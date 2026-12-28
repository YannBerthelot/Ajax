"""DreamerV3 (Hafner, Pasukonis, Ba and Lillicrap, 2023), as its paper-era
reference code runs it, for vector observations, synchronous, in float32 by
default or bfloat16 through train(precision=...).

A world model (block-GRU RSSM, encoder, decoder, reward and continue heads)
learns from replayed sequences; an actor and a critic learn in its
imagination; one joint gradient per update, with LaProp and adaptive
gradient clipping. One tick of the own-replay family's loop is the
reference's driver loop, made synchronous and seeded; each line is a method
below or the function it calls::

    filter the observation into the posterior, then sample the actor
        (the policy always samples, even in evaluation)  world_model.observe_and_act
    store one row per env, its action zeroed at is_last and its posterior
        latent kept for the replay context                            collect
    after the training start, the updates the train ratio gives the tick,
        run once the tick's rows are stored                        TrainRatio
        each on a fresh batch, online queue first, with fresh noise:
        world-model loss, imagined actor-critic loss, replay critic loss,
        one LaProp step, the slow critic's EMA            learner.train_step
        then the batch's posterior latents written back           update

n_timesteps counts rows, the reference's step: one per env per tick, reset
rows included. What DreamerV3 shares with other agents (its replay's sizing,
evaluation, logs, declarations and state) is in wiring.py;
docs/algorithms/dreamerv3.md gives each default's source and
docs/world_models/deviations.md each difference from the reference.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from functools import partial
from typing import Callable, Optional

import jax
import jax.numpy as jnp
import numpy as np

from ajax.agents.DreamerV3.learner import (
    LearnerState,
    draw_train_noise,
    init_learner,
    list_train_metrics,
    train_step,
)
from ajax.agents.DreamerV3.presets import PRESETS as PRESETS  # read by .preset
from ajax.agents.DreamerV3.state import LearningRate
from ajax.agents.DreamerV3.wiring import (
    DreamerV3State,
    DreamerV3Wiring,
    EnvSpec,
    TrainRatio,
    measure_env,
)
from ajax.agents.DreamerV3.wiring import (
    logger as logger,
)
from ajax.agents.DreamerV3.world_model import make_initial_carry, observe_and_act
from ajax.agents.families import TrainContext
from ajax.environments.row_collector import collect_row, init_row_collector_state
from ajax.log import MetricsAccumulator


@dataclass(kw_only=True, eq=False, repr=False)
class DreamerV3(DreamerV3Wiring):
    """DreamerV3, for vector observations and either action space. The env
    must not normalise observations or rewards.

    The world-model, actor-critic and optimiser fields are DreamerV3Config's
    of the same name and default, documented there; setup builds
    model_config from them. model_size and train_ratio are the reference's
    configuration for vector observations (dmc_proprio), every other default
    its defaults block's (sources in docs/algorithms/dreamerv3.md).

    Args:
        model_size: A preset of the model's widths, "1m" to "400m".
        units: The MLPs' width; None takes model_size's.
        deter: The deterministic state's width; None takes model_size's.
        hidden: The RSSM's hidden width; None takes model_size's.
        classes: Classes per categorical latent; None takes model_size's.
        return_horizon: 1 / (1 - gamma), the discount's horizon.
        train_ratio: Replayed steps trained per collected row: an update
            every batch_size * batch_length / train_ratio rows after the
            training start.
        batch_size: Sequences per batch.
        batch_length: Rows per sequence; each window holds one more, the
            replay context.
        replay_capacity: Rows kept, over all envs.
    """

    n_envs: int = 16
    model_size: str = "12m"
    units: Optional[int] = None
    deter: Optional[int] = None
    hidden: Optional[int] = None
    classes: Optional[int] = None
    stoch: int = 32
    blocks: int = 8
    # The world model.
    enc_layers: int = 3
    dec_layers: int = 3
    rew_layers: int = 1
    con_layers: int = 1
    bins: int = 255
    free_nats: float = 1.0
    unimix: float = 0.01
    dyn_scale: float = 1.0
    rep_scale: float = 0.1
    rec_scale: float = 1.0
    rew_scale: float = 1.0
    con_scale: float = 1.0
    # The actor-critic.
    actor_layers: int = 3
    critic_layers: int = 3
    actor_unimix: float = 0.01
    actor_scale: float = 1.0
    critic_scale: float = 1.0
    repval_scale: float = 0.3
    imag_horizon: int = 15
    return_horizon: float = 333
    lam: float = 0.95
    repval_lam: float = 0.95
    actent: float = 3e-4
    slowreg: float = 1.0
    slow_rate: float = 0.02
    retnorm_rate: float = 0.01
    retnorm_limit: float = 1.0
    minstd: float = 0.1
    maxstd: float = 1.0
    # LaProp with adaptive gradient clipping.
    learning_rate: LearningRate = 4e-5
    agc: float = 0.3
    agc_pmin: float = 1e-3
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-20
    warmup: int = 1000
    # The schedule and the replay.
    train_ratio: float = 512
    batch_size: int = 16
    batch_length: int = 64
    replay_capacity: int = 5_000_000
    #: Not a keyword: 1 - 1 / return_horizon, the discount of the continue
    #: target and of the replay critic.
    gamma: float = dataclasses.field(init=False)

    def init(self, key: jax.Array, context: TrainContext) -> DreamerV3State:
        """A fresh agent: parameters, optimisers, collector, empty replay."""
        learner_key, collector_key, training_key, evaluation_key = jax.random.split(
            key, 4
        )
        config, spec, replay = self.model_config, self.spec, context.buffer
        learner = init_learner(
            learner_key, config, spec.obs_dim, spec.action_dim, spec.discrete
        )
        carry = make_initial_carry(
            config, context.env_args.n_envs, spec.action_dim, spec.discrete
        )
        # An abstract trace of the training step, cached per configuration.
        metric_names = list_train_metrics(
            config,
            spec.obs_dim,
            spec.action_dim,
            spec.discrete,
            self.batch_size,
            self.batch_length,
        )
        return DreamerV3State(
            rng=training_key,
            eval_rng=evaluation_key,
            actor_state=learner.actor_state,
            critic_state=learner.critic_state,
            world_model_state=learner.world_model_state,
            retnorm=learner.retnorm,
            collector_state=init_row_collector_state(
                collector_key, context.env_args, policy_carry=carry
            ),
            replay_state=replay.init(
                spec.obs_dim,
                spec.action_dim,
                spec.discrete,
                config.deter,
                config.stoch,
                config.classes,
            ),
            train_metrics=MetricsAccumulator.zeros(metric_names),
            n_updates=jnp.zeros((), jnp.int32),
            n_logs=jnp.zeros((), jnp.int32),
        )

    def make_policy(self, agent_state: DreamerV3State) -> Callable:
        """observe_and_act with the agent's current parameters bound: the row
        collector's policy and the evaluation's."""
        return partial(
            observe_and_act,
            agent_state.world_model_state.params,
            agent_state.actor_state.params,
            config=self.model_config,
            action_dim=self.spec.action_dim,
            discrete=self.spec.discrete,
        )

    def collect(
        self, agent_state: DreamerV3State, tick: jax.Array, context: TrainContext
    ) -> tuple[DreamerV3State, jax.Array]:
        """Act and store one row per env.

        tick is the absolute, unbatched tick index (the scan input, offset
        on resume): the row of every env written now is the tick-th of its
        stream. Returns the state and tick, which locates the replay's newest
        rows for the tick's updates.
        """
        collector_state, row = collect_row(
            agent_state.collector_state,
            tick,
            self.make_policy(agent_state),
            env_args=context.env_args,
            reset_mode="dynamic",
            timestep_unit="rows",
        )
        agent_state = agent_state.replace(
            collector_state=collector_state,
            replay_state=context.buffer.add(agent_state.replay_state, row, tick),
        )
        return agent_state, tick

    def count_updates(
        self, agent_state: DreamerV3State, tick: jax.Array, context: TrainContext
    ) -> jax.Array:
        # The train ratio reads the absolute tick alone.
        del agent_state, context
        return self.schedule.updates_in_tick(tick)

    def planned_updates(self, ticks: np.ndarray) -> np.ndarray:
        return np.asarray(self.schedule.updates_in_tick(jnp.asarray(ticks)))

    def update(
        self, agent_state: DreamerV3State, tick: jax.Array, context: TrainContext
    ) -> tuple[DreamerV3State, None]:
        """One training step on a fresh batch, then the write-back.

        tick is the absolute, unbatched tick whose rows were added last: the
        replay holds tick + 1 rows per env. The batch pops the online queue
        and fills up uniformly (StreamReplay.sample); the learner's step
        (replay context, joint gradient, LaProp, slow critic) draws fresh
        noise. Its posterior latents of the trained rows are written back at
        once, where the reference writes them back asynchronously. The loop
        folds the extensions' post_update phase after it.
        """
        config, spec, replay = self.model_config, self.spec, context.buffer
        rows = jnp.asarray(tick, jnp.int32) + 1
        sample_key, noise_key, agent_state = agent_state.get_keys_and_new_state(2)
        replay_state, index = replay.sample(agent_state.replay_state, rows, sample_key)
        batch = replay.gather(
            replay_state, index, spec.action_dim if spec.discrete else None
        )
        noise = draw_train_noise(
            noise_key,
            config,
            replay.batch_size,
            replay.batch_length,
            spec.action_dim,
            spec.discrete,
        )
        trained = LearnerState(
            world_model_state=agent_state.world_model_state,
            actor_state=agent_state.actor_state,
            critic_state=agent_state.critic_state,
            retnorm=agent_state.retnorm,
        )
        learner, entries, metrics = train_step(trained, batch, noise, config=config)
        agent_state = agent_state.replace(
            world_model_state=learner.world_model_state,
            actor_state=learner.actor_state,
            critic_state=learner.critic_state,
            retnorm=learner.retnorm,
            replay_state=replay.write_back(replay_state, index, entries),
            n_updates=agent_state.n_updates + 1,
            train_metrics=agent_state.train_metrics.add(metrics),
        )
        return agent_state, None


__all__ = ["DreamerV3", "DreamerV3State", "EnvSpec", "TrainRatio", "measure_env"]

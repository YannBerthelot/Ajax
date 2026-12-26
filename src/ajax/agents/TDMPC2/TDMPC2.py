"""TD-MPC2 (Hansen, Su and Wang, ICLR 2024; arXiv:2310.16828v2), single-task
and online, as its paper-era code runs it.

A decoder-free world model (encoder, latent dynamics, two-hot reward and Q
ensemble) and a policy prior, trained on sub-trajectories of a
whole-episode replay (core, buffer), acting by MPPI planning in latent
space (planner). One tick of the own-replay family's loop is the
reference's online loop on obs-aligned rows, each line a method or class
below::

    act: uniform random up to the seed tick and on held ticks, else
        the MPPI planner, its warm start reset where an episode starts  collect
    store one row per env in the episode ring, in place                collect
    the burst of seed_steps updates on the seed tick, then updates_per_step
        per env step                                       FixedLengthSchedule
    each update on a fresh batch with fresh noise                       update
    every log_frequency env steps: evaluate and log           report, evaluate

T + 1 ticks make an episode of T agent steps: T stepping ticks, then the
held tick that emits the final observation and resets the envs with a fresh
key. With one env this is the reference exactly: random actions at env
steps 0 .. S, a burst of S updates right after step S, then one update per
env step; more envs generalise it. n_timesteps counts env (agent) steps,
summed over envs; logs add env_frames = env steps * action_repeat, the
papers' x-axis.

What TD-MPC2 shares with the framework (its declarations, settings, replay,
evaluation, schedules and state) is in wiring.py. docs/algorithms/tdmpc2.md
gives each default's source; docs/world_models/deviations.md lists every
departure from the reference by number.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Callable, Optional

import jax
import jax.numpy as jnp

from ajax.agents.families import TrainContext
from ajax.agents.TDMPC2 import core
from ajax.agents.TDMPC2.buffer import (
    EpisodeBufferState,
    EpisodicBuffer,
    EpisodicBufferState,
)
from ajax.agents.TDMPC2.planner import plan_for_envs
from ajax.agents.TDMPC2.presets import PRESETS as PRESETS  # read by TDMPC2.preset
from ajax.agents.TDMPC2.state import TDMPC2Config
from ajax.agents.TDMPC2.wiring import (
    EpisodicSchedule,
    FixedLengthSchedule,
    TDMPC2State,
    TDMPC2Wiring,
    logger,
    refuse_terminations,
    refuse_untrained,
)
from ajax.environments.row_collector import collect_row, init_row_collector_state
from ajax.types import FloatOrCallable


@dataclass(kw_only=True, eq=False, repr=False)
class TDMPC2(TDMPC2Wiring):
    """TD-MPC2 for continuous control, single task, online. Every default is
    the paper's (the reference's config.yaml, where lr is learning_rate);
    setup builds model_config (TDMPC2Config) from them.

    Continuous actions only. The env must be fixed-length and
    non-terminating (all DMC tasks): a termination raises ValueError after
    train, since the paper-era agent bootstraps through every episode end.
    Pass episodic=True to train on terminating tasks, for example
    TDMPC2.preset("MuJoCo", "mujoco:Hopper-v5", episodic=True); see
    docs/algorithms/tdmpc2.md (deviation T10).
    Observations and rewards are the env's raw values, as in the reference.
    The replay keeps min(buffer_size, total) env steps, total being the
    run's when a train call ends; every call sizes it again, so a run
    trained in chunks replays what the uninterrupted run does.

    Extensions: pretrain, post_update (after every update, step = env
    steps), eval_metrics (with init_state) and observe (the observation
    features, which the row collector and the evaluation append and the
    encoder reads).

    Args:
        model_size: A preset of 1, 5, 19, 48 or 317 M parameters, which
            fills the widths left None.
        enc_dim: The encoder's hidden width; None takes model_size's.
        mlp_dim: The other networks' hidden width; None takes model_size's.
        latent_dim: The latent state's width; None takes model_size's.
        num_enc_layers: The encoder's layers; None takes model_size's.
        num_q: Q-functions in the ensemble; None takes model_size's.
        simnorm_dim: The size of each simplex the latent is normalised over.
        num_bins: Bins of the two-hot reward and value targets.
        vmax: The largest symlog value the bins cover.
        dropout: Dropout rate in each Q member's first layer.
        horizon: Length of the training sub-trajectories and of the plans.
        rho: Per-step decay of the loss weights along the horizon.
        consistency_coef: Weight of the latent-consistency loss.
        reward_coef: Weight of the reward loss.
        value_coef: Weight of the value loss.
        learning_rate: A float or a schedule.
        enc_lr_scale: The encoder trains at learning_rate * enc_lr_scale.
        grad_clip_norm: Global gradient-norm clip of each update.
        pi_eps: The policy prior's Adam epsilon.
        tau: The target Q-functions' update rate.
        entropy_coef: The policy prior's entropy weight.
        log_std_min: Lower bound of the policy prior's log standard deviation.
        log_std_max: Upper bound of the policy prior's log standard deviation.
        batch_size: Sub-trajectories of horizon + 1 rows per update.
        buffer_size: Env steps kept in replay.
        seed_steps: Random env steps before training. None: max(1000, 5 T),
            T the episode length in agent steps.
        updates_per_step: Updates per env step after the seed phase.
        gamma: None derives it from T: clip((T/discount_denom - 1) /
            (T/discount_denom), discount_min, discount_max).
        discount_denom: Divisor of T in the derived gamma (see gamma).
        discount_min: Lower clip of the derived gamma.
        discount_max: Upper clip of the derived gamma.
        iterations: MPPI iterations per plan.
        num_samples: Action sequences sampled per iteration.
        num_elites: Sequences kept per iteration.
        num_pi_trajs: Sequences proposed by the policy prior.
        min_std: The smallest MPPI standard deviation.
        max_std: The largest MPPI standard deviation, the first iteration's.
        temperature: The MPPI weighting's temperature.
        episodic: Take terminating tasks (the latest official code's
            episodic mode): a termination head, 1 - terminated in the
            targets and the planner, a replay of variable-length episodes,
            and n_timesteps counting rows (env steps plus one per finished
            episode).
        termination_coef: The termination head's loss weight (episodic).
    """

    # The model's, the update's and the planner's defaults are written once,
    # in TDMPC2Config; the multi-task agent takes TDMPC2's.
    model_size: int = 5
    enc_dim: Optional[int] = None
    mlp_dim: Optional[int] = None
    latent_dim: Optional[int] = None
    num_enc_layers: Optional[int] = None
    num_q: Optional[int] = None
    simnorm_dim: int = TDMPC2Config.simnorm_dim
    num_bins: int = TDMPC2Config.num_bins
    vmax: float = TDMPC2Config.vmax
    dropout: float = TDMPC2Config.dropout
    horizon: int = TDMPC2Config.horizon
    rho: float = TDMPC2Config.rho
    consistency_coef: float = TDMPC2Config.consistency_coef
    reward_coef: float = TDMPC2Config.reward_coef
    value_coef: float = TDMPC2Config.value_coef
    learning_rate: FloatOrCallable = 3e-4
    enc_lr_scale: float = 0.3
    grad_clip_norm: float = TDMPC2Config.grad_clip_norm
    pi_eps: float = 1e-5
    tau: float = TDMPC2Config.tau
    entropy_coef: float = TDMPC2Config.entropy_coef
    log_std_min: float = TDMPC2Config.log_std_min
    log_std_max: float = TDMPC2Config.log_std_max
    batch_size: int = TDMPC2Config.batch_size
    buffer_size: int = TDMPC2Config.buffer_size
    seed_steps: Optional[int] = None
    updates_per_step: float = 1.0
    gamma: Optional[float] = None
    discount_denom: float = 5
    discount_min: float = 0.95
    discount_max: float = 0.995
    iterations: int = TDMPC2Config.iterations
    num_samples: int = TDMPC2Config.num_samples
    num_elites: int = TDMPC2Config.num_elites
    num_pi_trajs: int = TDMPC2Config.num_pi_trajs
    min_std: float = TDMPC2Config.min_std
    max_std: float = TDMPC2Config.max_std
    temperature: float = TDMPC2Config.temperature
    episodic: bool = TDMPC2Config.episodic
    termination_coef: float = TDMPC2Config.termination_coef

    def init(self, key: jax.Array, context: TrainContext) -> TDMPC2State:
        """Fresh networks and optimizers (core.create_update_state), a zero
        planner carry, reset envs (every env's first row is is_first) and an
        empty replay."""
        model_key, collector_key, training_key, evaluation_key = jax.random.split(
            key, 4
        )
        config = self.model_config
        learner = core.create_update_state(
            model_key,
            config,
            self.obs_dim,
            self.action_dim,
            learning_rate=self.learning_rate,
            enc_lr_scale=float(self.enc_lr_scale),
            pi_eps=float(self.pi_eps),
            weight_decay=float(self.weight_decay),
        )
        # The planner's warm-start mean per env (the reference's prev_mean).
        planner_carry = jnp.zeros(
            (context.env_args.n_envs, config.horizon, self.action_dim)
        )
        collector_state = init_row_collector_state(
            collector_key, context.env_args, policy_carry=planner_carry
        )
        return TDMPC2State(
            rng=training_key,
            eval_rng=evaluation_key,
            actor_state=learner.actor_state,
            world_model_state=learner.world_model_state,
            q_scale=learner.q_scale,
            pi_gradnorm_sq=learner.pi_gradnorm_sq,
            collector_state=collector_state,
            buffer_state=context.buffer.init(),
            update_metrics=core.make_zero_update_metrics(
                learner, config, self.resolved_gamma, self.obs_dim, self.action_dim
            ),
            n_terminations=jnp.zeros((), jnp.int32),
            n_updates=jnp.zeros((), jnp.int32),
            n_logs=jnp.zeros((), jnp.int32),
        )

    def collect(
        self, agent_state: TDMPC2State, tick: jax.Array, context: TrainContext
    ) -> tuple[TDMPC2State, jax.Array]:
        """Act and store one row per env on the absolute, unbatched tick;
        returns the state and the tick, which locates the replay's newest rows
        for the tick's updates. The episodic mode collects in the dynamic
        reset mode, counting rows."""
        previous_collector = agent_state.collector_state
        collector_state, row = collect_row(
            previous_collector,
            tick,
            self.make_planner_policy(agent_state, self.resolved_gamma, eval_mode=False),
            env_args=context.env_args,
            reset_mode="dynamic" if self.episodic else "static",
            episode_length=self.schedule.episode_length,  # the static mode's
            random_phase=self.schedule.random_phase(tick),
            timestep_unit="rows" if self.episodic else "env_steps",
        )
        replay, buffer = agent_state.buffer_state, context.buffer
        if isinstance(buffer, EpisodicBuffer):
            assert isinstance(replay, EpisodicBufferState)
            # The row's index in its episode: a final row (the env held) is
            # its episode's last, after last_episode_length steps.
            assert previous_collector.step_in_episode is not None
            step = jnp.where(
                previous_collector.is_last,
                previous_collector.last_episode_length,
                previous_collector.step_in_episode,
            )
            replay = buffer.add(replay, row, step, tick)
        else:
            assert isinstance(replay, EpisodeBufferState)
            replay = buffer.add(replay, row.obs, row.action, row.reward, tick)
        agent_state = agent_state.replace(
            collector_state=collector_state,
            buffer_state=replay,
            # True terminations on scheduled episode ends (the off-schedule
            # ones are the collector's n_offschedule_dones); every one in the
            # episodic mode.
            n_terminations=agent_state.n_terminations
            + jnp.sum(row.is_terminal, dtype=jnp.int32),
        )
        return agent_state, tick

    def count_updates(
        self, agent_state: TDMPC2State, tick: jax.Array, context: TrainContext
    ) -> jax.Array:
        """The schedule's updates of the tick. The episodic mode's follow the
        envs the tick stepped (those not held: the collector sets is_first
        exactly after a held tick) and wait for a sampleable episode."""
        if isinstance(self.schedule, FixedLengthSchedule):
            return self.schedule.n_updates(tick)
        replay, buffer = agent_state.buffer_state, context.buffer
        assert isinstance(buffer, EpisodicBuffer)
        assert isinstance(replay, EpisodicBufferState)
        held = agent_state.collector_state.is_first  # held this tick
        stepped = context.env_args.n_envs - jnp.sum(held, dtype=jnp.int32)
        ready = buffer.num_episodes(replay, tick, self.model_config.horizon)
        return jnp.where(ready > 0, self.schedule.n_updates(tick, stepped), 0)

    def update(
        self, agent_state: TDMPC2State, tick: jax.Array, context: TrainContext
    ) -> tuple[TDMPC2State, None]:
        """The reference's agent.update(buffer) after the tick's rows: a fresh
        batch and fresh noise, then core.update, its logged quantities kept
        on update_metrics. The loop folds post_update after it."""
        config, buffer = self.model_config, context.buffer
        sample_key, noise_key, agent_state = agent_state.get_keys_and_new_state(2)
        replay = agent_state.buffer_state
        if isinstance(buffer, EpisodicBuffer):
            assert isinstance(replay, EpisodicBufferState)
            batch = buffer.sample(
                replay, sample_key, tick, config.batch_size, config.horizon
            )
        else:
            assert isinstance(replay, EpisodeBufferState)
            batch = buffer.sample(
                replay, sample_key, tick, config.batch_size, config.horizon
            )
        noise = core.draw_update_noise(
            noise_key, config, config.batch_size, buffer.action_dim
        )
        agent_state, metrics = core.update(
            agent_state,
            batch,
            noise,
            config=config,
            gamma=self.resolved_gamma,
        )
        agent_state = agent_state.replace(
            n_updates=agent_state.n_updates + 1, update_metrics=metrics
        )
        return agent_state, None

    def make_planner_policy(
        self, agent_state: TDMPC2State, gamma: float, eval_mode: bool
    ) -> Callable:
        """plan_for_envs with the agent's current parameters and the gamma
        its caller passes bound: the row collector's policy and the
        evaluation's."""
        return partial(
            plan_for_envs,
            wm_params=agent_state.world_model_state.params,
            pi_params=agent_state.actor_state.params,
            config=self.model_config,
            gamma=gamma,
            eval_mode=eval_mode,
        )


# Defined in wiring.py and presets.py, still imported from here.
__all__ = [
    "PRESETS",
    "TDMPC2",
    "EpisodicSchedule",
    "FixedLengthSchedule",
    "TDMPC2State",
    "logger",
    "refuse_terminations",
    "refuse_untrained",
]

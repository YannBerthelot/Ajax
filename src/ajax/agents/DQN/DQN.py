"""Deep Q-Network (Mnih et al., 2015), as its reference code,
google-deepmind/dqn, runs it, for discrete action spaces.

One iteration on the replay family's loop (ReplayAgent): each env takes an
epsilon-greedy step on the greedy Q-network (DQN.choose_behaviour), uniform
during the warm-up, into the replay; from learning_starts, every
train_frequency env steps, n_gradient_steps updates, each line one function
below::

    y = scale r + gamma (1 - d) max_a' Q_target(s', a')        compute_dqn_td_target
        Double DQN: Q_target(s', argmax_a' Q(s', a'))    compute_double_dqn_td_target
    one centred-RMSProp step of Q down Huber_1(Q(s, a) - y)
                                         (critics.q_gradient_step, DQN.update_q_network)
    every target_update_interval-th update:
        Q_target <- tau Q + (1 - tau) Q_target

A hard refresh is tau=1 every target_update_interval updates (the
paper's), a Polyak one tau<1 every update. The Q-network lives in
agent_state.actor_state, which the shared evaluation reads (the greedy
policy, argmax_a Q); critic_state mirrors it at init and is never stepped.

What DQN shares with other agents (its declarations, settings hooks, state
and metrics) is in wiring.py, its presets in presets.py;
docs/algorithms/dqn.md gives each default's source.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional

import jax
import jax.numpy as jnp

from ajax.agents.critics import q_gradient_step
from ajax.agents.DQN.presets import PRESETS as PRESETS  # read by DQN.preset
from ajax.agents.DQN.wiring import (
    AuxiliaryLogs,
    DQNState,
    DQNWiring,
    PolicyAuxiliaries,
    adjust_value_targets_by_extensions,
)
from ajax.agents.families import TrainContext
from ajax.agents.update_steps import (
    bind_critic_objective,
    bootstrap_cuts,
    derive_extensions_key,
    run_if,
    scan_on_indexed_keys,
)
from ajax.buffers.utils import get_batch_from_buffer
from ajax.environments.interaction import (
    epsilon_greedy,
    explore_pipeline,
    reward_statistics,
)
from ajax.environments.utils import get_action_dim
from ajax.extensions.base import merge_metrics
from ajax.networks.q_networks import get_initialized_q_network, predict_q
from ajax.schedule import linear
from ajax.state import LoadedTrainState
from ajax.types import Architecture


@dataclass(kw_only=True, eq=False, repr=False)
class DQN(DQNWiring):
    """Deep Q-Network (Mnih et al., 2015) for discrete action spaces: a
    Q-network trained by TD against a periodically refreshed target network
    (the module's equations), acting epsilon-greedy.

    The defaults (sources in docs/algorithms/dqn.md): on vector
    observations, CleanRL's dqn.py, the classic-control reference, with its
    Adam and squared loss; on image observations (cnn_image_shape), Mnih et
    al.'s optimiser and Huber loss (optimizer_settings, default_td_loss),
    which the reference runs on Atari, where rewards are clipped to
    [-1, 1]: on CartPole's unclipped rewards that loss does not learn.

    Ajax counts the steps collected, CleanRL numbers them from 0
    (global_step): an update and a refresh of Ajax's at its 10,500th step
    are CleanRL's at global_step 10,500, its 10,501st. Ajax also updates
    and refreshes at step 10,000, where CleanRL waits for global_step >
    learning_starts: learning_starts counts the steps collected before the
    first update (ReplayAgent).

    Args:
        learning_rate: The one Q-network's learning rate.
        architecture: The one Q-network's hidden layers.
        train_frequency: Env steps between updating ticks.
        tau: The target's refresh rate: 1 every target_update_interval
            updates is the hard refresh, below 1 every update a Polyak one.
        target_update_interval: Updates between the target's refreshes.
            CleanRL refreshes every 500 env steps, after that step's
            update, so every 50 updates at train_frequency 10. The interval
            counts updates so that it keeps its meaning where no env step
            is taken (train_offline, a pretraining's updates).
        reward_scale: Multiplies the rewards in the target.
        n_gradient_steps: The updates per updating tick, once
            learning_starts is reached.
        epsilon_start: Epsilon-greedy's rate until epsilon_decay_start; it
            then falls linearly to epsilon_end over epsilon_decay_frac of
            training.
        epsilon_end: Epsilon-greedy's rate after the decay.
        epsilon_decay_frac: The fraction of training epsilon decays over.
        epsilon_decay_start: The step the decay starts at: 0 as CleanRL;
            Mnih et al.'s code starts it after its warm-up (the preset).
        td_target_fn: The TD target: None is compute_dqn_td_target;
            compute_double_dqn_td_target is Double DQN's. Either returns the
            target, the next actions it scored and the values it
            bootstrapped there, which the extensions learning from the
            target read; a function may return the target alone.
        td_loss_fn: The TD loss: None is default_td_loss, the observation
            kind's reference; compute_mse_td_loss and
            compute_huber_1_td_loss (ajax.agents.critics) name either. An
            extension's critic_objective (ajax.extensions.base) takes its
            place, with or without one.
        q_network_cls: The Q-network module: None is QNetwork;
            DuelingQNetwork (ajax.networks.q_networks) the dueling
            architecture.
    """

    learning_rate: float = 2.5e-4
    architecture: Architecture = ("120", "relu", "84", "relu")
    gamma: float = 0.99
    buffer_size: int = 10_000
    batch_size: int = 128
    learning_starts: int = 10_000
    train_frequency: int = 10
    tau: float = 1.0
    target_update_interval: int = 50
    reward_scale: float = 1.0
    n_gradient_steps: int = 1
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_frac: float = 0.5
    epsilon_decay_start: int = 0
    td_target_fn: Optional[Callable] = None
    td_loss_fn: Optional[Callable] = None
    q_network_cls: Optional[type] = None

    def make_epsilon_schedule(
        self, context: TrainContext
    ) -> Callable[[Any], jax.Array]:
        """The exploration rate at a timestep: epsilon_start until
        epsilon_decay_start, linear over the next epsilon_decay_frac of the
        horizon, then flat."""
        decay = linear(
            self.epsilon_start,
            self.epsilon_end,
            self.epsilon_decay_frac * context.total_timesteps,
        )
        return lambda timestep: decay(timestep - self.epsilon_decay_start)

    def choose_behaviour(self, context: TrainContext) -> Callable:
        """Epsilon-greedy collection on the greedy Q-network, uniform (or
        the warm-up's chooser) until learning_starts."""
        env_args = context.env_args
        n_actions = get_action_dim(env_args.env, env_args.env_params)
        explore = epsilon_greedy(self.make_epsilon_schedule(context), n_actions)
        return explore_pipeline(explore, False, n_actions, warmups=env_args.warmups)

    def init(self, key: jax.Array, context: TrainContext) -> DQNState:
        """The Q-network and the collector, writing to the replay."""
        training_key, init_key, collector_key, evaluation_key = jax.random.split(key, 4)
        env_args = context.env_args
        q_state = context.initialise(
            lambda network_args: get_initialized_q_network(
                key=init_key,
                env_config=env_args,
                optimizer_config=context.critic_optimizer_args,
                network_config=network_args,
                n_actions=get_action_dim(env_args.env, env_args.env_params),
                q_network_cls=self.q_network_cls,
            )
        )
        return DQNState(
            rng=training_key,
            eval_rng=evaluation_key,
            actor_state=q_state,
            critic_state=q_state,
            collector_state=context.make_collector(collector_key),
        )

    def update(
        self, agent_state: DQNState, context: TrainContext
    ) -> tuple[DQNState, AuxiliaryLogs]:
        """n_gradient_steps steps of the Q-network: the metrics of the last."""

        def step(agent_state: DQNState, _: Any) -> tuple[DQNState, AuxiliaryLogs]:
            return self.update_q_network(agent_state, context)

        # Carry-only scan: only the final step's metrics are materialised,
        # each step on a key of its index (update_steps.scan_on_indexed_keys).
        return scan_on_indexed_keys(step, agent_state, self.n_gradient_steps)

    def update_q_network(
        self, agent_state: DQNState, context: TrainContext
    ) -> tuple[DQNState, AuxiliaryLogs]:
        """One gradient step on a replay batch, then the target's refresh
        every target_update_interval steps; also logs the exploration rate
        at the collector's timestep."""
        sample_key, agent_state = agent_state.get_keys_and_new_state()
        collector = agent_state.collector_state
        batch = get_batch_from_buffer(
            self.buffer,
            collector.buffer_state,
            sample_key,
            reward_statistics(
                collector.env_state, collector.swept_reward_normalization
            ),
        )
        observations, actions, rewards = batch.obs, batch.action, batch.reward
        terminated, next_observations = batch.terminated, batch.next_obs
        # A truncated row bootstraps on its final observation (bootstrap_obs).
        dones = bootstrap_cuts(terminated.astype(jnp.float32), context.extensions)
        td_target_fn = self.td_target_fn
        if td_target_fn is None:
            td_target_fn = compute_dqn_td_target
        td_loss_fn = self.td_loss_fn
        if td_loss_fn is None:
            td_loss_fn = self.default_td_loss()
        targeted: Any = td_target_fn(
            q_state=agent_state.actor_state,
            next_observations=next_observations,
            dones=dones,
            rewards=rewards,
            gamma=self.gamma,
            reward_scale=self.reward_scale,
        )
        # A td_target_fn returning the target alone (the form before 0.6)
        # gives the extensions no next actions or values.
        target_q, next_actions, next_values = targeted, None, None
        if isinstance(targeted, tuple):
            target_q, next_actions, next_values = targeted
        # Bound to the extensions' states as the previous update left them,
        # before on_target moves them (Extension.critic_objective).
        objective = bind_critic_objective(
            context.extensions, agent_state, sample_key, context.total_timesteps
        )
        if objective is not None:
            td_loss_fn = one_member_objective(objective)
        # The extensions reshape the target, then add their loss terms, each
        # on a key of its own.
        target_key, loss_key = jax.random.split(derive_extensions_key(sample_key))
        target_q, target_metrics, ext_state = adjust_value_targets_by_extensions(
            agent_state,
            batch,
            dones,
            target_q,
            next_actions,
            next_values,
            self.gamma,
            self.reward_scale,
            target_key,
            context,
        )
        agent_state = agent_state.replace(ext_state=ext_state)
        q_state, value_aux, loss_metrics = q_gradient_step(
            agent_state,
            observations,
            actions,
            target_q,
            td_loss_fn,
            context.extensions,
            loss_key,
            context.total_timesteps,
        )
        refresh = (agent_state.n_updates % self.target_update_interval) == 0
        q_state = run_if(
            refresh, lambda q_state: q_state.soft_update(self.tau), q_state
        )
        agent_state = agent_state.replace(
            actor_state=q_state, n_updates=agent_state.n_updates + 1
        )
        epsilon = self.make_epsilon_schedule(context)(collector.timestep)
        return agent_state, AuxiliaryLogs(
            value=value_aux,
            policy=PolicyAuxiliaries(epsilon=epsilon),
            extensions=merge_metrics(target_metrics, loss_metrics),
        )


def one_member_objective(objective: Callable) -> Callable:
    """An extension's critic_objective as DQN's TD loss: the one Q-network's
    values at the taken actions are an ensemble of one member, its axis
    first (Extension.critic_objective)."""

    def td_loss(q_taken: jax.Array, target_q: jax.Array) -> jax.Array:
        return objective(q_taken[None], target_q)

    return td_loss


# -- DQN's equations, in the order the update calls them ---------------------
def compute_dqn_td_target(
    q_state: LoadedTrainState,
    next_observations: jax.Array,
    dones: jax.Array,
    rewards: jax.Array,
    gamma: float,
    reward_scale: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """DQN's target: y = scale r + gamma (1 - d) max_a' Q_target(s', a'), the
    greedy next actions and their values."""
    rewards = rewards * reward_scale
    next_q_values = predict_q(q_state, q_state.target_params, next_observations)
    max_next_q_values = jnp.max(next_q_values, axis=-1, keepdims=True)
    target = rewards + gamma * (1.0 - dones) * max_next_q_values
    next_actions = jnp.argmax(next_q_values, axis=-1, keepdims=True)
    return (
        jax.lax.stop_gradient(target),
        next_actions,
        jax.lax.stop_gradient(max_next_q_values),
    )


def compute_double_dqn_td_target(
    q_state: LoadedTrainState,
    next_observations: jax.Array,
    dones: jax.Array,
    rewards: jax.Array,
    gamma: float,
    reward_scale: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Double DQN's target (van Hasselt et al., 2016): the online network
    selects the next action, the target network scores it, which removes
    the maximisation bias of max_a' Q_target::

        a* = argmax_a' Q(s', a')
        y  = scale r + gamma (1 - d) Q_target(s', a*)

    In place of compute_dqn_td_target: DQN(..., td_target_fn=
    compute_double_dqn_td_target). Returns the target, a* and Q_target(s', a*).
    """
    rewards = rewards * reward_scale
    next_online_q_values = predict_q(q_state, q_state.params, next_observations)
    next_actions = jnp.argmax(next_online_q_values, axis=-1, keepdims=True)
    next_target_q_values = predict_q(q_state, q_state.target_params, next_observations)
    next_q_values = jnp.take_along_axis(next_target_q_values, next_actions, axis=-1)
    target = rewards + gamma * (1.0 - dones) * next_q_values
    return (
        jax.lax.stop_gradient(target),
        next_actions,
        jax.lax.stop_gradient(next_q_values),
    )

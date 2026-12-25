"""Parallelised Q-Network (Gallici et al., 2024, "Simplifying Deep Temporal
Difference Learning"), as its reference code, purejaxql, runs it; its
Q-network is PQNNetwork.

One iteration. The on-policy family runs the epsilon-greedy policy for
n_steps in each of n_envs envs
(OnPolicyAgent, PQN.choose_behaviour); each
line after that is a function below::

    V_t = max_a Q(s_{t+1}, a), on the network that collected      PQN.update
    G_t = r_t + gamma ((1 - lambda) V_t + lambda G_{t+1})
          (r_t at an episode's end)                    compute_q_lambda_targets
          no gradient flows back through the targets G_t
    for each of n_epochs, for each minibatch of shuffled single steps:
        one RAdam step of Q down (Q(s_t, a_t) - G_t)^2 / 2     compute_half_mse_td_loss
                                                (critics.q_gradient_step)

PQN is DQN's sibling: it shares the value agents' Q-network wrapper
(ajax.networks.q_networks), their TD step (ajax.agents.critics)
and epsilon-greedy collection, not DQN's code. What PQN shares with other
agents (its declarations, settings hooks, state and metrics) is in
wiring.py, its presets in presets.py; docs/algorithms/pqn.md gives each
default's source.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, Literal, Optional, Tuple

import jax
import jax.numpy as jnp

from ajax.agents.critics import q_gradient_step
from ajax.agents.families import TrainContext
from ajax.agents.minibatch import get_minibatches_from_batch
from ajax.agents.PQN.networks import PQNNetwork
from ajax.agents.PQN.presets import PRESETS as PRESETS  # read by PQN.preset
from ajax.agents.PQN.wiring import (
    AuxiliaryLogs,
    PolicyAuxiliaries,
    PQNState,
    PQNWiring,
    adjust_value_targets_by_extensions,
)
from ajax.agents.update_steps import derive_extensions_key
from ajax.buffers.utils import as_read
from ajax.environments.interaction import epsilon_greedy, explore_pipeline
from ajax.environments.utils import get_action_dim
from ajax.extensions.base import merge_metrics
from ajax.networks.q_networks import get_initialized_q_network, predict_q
from ajax.schedule import linear
from ajax.state import LoadedTrainState, Transition
from ajax.types import Architecture


@dataclass(kw_only=True, eq=False, repr=False)
class PQN(PQNWiring):
    """Parallelised Q-Network (Gallici et al., 2024) for discrete action spaces.

    On-policy value-based RL: vectorised rollouts, Q(lambda) regression
    targets, no replay buffer and no target network -- training stability
    instead comes from LayerNorm in the Q-network. The policy is greedy
    over Q, with epsilon-greedy exploration during collection.

    The defaults are its reference's MinAtar config (sources in
    docs/algorithms/pqn.md): RAdam decayed linearly over the run, and
    MinAtar's network on images, which it reads divided by 255. On vector
    observations, which that config does not cover, the network is the
    128-128 LayerNorm MLP.

    Args:
        learning_rate: The one Q-network's learning rate.
        learning_rate_decay: "linear" makes the rate fall linearly to 1e-20
            over the run's gradient steps, as the reference's MinAtar and
            CartPole configs do (its Atari config keeps the rate constant);
            None keeps it constant. A schedule given as learning_rate runs
            as given.
        architecture: The one Q-network's hidden layers.
        q_lambda: Q(lambda)'s trace decay (0, 1-step TD; 1, Monte Carlo).
        num_minibatches: Minibatches per epoch; must divide the rollout's
            n_steps * n_envs rows.
        reward_scale: Multiplies the rewards in the targets.
        max_grad_norm: The global clip of the gradient; None turns it off.
        epsilon_start: Epsilon-greedy's rate at the start of its linear
            decay, which ends at epsilon_end after the first
            epsilon_decay_frac of training.
        epsilon_end: Epsilon-greedy's rate after the decay.
        epsilon_decay_frac: The fraction of training epsilon decays over.
        td_loss_fn: The TD loss: None is compute_half_mse_td_loss, the
            reference's; make_huber_td_loss(delta) (from
            ajax.agents.critics) the Huber loss.
    """

    n_envs: int = 128
    learning_rate: float = 5e-4
    learning_rate_decay: Optional[Literal["linear"]] = "linear"
    architecture: Architecture = ("128", "relu", "128", "relu")
    gamma: float = 0.99
    q_lambda: float = 0.65
    n_steps: int = 32
    n_epochs: int = 2
    num_minibatches: int = 32
    reward_scale: float = 1.0
    max_grad_norm: Optional[float] = 10.0
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_frac: float = 0.1
    td_loss_fn: Optional[Callable] = None

    def make_epsilon_schedule(
        self, context: TrainContext
    ) -> Callable[[Any], jax.Array]:
        """The exploration rate at a timestep: linear over the first
        epsilon_decay_frac of the horizon, then flat."""
        return linear(
            self.epsilon_start,
            self.epsilon_end,
            self.epsilon_decay_frac * context.total_timesteps,
        )

    def choose_behaviour(self, context: TrainContext) -> Callable:
        """Epsilon-greedy collection on the greedy Q-network."""
        env_args = context.env_args
        n_actions = get_action_dim(env_args.env, env_args.env_params)
        epsilon_schedule = self.make_epsilon_schedule(context)
        # The reference reads epsilon once per update, at its update count:
        # here at the first step of the rollout, update count x rollout size.
        rollout_size = self.n_steps * env_args.n_envs

        def epsilon_at_rollout_start(timestep: jax.Array) -> jax.Array:
            return epsilon_schedule(timestep - timestep % rollout_size)

        return explore_pipeline(
            epsilon_greedy(epsilon_at_rollout_start, n_actions),
            False,
            n_actions,
            warmup=False,
            keep_q_values=True,
        )

    def init(self, key: jax.Array, context: TrainContext) -> PQNState:
        """The Q-network and the collector."""
        training_key, init_key, collector_key, evaluation_key = jax.random.split(key, 4)
        env_args = context.env_args
        q_state = context.initialise(
            lambda network_args: get_initialized_q_network(
                key=init_key,
                env_config=env_args,
                optimizer_config=self.decayed_optimizer_args(context),
                network_config=network_args,
                n_actions=get_action_dim(env_args.env, env_args.env_params),
                q_network_cls=PQNNetwork,
            )
        )
        # The single Q-network lives in actor_state (so the shared eval loop
        # works); critic_state mirrors it at init and is never updated.
        return PQNState(
            rng=training_key,
            eval_rng=evaluation_key,
            actor_state=q_state,
            critic_state=q_state,
            collector_state=context.make_collector(collector_key),
        )

    def update(
        self,
        agent_state: PQNState,
        rollout: Transition,
        agent_state_at_rollout_start: PQNState,
        context: TrainContext,
    ) -> Tuple[PQNState, AuxiliaryLogs]:
        """One PQN update on an (n_steps, n_envs) rollout: Q(lambda)
        targets bootstrapped on the current network (no target network), then
        n_epochs epochs of TD steps, the rollout reshuffled each epoch;
        also logs the epsilon its rollout read (the schedule read once per
        update, as purejaxql reads it)."""
        del agent_state_at_rollout_start  # a feedforward network replays nothing
        extensions, total_timesteps = context.extensions, context.total_timesteps
        # Q is fitted at the actions the steps executed, whose rewards and
        # next observations the targets read: an action extension (JSRL) may
        # execute another than the policy's column (rollout.action).
        actions = rollout.executed_action
        next_q_max = bootstrap_q_max(agent_state.actor_state, rollout)
        targets = compute_q_lambda_targets(
            rollout.reward * self.reward_scale,
            next_q_max,
            rollout.terminated,
            rollout.truncated,
            self.gamma,
            self.q_lambda,
        )
        # The carried key first, as purejaxql splits it.
        update_key, agent_state = agent_state.get_keys_and_new_state()
        # The extensions reshape the targets before the gradient is stopped
        # there (stop_gradient below), on a key derived from the update's,
        # then add their loss terms, on keys derived from each epoch's: one
        # per minibatch.
        target_metrics: dict = {}
        if extensions:
            targets, target_metrics, ext_state = adjust_value_targets_by_extensions(
                agent_state,
                rollout,
                actions,
                targets,
                self.gamma,
                self.reward_scale,
                derive_extensions_key(update_key),
                context,
            )
            agent_state = agent_state.replace(ext_state=ext_state)
        targets = jax.lax.stop_gradient(targets)
        # The rollout's observations are shuffled as kept (bool for 0/1
        # images) and read back one minibatch at a time, never all at once.
        batch = (rollout.obs, actions, targets)
        td_loss_fn = (
            compute_half_mse_td_loss if self.td_loss_fn is None else self.td_loss_fn
        )

        # PQN always cuts the rollout one way: shuffled single steps, targets fixed above.
        epoch_keys = jax.random.split(update_key, self.n_epochs)

        def run_epoch(agent_state: PQNState, epoch_key: jax.Array) -> Tuple[Any, Any]:
            minibatches = get_minibatches_from_batch(
                batch, epoch_key, self.num_minibatches
            )
            loss_keys = jax.random.split(
                derive_extensions_key(epoch_key), self.num_minibatches
            )

            def step_on_minibatch(
                agent_state: PQNState, minibatch_and_key: tuple
            ) -> Tuple[Any, Any]:
                (observations, actions, targets), loss_key = minibatch_and_key
                q_state, value_aux, loss_metrics = q_gradient_step(
                    agent_state,
                    as_read(observations),
                    actions,
                    targets,
                    td_loss_fn,
                    extensions,
                    loss_key,
                    total_timesteps,
                )
                agent_state = agent_state.replace(actor_state=q_state)
                return agent_state, (value_aux, loss_metrics)

            return jax.lax.scan(
                step_on_minibatch, agent_state, (minibatches, loss_keys)
            )

        agent_state, (value_aux, loss_metrics) = jax.lax.scan(
            run_epoch, agent_state, epoch_keys
        )
        # (n_epochs, num_minibatches, ...) -> one (1,) value per metric.
        value_aux, loss_metrics = jax.tree.map(
            lambda metric: metric.mean().reshape((1,)), (value_aux, loss_metrics)
        )
        rollout_size = rollout.reward.shape[0] * rollout.reward.shape[1]
        epsilon_schedule = self.make_epsilon_schedule(context)
        epsilon = epsilon_schedule(agent_state.n_updates * rollout_size).reshape((1,))
        agent_state = agent_state.replace(n_updates=agent_state.n_updates + 1)
        return agent_state, AuxiliaryLogs(
            value=value_aux,
            policy=PolicyAuxiliaries(epsilon=epsilon),
            extensions=merge_metrics(target_metrics, loss_metrics),
        )


# -- PQN's equations, in the order the update calls them ---------------------
def bootstrap_q_max(q_state: LoadedTrainState, rollout: Transition) -> jax.Array:
    """max_a Q(s'_t, a) at each step's next observation s'_t, shaped
    (n_steps, n_envs, 1): the bootstrap compute_q_lambda_targets reads.

    Where step t ended no episode, s'_t is step t + 1's observation, whose
    Q-values the acting pass computed at the same parameters
    (rollout.q_values): only the last step's next observations take a pass,
    as purejaxql's. Where step t ended an
    episode, the targets mask the bootstrap, so step t + 1's value, the next
    episode's first observation's, is never read. Every next observation
    takes a pass without the acting values (another pipeline acted) or with
    observation statistics, which moved during the rollout: the acting pass
    read each step's. Observations kept compact (collect_experience's
    compact_observations) are read back with as_read."""
    params = q_state.params
    if rollout.q_values is None or q_state.obs_norm_info is not None:
        next_q = predict_q(q_state, params, as_read(rollout.next_obs))
    else:
        last_q = predict_q(q_state, params, as_read(rollout.next_obs[-1:]))
        next_q = jnp.concatenate([rollout.q_values[1:], last_q])
    return jnp.max(next_q, axis=-1, keepdims=True)


@partial(jax.jit, static_argnames=["gamma", "q_lambda"])
def compute_q_lambda_targets(
    rewards: jax.Array,
    next_q_max: jax.Array,
    terminateds: jax.Array,
    truncateds: jax.Array,
    gamma: float,
    q_lambda: float,
) -> jax.Array:
    """Backward Q(lambda) returns over a rollout, as purejaxql's PQN
    computes them.

    With the bootstrap V_t := max_a Q(s_{t+1}, a), for each step t:

        G_t = r_t                                         at an end
        G_t = r_t + gamma ((1 - lambda) V_t + lambda G_{t+1})   else

    and the last step's G = r + gamma V. An end is a termination or a
    time limit: gymnax's done flag, which purejaxql reads, does not tell
    them apart. purejaxql seeds its backward pass with the last step's
    bootstrap, V(s_T), as the next value of step T - 2, whose own is
    V(s_{T-1}); that target, and through lambda the ones before it in
    its episode, are not Q(lambda)'s (purejaxql issue #12). Ajax does the
    same.

    All inputs are shaped (n_steps, n_envs, 1); returns the same.
    """
    done = jnp.logical_or(terminateds.astype(bool), truncateds.astype(bool))
    done = done.astype(rewards.dtype)
    bootstraps = (1.0 - done) * next_q_max
    last = rewards[-1] + gamma * bootstraps[-1]
    if rewards.shape[0] == 1:
        return last[None]
    bootstraps = bootstraps.at[-2].set(bootstraps[-1])  # purejaxql's off-by-one

    def step_back(next_return, transition):
        reward, bootstrap, ended = transition
        lambda_return = reward + gamma * (
            (1.0 - q_lambda) * bootstrap + q_lambda * next_return
        )
        lambda_return = (1.0 - ended) * lambda_return + ended * reward
        return lambda_return, lambda_return

    _, returns = jax.lax.scan(
        step_back, last, (rewards[:-1], bootstraps[:-1], done[:-1]), reverse=True
    )
    return jnp.concatenate([returns, last[None]])


def compute_half_mse_td_loss(q_taken: jax.Array, target_q: jax.Array) -> jax.Array:
    """Half the mean-squared TD error, PQN's default: purejaxql's loss,
    whose gradient its global clip of 10 is set against."""
    return 0.5 * jnp.mean((q_taken - target_q) ** 2)

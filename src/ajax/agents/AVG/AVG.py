"""Action Value Gradient (Vasan et al., 2024, https://arxiv.org/abs/2411.15370),
Algorithm 1, for continuous actions: incremental deep RL, one env step and
then one update on that single step, with no replay and no target network.

Each step, in the order of the authors' code, each line one method below
or one of the equations under it::

    the TD-error scale's statistics: the step's entropy-regularised reward
    and discount and, where an episode ended, its return
                                update_step_statistics, compute_td_error_scaling
    a' ~ pi(. | s'), log pi(a' | s')                  sample_next_actions (SAC's)
    y = scale r + gamma (1 - d) (min_i Q_i(s', a') - alpha log pi(a' | s'))
                     compute_avg_td_target, compute_soft_bellman_target (SAC's)
    Q <- argmin ((Q(s, a) - y) / scale of the TD error)^2
                                                  update_critic, compute_critic_loss
    actor <- argmin alpha log pi(a | s) - Q(s, a) at the action taken
                                                   update_actor, compute_policy_loss

The critic's and the actor's steps both read the networks from before
either; alpha stays at its initial value. AVG has no memory option: its
one-transition updates backpropagate through a single time step, so a
recurrent block could not learn anything temporal without eligibility
traces or real-time recurrent learning.

What AVG shares with other agents (its declarations, state and metrics) is
in wiring.py; docs/algorithms/avg.md gives each default's source.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import jax
import jax.numpy as jnp
from flax.core import FrozenDict
from flax.serialization import to_state_dict

from ajax.agents import update_steps
from ajax.agents.AVG.wiring import ORTHOGONAL as ORTHOGONAL  # a public name
from ajax.agents.AVG.wiring import (
    AuxiliaryLogs,
    AVGState,
    AVGWiring,
    PolicyAuxiliaries,
    RunningMoments,
    ValueAuxiliaries,
)
from ajax.agents.families import TrainContext
from ajax.agents.recurrent import q_values
from ajax.agents.SAC.SAC import compute_soft_bellman_target, sample_next_actions
from ajax.agents.temperature import (
    TemperatureAuxiliaries,
    create_alpha_train_state,
    get_alpha,
)
from ajax.controller import leave_unchanged
from ajax.environments.interaction import get_pi
from ajax.extensions.base import merge_metrics
from ajax.state import LoadedTrainState, Transition
from ajax.types import Architecture


@dataclass(kw_only=True, eq=False, repr=False)
class AVG(AVGWiring):
    """AVG: an incremental soft actor-critic whose critic's TD error is
    divided by a running estimate of its scale (the module's update). It
    always normalises its observations, never its rewards, and squashes its
    actions; with learning_starts above 0 it acts uniformly until then. The
    defaults are the authors' (sources in docs/algorithms/avg.md).

    Args:
        alpha_init: The entropy coefficient, which never steps.
        beta_1: Adam's first-moment decay (AVG uses 0).
        beta_2: Adam's second-moment decay.
        num_critics: The critics; each regresses on the target, and the
            target and the actor read their minimum.
    """

    actor_learning_rate: float = 6.3e-3
    critic_learning_rate: float = 8.7e-3
    actor_architecture: Architecture = ("256", "leaky_relu", "256", "leaky_relu")
    critic_architecture: Architecture = ("256", "leaky_relu", "256", "leaky_relu")
    gamma: float = 0.99
    reward_scale: float = 1.0
    alpha_init: float = 0.07
    beta_1: float = 0
    beta_2: float = 0.999
    num_critics: int = 1
    learning_starts: int = 0

    def init(self, key: jax.Array, context: TrainContext) -> AVGState:
        """A squashed Gaussian actor, num_critics Q critics without targets,
        the fixed temperature and the TD-error scale's statistics."""
        training_key, init_key, collector_key, evaluation_key = jax.random.split(key, 4)
        actor_state, critic_state = context.make_actor_critic(
            init_key,
            continuous=True,
            action_value=True,
            squash=True,
            num_critics=self.num_critics,
        )
        collector_state = context.make_collector(collector_key)
        # One running statistic per scalar (reward, discount, return), shared
        # by every env.
        no_moments = RunningMoments(
            value=jnp.zeros((context.env_args.n_envs, 1)),
            count=jnp.zeros((1,)),
            mean=jnp.zeros((1, 1)),
            mean_2=jnp.zeros((1, 1)),
        )
        return AVGState(
            rng=training_key,
            eval_rng=evaluation_key,
            actor_state=actor_state,
            critic_state=critic_state,
            alpha=create_alpha_train_state(**to_state_dict(self.alpha_args)),
            collector_state=collector_state,
            reward=no_moments,
            gamma=no_moments,
            G_return=no_moments,
            scaling_coef=jnp.ones((1, 1)),
        )

    def update_step_statistics(
        self, agent_state: AVGState, transition: Transition, context: TrainContext
    ) -> AVGState:
        """Add the step just taken to the statistics behind the TD-error
        scale: its entropy-regularised reward and discount and, where an
        episode ended, its return."""
        del context
        alpha = get_alpha(agent_state)
        assert transition.log_prob is not None
        soft_reward = transition.reward - alpha * jax.lax.stop_gradient(
            transition.log_prob
        ).sum(-1, keepdims=True)
        reward = agent_state.reward.replace(value=soft_reward)
        gamma = agent_state.gamma.replace(
            value=self.gamma * (1 - transition.terminated)
        )
        new_return = agent_state.G_return.value + soft_reward
        ended = transition.terminated.astype(bool)
        # The statistics read the soft return accumulated since the last
        # termination, at a termination only (NaN marks the other steps). The
        # return restarts at 0 only at a termination, so it spans
        # time-limited episodes, as the authors' self.G does.
        scaling_coef, reward, gamma, G_return = compute_td_error_scaling(
            reward,
            gamma,
            G_return=agent_state.G_return.replace(
                value=jnp.where(ended, new_return, jnp.nan)
            ),
        )
        G_return = G_return.replace(value=jnp.where(ended, 0.0, new_return))
        return agent_state.replace(
            reward=reward, gamma=gamma, G_return=G_return, scaling_coef=scaling_coef
        )

    def update(
        self, agent_state: AVGState, transition: Transition, context: TrainContext
    ) -> tuple[AVGState, AuxiliaryLogs]:
        """One update on the step just taken: a critic and an actor step,
        both from the current parameters (the actor's loss sees the critic
        before its step, the critic's TD target the actor before its), the
        actor's kept from policy_update_start; alpha is not updated.

        This is the authors' code's order: both losses are built before
        either optimiser steps. Algorithm 1 of the paper writes the critic's
        update line before the actor's; the paper's runs come from the
        code.
        """
        critic_updated, value_aux, value_metrics = self.update_critic(
            agent_state, transition, context
        )
        # The actor step reads the networks from before the critic's.
        policy_updated, policy_aux, policy_metrics = self.update_actor(
            agent_state, transition, context
        )
        stepped = critic_updated.replace(actor_state=policy_updated.actor_state)
        agent_state, (policy_aux, policy_metrics) = update_steps.run_actor_if(
            self.policy_update_due(agent_state.collector_state.timestep),
            lambda _: (stepped, (policy_aux, policy_metrics)),
            critic_updated,
        )
        log_alpha = agent_state.alpha.params["log_alpha"]
        return agent_state, AuxiliaryLogs(
            temperature=TemperatureAuxiliaries(
                alpha=jnp.exp(log_alpha),
                log_alpha=log_alpha,
                effective_target_entropy=jnp.nan,  # alpha is not tuned
            ),
            policy=policy_aux,
            value=value_aux,
            extensions=merge_metrics(value_metrics, policy_metrics),
        )

    def update_critic(
        self, agent_state: AVGState, transition: Transition, context: TrainContext
    ) -> tuple[AVGState, ValueAuxiliaries, dict]:
        """The critic step on the scaled TD error of the step, at the action
        the step executed (a residual policy's executed one, or the expert's
        where an extension handed it the step)."""
        critic_key, agent_state = agent_state.get_keys_and_new_state()
        alpha = get_alpha(agent_state)
        critic_state = agent_state.critic_state
        to_executed = context.executed_action_maps(transition)
        # The critic and its extensions read the executed action, as a replay
        # agent's read the action its rows stored.
        executed = transition.replace(action=transition.executed_action)
        # Only a termination cuts the bootstrap: the authors' code passes
        # terminated alone as the update's done, so a time limit
        # still bootstraps on the final observation, which next_obs holds
        # (get_final_obs).
        dones = transition.terminated
        target_q, next_log_probs, next_actions, next_values = compute_avg_td_target(
            agent_state.actor_state,
            critic_state,
            critic_state.params,
            critic_key,
            transition.next_obs,
            dones,
            transition.reward,
            self.gamma,
            alpha,
            self.reward_scale,
            to_executed.at_next_obs,
        )

        def critic_loss(
            params: FrozenDict, target_q: jax.Array
        ) -> tuple[jax.Array, Any]:
            return compute_critic_loss(
                params,
                critic_state,
                transition.obs,
                executed.action,
                target_q,
                next_log_probs,
                agent_state.scaling_coef,
            )

        agent_state, aux, _, metrics = update_steps.critic_step(
            agent_state,
            executed,
            target_q,
            critic_loss,
            context.extensions,
            critic_key,
            context.total_timesteps,
            rewards=transition.reward,
            dones=dones,
            gamma=self.gamma,
            reward_scale=self.reward_scale,
            next_actions=next_actions,
            next_values=next_values,
        )
        return agent_state, aux, metrics

    def update_actor(
        self,
        agent_state: AVGState,
        transition: Transition,
        context: TrainContext,
    ) -> tuple[AVGState, PolicyAuxiliaries, dict]:
        """The actor step through the action taken; the extensions also read
        the env's own observations, the policy's mean action and the agent's
        expert's action from its state (which only an extension holding that
        expert reads: zeros without one)."""
        actor_key = update_steps.derive_actor_key(agent_state)
        alpha = get_alpha(agent_state)
        actor_state = agent_state.actor_state
        raw_actions = transition.raw_action  # the pre-squash sample, as collected
        assert raw_actions is not None
        to_executed = context.executed_action_maps(transition)

        def policy_loss(params: FrozenDict) -> tuple[jax.Array, Any, jax.Array]:
            loss, aux = compute_policy_loss(
                params,
                actor_state,
                agent_state.critic_state,
                transition.obs,
                raw_actions,
                alpha,
                to_executed.at_obs,
            )
            # The mean action is the extensions' (unused without them,
            # compiled out).
            pi_mean = get_pi(actor_state, params, transition.obs)[0].mean()
            return loss, aux, pi_mean

        actor_state, aux, _, metrics = update_steps.actor_step(
            agent_state,
            policy_loss,
            context.extensions,
            actor_key,
            context.total_timesteps,
            transition,
            agent_state.critic_state,
        )
        return agent_state.replace(actor_state=actor_state), aux, metrics


# -- AVG's equations, in the order update calls them -------------------------
def compute_td_error_scaling(
    reward: RunningMoments,
    gamma: RunningMoments,
    G_return: RunningMoments,
) -> tuple[jax.Array, RunningMoments, RunningMoments, RunningMoments]:
    """AVG's TD-error scale, the authors' TDErrorScaler (after Schaul et
    al. 2021): sqrt(max(var(r) + E[G^2] var(gamma), 1e-4)), or 1 while
    that variance is at most 0.01 and no return has been seen. The reward,
    discount and squared-return statistics are updated first. G_return.value
    is the soft return accumulated since the last termination (it spans
    time-limited episodes, as the authors' self.G does), and NaN unless the
    step terminated: only those returns count, however many envs run."""
    reward = _add_to_moments(reward, reward.value)
    gamma = _add_to_moments(gamma, gamma.value)
    G_return = _add_to_moments(G_return, jnp.square(G_return.value))
    variance = jnp.maximum(_variance(reward) + G_return.mean * _variance(gamma), 1e-4)
    unscaled = (variance <= 0.01) & (G_return.count == 0)
    scaling = jnp.where(unscaled, jnp.ones_like(variance), jnp.sqrt(variance))
    return scaling, reward, gamma, G_return


def _add_to_moments(moments: RunningMoments, values: jax.Array) -> RunningMoments:
    """Add the entries of values (one per env) to the moments' running count,
    mean and sum of squared deviations (Chan et al.'s parallel update). A
    NaN entry is absent: it neither moves the mean nor counts."""
    valid = ~jnp.isnan(values)
    valid_count = jnp.sum(valid)
    values = jnp.where(valid, values, 0.0)
    batch_mean = jnp.sum(values) / jnp.maximum(valid_count, 1)
    batch_squared_deviations = jnp.sum(
        jnp.where(valid, jnp.square(values - batch_mean), 0.0)
    )
    total = moments.count + valid_count
    share = valid_count / jnp.maximum(total, 1)
    delta = batch_mean - moments.mean
    return moments.replace(
        count=total,
        mean=moments.mean + delta * share,
        mean_2=moments.mean_2
        + batch_squared_deviations
        + jnp.square(delta) * moments.count * share,
    )


def _variance(moments: RunningMoments) -> jax.Array:
    """The population variance, 0 before any value."""
    return moments.mean_2 / jnp.maximum(moments.count, 1)


def compute_avg_td_target(
    actor_state: LoadedTrainState,
    critic_states: LoadedTrainState,
    critic_params: FrozenDict,
    key: jax.Array,
    next_observations: jax.Array,
    dones: jax.Array,
    rewards: jax.Array,
    gamma: float,
    alpha: jax.Array,
    reward_scale: float,
    map_next_actions: Callable[[jax.Array], jax.Array] = leave_unchanged,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """AVG's Bellman target, from the current critic (no target network), at
    the next action the critic scores (map_next_actions: a residual policy's
    executed one).

    Returns: the target; the next action's log-probs; that next action; the
    bootstrapped value min_i Q_i(s', a') - alpha log pi(a'|s')."""
    sample_key, _ = jax.random.split(key)
    next_actions, next_log_probs = sample_next_actions(
        actor_state,
        next_observations,
        sample_key,
        map_next_actions=map_next_actions,
    )
    q_target = jnp.min(
        q_values(critic_states, critic_params, next_observations, next_actions),
        axis=0,
    )
    target = compute_soft_bellman_target(
        q_target, next_log_probs, rewards, dones, gamma, alpha, reward_scale
    )
    next_values = jax.lax.stop_gradient(q_target - alpha * next_log_probs)
    return jax.lax.stop_gradient(target), next_log_probs, next_actions, next_values


def compute_critic_loss(
    critic_params: FrozenDict,
    critic_states: LoadedTrainState,
    observations: jax.Array,
    actions: jax.Array,
    target_q: jax.Array,
    next_log_probs: jax.Array,
    scaling_coef: jax.Array,
) -> tuple[jax.Array, ValueAuxiliaries]:
    """The squared TD error divided by its running scale. Every critic
    regresses on the one target and their losses are summed, as TD3 sums
    its critics'; regressing their minimum would train only the lower
    critic on each sample. With one critic this is the authors' loss."""
    q_all = q_values(critic_states, critic_params, observations, actions)
    q_pred = jnp.min(q_all, axis=0)
    assert target_q.shape == q_pred.shape, f"{target_q.shape} != {q_pred.shape}"
    scaled_delta = (q_all - target_q) / scaling_coef
    # Every critic sees the same batch, so the mean over all of them times
    # their number is the sum of their mean losses.
    total_loss = jnp.mean(scaled_delta**2) * q_all.shape[0]
    return total_loss, ValueAuxiliaries(
        critic_loss=total_loss,
        q_pred=q_pred.mean().flatten(),
        target_q=target_q.mean().flatten(),
        log_probs=next_log_probs.mean().flatten(),
        scaling_coef=scaling_coef.mean().flatten(),
    )


def compute_policy_loss(
    actor_params: FrozenDict,
    actor_state: LoadedTrainState,
    critic_states: LoadedTrainState,
    observations: jax.Array,
    raw_actions: jax.Array,
    alpha: jax.Array,
    map_actions: Callable[[jax.Array], jax.Array] = leave_unchanged,
) -> tuple[jax.Array, PolicyAuxiliaries]:
    """alpha log pi(a|s) - Q(s, a) at the action taken, as the critic
    scores it (map_actions: a residual policy's executed one).

    The action is reparameterised with the noise eps of its stored
    pre-squash sample u: a = tanh(mu(s) + sigma(s) eps), eps = (u - mu(s)) /
    sigma(s). The actor has not changed since it sampled u, so a is the
    action executed and the gradient flows through it, as in AVG's update.
    """
    policy, _ = get_pi(actor_state, actor_params, observations)
    loc, scale = policy.distribution.loc, policy.distribution.scale
    eps = jax.lax.stop_gradient((raw_actions - loc) / scale)
    raw = loc + scale * eps
    log_probs = policy.log_prob_from_raw(raw).sum(-1, keepdims=True)
    action = map_actions(jnp.tanh(raw))
    q_pred = jnp.min(
        q_values(critic_states, critic_states.params, observations, action),
        axis=0,
    )
    assert log_probs.shape == q_pred.shape, f"{log_probs.shape} != {q_pred.shape}"
    loss = (alpha * log_probs - q_pred).mean()
    return loss, PolicyAuxiliaries(
        policy_loss=loss, log_pi=log_probs.mean(), q_min=q_pred.mean()
    )

"""Average-Reward Soft Actor-Critic (Adamczyk et al., 2025,
https://arxiv.org/abs/2501.09080v2), for continuous actions: SAC for the
average-reward criterion.

The critics learn the differential soft Q, bootstrapped without discount on
r - theta, where theta tracks the entropy-regularised reward rate. Every
target is shifted by the target critics' value at the origin Q(0, 0), their
reference point, and a termination drops the next value and is charged a
penalty learned from the rewards (p_0 scales it), so that episodic tasks fit
the continuing criterion. One update on a replay batch, in the order of the
authors' code, each line one method below or one of the equations under
it::

    P <- (1 - tau_theta) P + tau_theta p_0 max r[terminated]
                                            compute_episode_termination_penalty
    r_P = r - P terminated            get_episode_termination_penalized_rewards
    a' ~ pi(. | s'), log pi(a' | s')                  sample_next_actions (SAC's)
    y = r_P - theta + (1 - d) (min_i Q_target_i(s', a') - alpha (log pi(a' | s')
        - log(1 / nA))) - Q_target(0, 0)                    compute_asac_td_target
    Q_i <- argmin sum_i E[(Q_i(s, a) - y)^2] / 2    update_critic, compute_critic_loss
    actor <- argmin E[alpha log pi(a | s) - min_i Q_i(s, a)]
                                       update_actor, compute_soft_policy_loss (SAC's)
    alpha <- argmin log alpha sg(-log pi(a | s) - H_target), unless fixed_alpha
    theta <- (1 - tau_theta) theta + tau_theta mean(r - alpha (log pi - log(1 / nA)))
                                                                    update_theta
    Q_target <- tau Q + (1 - tau) Q_target

What ASAC shares with other agents (its families, declarations, state and
metrics) is in wiring.py, its presets in presets.py; docs/algorithms/asac.md
gives each default's source.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Optional

import jax
import jax.numpy as jnp
from flax.core import FrozenDict
from flax.serialization import to_state_dict

from ajax.agents import update_steps
from ajax.agents.ASAC.presets import PRESETS as PRESETS  # read by ASAC.preset
from ajax.agents.ASAC.presets import TUNED_TASKS as TUNED_TASKS
from ajax.agents.ASAC.wiring import (
    ASACState,
    ASACWiring,
    AuxiliaryLogs,
    PolicyAuxiliaries,
    ThetaAuxiliaries,
    ValueAuxiliaries,
)
from ajax.agents.families import TrainContext
from ajax.agents.recurrent import RecurrentCarries, q_values, sample_replay
from ajax.agents.SAC.SAC import (
    compute_soft_policy_loss,
    compute_temperature_loss,
    sample_next_actions,
)
from ajax.agents.temperature import (
    apply_actor_step_when_due_then_update_temperature,
    create_alpha_train_state,
    get_alpha,
    update_soft_actor,
)
from ajax.controller import leave_unchanged
from ajax.extensions.base import merge_metrics
from ajax.networks.memory import zeros_carry_like
from ajax.networks.networks import (
    action_value_input,
    predict_value,
    predict_value_sequence,
)
from ajax.state import LoadedTrainState, Transition
from ajax.types import Architecture

#: The authors' twin critics, whose minimum the targets and the actor read.
NUM_CRITICS = 2


@dataclass(kw_only=True, eq=False, repr=False)
class ASAC(ASACWiring):
    """ASAC: SAC on the average reward, its targets differential. It takes
    no discount. The learning rates, the gradient clip (each critic and the
    actor on its own; the temperature unclipped) and tau_theta are the
    authors' (sources in docs/algorithms/asac.md).

    Args:
        tau_theta: Rate of the theta and penalty averages. The authors tune
            it per environment, 0.0005 to 0.1 (PRESETS); 0.005 is their
            default and six of their 11 configs'.
        alpha_init: The temperature, or its initial value when fixed_alpha
            is False.
        fixed_alpha: Keep the temperature at alpha_init. The authors'
            published runs fix it at 1/beta: 0.2, and 0.05 for Humanoid and
            Swimmer (PRESETS). False learns it towards the target entropy,
            as SAC does.
        p_0: The termination penalty's scale.
        batch_size: Rows per update; None is 256, or 64 windows with
            memory.
    """

    actor_learning_rate: float = 1e-4
    critic_learning_rate: float = 5e-4
    alpha_learning_rate: Optional[float] = 1e-4
    actor_architecture: Architecture = ("256", "relu", "256", "relu")
    critic_architecture: Architecture = ("256", "relu", "256", "relu")
    max_grad_norm: Optional[float] = 10.0
    tau: float = 0.005
    tau_theta: float = 0.005
    reward_scale: float = 1.0
    alpha_init: float = 0.2
    fixed_alpha: bool = True
    p_0: float = 20
    buffer_size: int = int(1e6)
    batch_size: Optional[int] = None  # type: ignore[assignment]
    learning_starts: int = int(1e4)

    def init(self, key: jax.Array, context: TrainContext) -> ASACState:
        """A squashed Gaussian actor, two Q critics with their targets, the
        temperature, the reward rate theta and the termination penalty, both
        from 0."""
        training_key, init_key, collector_key, evaluation_key = jax.random.split(key, 4)
        actor_state, critic_state = context.make_actor_critic(
            init_key,
            continuous=True,
            action_value=True,
            squash=True,
            num_critics=NUM_CRITICS,
        )
        collector_state = context.make_collector(collector_key)
        return ASACState(
            rng=training_key,
            eval_rng=evaluation_key,
            actor_state=actor_state,
            critic_state=critic_state,
            alpha=create_alpha_train_state(**to_state_dict(self.alpha_args)),
            collector_state=collector_state,
            episode_termination_penalty=jnp.zeros(()),
            theta=0.0,
        )

    def update(
        self, agent_state: ASACState, context: TrainContext
    ) -> tuple[ASACState, AuxiliaryLogs]:
        """One update on a replay batch: the termination penalty, then the
        critic, actor, temperature, theta and target steps. The actor's step
        applies only from policy_update_start on, the temperature's only from
        alpha_update_start on."""
        sample_key, agent_state = agent_state.get_keys_and_new_state()
        batch, carries = sample_replay(
            agent_state,
            context.buffer,
            sample_key,
            context.recurrent,
            self.burn_in,
            self.stored_state,
        )
        episode_termination_penalty = compute_episode_termination_penalty(
            agent_state.episode_termination_penalty,
            batch.reward,
            batch.terminated,
            self.p_0,
            self.tau_theta,
        )
        rewards = get_episode_termination_penalized_rewards(
            episode_termination_penalty, batch.reward, batch.terminated
        )
        agent_state = agent_state.replace(
            episode_termination_penalty=episode_termination_penalty
        )
        agent_state, value_aux, value_metrics = self.update_critic(
            agent_state, batch, rewards, carries, context
        )
        # The temperature and theta read the actor's own sample, drawn before
        # its step, as the authors' code does.
        stepped, policy_aux, log_probs, policy_metrics = self.update_actor(
            agent_state, batch, carries, context
        )
        agent_state, (policy_aux, policy_metrics), temperature_aux = (
            apply_actor_step_when_due_then_update_temperature(
                self,
                agent_state,
                stepped,
                (policy_aux, policy_metrics),
                log_probs,
                context.extensions,
                compute_temperature_loss,
                self.fixed_alpha,
            )
        )
        # In the target's units: the reward rate theta is subtracted from the
        # scaled rewards there. It averages the rewards without the penalty,
        # as the authors' code does.
        agent_state = update_theta(
            agent_state,
            self.tau_theta,
            batch.reward * self.reward_scale,
            log_probs,
            batch.action.shape[-1],
        )
        agent_state = update_steps.update_target_networks(agent_state, self.tau)
        return agent_state, AuxiliaryLogs(
            temperature=temperature_aux,
            policy=policy_aux,
            value=value_aux,
            theta=ThetaAuxiliaries(
                theta=agent_state.theta,
                episode_termination_penalty=episode_termination_penalty,
            ),
            extensions=merge_metrics(value_metrics, policy_metrics),
        )

    def update_critic(
        self,
        agent_state: ASACState,
        batch: Transition,
        rewards: jax.Array,
        carries: Optional[RecurrentCarries],
        context: TrainContext,
    ) -> tuple[ASACState, ValueAuxiliaries, dict]:
        """The critics' step on the differential target of the penalised
        rewards."""
        critic_key, agent_state = agent_state.get_keys_and_new_state()
        alpha = get_alpha(agent_state)
        dones = batch.terminated
        target_q, next_log_probs, next_actions, next_values = compute_asac_td_target(
            agent_state.actor_state,
            agent_state.critic_state,
            critic_key,
            batch.next_obs,
            dones,
            rewards,
            agent_state.theta,
            alpha,
            self.reward_scale,
            carries,
            context.executed_action_maps(batch).at_next_obs,
        )

        def critic_loss(
            params: FrozenDict, target_q: jax.Array
        ) -> tuple[jax.Array, Any]:
            return compute_critic_loss(
                params,
                agent_state.critic_state,
                batch.obs,
                batch.action,
                target_q,
                next_log_probs,
                carries,
            )

        # ASAC is average-reward: no gamma, None tells the extensions so.
        agent_state, aux, _, metrics = update_steps.critic_step(
            agent_state,
            batch,
            target_q,
            critic_loss,
            context.extensions,
            critic_key,
            context.total_timesteps,
            rewards=rewards,
            dones=dones,
            gamma=None,
            reward_scale=self.reward_scale,
            next_actions=next_actions,
            next_values=next_values,
        )
        return agent_state, aux, metrics

    def update_actor(
        self,
        agent_state: ASACState,
        batch: Transition,
        carries: Optional[RecurrentCarries],
        context: TrainContext,
    ) -> tuple[ASACState, PolicyAuxiliaries, jax.Array, dict]:
        """The actor step on alpha log pi(a|s) - min_i Q_i(s, a), the
        critics scoring a residual policy's executed actions; also returns
        its sample's log-probs (the temperature and theta read them)."""
        agent_state, loss, log_probs, q_min, metrics = update_soft_actor(
            agent_state, batch, carries, context, compute_soft_policy_loss, jnp.min
        )
        aux = PolicyAuxiliaries(
            policy_loss=loss, log_pi=log_probs.mean(), q_min=q_min.mean()
        )
        return agent_state, aux, log_probs, metrics


# -- ASAC's equations, in the order update calls them ------------------------
def compute_episode_termination_penalty(
    episode_termination_penalty: jax.Array,
    rewards: jax.Array,
    terminated: jax.Array,
    p_0: float,
    tau: float,
) -> jax.Array:
    """Move the penalty by tau towards p_0 times the largest reward the rows
    read, as the authors' code computes it (with 20 for p_0). A row that did
    not terminate reads the flattened batch's row-0 reward and a row that
    terminated reads the row-1 reward, so the target is p_0 times the larger
    of those two rewards when the batch holds both kinds of row. Their
    comment means the mean non-terminal reward."""
    rows = terminated.reshape(-1).astype(jnp.int32)
    p_bar = p_0 * jnp.max(rewards.reshape(-1)[rows])
    episode_termination_penalty = episode_termination_penalty * (1 - tau) + tau * p_bar
    return episode_termination_penalty


def get_episode_termination_penalized_rewards(
    episode_termination_penalty: jax.Array, rewards: jax.Array, terminated: jax.Array
) -> jax.Array:
    """The rewards, a terminated row's charged the penalty."""
    return rewards - episode_termination_penalty * terminated


def uniform_log_prob(action_dim: int) -> float:
    """log(1 / nA), the authors' reference point for the entropy term: 0
    for one action dimension."""
    return -math.log(action_dim)


def compute_asac_td_target(
    actor_state: LoadedTrainState,
    critic_states: LoadedTrainState,
    key: jax.Array,
    next_observations: jax.Array,
    dones: jax.Array,
    rewards: jax.Array,
    theta: float | jax.Array,
    alpha: jax.Array,
    reward_scale: float,
    carries: Optional[RecurrentCarries] = None,
    map_next_actions: Callable[[jax.Array], jax.Array] = leave_unchanged,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """r - theta + (1 - done) (min_i Q_target_i(s', a') - alpha (log pi(a'|s')
    - log(1 / nA))) - Q_target(0, 0), r with a termination's penalty.

    As the authors' code: a termination drops the next value and is charged
    the penalty; the origin shift applies to every row. a' is the one the
    critics score (map_next_actions: a residual policy's executed one).
    Returns the target, no gradient flowing back through it, the next
    actions' log-probs, the next actions and the value bootstrapped before
    the cut.
    """
    rewards = rewards * reward_scale
    sample_key, _ = jax.random.split(key)
    next_actions, log_probs = sample_next_actions(
        actor_state, next_observations, sample_key, carries, map_next_actions
    )
    q_targets = q_values(
        critic_states,
        critic_states.target_params,
        next_observations,
        next_actions,
        carries,
        bootstrap=True,
    )
    # The origin shift Q(0, 0): one zero input; in sequence mode at an
    # episode start (a batch of 1, a fresh carry, no previous action).
    zero_observation = jnp.zeros((1, next_observations.shape[-1]))
    zero_action = jnp.zeros((1, next_actions.shape[-1]))
    assert critic_states.target_params is not None
    if carries is None:
        zero_input = action_value_input(zero_observation, zero_action)
        shift_value = predict_value(
            critic_states, critic_states.target_params, zero_input
        )
    else:
        shift_value, _ = predict_value_sequence(
            critic_state=critic_states,
            critic_params=critic_states.target_params,
            x=action_value_input(
                zero_observation,
                zero_action,
                None if carries.prev_actions is None else zero_action,
            )[None],
            resets=jnp.zeros((1, 1), dtype=bool),
            initial_hidden=zeros_carry_like(
                carries.target_critic_hidden, 1, batch_axis=1
            ),
        )
    q1_target, q2_target = jnp.split(q_targets, 2, axis=0)
    min_q_target = jnp.minimum(q1_target, q2_target).squeeze(0)
    logpi0 = uniform_log_prob(next_actions.shape[-1])
    next_value = (1.0 - dones) * (min_q_target - alpha * (log_probs - logpi0))
    target = rewards - theta + next_value - jnp.mean(shift_value)
    bootstrapped = jax.lax.stop_gradient(min_q_target - alpha * (log_probs - logpi0))
    return jax.lax.stop_gradient(target), log_probs, next_actions, bootstrapped


def compute_critic_loss(
    critic_params: FrozenDict,
    critic_states: LoadedTrainState,
    observations: jax.Array,
    actions: jax.Array,
    target_q: jax.Array,
    next_log_probs: jax.Array,
    carries: Optional[RecurrentCarries] = None,
) -> tuple[jax.Array, ValueAuxiliaries]:
    """Both critics regress on the one differential target."""
    q_preds = q_values(critic_states, critic_params, observations, actions, carries)
    assert target_q.shape == q_preds.shape[1:], f"{target_q.shape} != {q_preds.shape}"
    q1_pred, q2_pred = jnp.split(q_preds, 2, axis=0)
    loss_q1 = 0.5 * jnp.mean((q1_pred.squeeze(0) - target_q) ** 2)
    loss_q2 = 0.5 * jnp.mean((q2_pred.squeeze(0) - target_q) ** 2)
    total_loss = loss_q1 + loss_q2
    return total_loss, ValueAuxiliaries(
        critic_loss=total_loss,
        q1_pred=q1_pred.mean().flatten(),
        q2_pred=q2_pred.mean().flatten(),
        target_q=target_q.mean().flatten(),
        log_probs=next_log_probs.mean().flatten(),
    )


def update_theta(
    agent_state: ASACState,
    tau: float,
    rewards: jax.Array,
    log_probs: jax.Array,
    action_dim: int,
) -> ASACState:
    """Track the entropy-regularised reward rate: an exponential average of
    mean(r - alpha (log pi(a|s) - log(1 / nA))) over the batch, a ~ pi(.|s)."""
    alpha = get_alpha(agent_state)
    log_probs_above_uniform = log_probs.sum(-1, keepdims=True) - uniform_log_prob(
        action_dim
    )
    new_theta = jnp.mean(rewards - alpha * log_probs_above_uniform)
    theta = agent_state.theta * (1 - tau) + tau * new_theta
    return agent_state.replace(theta=theta)

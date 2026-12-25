"""Truncated Quantile Critics (Kuznetsov, Shvechikov, Grishin and Vetrov,
ICML 2020), for continuous actions: SAC with distributional critics whose
largest pooled target quantiles are dropped.

One update on a replay batch, in the order of the authors' code, each line
one method below or one of the equations under it::

    a' ~ pi(. | s'), log pi(a' | s')                  sample_next_actions (SAC's)
    every target critic's quantiles at (s', a'), pooled and sorted, without
    the top_quantiles_to_drop_per_net * num_critics largest  truncated_quantiles
    y = scale r + gamma (1 - d) (z - alpha log pi(a' | s')) for each kept z
                                                         compute_tqc_td_target
    Z_i <- argmin quantile Huber loss of every critic's quantiles to y
                                                    update_critic, quantile_huber_loss
    Z_target <- tau Z + (1 - tau) Z_target
    actor <- argmin E[alpha log pi(a | s) - mean of every quantile at (s, a)]
                                       update_actor, compute_soft_policy_loss (SAC's)
    alpha <- argmin log alpha sg(-log pi(a | s) - H_target)
                                                 compute_temperature_loss (SAC's)

The actor reads the critics from before their step (update). The policy acts
from the first step, with no uniform warm-up, as the authors' code does.

What TQC shares with other agents (its families, declarations, state and
metrics) is in wiring.py, its presets in presets.py; docs/algorithms/tqc.md
gives each default's source.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional

import jax
import jax.numpy as jnp
from flax.core import FrozenDict
from flax.serialization import to_state_dict

from ajax.agents import update_steps
from ajax.agents.families import TrainContext
from ajax.agents.recurrent import RecurrentCarries, q_values, sample_replay
from ajax.agents.SAC.SAC import (
    compute_soft_bellman_target,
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
from ajax.agents.TQC.presets import PRESETS as PRESETS  # read by TQC.preset
from ajax.agents.TQC.wiring import (
    AuxiliaryLogs,
    PolicyAuxiliaries,
    TQCState,
    TQCWiring,
    ValueAuxiliaries,
)
from ajax.controller import leave_unchanged
from ajax.extensions.base import merge_metrics
from ajax.state import LoadedTrainState, Transition
from ajax.types import Architecture


@dataclass(kw_only=True, eq=False, repr=False)
class TQC(TQCWiring):
    """TQC: SAC with num_critics distributional critics, each predicting
    n_quantiles quantiles of the return, whose largest pooled target
    quantiles are dropped. The defaults are the authors' code's (sources in
    docs/algorithms/tqc.md); training starts at the 257th step, the policy
    acting from the first.

    Args:
        num_critics: The distributional critics (n_nets).
        n_quantiles: The quantiles each critic predicts.
        top_quantiles_to_drop_per_net: The pooled target quantiles dropped
            per critic. The paper tunes it per task (PRESETS).
        batch_size: Rows per update; None is 256, or 64 windows with
            memory.
    """

    actor_learning_rate: float = 3e-4
    critic_learning_rate: float = 3e-4
    actor_architecture: Architecture = ("256", "relu", "256", "relu")
    critic_architecture: Architecture = ("512", "relu", "512", "relu", "512", "relu")
    gamma: float = 0.99
    tau: float = 0.005
    reward_scale: float = 1.0
    num_critics: int = 5
    n_quantiles: int = 25
    top_quantiles_to_drop_per_net: int = 2
    buffer_size: int = int(1e6)
    batch_size: Optional[int] = None  # type: ignore[assignment]
    learning_starts: int = 257

    def init(self, key: jax.Array, context: TrainContext) -> TQCState:
        """A squashed Gaussian actor, num_critics quantile critics with their
        targets, and the temperature."""
        training_key, init_key, collector_key, evaluation_key = jax.random.split(key, 4)
        actor_state, critic_state = context.make_actor_critic(
            init_key,
            continuous=True,
            action_value=True,
            squash=True,
            num_critics=self.num_critics,
        )
        collector_state = context.make_collector(collector_key)
        return TQCState(
            rng=training_key,
            eval_rng=evaluation_key,
            actor_state=actor_state,
            critic_state=critic_state,
            alpha=create_alpha_train_state(**to_state_dict(self.alpha_args)),
            collector_state=collector_state,
        )

    def update(
        self, agent_state: TQCState, context: TrainContext
    ) -> tuple[TQCState, AuxiliaryLogs]:
        """One update on a replay batch: the critics' step and the target
        update, then the actor's and the temperature's steps. The actor's step
        applies only from policy_update_start on, the temperature's only from
        alpha_update_start on.

        The actor step reads the critics from before their step, as the
        authors' code builds its actor loss before the critics' optimizer
        steps. Their code differentiates that loss after the step, and its
        torch, which steps parameters in place outside autograd, then reads
        the stepped critics' weights; Ajax differentiates at the critics
        before their step (docs/algorithms/tqc.md, Differences).
        """
        sample_key, agent_state = agent_state.get_keys_and_new_state()
        batch, carries = sample_replay(
            agent_state,
            context.buffer,
            sample_key,
            context.recurrent,
            self.burn_in,
            self.stored_state,
        )
        critics_before = agent_state.critic_state.params
        agent_state, value_aux, value_metrics = self.update_critic(
            agent_state, batch, carries, context
        )
        agent_state = update_steps.update_target_networks(agent_state, self.tau)
        critic_state = agent_state.critic_state
        stepped, policy_aux, log_probs, policy_metrics = self.update_actor(
            agent_state.replace(
                critic_state=critic_state.replace(params=critics_before)
            ),
            batch,
            carries,
            context,
        )
        stepped = stepped.replace(critic_state=critic_state)
        agent_state, (policy_aux, policy_metrics), temperature_aux = (
            apply_actor_step_when_due_then_update_temperature(
                self,
                agent_state,
                stepped,
                (policy_aux, policy_metrics),
                log_probs,
                context.extensions,
                compute_temperature_loss,
            )
        )
        return agent_state, AuxiliaryLogs(
            temperature=temperature_aux,
            policy=policy_aux,
            value=value_aux,
            extensions=merge_metrics(value_metrics, policy_metrics),
        )

    def update_critic(
        self,
        agent_state: TQCState,
        batch: Transition,
        carries: Optional[RecurrentCarries],
        context: TrainContext,
    ) -> tuple[TQCState, ValueAuxiliaries, dict]:
        """The quantile critics' step on the truncated target."""
        critic_key, agent_state = agent_state.get_keys_and_new_state()
        # A truncated row bootstraps on its final observation (bootstrap_obs).
        dones = update_steps.bootstrap_cuts(batch.terminated, context.extensions)
        target_q, next_log_probs, next_actions, next_values = compute_tqc_td_target(
            agent_state.actor_state,
            agent_state.critic_state,
            critic_key,
            batch.next_obs,
            dones,
            batch.reward,
            self.gamma,
            get_alpha(agent_state),
            self.top_quantiles_to_drop_per_net * self.num_critics,
            self.reward_scale,
            carries,
            context.executed_action_maps(batch).at_next_obs,
        )

        def critic_loss(
            params: FrozenDict, target_q: jax.Array
        ) -> tuple[jax.Array, Any]:
            quantiles = q_values(
                agent_state.critic_state,
                params,
                batch.obs,
                batch.action,
                carries,
                quantiles=True,
            )
            loss = quantile_huber_loss(quantiles, target_q)
            spread = jnp.max(target_q, axis=-1) - jnp.min(target_q, axis=-1)
            return loss, ValueAuxiliaries(
                critic_loss=loss,
                target_q=target_q.mean().flatten(),
                log_probs=next_log_probs.mean().flatten(),
                target_spread=spread.mean().flatten(),
            )

        agent_state, aux, _, metrics = update_steps.critic_step(
            agent_state,
            batch,
            target_q,
            critic_loss,
            context.extensions,
            critic_key,
            context.total_timesteps,
            rewards=batch.reward,
            dones=dones,
            gamma=self.gamma,
            reward_scale=self.reward_scale,
            next_actions=next_actions,
            next_values=next_values,
        )
        return agent_state, aux, metrics

    def update_actor(
        self,
        agent_state: TQCState,
        batch: Transition,
        carries: Optional[RecurrentCarries],
        context: TrainContext,
    ) -> tuple[TQCState, PolicyAuxiliaries, jax.Array, dict]:
        """The actor step on alpha log pi(a|s) - mean Z(s, a), the mean over
        every critic's quantiles, the critics scoring a residual policy's
        executed actions; also returns its sample's log-probs, which the
        temperature step reads."""
        agent_state, loss, log_probs, q_mean, metrics = update_soft_actor(
            agent_state, batch, carries, context, compute_soft_policy_loss, jnp.mean
        )
        aux = PolicyAuxiliaries(
            policy_loss=loss, log_pi=log_probs.mean(), q_mean=q_mean.mean()
        )
        return agent_state, aux, log_probs, metrics


# -- TQC's equations, in the order update calls them -------------------------
def compute_tqc_td_target(
    actor_state: LoadedTrainState,
    critic_state: LoadedTrainState,
    key: jax.Array,
    next_observations: jax.Array,
    dones: jax.Array,
    rewards: jax.Array,
    gamma: float,
    alpha: jax.Array,
    n_drop: int,
    reward_scale: float,
    carries: Optional[RecurrentCarries] = None,
    map_next_actions: Callable[[jax.Array], jax.Array] = leave_unchanged,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """r + gamma (1 - d)(z - alpha log pi(a'|s')) for every kept target
    quantile z at a' ~ pi(.|s'), a' as the critics score
    it (map_next_actions: a residual policy's executed one). Returns the
    held target atoms, the next actions' log-probs, the next actions and
    the value bootstrapped, the kept atoms' mean less alpha log pi(a'|s')."""
    next_actions, log_probs = sample_next_actions(
        actor_state, next_observations, key, carries, map_next_actions
    )
    next_quantiles = q_values(
        critic_state,
        critic_state.target_params,
        next_observations,
        next_actions,
        carries,
        bootstrap=True,
        quantiles=True,
    )
    kept = truncated_quantiles(next_quantiles, n_drop)
    target = compute_soft_bellman_target(
        kept, log_probs, rewards, dones, gamma, alpha, reward_scale
    )
    next_values = jnp.mean(kept, axis=-1, keepdims=True) - alpha * log_probs
    return (
        jax.lax.stop_gradient(target),
        log_probs,
        next_actions,
        jax.lax.stop_gradient(next_values),
    )


def truncated_quantiles(quantiles: jax.Array, n_drop: int) -> jax.Array:
    """Every critic's quantiles (the ensemble axis first, the quantiles
    last) pooled per row and sorted, without the n_drop largest."""
    pooled = jnp.moveaxis(quantiles, 0, -2)
    pooled = pooled.reshape(pooled.shape[:-2] + (-1,))
    return jnp.sort(pooled, axis=-1)[..., : pooled.shape[-1] - n_drop]


def quantile_huber_loss(quantiles: jax.Array, targets: jax.Array) -> jax.Array:
    """Every critic's quantiles (num_critics, ..., M) against every target
    atom (..., K): the quantile Huber loss, threshold 1, at the quantile
    fractions (2m + 1) / 2M, averaged over critics, rows, quantiles and
    atoms."""
    delta = targets[None, ..., None, :] - quantiles[..., :, None]
    abs_delta = jnp.abs(delta)
    huber = jnp.where(abs_delta > 1.0, abs_delta - 0.5, 0.5 * delta**2)
    quantile_count = quantiles.shape[-1]
    tau = (
        jnp.arange(quantile_count, dtype=jnp.float32) / quantile_count
        + 1 / 2 / quantile_count
    )
    return jnp.mean(jnp.abs(tau[:, None] - (delta < 0)) * huber)

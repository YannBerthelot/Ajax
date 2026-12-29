"""Soft Actor-Critic (Haarnoja et al., 2018a, 2018b), for continuous actions:
an actor maximising the critics' value plus its entropy, its temperature
learned towards a target entropy.

One update on a replay batch, each line one method below or one of the
equations under it::

    num_critic_updates critic steps on the batch:                 update_critic
        a' ~ pi(. | s'), log pi(a' | s')                    sample_next_actions
        y = scale r + gamma (1 - d) (min_i Q_target_i(s', a') - alpha log pi(a' | s'))
                                     compute_td_target, compute_soft_bellman_target
        Q_i <- argmin mean_i E[(Q_i(s, a) - y)^2]          compute_mean_critic_loss
    actor <- argmin E[alpha log pi(a | s) - min_i Q_i(s, a)]          update_actor
                                                        compute_soft_policy_loss
    alpha <- argmin log alpha sg(-log pi(a | s) - H_target)   update_temperature
                                                         compute_temperature_loss
    Q_target <- tau Q + (1 - tau) Q_target                update_target_networks

Two options change the ensemble: ensemble_target replaces the minimum,
in the target by the members' mean or each critic's own value, in the
actor's loss by the mean; critic_prior_scale adds a fixed random prior to
each critic, online and in the target (Osband et al., 2018).

The actor's step applies only from policy_update_start on, the
temperature's only from alpha_update_start on. The steps follow one another:
the actor reads the stepped critics, the temperature a fresh sample of the
stepped actor, where the reference code computes every gradient from the
parameters before the update. A residual policy makes the critics score the
executed actions, from the expert's stored ones.

What SAC shares with other agents (its families, declarations, state and
metrics) is in wiring.py; docs/algorithms/sac.md gives each default's
source and how SAC differs from its reference.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional, Union

import jax
import jax.numpy as jnp
from flax.core import FrozenDict

from ajax.agents import update_steps
from ajax.agents.critics import compute_mean_critic_loss
from ajax.agents.families import TrainContext
from ajax.agents.recurrent import (
    RecurrentCarries,
    actor_dist,
    q_values,
    sample_replay,
)
from ajax.agents.SAC.wiring import GLOROT as GLOROT
from ajax.agents.SAC.wiring import (
    AuxiliaryLogs,
    PolicyAuxiliaries,
    SACState,
    SACWiring,
    ValueAuxiliaries,
)
from ajax.agents.temperature import (
    TemperatureAuxiliaries,
    apply_actor_step_when_due_then_update_temperature,
    create_temperature_state,
    get_alpha,
)
from ajax.controller import leave_unchanged
from ajax.extensions.base import merge_metrics
from ajax.networks.distributions import latent
from ajax.networks.ensembles import bootstrap_value as bootstrap_value
from ajax.random_keys import split_by_index
from ajax.state import LoadedTrainState, Transition
from ajax.types import Architecture


@dataclass(kw_only=True, eq=False, repr=False)
class SAC(SACWiring):
    """Soft Actor-Critic with a learned temperature. The defaults are those
    of the learned-temperature version's reference code, softlearning
    (sources in docs/algorithms/sac.md). The actor and the temperature step
    from the first update, as in the reference; policy_update_start and
    alpha_update_start can delay them.

    Args:
        tau: The target critics' Polyak rate.
        fixed_alpha: Keep the temperature at alpha_init (SAC v1's fixed
            temperature); its loss is still computed for the logs.
        num_critics: The critics, whose minimum the targets and the actor
            read (ensemble_target).
        ensemble_target: What each critic bootstraps from at (s', a'):
            "min", the members' minimum (SAC's); "mean", one target for
            every critic from the members' mean; "own", each critic its own
            target network's value. The actor maximises the minimum under
            "min", the members' mean otherwise. Ajax's option, for critic
            ensembles; "own" runs without the extensions that read or
            replace the target (on_target, critic_loss, critic_objective).
        critic_prior_scale: Each critic's randomized prior (Osband,
            Aslanides and Cassirer, NeurIPS 2018): a fixed network of the
            critic's architecture, each member initialised apart, whose
            values times this scale are added to the critic's, online and
            in the target alike. The prior is never trained. 0: no prior.
            Ajax's option; a feedforward critic only.
        num_critic_updates: The critic steps of each update, all on the
            same replay batch (REDQ's steps each sample a fresh one).
        n_step: The rewards each target sums before it bootstraps, with
            gamma^n in place of gamma, stopping at an episode's end (1:
            SAC's own). Ajax's option, not SAC's: the return is uncorrected,
            as Rainbow's, with no importance weights and no entropy bonus
            for the steps between. The first update waits for each env's
            replay to hold n_step rows; a run with memory refuses more
            than 1.
        batch_size: Rows per update; None is 256, or 64 windows with
            memory.
    """

    actor_learning_rate: float = 3e-4
    critic_learning_rate: float = 3e-4
    actor_architecture: Architecture = ("256", "relu", "256", "relu")
    critic_architecture: Architecture = ("256", "relu", "256", "relu")
    gamma: float = 0.99
    tau: float = 0.005
    reward_scale: float = 1.0
    fixed_alpha: bool = False
    num_critics: int = 2
    ensemble_target: str = "min"
    critic_prior_scale: float = 0.0
    num_critic_updates: int = 1
    n_step: int = 1
    buffer_size: int = int(1e6)
    batch_size: Optional[int] = None  # type: ignore[assignment]
    learning_starts: int = int(1e4)

    def init(self, key: jax.Array, context: TrainContext) -> SACState:
        """A squashed Gaussian actor, num_critics Q critics with their
        targets, and the temperature."""
        # Deliberate workaround: the fourth key fed SAC's built-in expert
        # prefill, now the ExpertPrefill extension, which draws its own. It
        # is still split and left unused so that every other key, and so
        # every run without a prefill, stays as it was.
        training_key, init_key, collector_key, _, evaluation_key = jax.random.split(
            key, 5
        )
        actor_state, critic_state = self.build_networks(init_key, context)
        if self.critic_prior_scale:
            critic_state = self.with_critic_prior(critic_state, init_key, context)
        collector_state = context.make_collector(
            collector_key, include_seam=self.n_step > 1
        )
        return SACState(
            rng=training_key,
            eval_rng=evaluation_key,
            actor_state=actor_state,
            critic_state=critic_state,
            alpha=create_temperature_state(self.alpha_args),
            collector_state=collector_state,
        )

    def temperature_loss(self) -> Callable:
        """The temperature's loss; Ni et al.'s recurrent SAC steps alpha,
        not log alpha."""
        if self.memory is not None:
            return compute_alpha_temperature_loss
        return compute_temperature_loss

    def extension_values(self, configs: dict[str, Any]) -> dict[str, Any]:
        """The family's, and SAC's equations, which extensions training
        soft actor-critics of their own read (HeldMembers): its soft Bellman
        target and its temperature's loss."""
        values = super().extension_values(configs)
        values["soft_target_fn"] = compute_soft_bellman_target
        values["temperature_loss_fn"] = self.temperature_loss()
        return values

    def update(
        self, agent_state: SACState, context: TrainContext
    ) -> tuple[SACState, AuxiliaryLogs]:
        """num_critic_updates critic steps on one replay batch, then the
        actor's and the temperature's steps on it, then the target critics'
        Polyak update. The actor's step applies only from policy_update_start
        on, the temperature's only from alpha_update_start on."""
        sample_key, agent_state = agent_state.get_keys_and_new_state()
        # Sequence replay burns the carries in (R2D2-style); a run with
        # memory refuses an expert (make_context), so the expert's stored
        # actions below are None there.
        batch, carries = sample_replay(
            agent_state,
            context.buffer,
            sample_key,
            context.recurrent,
            self.burn_in,
            self.stored_state,
        )
        # A prioritised replay's rows weigh by their importance weights.
        batch = update_steps.weigh_rows(
            context.extensions, agent_state, batch, sample_key, context.total_timesteps
        )

        def update_critic_once(agent_state: SACState, _: Any) -> tuple:
            agent_state, value_aux, metrics = self.update_critic(
                agent_state, batch, carries, context
            )
            return agent_state, (value_aux, metrics)

        # The critics step num_critic_updates times on this batch, each step
        # with a key of its own; the logs keep the last step's metrics.
        agent_state, (value_aux, value_metrics) = update_steps.scan_on_indexed_keys(
            update_critic_once, agent_state, self.num_critic_updates
        )
        # The actor's step is computed on every update, because the
        # temperature's step reads its sample, but it replaces the actor only
        # from policy_update_start on.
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
                self.temperature_loss(),
                self.fixed_alpha,
            )
        )
        agent_state = update_steps.update_target_networks(agent_state, tau=self.tau)
        return agent_state, AuxiliaryLogs(
            temperature=temperature_aux,
            policy=policy_aux,
            value=value_aux,
            extensions=merge_metrics(value_metrics, policy_metrics),
        )

    def update_critic(
        self,
        agent_state: SACState,
        batch: Transition,
        carries: Optional[RecurrentCarries],
        context: TrainContext,
    ) -> tuple[SACState, ValueAuxiliaries, dict]:
        """The critics' step on SAC's soft target. Under a residual policy
        the bootstrap reads the executed next action, from the expert's
        stored action at s', so the critics are queried where they were
        trained."""
        critic_key, agent_state = agent_state.get_keys_and_new_state()
        # A truncated row bootstraps on its final observation (bootstrap_obs).
        dones = update_steps.bootstrap_cuts(batch.terminated, context.extensions)
        # Under a residual policy the env executes the expert's action plus
        # the policy's, and the critics score that executed action: these
        # map the policy's actions to it, at s and at s'. Without one they
        # leave the actions unchanged.
        to_executed = context.executed_action_maps(batch)
        # With n_step > 1, each row holds the discounted sum of its next n
        # rewards (fewer if the episode ends first), so its target
        # bootstraps from the state that many steps later and discounts by
        # gamma to that power, which the row stores. One-step rows store
        # nothing and take gamma.
        discount = batch.bootstrap_discount
        gamma = self.gamma if discount is None else discount
        target_q, next_actions, next_values = compute_td_target(
            actor_state=agent_state.actor_state,
            critic_state=agent_state.critic_state,
            next_observations=batch.next_obs,
            dones=dones,
            rewards=batch.reward,
            gamma=gamma,
            alpha=get_alpha(agent_state),
            key=critic_key,
            reward_scale=self.reward_scale,
            map_next_actions=to_executed.at_next_obs,
            carries=carries,
            ensemble_target=self.ensemble_target,
        )

        objective = update_steps.bind_critic_objective(
            context.extensions,
            agent_state,
            critic_key,
            context.total_timesteps,
            batch.importance_weight,
        )

        def critic_loss(params: FrozenDict, target_q: jax.Array) -> tuple:
            loss, aux = compute_mean_critic_loss(
                params,
                agent_state.critic_state,
                batch.obs,
                batch.action,
                target_q,
                carries=carries,
                objective=objective,
            )
            if self.memory is None:
                return loss, aux
            # The loss above averages over the critics; Ni et al.'s
            # recurrent SAC sums them instead, so the critics' shared memory
            # gets each critic's full gradient. The sum is the mean times
            # the number of critics.
            return loss * self.num_critics, aux

        agent_state, aux, grad_norm, metrics = update_steps.critic_step(
            agent_state,
            batch,
            target_q,
            critic_loss,
            context.extensions,
            critic_key,
            context.total_timesteps,
            rewards=batch.reward,
            dones=dones,
            gamma=gamma,
            reward_scale=self.reward_scale,
            next_actions=next_actions,
            next_values=next_values,
        )
        value_aux = ValueAuxiliaries(
            critic_loss=aux.critic_loss,
            q_pred_min=aux.q_pred_min,
            var_preds=aux.var_preds,
            residual_mean=aux.residual_mean,
            residual_var=aux.residual_var,
            grad_norm=grad_norm,
        )
        return agent_state, value_aux, metrics

    def update_actor(
        self,
        agent_state: SACState,
        batch: Transition,
        carries: Optional[RecurrentCarries],
        context: TrainContext,
    ) -> tuple[SACState, PolicyAuxiliaries, jax.Array, dict]:
        """The actor's step on SAC's soft policy loss, the critics scoring a
        residual policy's executed actions from the expert's stored ones,
        which the actor-loss extensions (OnlineBC, ImitationLoss) read as
        their clone target. Also returns the log-probs of a fresh
        sample of the stepped actor, which the temperature's step reads
        (CleanRL's order); with memory, the mean of the loss's own, before
        the step, as Ni et al.'s recurrent SAC."""
        actor_key, sample_key = split_by_index(
            update_steps.derive_actor_key(agent_state), 2
        )
        alpha = get_alpha(agent_state)
        to_executed = context.executed_action_maps(batch)

        def policy_loss(params: FrozenDict) -> tuple[jax.Array, Any, jax.Array]:
            loss, (log_probs, q_values, policy) = compute_soft_policy_loss(
                params,
                agent_state.actor_state,
                agent_state.critic_state,
                batch.obs,
                alpha,
                actor_key,
                carries,
                q_reduce=jnp.min if self.ensemble_target == "min" else jnp.mean,
                map_actions=to_executed.at_obs,
            )
            aux = PolicyAuxiliaries(
                policy_loss=loss,
                log_pi=log_probs.mean(),
                policy_std=latent(policy).stddev().mean(),
                q_min=q_values.mean(),
            )
            return loss, aux, policy.mean()

        agent_state, aux, grad_norm, metrics = update_steps.policy_step(
            agent_state,
            policy_loss,
            context.extensions,
            actor_key,
            context.total_timesteps,
            batch,
            agent_state.critic_state,
        )
        if self.memory is not None:
            # The loss's log-density, summed over the action's dimensions,
            # as one column the temperature's step sums (update_temperature).
            log_probs = aux.log_pi.reshape(1)
        else:
            actor_state = agent_state.actor_state
            policy = actor_dist(actor_state, actor_state.params, batch.obs, carries)
            _, log_probs = policy.sample_and_log_prob(seed=sample_key)
        return (
            agent_state,
            aux.replace(grad_norm=grad_norm),
            jax.lax.stop_gradient(log_probs),
            metrics,
        )


# -- SAC's equations, in the order update calls them --------------------------
def sample_next_actions(
    actor_state: Any,
    next_observations: jax.Array,
    key: jax.Array,
    carries: Optional[RecurrentCarries] = None,
    map_next_actions: Callable[[jax.Array], jax.Array] = leave_unchanged,
) -> tuple[jax.Array, jax.Array]:
    """The bootstrap actions a' ~ pi(.|s') and their log-probabilities,
    summed over the action dimensions; the actions are those the critics
    score, map_next_actions(a') (a residual policy's executed ones)."""
    next_policy = actor_dist(
        actor_state, actor_state.params, next_observations, carries, bootstrap=True
    )
    next_actions, log_probs = next_policy.sample_and_log_prob(seed=key)
    next_actions = map_next_actions(next_actions)
    return next_actions, log_probs.sum(-1, keepdims=True)


def compute_td_target(
    actor_state: LoadedTrainState,
    critic_state: LoadedTrainState,
    next_observations: jax.Array,
    dones: jax.Array,
    rewards: jax.Array,
    gamma: Union[float, jax.Array],
    alpha: jax.Array,
    key: jax.Array,
    reward_scale: float = 1.0,
    map_next_actions: Callable[[jax.Array], jax.Array] = leave_unchanged,
    carries: Optional[RecurrentCarries] = None,
    ensemble_target: str = "min",
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """SAC's Bellman target r + gamma (1 - d)(min_i Q_target_i(s', a') -
    alpha log pi(a'|s')), a' ~ pi(.|s'), no gradient flowing back through
    it, the next actions a' it scored and the value it bootstrapped,
    min_i Q_target_i(s', a') - alpha log pi(a'|s'); the target extensions
    (IBRL, CriticBlend, MCVarianceCorrection) may change it before the
    critic loss reads it.

    With a residual policy, map_next_actions maps the sampled next actions
    to the executed ones, from the expert's stored next actions
    (ajax.controller.executed_action_maps): the bootstrap is queried where
    the critic was trained, clip(a_expert(s') + scale * pi(s'), -1, 1).
    Without it the target Q is out of distribution and training diverges.
    The carries are set for sequence replay alone. ensemble_target
    replaces the minimum (ajax.networks.ensembles.bootstrap_value): with
    "own" the target and the bootstrapped value hold one row per critic, on
    the leading axis.
    """
    sample_key, _ = jax.random.split(key)
    next_actions, log_probs = sample_next_actions(
        actor_state, next_observations, sample_key, carries, map_next_actions
    )
    q_targets = q_values(
        critic_state,
        critic_state.target_params,
        next_observations,
        next_actions,
        carries,
        bootstrap=True,
    )
    next_q = bootstrap_value(q_targets, ensemble_target)
    target = compute_soft_bellman_target(
        next_q, log_probs, rewards, dones, gamma, alpha, reward_scale
    )
    next_values = jax.lax.stop_gradient(next_q - alpha * log_probs)
    return jax.lax.stop_gradient(target), next_actions, next_values


def compute_soft_bellman_target(
    next_q_values: jax.Array,
    next_log_probs: jax.Array,
    rewards: jax.Array,
    dones: jax.Array,
    gamma: Union[float, jax.Array],
    alpha: jax.Array,
    reward_scale: float = 1.0,
) -> jax.Array:
    """SAC's Bellman target r + gamma (1 - d)(Q' - alpha log pi(a'|s')) from
    the bootstrap value next_q_values (the critics' reduced value at (s', a')) and
    a''s log-probabilities, however the agent computed them: a target
    critic's pass (compute_td_target) or CrossQ's joint pass."""
    rewards = rewards * reward_scale
    return rewards + gamma * (1.0 - dones) * (next_q_values - alpha * next_log_probs)


def compute_soft_policy_loss(
    actor_params: FrozenDict,
    actor_state: LoadedTrainState,
    critic_state: LoadedTrainState,
    observations: jax.Array,
    alpha: jax.Array,
    key: jax.Array,
    carries: Optional[RecurrentCarries] = None,
    q_reduce: Callable[..., jax.Array] = jnp.min,
    map_actions: Callable[[jax.Array], jax.Array] = leave_unchanged,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, Any]]:
    """mean(alpha log pi(a|s) - Q(s, a)), a ~ pi(.|s), Q the critics'
    values reduced by q_reduce over the ensemble axis, at map_actions(a),
    the actions the critics score (residual RL's executed ones).

    Returns the loss and (log_probs, q_values, policy). In sequence mode the fresh
    actions are queried at the critic's head, its memory reading the actions
    taken (ajax.agents.recurrent.q_values).
    """
    policy = actor_dist(actor_state, actor_params, observations, carries)
    return compute_soft_policy_objective(
        policy,
        critic_state,
        observations,
        alpha,
        key,
        carries,
        q_reduce,
        map_actions,
    )


def compute_soft_policy_objective(
    policy: Any,
    critic_state: LoadedTrainState,
    observations: jax.Array,
    alpha: jax.Array,
    key: jax.Array,
    carries: Optional[RecurrentCarries] = None,
    q_reduce: Callable[..., jax.Array] = jnp.min,
    map_actions: Callable[[jax.Array], jax.Array] = leave_unchanged,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, Any]]:
    """compute_soft_policy_loss on the policy at observations, however
    the agent computed it (CrossQ's actor in training)."""
    sample_key, _ = jax.random.split(key)
    actions, log_probs = policy.sample_and_log_prob(seed=sample_key)
    actions = map_actions(actions)
    reduced_q_values = q_reduce(
        q_values(critic_state, critic_state.params, observations, actions, carries),
        axis=0,
    )
    log_probs = log_probs.sum(-1, keepdims=True)
    assert log_probs.shape == reduced_q_values.shape, (
        f"{log_probs.shape} != {reduced_q_values.shape}"
    )
    return (alpha * log_probs - reduced_q_values).mean(), (
        log_probs,
        reduced_q_values,
        policy,
    )


def compute_temperature_loss(
    log_alpha_params: FrozenDict,
    log_probs: jax.Array,
    target_entropy: jax.Array,
) -> tuple[jax.Array, TemperatureAuxiliaries]:
    """SAC's temperature loss, log alpha sg(-log pi - H_target)."""
    log_alpha = log_alpha_params["log_alpha"]
    alpha = jnp.exp(log_alpha)
    loss = (log_alpha * jax.lax.stop_gradient(-log_probs - target_entropy)).mean()
    return loss, TemperatureAuxiliaries(
        alpha=alpha,
        log_alpha=log_alpha,
        effective_target_entropy=target_entropy,
    )


def compute_alpha_temperature_loss(
    log_alpha_params: FrozenDict,
    log_probs: jax.Array,
    target_entropy: jax.Array,
) -> tuple[jax.Array, TemperatureAuxiliaries]:
    """alpha (H - H_target), H = -mean log pi: the temperature's loss of
    CrossQ's authors' SBX fork, Ni et al.'s recurrent SAC and Hisaki and
    Ono's RVI-SAC, alpha in place of log alpha, so its gradient is alpha
    times compute_temperature_loss's (SBX later took the log)."""
    log_alpha = log_alpha_params["log_alpha"]
    alpha = jnp.exp(log_alpha)
    loss = alpha * jax.lax.stop_gradient(-log_probs.mean() - target_entropy)
    return loss, TemperatureAuxiliaries(
        alpha=alpha,
        log_alpha=log_alpha,
        effective_target_entropy=target_entropy,
    )

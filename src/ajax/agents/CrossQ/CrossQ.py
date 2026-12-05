"""CrossQ (Bhatt et al., ICLR 2024): SAC without target networks, for
continuous actions.

One update on a replay batch, in the order of the reference
(adityab/CrossQ@a318a26, sbx/sac/sac.py:195-400), each line one method
below or one of SAC's equations (ajax.agents.SAC.SAC)::

    a' ~ pi(. | s'), log pi(a' | s')                          sample_next_actions
    Q(s, a), Q(s', a') in one training pass over both               update_critic
    y = sg(scale r + gamma (1 - d) (min_i Q_i(s', a') - alpha log pi(a' | s')))
                                                  compute_soft_bellman_target
    Q <- argmin E[(Q(s, a) - y)^2], its running statistics kept
    every policy_delay-th update, on the same batch:                 update_actor
      actor <- argmin E[alpha log pi(a | s) - min_i Q_i(s, a)]
                                                compute_soft_policy_objective
      alpha <- argmin alpha sg(-log pi(a | s) - H_target)
                                               compute_alpha_temperature_loss

Batch Renormalization in the actor and the critics, and one training pass of
the critics over the rows (s, a) and their next states (s', a')
together, so that both share the batch statistics: the bootstrap reads that
pass's second half, the next states', and no gradient flows back through
it. a' comes from the actor reading its running statistics, and so does
every critic read outside the critic loss.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from types import MappingProxyType
from typing import Any, ClassVar, Optional

import jax
import jax.numpy as jnp
from flax import struct
from flax.serialization import to_state_dict

from ajax.agents import update_steps
from ajax.agents.critics import CoreCriticAux, compute_q_regression_loss
from ajax.agents.families import (
    EntropyTemperature,
    ExpertGuided,
    GradientClipping,
    ObservationNormalization,
    PolicyUpdateStart,
    ReplayAgent,
    RewardNormalization,
    TrainContext,
)
from ajax.agents.presets import Preset
from ajax.agents.recurrent import sample_replay
from ajax.agents.SAC.SAC import (
    compute_alpha_temperature_loss,
    compute_soft_bellman_target,
    compute_soft_policy_objective,
    sample_next_actions,
)
from ajax.agents.temperature import (
    SoftActorCriticState,
    TemperatureAuxiliaries,
    create_alpha_train_state,
    get_alpha,
    update_temperature_when_due,
)
from ajax.extensions.base import merge_metrics
from ajax.networks.networks import (
    action_value_input,
    get_policy_updating_batch_statistics,
    predict_value_updating_batch_statistics,
)
from ajax.state import Transition

#: The authors' layers are flax's defaults: lecun-normal kernels, zero biases.
LECUN = "lecun_normal"
#: The one task the authors' runs set apart (adityab/CrossQ@a318a26,
#: train.py:200): Swimmer discounts at 0.9999, every other task at 0.99.
PRESETS = {
    "Swimmer": Preset(
        {"gamma": 0.9999}, "adityab/CrossQ@a318a26 train.py:200 (Swimmer-v4)"
    )
}


@dataclass(kw_only=True, eq=False, repr=False)
class CrossQ(
    EntropyTemperature,
    PolicyUpdateStart,
    GradientClipping,
    ObservationNormalization,
    RewardNormalization,
    ExpertGuided,
    ReplayAgent,
):
    """CrossQ: SAC without target networks, its actor and critics
    batch-renormalised, its critics trained on one pass over the rows and
    their next states (the module's equations).

    Defaults are the authors' train.py -algo crossq
    (adityab/CrossQ@a318a26, train.py:126-136, :171-200): Batch
    Renorm MLPs, the actor 256 wide and the critics 2048; a squashed
    Gaussian actor whose log-std head starts at 0; Adam at 1e-3 with beta1
    0.5 and optax's eps 1e-8; the actor and the temperature stepping every
    3rd update; a target entropy of -1 per action dimension.

    Args:
        learning_rate: The actor's and the critics' (and the temperature's,
            unless alpha_learning_rate is given).
        actor_width: The units of the actor's two hidden layers.
        critic_width: The units of the critics' two hidden layers; the
            paper's are 2048 wide (SBX's 1024).
        adam_beta_1: The actor's and the critics' Adam beta1; the
            temperature's Adam keeps 0.9, as the authors'.
    """

    learning_rate: float = 1e-3
    alpha_learning_rate: Optional[float] = None  # the actor's: learning_rate
    actor_width: int = 256
    critic_width: int = 2048
    num_critics: int = 2
    gamma: float = 0.99
    policy_delay: int = 3
    adam_beta_1: float = 0.5
    reward_scale: float = 1.0
    buffer_size: int = int(1e6)
    batch_size: int = 256
    learning_starts: int = 5000

    #: The numbers a sweep may vary in one program (ActorCritic.sweepable),
    #: with the temperature's from EntropyTemperature. A CrossQ sweep rounds
    #: apart from separate runs sooner than the other agents' (its moments
    #: are of order 10, and no target network damps a difference), so
    #: tests/agents/test_sweep_every_agent.py checks each against a sweep of
    #: the agent built with the value.
    sweepable: ClassVar[frozenset[str]] = frozenset({"gamma", "reward_scale"})
    unsweepable: ClassVar[Mapping[str, str]] = MappingProxyType(
        {
            "alpha_learning_rate": (
                "CrossQ steps its temperature at the actor's rate unless given"
                " one (None), and a sweep varies numbers."
            ),
        }
    )

    def actor_critic_args(self) -> dict[str, Any]:
        return {
            "actor_learning_rate": self.learning_rate,
            "critic_learning_rate": self.learning_rate,
            "actor_architecture": make_batch_renorm_mlp(self.actor_width),
            "critic_architecture": make_batch_renorm_mlp(self.critic_width),
            "squash": True,
            "encoder_kernel_init": LECUN,
            "value_kernel_init": LECUN,
            "mean_kernel_init": LECUN,
            "log_std_kernel_init": LECUN,
            "log_std_init": 0.0,
        }

    def optimizer_settings(self) -> dict[str, Any]:
        # The authors' optax.adam: its default eps, their beta1 (train.py).
        return {"eps": 1e-8, "beta_1": self.adam_beta_1}

    def keeps_actor_metrics(self) -> bool:
        """The policy delay skips the actor on some updates."""
        return True

    def init(self, key: jax.Array, context: TrainContext) -> CrossQState:
        """A squashed Gaussian actor, num_critics Q critics without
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
        return CrossQState(
            rng=training_key,
            eval_rng=evaluation_key,
            actor_state=actor_state,
            # No target networks: nothing reads a copy of the critics.
            critic_state=critic_state.replace(target_params=None),
            alpha=create_alpha_train_state(**to_state_dict(self.alpha_args)),
            collector_state=collector_state,
        )

    def update(
        self, agent_state: CrossQState, context: TrainContext
    ) -> tuple[CrossQState, AuxiliaryLogs]:
        """A critic step on a fresh replay batch, then, on the
        policy_delay-th, an actor and a temperature step on the same
        batch (the authors' (n_updates + i + 1) % policy_delay,
        sbx/sac/sac.py:201)."""
        sample_key, agent_state = agent_state.get_keys_and_new_state()
        batch, _ = sample_replay(agent_state, context.buffer, sample_key)
        agent_state, value_aux, value_metrics = self.update_critic(
            agent_state, batch, context
        )
        due = update_steps.all_of(
            (agent_state.n_updates + 1) % self.policy_delay == 0,
            self.policy_update_due(agent_state.collector_state.timestep),
        )
        update_actor_on_batch = partial(self.update_actor, batch=batch, context=context)
        agent_state, (policy_aux, temperature, policy_metrics) = (
            update_steps.run_actor_if(due, update_actor_on_batch, agent_state)
        )
        agent_state = agent_state.replace(n_updates=agent_state.n_updates + 1)
        return agent_state, AuxiliaryLogs(
            temperature=temperature,
            policy=policy_aux,
            value=value_aux,
            extensions=merge_metrics(value_metrics, policy_metrics),
        )

    def update_critic(
        self, agent_state: CrossQState, batch: Transition, context: TrainContext
    ) -> tuple[CrossQState, CoreCriticAux, dict]:
        """One critic step on one training pass over (s, a) and (s',
        a'), its running statistics kept (sbx/sac/sac.py:251-342);
        a' is executed (a residual policy's)."""
        critic_key, next_key, agent_state = agent_state.get_keys_and_new_state(2)
        alpha = get_alpha(agent_state)
        next_actions, next_log_probs = sample_next_actions(
            agent_state.actor_state,
            batch.next_obs,
            next_key,
            map_next_actions=context.make_scored_actions(batch).map_next_actions,
        )
        critic_state = agent_state.critic_state
        rows = jnp.concatenate(
            [
                action_value_input(batch.obs, batch.action),
                action_value_input(batch.next_obs, next_actions),
            ]
        )
        dones = update_steps.bootstrap_cuts(batch.terminated, context.extensions)
        # The critic's value at given rows, at its running statistics (the
        # reference point's); its predictions are the loss's own pass, below.
        _, target_value_at = update_steps.critic_value_readers(
            critic_state, batch.obs, batch.action
        )

        def critic_loss(params: Any) -> tuple[jax.Array, Any]:
            q_values, batch_stats = predict_value_updating_batch_statistics(
                critic_state, params, rows
            )
            current_q_values, next_q_values = jnp.split(q_values, 2, axis=1)
            min_next_q_values = jnp.min(next_q_values, axis=0)
            target = compute_soft_bellman_target(
                min_next_q_values,
                next_log_probs,
                batch.reward,
                dones,
                self.gamma,
                alpha,
                self.reward_scale,
            )
            next_values = min_next_q_values - alpha * next_log_probs
            # The extensions' states leave through the loss's aux.
            target, target_metrics, targeted = update_steps.adjust_value_targets(
                context.extensions,
                agent_state,
                batch,
                target,
                critic_key,
                context.total_timesteps,
                rewards=batch.reward,
                dones=dones,
                gamma=self.gamma,
                reward_scale=self.reward_scale,
                next_actions=next_actions,
                next_values=jax.lax.stop_gradient(next_values),
                predictions=lambda: jax.lax.stop_gradient(
                    jnp.mean(current_q_values, axis=0)
                ),
                target_value_at=target_value_at,
            )
            loss, aux = compute_q_regression_loss(current_q_values, target)
            extra, loss_metrics = update_steps.compute_extensions_critic_loss(
                context.extensions,
                agent_state,
                batch,
                params,
                target,
                critic_key,
                context.total_timesteps,
            )
            metrics = merge_metrics(target_metrics, loss_metrics)
            return loss + extra, (aux, batch_stats, metrics, targeted.ext_state)

        critic_state, (aux, batch_stats, metrics, ext_state), _ = (
            update_steps.gradient_step(critic_state, critic_loss)
        )
        critic_state = critic_state.replace(batch_stats=batch_stats)
        return (
            agent_state.replace(critic_state=critic_state, ext_state=ext_state),
            aux,
            metrics,
        )

    def update_actor(
        self, agent_state: CrossQState, batch: Transition, context: TrainContext
    ) -> tuple[CrossQState, tuple]:
        """The actor step in training, the critics read with their running
        statistics (at the executed actions, a residual policy's), then the
        temperature's on the same samples (sbx/sac/sac.py:355-400)."""
        actor_key = update_steps.derive_actor_key(agent_state)
        alpha = get_alpha(agent_state)
        actor_state, critic_state = agent_state.actor_state, agent_state.critic_state
        scored = context.make_scored_actions(batch)

        def policy_loss(params: Any) -> tuple[jax.Array, Any, jax.Array]:
            policy, batch_stats = get_policy_updating_batch_statistics(
                actor_state, params, batch.obs
            )
            loss, (log_probs, q_values, policy) = compute_soft_policy_objective(
                policy,
                critic_state,
                batch.obs,
                alpha,
                actor_key,
                map_actions=scored.map_actions,
            )
            aux = PolicyAuxiliaries(
                policy_loss=loss, log_pi=log_probs.mean(), q_min=q_values.mean()
            )
            return loss, (aux, log_probs, batch_stats), policy.mean()

        actor_state, (aux, log_probs, batch_stats), _, metrics = (
            update_steps.actor_step(
                agent_state,
                policy_loss,
                context.extensions,
                actor_key,
                context.total_timesteps,
                batch,
                critic_state,
            )
        )
        actor_state = actor_state.replace(batch_stats=batch_stats)
        agent_state = agent_state.replace(actor_state=actor_state)
        # The authors' temperature loss: alpha, not log alpha, times the gap.
        agent_state, temperature = update_temperature_when_due(
            self,
            agent_state,
            jax.lax.stop_gradient(log_probs),
            context.extensions,
            compute_alpha_temperature_loss,
        )
        return agent_state, (aux, temperature, metrics)

    # -- What extensions may rely on (ajax.extensions.capabilities) ----------
    name = "CrossQ"
    capabilities = frozenset(
        {
            "actor",
            "critic_ensemble",
            "discounted",
            "entropy_temperature",
            "next_action_target",
            "obs_networks",
            "off_policy",
            "policy_density",
            "one_step_target",
            "q_critic",
            "replay",
            "reward_learning",
            "warmup",
        }
    )
    trains_batch_norm = True
    stores_expert_actions = True
    supported_buffer_fields = ReplayAgent.supported_buffer_fields.union(
        {"raw_next_obs", "return_to_go"}
    )


# -- CrossQ's own helpers; its equations are SAC's ---------------------------
def make_batch_renorm_mlp(width: int) -> tuple[str, ...]:
    """The authors' MLP: Batch Renorm on the input and after each of two
    ReLU layers of width units (sbx/sac/policies.py:199-231)."""
    layer = (str(width), "relu", "batchrenorm")
    return ("batchrenorm", *layer, *layer)


# -- State and logged metrics -------------------------------------------------
@struct.dataclass(kw_only=True)
class CrossQState(SoftActorCriticState):
    """CrossQ's state: a soft actor-critic's, its critics without targets."""


@struct.dataclass
class PolicyAuxiliaries:
    policy_loss: jax.Array
    log_pi: jax.Array
    q_min: jax.Array


@struct.dataclass
class AuxiliaryLogs:
    temperature: TemperatureAuxiliaries
    policy: PolicyAuxiliaries
    value: CoreCriticAux
    extensions: dict  # the extensions' training metrics

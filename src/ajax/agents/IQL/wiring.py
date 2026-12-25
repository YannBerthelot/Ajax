"""What IQL needs beside its algorithm: the options it shares with other
agents, what it declares to the framework and the extensions, how its
settings reach the networks and optimisers, and its state and metrics.

IQL.py holds the algorithm and its hyperparameters; docs/algorithms/iql.md
gives each default's source.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, ClassVar

import jax
import numpy as np
import optax
from flax import struct

from ajax.agents.families import (
    KEPT_IN_OPTIMISERS,
    EncoderSharing,
    ExpertGuided,
    GradientClipping,
    ObservationNormalization,
    PolicyUpdateStart,
    ReplayAgent,
    RewardNormalization,
    TrainContext,
)
from ajax.agents.update_steps import reached, reaches_multiple
from ajax.controller import executed_fn
from ajax.state import BaseAgentState, LoadedTrainState

#: The reference's initialisation.
ORTHOGONAL_SQRT2 = "orthogonal(np.sqrt(2))"


#: Ticks counted at once by online_actor_steps: about 8 MB per array.
TICKS_PER_COUNT_CHUNK = 1 << 20


@dataclass(kw_only=True, eq=False, repr=False)
class IQLWiring(
    PolicyUpdateStart,
    GradientClipping,
    ObservationNormalization,
    RewardNormalization,
    ExpertGuided,
    EncoderSharing,
    ReplayAgent,
):
    """IQL's base: the families it belongs to and its declarations."""

    # -- Declarations: what the framework and the extensions read ------------
    name = "IQL"
    unsweepable: ClassVar[Mapping[str, str]] = MappingProxyType(
        {
            "actor_learning_rate": (
                "its cosine schedule is built from float(actor_learning_rate)."
            ),
            "value_learning_rate": KEPT_IN_OPTIMISERS,
        }
    )
    #: V's optimiser, built from the critics' (setup), takes their eps and
    #: clip too.
    derived_at_construction: ClassVar[Mapping[str, tuple]] = MappingProxyType(
        {
            "adam_eps": (("value_optimizer_args", "eps"),),
            "max_grad_norm": (("value_optimizer_args", "max_grad_norm"),),
        }
    )
    capabilities = frozenset(
        {
            "actor",
            "critic_ensemble",
            "discounted",
            "obs_networks",
            "off_policy",
            "policy_density",
            "one_step_target",
            "q_critic",
            "replay",
            "target_critic",
            "v_critic",
            "reward_learning",
            "warmup",
        }
    )
    # Its collection stores the expert's actions from the expert's state, and
    # its shared critic and actor steps hand them to the extensions
    # (next_a_expert, a_expert): the replay family's batch keys, a_expert
    # included.
    stores_expert_actions = True
    supported_buffer_fields = ReplayAgent.supported_buffer_fields.union(
        {"raw_next_obs", "return_to_go"}
    )

    # -- How the options reach the networks and optimisers -------------------
    def actor_critic_args(self) -> dict[str, Any]:
        """The reference's networks: orthogonal(sqrt 2) layers, and a
        Gaussian on a tanh mean with one learned log-std per action
        dimension, clipped to [-5, 2]."""
        return {
            "encoder_kernel_init": ORTHOGONAL_SQRT2,
            "mean_kernel_init": ORTHOGONAL_SQRT2,
            "value_kernel_init": ORTHOGONAL_SQRT2,
            "log_std_state_independent": True,
            "log_std_init": 0.0,
            "log_std_bounds": (-5.0, 2.0),
            "tanh_mean": True,
        }

    def optimizer_settings(self) -> dict[str, Any]:
        return {"eps": self.adam_eps}  # optax's Adam, as the reference

    def with_decayed_actor_rate(self: Any, context: TrainContext) -> TrainContext:
        """The context whose actor optimiser follows actor_learning_rate_decay:
        a cosine from actor_learning_rate to 0 over the actor's optimiser
        steps: those its extensions' pretrain runs before any env step, then
        one per timestep offline, and online_actor_steps online. The
        schedule counts the optimiser's steps, so a resumed call of the same
        run continues it."""
        peak = context.actor_optimizer_args.learning_rate
        if self.actor_learning_rate_decay is None or callable(peak):
            return context
        if context.offline:
            updates = context.total_timesteps
        else:
            updates = self.online_actor_steps(
                context.total_timesteps, context.env_args.n_envs
            )
        for extension in context.extensions.extensions:
            updates += extension.pretrain_updates()
        schedule = optax.cosine_decay_schedule(float(peak), max(updates, 1))
        actor_args = context.actor_optimizer_args.replace(learning_rate=schedule)
        return dataclasses.replace(context, actor_optimizer_args=actor_args)

    def online_actor_steps(self: Any, total_timesteps: int, n_envs: int) -> int:
        """The actor's optimiser steps in an online run of total_timesteps:
        on each tick the off-policy loop updates (from update_start, reaching
        a multiple of train_frequency), gradient_steps of them, or one under
        gradient_steps_repeat "critic", once policy_update_due holds. The
        ticks are counted a chunk at a time so a long run's count stays
        small in host memory."""
        ticks = total_timesteps // n_envs
        actor_ticks = 0
        for first in range(0, ticks, TICKS_PER_COUNT_CHUNK):
            last = min(first + TICKS_PER_COUNT_CHUNK, ticks)
            collected = n_envs * np.arange(first, last)
            # The update reads the timestep after its tick's collection.
            after = collected + n_envs
            updates = np.logical_and(
                reached(self.update_start(), after),
                reaches_multiple(self.train_frequency, collected, n_envs),
            )
            due = np.logical_and(updates, self.policy_update_due(after))
            actor_ticks += int(np.sum(np.broadcast_to(due, collected.shape)))
        per_tick = 1 if self.gradient_steps_repeat == "critic" else self.gradient_steps
        return per_tick * actor_ticks

    # -- Refusing what cannot run --------------------------------------------
    def check(self: Any) -> None:
        if not 0.0 < self.expectile < 1.0:
            raise ValueError(f"IQL's expectile is in (0, 1), got {self.expectile}.")
        if self.actor_learning_rate_decay not in (None, "cosine"):
            raise ValueError(
                "IQL's actor_learning_rate_decay is 'cosine' or None, got"
                f" {self.actor_learning_rate_decay!r}."
            )

    def setup(self: Any) -> None:
        # V's Adam: the critics', at its own learning rate.
        self.value_optimizer_args = self.critic_optimizer_args.replace(
            learning_rate=self.value_learning_rate
        )
        # Under a residual policy the replay keeps the residual the actor
        # chose beside the executed action, and the actor fits it; where an
        # action extension executes the agent's expert's action, the residual
        # 0 (the stage's policy_action_for_expert). A residual reaches only
        # clip(a_expert + scale r): another expert's action need not lie in
        # reach, so no residual exists to keep.
        foreign = [
            type(extension).__name__
            for extension in self.extension_stack
            if "action" in extension.implemented_phases()
            and any(expert is not self.expert for expert in extension.experts())
        ]
        if foreign and executed_fn(self.env_args) is not None:
            raise ValueError(
                f"IQL cannot run {foreign} with a residual policy: each executes"
                " an expert other than the agent's, whose action a residual,"
                " reaching only clip(a_expert + scale r), need not reach, so its"
                " replay has no residual to keep. Give the extension the agent's"
                " expert_policy."
            )


# -- State and logged metrics -------------------------------------------------
@struct.dataclass(kw_only=True)
class IQLState(BaseAgentState):
    """IQL's actor, twin Q critic (with its target), and state-value network."""

    value_state: LoadedTrainState


@struct.dataclass
class Auxiliaries:
    value_loss: jax.Array
    actor_loss: jax.Array
    critic_loss: jax.Array
    advantage: jax.Array  # mean q - V(s) on the batch
    weight: jax.Array  # mean advantage weight


@struct.dataclass
class AuxiliaryLogs:
    value: Auxiliaries
    extensions: dict  # the extensions' training metrics

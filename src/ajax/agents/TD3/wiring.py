"""What TD3 needs beside its algorithm: the options it shares with other
agents, what it declares to the framework and the extensions, how its
settings reach the networks and optimisers, and its state and metrics.

TD3.py holds the algorithm and its hyperparameters; docs/algorithms/td3.md
gives each default's source.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, ClassVar, Optional

import jax
import jax.numpy as jnp
from flax import struct

from ajax.agents.families import (
    BELLMAN_CONTEXT,
    EncoderSharing,
    ExpertGuided,
    GradientClipping,
    ObservationNormalization,
    PolicyUpdateStart,
    RecurrentReplayAgent,
    RewardNormalization,
    refuse_counts_below,
)
from ajax.agents.recurrent import ni_initialisation
from ajax.agents.update_steps import PRIORITY_BATCH_KEYS
from ajax.networks.utils import TORCH_LINEAR
from ajax.state import BaseAgentState


@dataclass(kw_only=True, eq=False, repr=False)
class TD3Wiring(
    PolicyUpdateStart,
    GradientClipping,
    ObservationNormalization,
    RewardNormalization,
    ExpertGuided,
    EncoderSharing,
    RecurrentReplayAgent,
):
    """TD3's base: the families it belongs to, the generic options it
    exposes at their usual defaults, and its declarations."""

    #: The replay family's phases, its critics' loss in place of their mean
    #: squared error (critic_objective, critic_head), and a prioritised
    #: replay's.
    supported_extension_phases = RecurrentReplayAgent.supported_extension_phases.union(
        {"critic_objective", "critic_head"}, PRIORITY_BATCH_KEYS
    )
    phase_batch_keys = {  # noqa: RUF012
        **RecurrentReplayAgent.phase_batch_keys,
        **PRIORITY_BATCH_KEYS,
    }

    #: Collection's action selection, in place of TD3's Gaussian exploration
    #: (AjaxExperiments' TD3 variants).
    action_pipeline: Optional[Callable] = None

    # -- Declarations: what the framework and the extensions read ------------
    name = "TD3"
    #: Declared by its family, refused here (ActorCritic.unsweepable).
    unsweepable: ClassVar[Mapping[str, str]] = MappingProxyType(
        {"torch_linear_init": "its layers start as torch's nn.Linear already."}
    )
    inert: ClassVar[frozenset[str]] = frozenset({"torch_linear_init"})
    capabilities = frozenset(
        {
            "actor",
            "critic_ensemble",
            "discounted",
            "next_action_target",
            "obs_networks",
            "off_policy",
            "one_step_target",
            "q_critic",
            "replay",
            "target_critic",
            "reward_learning",
            "warmup",
        }
    )
    extension_context = RecurrentReplayAgent.extension_context.union(BELLMAN_CONTEXT)
    stores_expert_actions = True
    supported_buffer_fields = RecurrentReplayAgent.supported_buffer_fields.union(
        {"raw_next_obs", "return_to_go"}
    )

    def _policy_delay(self: Any) -> int:
        delay = self.policy_delay
        assert delay is not None  # resolved before the agent is built
        return delay

    def keeps_actor_metrics(self) -> bool:
        """The policy delay skips the actor on some updates."""
        return True

    # -- How the options reach the networks and optimisers -------------------
    def actor_critic_args(self: Any) -> dict[str, Any]:
        """Every layer starts as torch's nn.Linear, as the reference's do;
        recurrent TD3 starts as its own reference's networks."""
        args: dict[str, Any] = {"squash": True}
        if self.memory is not None:
            args.update(ni_initialisation(deterministic=True))
            return args
        init = ("encoder_kernel_init", "mean_kernel_init", "value_kernel_init")
        args.update(dict.fromkeys(init, TORCH_LINEAR))
        return args

    def optimizer_settings(self) -> dict[str, Any]:
        return {"eps": self.adam_eps}  # torch's Adam, as the reference

    # -- Refusing what cannot run --------------------------------------------
    def check(self: Any) -> None:
        refuse_counts_below(
            "TD3", 1, policy_delay=self.policy_delay, num_critics=self.num_critics
        )

    def setup(self) -> None:
        # The user's pipeline replaces the default one, which alone runs the
        # warm-up's chooser.
        if self.action_pipeline is not None and self.env_args.warmups:
            names = [warmup.name for warmup in self.env_args.warmups]
            raise ValueError(
                f"TD3's action_pipeline never sees the warm-up's chooser {names}:"
                " pass one or the other."
            )


# -- State and logged metrics -------------------------------------------------
@struct.dataclass(kw_only=True)
class TD3State(BaseAgentState):
    """TD3's state: the base state's fields."""


@struct.dataclass
class PolicyAuxiliaries:
    policy_loss: jax.Array
    q_mean: jax.Array
    # Before clipping; the loss builds these metrics before the gradient
    # exists, the step fills it in.
    grad_norm: jax.Array | float = jnp.nan


@struct.dataclass
class ValueAuxiliaries:
    critic_loss: jax.Array
    target_q: jax.Array
    q_pred_min: jax.Array
    q_gap: jax.Array  # mean max - min over the critics: |Q1 - Q2| for two
    residual_mean: jax.Array  # Q - target, signed
    residual_var: jax.Array  # each critic's over the batch, averaged
    target_noise_clip_frac: jax.Array  # share of the target noise clipped
    grad_norm: jax.Array | float = jnp.nan  # as the policy's


@struct.dataclass
class AuxiliaryLogs:
    policy: PolicyAuxiliaries
    value: ValueAuxiliaries
    extensions: dict  # the extensions' training metrics

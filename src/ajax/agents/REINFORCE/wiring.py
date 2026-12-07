"""What REINFORCE needs beside its algorithm: the options it shares with
other agents, what it declares to the framework and the extensions, how its
settings reach the networks and optimisers, and its state and metrics.

REINFORCE.py holds the algorithm and its hyperparameters;
docs/algorithms/reinforce.md gives each default's source.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
from flax import struct

from ajax.agents.families import (
    GradientClipping,
    ObservationNormalization,
    OnPolicyAgent,
    RewardNormalization,
)
from ajax.agents.loop import LOOP_PHASES, POLICY_NOISE_PHASES
from ajax.networks.utils import TORCH_LINEAR
from ajax.state import BaseAgentState


@dataclass(kw_only=True, eq=False, repr=False)
class REINFORCEWiring(
    ObservationNormalization,
    RewardNormalization,
    GradientClipping,
    OnPolicyAgent,
):
    """REINFORCE's base: the families it belongs to, the on-policy options
    it fixes, and its declarations."""

    #: Not keywords: one full-batch policy step per rollout; a second pass
    #: would follow a policy that did not collect the rollout.
    n_epochs: int = dataclasses.field(default=1, init=False)
    num_minibatches: int = dataclasses.field(default=1, init=False)

    # -- Declarations: what the framework and the extensions read ------------
    name = "REINFORCE"
    action_space = "any"
    #: The numbers a sweep may vary in one program (ActorCritic.train's sweep).
    sweepable: ClassVar[frozenset[str]] = frozenset(
        {"actor_learning_rate", "critic_learning_rate", "gamma", "gae_lambda"}
    )
    #: Declared by its family, refused here (ActorCritic.unsweepable).
    unsweepable: ClassVar[Mapping[str, str]] = MappingProxyType(
        {"torch_linear_init": "its layers start as torch's nn.Linear already."}
    )
    capabilities = frozenset(
        {
            "actor",
            "discounted",
            "obs_networks",
            "policy_density",
            "v_critic",
            "reward_learning",
        }
    )
    supported_extension_phases = LOOP_PHASES.union(POLICY_NOISE_PHASES)

    # -- How the options reach the networks and optimisers -------------------
    def actor_critic_args(self: Any) -> dict[str, Any]:
        # Spinning Up's networks: torch's nn.Linear initialisation in every
        # layer, and the Gaussian's log-std one learned parameter per action
        # dimension, starting at -0.5.
        return {
            "encoder_kernel_init": TORCH_LINEAR,
            "mean_kernel_init": TORCH_LINEAR,
            "logits_kernel_init": TORCH_LINEAR,
            "value_kernel_init": TORCH_LINEAR,
            "log_std_state_independent": True,
            "log_std_init": -0.5,
        }

    def optimizer_settings(self: Any) -> dict[str, Any]:
        return {"eps": self.adam_eps}  # torch.optim.Adam's default eps


# -- State and logged metrics -------------------------------------------------
@struct.dataclass
class REINFORCEState(BaseAgentState):
    """REINFORCE's state: the base state's fields."""


@struct.dataclass
class PolicyAuxiliaries:
    policy_loss: jax.Array
    entropy: jax.Array
    policy_std: jax.Array
    #: The fraction of the rollout's steps in the loss (1 with a baseline).
    weighted_fraction: jax.Array
    # Filled in after the step.
    approx_kl: jax.Array | float = jnp.nan
    grad_norm: jax.Array | float = jnp.nan


@struct.dataclass
class ValueAuxiliaries:
    # NaN without a baseline, whose critic is never trained.
    critic_loss: jax.Array | float
    explained_variance: jax.Array | float
    grad_norm: jax.Array | float = jnp.nan  # filled in after the step


@struct.dataclass
class AuxiliaryLogs:
    policy: PolicyAuxiliaries
    value: ValueAuxiliaries
    extensions: dict  # the extensions' training metrics (none here)

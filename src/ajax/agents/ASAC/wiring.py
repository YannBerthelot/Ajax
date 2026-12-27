"""What ASAC needs beside its algorithm: the families it belongs to, what
it declares to the framework and the extensions, how its settings reach the
networks and optimisers, and its state and metrics.

ASAC.py holds the algorithm and its hyperparameters; docs/algorithms/asac.md
gives each default's source.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, ClassVar, Union

import jax
from flax import struct

from ajax.agents.soft_actor_critic import (
    SOFT_ACTOR_CRITIC_CAPABILITIES,
    MinimumPolicyAuxiliaries,
    SoftActorCriticWiring,
    every_layer_from,
)
from ajax.agents.temperature import SoftActorCriticState, TemperatureAuxiliaries
from ajax.networks.utils import TORCH_LINEAR


@dataclass(kw_only=True, eq=False, repr=False)
class ASACWiring(SoftActorCriticWiring):
    """ASAC's base: the families it belongs to and its declarations."""

    # -- Declarations: what the framework and the extensions read ------------
    name = "ASAC"
    #: Declared by a base, refused here (ActorCritic.unsweepable).
    unsweepable: ClassVar[Mapping[str, str]] = MappingProxyType(
        {
            "target_entropy_per_dim": (
                "with fixed_alpha (the default) the temperature never steps, so"
                " the target entropy reaches no training; with fixed_alpha=False"
                " it is swept."
            ),
            "torch_linear_init": "its layers start as torch's nn.Linear already.",
        }
    )
    inert: ClassVar[frozenset[str]] = frozenset({"torch_linear_init"})
    capabilities = SOFT_ACTOR_CRITIC_CAPABILITIES.union(
        {"replay", "target_critic", "warmup"}
    )

    def sweepable_fields(self: Any) -> frozenset[str]:
        # A learnt temperature steps towards the target entropy, as SAC's does.
        fields = super().sweepable_fields()
        if self.fixed_alpha:
            return fields
        return fields.union({"target_entropy_per_dim"})

    def inert_settings(self: Any) -> frozenset[str]:
        # A fixed temperature never steps towards the target entropy.
        inert = super().inert_settings()
        if self.fixed_alpha:
            return inert.union({"target_entropy_per_dim"})
        return inert

    # -- How the options reach the networks and optimisers -------------------
    def reference_initialisation(self: Any) -> dict[str, Any]:
        """The reference's initialisation: its actor is stable-baselines3's
        SAC actor and its critics plain torch layers, all at torch's default
        initialisation, biases included."""
        return every_layer_from(TORCH_LINEAR, None)

    def network_settings(self: Any) -> dict[str, Any]:
        # The reference's actor is stable-baselines3's squashed Gaussian,
        # whose log-prob subtracts log(1 - tanh^2 + 1e-6).
        return {"squash_log_det_eps": 1e-6}


# -- State and logged metrics -------------------------------------------------
@struct.dataclass(kw_only=True)
class ASACState(SoftActorCriticState):
    """ASAC's state: a soft actor-critic's plus the reward rate and the
    termination penalty."""

    episode_termination_penalty: jax.Array
    theta: Union[float, jax.Array]


PolicyAuxiliaries = MinimumPolicyAuxiliaries


@struct.dataclass
class ValueAuxiliaries:
    critic_loss: jax.Array
    q1_pred: jax.Array
    q2_pred: jax.Array
    target_q: jax.Array
    log_probs: jax.Array


@struct.dataclass
class ThetaAuxiliaries:
    theta: Union[float, jax.Array]
    episode_termination_penalty: jax.Array


@struct.dataclass
class AuxiliaryLogs:
    temperature: TemperatureAuxiliaries
    policy: PolicyAuxiliaries
    value: ValueAuxiliaries
    theta: ThetaAuxiliaries
    extensions: dict  # the extensions' training metrics

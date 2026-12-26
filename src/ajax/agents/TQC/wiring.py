"""What TQC needs beside its algorithm: the families it belongs to, what it
declares to the framework and the extensions, how its settings reach the
networks and optimisers, and its state and metrics.

TQC.py holds the algorithm and its hyperparameters; docs/algorithms/tqc.md
gives each default's source.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, ClassVar

import jax
from flax import struct

from ajax.agents.families import (
    BELLMAN_CONTEXT,
    RecurrentReplayAgent,
)
from ajax.agents.soft_actor_critic import (
    SOFT_ACTOR_CRITIC_CAPABILITIES,
    SoftActorCriticWiring,
    every_layer_from,
)
from ajax.agents.temperature import SoftActorCriticState, TemperatureAuxiliaries
from ajax.networks.utils import TORCH_LINEAR


@dataclass(kw_only=True, eq=False, repr=False)
class TQCWiring(SoftActorCriticWiring):
    """TQC's base: the families it belongs to and its declarations."""

    # -- Declarations: what the framework and the extensions read ------------
    name = "TQC"
    #: Declared by its family, refused here (ActorCritic.unsweepable).
    unsweepable: ClassVar[Mapping[str, str]] = MappingProxyType(
        {"torch_linear_init": "its layers start as torch's nn.Linear already."}
    )
    # No warmup: TQC acts with its policy from its first step, as its
    # authors' code does (DeclaredAgent.uniform_steps), so no warm-up chooser.
    capabilities = SOFT_ACTOR_CRITIC_CAPABILITIES.union(
        {"discounted", "distributional_critic", "replay", "target_critic"}
    )
    supported_extension_phases = (
        RecurrentReplayAgent.supported_extension_phases.difference(
            {"choose_warmup_action"}
        )
    )
    extension_context = RecurrentReplayAgent.extension_context.union(BELLMAN_CONTEXT)
    supported_buffer_fields = SoftActorCriticWiring.supported_buffer_fields.union(
        {"return_to_go"}
    )

    # -- How the options reach the networks and optimisers -------------------
    def reference_initialisation(self: Any) -> dict[str, Any]:
        """The authors' layers are torch's at its default initialisation,
        biases included."""
        return every_layer_from(TORCH_LINEAR, None)

    def network_settings(self: Any) -> dict[str, Any]:
        # The critics' quantile heads; the tanh log-det is exact, as the
        # authors', Squash's default.
        return {"critic_quantiles": self.n_quantiles}

    # -- Refusing what cannot run --------------------------------------------
    def check(self: Any) -> None:
        n_drop = self.top_quantiles_to_drop_per_net * self.num_critics
        if (
            self.n_quantiles < 1
            or not 0 <= n_drop < self.num_critics * self.n_quantiles
        ):
            raise ValueError(
                "TQC keeps some of its num_critics * n_quantiles pooled target"
                " quantiles: need n_quantiles >= 1 and 0 <="
                " top_quantiles_to_drop_per_net < n_quantiles, got"
                f" n_quantiles={self.n_quantiles},"
                f" top_quantiles_to_drop_per_net={self.top_quantiles_to_drop_per_net}."
            )


# -- State and logged metrics -------------------------------------------------
@struct.dataclass(kw_only=True)
class TQCState(SoftActorCriticState):
    """TQC's state: a soft actor-critic's, nothing more."""


@struct.dataclass
class PolicyAuxiliaries:
    policy_loss: jax.Array
    log_pi: jax.Array
    q_mean: jax.Array


@struct.dataclass
class ValueAuxiliaries:
    critic_loss: jax.Array
    target_q: jax.Array  # the kept target quantiles' mean
    log_probs: jax.Array
    # The kept target quantiles' spread, max - min per row: the return
    # distribution's width the critics learn.
    target_spread: jax.Array


@struct.dataclass
class AuxiliaryLogs:
    temperature: TemperatureAuxiliaries
    policy: PolicyAuxiliaries
    value: ValueAuxiliaries
    extensions: dict  # the extensions' training metrics

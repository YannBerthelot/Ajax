"""What RVI-SAC needs beside its algorithm: the families it belongs to, what
it declares to the framework and the extensions, how its settings reach the
networks and optimisers, and its state and metrics.

RVISAC.py holds the algorithm and its hyperparameters;
docs/algorithms/rvisac.md gives each default's source.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import jax
from flax import struct

from ajax.agents.families import (
    RecurrentReplayAgent,
)
from ajax.agents.reset_cost import ORTHOGONAL_THIRD, ResetCostState
from ajax.agents.soft_actor_critic import (
    SOFT_ACTOR_CRITIC_CAPABILITIES,
    SoftActorCriticWiring,
    every_layer_from,
)
from ajax.agents.temperature import SoftActorCriticState, TemperatureAuxiliaries


@dataclass(kw_only=True, eq=False, repr=False)
class RVISACWiring(SoftActorCriticWiring):
    """RVI-SAC's base: the families it belongs to and its declarations."""

    #: The replay family's phases, and its critics' loss in place of their
    #: mean squared error (critic_objective).
    supported_extension_phases = RecurrentReplayAgent.supported_extension_phases.union(
        {"critic_objective"}
    )

    # -- Declarations: what the framework and the extensions read ------------
    name = "RVISAC"
    capabilities = SOFT_ACTOR_CRITIC_CAPABILITIES.union(
        {"continuing_target", "replay", "target_critic", "warmup"}
    )

    # -- How the options reach the networks and optimisers -------------------
    def reference_initialisation(self: Any) -> dict[str, Any]:
        """The authors' initialisation: every layer orthogonal with gain
        sqrt(1/3) and a zero bias. Their actor draws the mean and the
        log-std from one output layer, one orthogonal matrix; here each head
        draws its own, the log-std head's bias at 0."""
        return every_layer_from(ORTHOGONAL_THIRD, 0.0)

    def network_settings(self: Any) -> dict[str, Any]:
        # The authors evaluate at the mean of tanh at mu +- sigma, not at
        # tanh(mu); their log-prob is torch's exact TanhTransform, Ajax's
        # default.
        return {"squash_sigma_point_mean": True}


# -- State and logged metrics -------------------------------------------------
@struct.dataclass(kw_only=True)
class RVISACState(SoftActorCriticState):
    """RVI-SAC's state: a soft actor-critic's plus the offset xi and the reset
    cost's (None without one)."""

    offset: jax.Array
    reset_cost: Optional[ResetCostState]


@struct.dataclass
class PolicyAuxiliaries:
    policy_loss: jax.Array
    log_pi: jax.Array
    q_min: jax.Array


@struct.dataclass
class ValueAuxiliaries:
    critic_loss: jax.Array  # summed over the critics, as the authors'
    q_pred_min: jax.Array
    var_preds: jax.Array  # inter-critic variance
    residual_mean: jax.Array  # Q - target, signed
    residual_var: jax.Array  # each critic's over the batch, averaged
    grad_norm: jax.Array
    target_q: jax.Array
    offset: jax.Array  # xi, the reward rate the critics are centred on
    reset_rate: jax.Array  # xi_reset, the termination rate the reset critic reads
    reset_cost: jax.Array  # c
    reset_critic_loss: jax.Array


@struct.dataclass
class AuxiliaryLogs:
    temperature: TemperatureAuxiliaries
    policy: PolicyAuxiliaries
    value: ValueAuxiliaries
    extensions: dict  # the extensions' training metrics

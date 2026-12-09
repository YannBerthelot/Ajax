"""What RVI-SAC needs beside its algorithm: the families it belongs to, what
it declares to the framework and the extensions, how its settings reach the
networks and optimisers, and its state and metrics.

RVISAC.py holds the algorithm and its hyperparameters;
docs/algorithms/rvisac.md gives each default's source.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar, Optional

import jax
from flax import struct

from ajax.agents.families import (
    EncoderSharing,
    EntropyTemperature,
    ExpertGuided,
    GradientClipping,
    ObservationNormalization,
    PolicyUpdateStart,
    RecurrentReplayAgent,
    RewardNormalization,
)
from ajax.agents.recurrent import ni_initialisation
from ajax.agents.reset_cost import ORTHOGONAL_THIRD, ResetCostState
from ajax.agents.temperature import SoftActorCriticState, TemperatureAuxiliaries


@dataclass(kw_only=True, eq=False, repr=False)
class RVISACWiring(
    EntropyTemperature,
    PolicyUpdateStart,
    GradientClipping,
    ObservationNormalization,
    RewardNormalization,
    ExpertGuided,
    EncoderSharing,
    RecurrentReplayAgent,
):
    """RVI-SAC's base: the families it belongs to and its declarations."""

    # -- Declarations: what the framework and the extensions read ------------
    name = "RVISAC"
    #: The numbers a sweep may vary in one program (ActorCritic.sweepable),
    #: each checked against separate runs by tests/agents/test_sweep_every_agent.py.
    sweepable: ClassVar[frozenset[str]] = frozenset(
        {
            "actor_learning_rate",
            "critic_learning_rate",
            "reward_scale",
            "tau",
        }
    )
    capabilities = frozenset(
        {
            "actor",
            "continuing_target",
            "critic_ensemble",
            "entropy_temperature",
            "next_action_target",
            "obs_networks",
            "off_policy",
            "policy_density",
            "one_step_target",
            "q_critic",
            "replay",
            "target_critic",
            "reward_learning",
            "warmup",
        }
    )
    stores_expert_actions = True
    supported_buffer_fields = RecurrentReplayAgent.supported_buffer_fields.union(
        {"raw_next_obs"}
    )

    # -- How the options reach the networks and optimisers -------------------
    def actor_critic_args(self: Any) -> dict[str, Any]:
        """The authors' initialisation: every layer orthogonal with gain
        sqrt(1/3) and a zero bias. Their actor draws the mean and the
        log-std from one output layer, one orthogonal matrix; here each head
        draws its own. Recurrent RVI-SAC (memory set) starts as Ni et al.'s
        recurrent SAC, as the other recurrent off-policy agents do."""
        args: dict[str, Any] = {"squash": True}
        if self.memory is not None:
            args.update(ni_initialisation())
            return args
        init = ("encoder_kernel_init", "mean_kernel_init", "log_std_kernel_init")
        args.update(dict.fromkeys((*init, "value_kernel_init"), ORTHOGONAL_THIRD))
        args.update({"log_std_init": 0.0})  # the log-std head's zero bias
        return args

    def optimizer_settings(self: Any) -> dict[str, Any]:
        return {"eps": self.adam_eps}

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

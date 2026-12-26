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
from ajax.agents.temperature import SoftActorCriticState, TemperatureAuxiliaries
from ajax.buffers.utils import BEHAVIOUR_FIELDS
from ajax.networks.utils import TORCH_LINEAR


@dataclass(kw_only=True, eq=False, repr=False)
class ASACWiring(
    EntropyTemperature,
    PolicyUpdateStart,
    GradientClipping,
    ObservationNormalization,
    RewardNormalization,
    ExpertGuided,
    EncoderSharing,
    RecurrentReplayAgent,
):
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
    capabilities = frozenset(
        {
            "actor",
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
    ).union(BEHAVIOUR_FIELDS)

    def sweepable_fields(self: Any) -> frozenset[str]:
        # A learnt temperature steps towards the target entropy, as SAC's does.
        fields = super().sweepable_fields()
        if self.fixed_alpha:
            return fields
        return fields.union({"target_entropy_per_dim"})

    # -- How the options reach the networks and optimisers -------------------
    def actor_critic_args(self: Any) -> dict[str, Any]:
        """The reference's initialisation: its actor is stable-baselines3's
        SAC actor and its critics plain torch layers, all at torch's default
        initialisation, biases included. Recurrent ASAC (memory set) starts
        as Ni et al.'s recurrent SAC."""
        args: dict[str, Any] = {"squash": True}
        if self.memory is not None:
            args.update(ni_initialisation())
            return args
        init = ("encoder_kernel_init", "mean_kernel_init", "log_std_kernel_init")
        args.update(dict.fromkeys((*init, "value_kernel_init"), TORCH_LINEAR))
        args.update({"log_std_init": None})
        return args

    def optimizer_settings(self: Any) -> dict[str, Any]:
        # torch's Adam eps, which the reference keeps, as does recurrent
        # SAC's reference.
        return {"eps": self.adam_eps}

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


@struct.dataclass
class PolicyAuxiliaries:
    policy_loss: jax.Array
    log_pi: jax.Array
    q_min: jax.Array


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

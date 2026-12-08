"""What CrossQ needs beside its algorithm: the families it belongs to, what
it declares to the framework and the extensions, how its settings reach the
networks and optimisers, and its state and metrics.

CrossQ.py holds the algorithm and its hyperparameters;
docs/algorithms/crossq.md gives each default's source.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, ClassVar

import jax
from flax import struct

from ajax.agents.critics import CoreCriticAux
from ajax.agents.families import (
    EntropyTemperature,
    ExpertGuided,
    GradientClipping,
    ObservationNormalization,
    PolicyUpdateStart,
    ReplayAgent,
    RewardNormalization,
)
from ajax.agents.temperature import SoftActorCriticState, TemperatureAuxiliaries

#: The authors' layers are flax's defaults: lecun-normal kernels, zero biases.
LECUN = "lecun_normal"


@dataclass(kw_only=True, eq=False, repr=False)
class CrossQWiring(
    EntropyTemperature,
    PolicyUpdateStart,
    GradientClipping,
    ObservationNormalization,
    RewardNormalization,
    ExpertGuided,
    ReplayAgent,
):
    """CrossQ's base: the families it belongs to and its declarations."""

    #: The replay family's phases, and its critics' loss in place of their
    #: mean squared error (critic_objective).
    supported_extension_phases = ReplayAgent.supported_extension_phases.union(
        {"critic_objective"}
    )

    # -- Declarations: what the framework and the extensions read ------------
    name = "CrossQ"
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

    def keeps_actor_metrics(self: Any) -> bool:
        """The policy delay skips the actor on some updates."""
        return True

    # -- How the options reach the networks and optimisers -------------------
    def actor_critic_args(self: Any) -> dict[str, Any]:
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

    def optimizer_settings(self: Any) -> dict[str, Any]:
        # The authors' optax.adam: its default eps, their beta1.
        return {"eps": self.adam_eps, "beta_1": self.adam_beta_1}


def make_batch_renorm_mlp(width: int) -> tuple[str, ...]:
    """The authors' MLP: Batch Renorm on the input and after each of two
    ReLU layers of width units."""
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

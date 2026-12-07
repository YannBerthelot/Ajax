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
from ajax.networks.utils import TORCH_LINEAR


@dataclass(kw_only=True, eq=False, repr=False)
class TQCWiring(
    EntropyTemperature,
    PolicyUpdateStart,
    GradientClipping,
    ObservationNormalization,
    RewardNormalization,
    ExpertGuided,
    EncoderSharing,
    RecurrentReplayAgent,
):
    """TQC's base: the families it belongs to and its declarations."""

    # -- Declarations: what the framework and the extensions read ------------
    name = "TQC"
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
    #: Declared by its family, refused here (ActorCritic.unsweepable).
    unsweepable: ClassVar[Mapping[str, str]] = MappingProxyType(
        {"torch_linear_init": "its layers start as torch's nn.Linear already."}
    )
    # No warmup: TQC acts with its policy from its first step, as its
    # authors' code does (DeclaredAgent.uniform_steps), so no warm-up chooser.
    capabilities = frozenset(
        {
            "actor",
            "critic_ensemble",
            "discounted",
            "entropy_temperature",
            "next_action_target",
            "distributional_critic",
            "obs_networks",
            "off_policy",
            "policy_density",
            "one_step_target",
            "q_critic",
            "replay",
            "target_critic",
            "reward_learning",
        }
    )
    supported_extension_phases = (
        RecurrentReplayAgent.supported_extension_phases.difference(
            {"choose_warmup_action"}
        )
    )
    extension_context = RecurrentReplayAgent.extension_context.union(BELLMAN_CONTEXT)
    stores_expert_actions = True
    supported_buffer_fields = RecurrentReplayAgent.supported_buffer_fields.union(
        {"raw_next_obs", "return_to_go"}
    )

    # -- How the options reach the networks and optimisers -------------------
    def actor_critic_args(self: Any) -> dict[str, Any]:
        """The authors' layers are torch's at its default initialisation,
        biases included. Recurrent TQC (memory set) starts as Ni et al.'s
        recurrent SAC, as the other recurrent off-policy agents do."""
        args: dict[str, Any] = {"squash": True}
        if self.memory is not None:
            args.update(ni_initialisation())
            return args
        init = ("encoder_kernel_init", "mean_kernel_init", "log_std_kernel_init")
        args.update(dict.fromkeys((*init, "value_kernel_init"), TORCH_LINEAR))
        args.update({"log_std_init": None})
        return args

    def optimizer_settings(self: Any) -> dict[str, Any]:
        return {"eps": self.adam_eps}  # torch's Adam, as the authors'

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

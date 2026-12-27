"""What the soft actor-critics (SAC and its descendants: ASAC, AVG, CrossQ,
REDQ, RVI-SAC, TQC) share beside their equations and their temperature
(ajax.agents.temperature): the capabilities each declares, the networks
each starts from, the replay agents' families, and the actor's and the
update's logs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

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
from ajax.agents.temperature import TemperatureAuxiliaries
from ajax.buffers.utils import BEHAVIOUR_FIELDS

#: What every soft actor-critic declares; each adds its own (replay, target
#: critics, a discount, a warm-up).
SOFT_ACTOR_CRITIC_CAPABILITIES = frozenset(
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
        "reward_learning",
    }
)


def make_soft_networks(context: Any, key: jax.Array, num_critics: int) -> tuple:
    """A squashed Gaussian actor and num_critics Q critics, drawn from key
    (each agent splits or derives it as its own key scheme does)."""
    return context.make_actor_critic(
        key,
        continuous=True,
        action_value=True,
        squash=True,
        num_critics=num_critics,
    )


def every_layer_from(kernel_init: str, log_std_init: Optional[float]) -> dict[str, Any]:
    """The initialisation of a reference starting every layer alike: each
    kernel, the encoder's, the critics' and both of the actor's heads, from
    kernel_init, the log-std head's bias at log_std_init (None: the
    initialiser's own, as torch's nn.Linear draws it)."""
    args: dict[str, Any] = dict.fromkeys(
        (
            "encoder_kernel_init",
            "value_kernel_init",
            "mean_kernel_init",
            "log_std_kernel_init",
        ),
        kernel_init,
    )
    args["log_std_init"] = log_std_init
    return args


@dataclass(kw_only=True, eq=False, repr=False)
class SoftActorCriticWiring(
    EntropyTemperature,
    PolicyUpdateStart,
    GradientClipping,
    ObservationNormalization,
    RewardNormalization,
    ExpertGuided,
    EncoderSharing,
    RecurrentReplayAgent,
):
    """The families of a soft actor-critic learning from a replay, with or
    without memory (SAC, ASAC, REDQ, RVI-SAC, TQC), and what they declare
    alike."""

    stores_expert_actions = True
    supported_buffer_fields = RecurrentReplayAgent.supported_buffer_fields.union(
        {"raw_next_obs"}
    ).union(BEHAVIOUR_FIELDS)

    def actor_critic_args(self: Any) -> dict[str, Any]:
        """Squashed actions; with memory, the initialisation of Ni et al.'s
        recurrent SAC, which every recurrent soft actor-critic starts from,
        else the agent's reference's (reference_initialisation)."""
        args: dict[str, Any] = {"squash": True}
        if self.memory is not None:
            args.update(ni_initialisation())
            return args
        args.update(self.reference_initialisation())
        return args

    def reference_initialisation(self: Any) -> dict[str, Any]:
        """The feedforward networks' initialisers, the agent's reference's."""
        raise NotImplementedError

    def optimizer_settings(self: Any) -> dict[str, Any]:
        # Each reference keeps its framework's default Adam eps, 1e-8
        # (softlearning's TensorFlow, the others' torch), as do the recurrent
        # agents' reference, Ni et al.'s.
        return {"eps": self.adam_eps}


@struct.dataclass
class MinimumPolicyAuxiliaries:
    """The soft actor's logs, its critics read by their minimum."""

    policy_loss: jax.Array
    log_pi: jax.Array
    q_min: jax.Array


@struct.dataclass
class MeanPolicyAuxiliaries:
    """The soft actor's logs, its critics read by their mean (REDQ's and
    TQC's actors)."""

    policy_loss: jax.Array
    log_pi: jax.Array
    q_mean: jax.Array


@struct.dataclass
class SoftActorCriticLogs:
    """One update's logs: the temperature's, the actor's, the critics' (each
    agent's own) and the extensions' training metrics."""

    temperature: TemperatureAuxiliaries
    policy: Any
    value: Any
    extensions: dict

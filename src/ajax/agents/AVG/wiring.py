"""What AVG needs beside its algorithm: the families it belongs to, what it
declares to the framework and the extensions, how its settings reach the
networks and optimisers, and its state and metrics.

AVG.py holds the algorithm and its hyperparameters; docs/algorithms/avg.md
gives each default's source.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
from flax import struct

from ajax.agents import update_steps
from ajax.agents.families import (
    EncoderSharing,
    ExpertGuided,
    GradientClipping,
    IncrementalAgent,
    PolicyUpdateStart,
)
from ajax.agents.temperature import SoftActorCriticState, TemperatureAuxiliaries
from ajax.state import AlphaConfig
from ajax.types import Replaceable

#: The reference's initialisation: every Linear layer, the mean and log-std
#: heads included, starts orthogonal with gain 1 and a zero bias.
ORTHOGONAL = "orthogonal(1.0)"


@dataclass(kw_only=True, eq=False, repr=False)
class AVGWiring(
    PolicyUpdateStart, GradientClipping, ExpertGuided, EncoderSharing, IncrementalAgent
):
    """AVG's base: the families it belongs to and its declarations."""

    # -- Declarations: what the framework and the extensions read ------------
    name = "AVG"
    #: The numbers a sweep may vary in one program (ActorCritic.sweepable),
    #: each checked against separate runs by tests/agents/test_sweep_every_agent.py.
    sweepable: ClassVar[frozenset[str]] = frozenset(
        {
            "actor_learning_rate",
            "alpha_init",
            "critic_learning_rate",
            "gamma",
            "reward_scale",
        }
    )
    # No replay: AVG learns from each step as it comes. Its warm-up, before a
    # learning_starts above 0, acts uniformly or by the warm-up's chooser.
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
            "reward_learning",
            "warmup",
        }
    )
    phase_batch_keys = {  # noqa: RUF012
        "on_target": update_steps.TARGET_KEYS,
        "critic_loss": update_steps.CRITIC_LOSS_KEYS,
        "actor_loss": update_steps.ACTOR_STEP_KEYS.union(
            {"observations", "raw_observations", "a_expert", "critic_state"}
        ),
    }
    # The step's transition carries what a replay batch holds: the expert's
    # stored actions and, for a reader, the raw next observation.
    stores_expert_actions = True
    supported_buffer_fields = frozenset({"raw_next_obs"})

    # -- How the options reach the networks and optimisers -------------------
    def actor_critic_args(self) -> dict[str, Any]:
        """AVG always normalises its observations and squashes its actions,
        and starts every layer as its reference does."""
        args: dict[str, Any] = {
            "normalize_observations": True,
            "squash": True,
            "encoder_kernel_init": ORTHOGONAL,
            "value_kernel_init": ORTHOGONAL,
            "mean_kernel_init": ORTHOGONAL,
            "log_std_kernel_init": ORTHOGONAL,
            "log_std_init": 0.0,
        }
        return args

    def optimizer_settings(self: Any) -> dict[str, Any]:
        return {"beta_1": self.beta_1, "beta_2": self.beta_2, "eps": self.adam_eps}

    def network_settings(self) -> dict[str, Any]:
        # The reference's penultimate normalisation. Its MultivariateNormal
        # takes exp(log_std) as the covariance's diagonal, so the head is
        # read as a log-variance.
        return {"penultimate_normalization": True, "log_variance_head": True}

    @property
    def alpha_args(self: Any) -> AlphaConfig:
        """AVG keeps its entropy coefficient at alpha_init, as its reference
        code does: the temperature's optimizer never steps."""
        return AlphaConfig(learning_rate=0.0, alpha_init=self.alpha_init)


# -- State and logged metrics -------------------------------------------------
@struct.dataclass
class RunningMoments(Replaceable):
    """The latest value of one scalar stream (AVG's reward, discount or
    squared return) and its running count, mean and mean_2; not the
    observation normaliser's ajax.types.NormalizationInfo."""

    value: jax.Array
    count: jax.Array
    mean: jax.Array
    mean_2: jax.Array


@struct.dataclass(kw_only=True)
class AVGState(SoftActorCriticState):
    """AVG's state: a soft actor-critic's plus the TD-error scale statistics."""

    reward: RunningMoments
    gamma: RunningMoments
    G_return: RunningMoments
    scaling_coef: jnp.ndarray


@struct.dataclass
class PolicyAuxiliaries:
    policy_loss: jax.Array
    log_pi: jax.Array
    q_min: jax.Array


@struct.dataclass
class ValueAuxiliaries:
    critic_loss: jax.Array
    q_pred: jax.Array
    target_q: jax.Array
    log_probs: jax.Array
    scaling_coef: jax.Array


@struct.dataclass
class AuxiliaryLogs:
    temperature: TemperatureAuxiliaries
    policy: PolicyAuxiliaries
    value: ValueAuxiliaries
    extensions: dict  # the extensions' training metrics

"""What PPO needs beside its algorithm: the options it shares with other
agents, what it declares to the framework and the extensions, how its
settings reach the networks and optimisers, and its state and metrics.

PPO.py holds the algorithm and its hyperparameters; docs/algorithms/ppo.md
gives each default's source.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, ClassVar, Optional, Union

import jax
import jax.numpy as jnp
from flax import struct
from flax.core import FrozenDict

from ajax.agents.families import (
    EncoderSharing,
    ExpertGuided,
    ImageObservations,
    ObservationNormalization,
    OnPolicyAgent,
    RewardNormalization,
    TrainContext,
)
from ajax.agents.loop import LOOP_PHASES, POLICY_NOISE_PHASES
from ajax.agents.minibatch import check_minibatch_scheme
from ajax.buffers.utils import as_read
from ajax.extensions.base import ExtensionStack
from ajax.state import BaseAgentState, LoadedTrainState
from ajax.types import InitializationFunction

#: The hidden layers' initialiser of ppo2, CleanRL and PureJaxRL.
PPO_HIDDEN_INIT = "orthogonal(np.sqrt(2))"


@dataclass(kw_only=True, eq=False, repr=False)
class PPOWiring(
    ObservationNormalization,
    RewardNormalization,
    ExpertGuided,
    ImageObservations,
    EncoderSharing,
    OnPolicyAgent,
):
    """PPO's base: the families it belongs to, the generic options it
    exposes at their usual defaults, and its declarations."""

    actor_bias_init: Optional[Union[str, InitializationFunction]] = None
    critic_bias_init: Optional[Union[str, InitializationFunction]] = None
    mean_kernel_init: Optional[Union[str, InitializationFunction]] = None
    encoder_layer_norm: bool = False
    #: brax's num_resets_per_eval: every env reset with a fresh key this
    #: many times per evaluation; 0, only the episodes' own resets.
    #: Playground envs already start every episode from a fresh state unless
    #: built with fresh_reset=False.
    num_resets_per_eval: int = 0
    #: brax's num_evals, read only to space the forced resets above: the run
    #: is cut into num_evals - 1 equal parts, as brax cuts training between
    #: its evaluations, and each part gets num_resets_per_eval resets. The
    #: field does not set how many evaluations run (LoggingConfig's
    #: log_frequency does), and it has no effect while num_resets_per_eval
    #: is 0.
    num_evals: int = 1

    # -- Declarations: what the framework and the extensions read ------------
    name = "PPO"
    action_space = "any"
    supports_memory = True
    #: The rollout keeps 0/1 images as bool; the minibatch loop reads them
    #: back in float32.
    reads_compact_observations = True
    #: Beside its numbers, what a sweep may vary in one program
    #: (ActorCritic.train's sweep): its on/off settings as 0 and 1, and the
    #: clip, whose "none" is +inf. They are implementation details
    #: (Andrychowicz et al., 2021), as observation_clip is.
    sweepable: ClassVar[frozenset[str]] = frozenset(
        {"clip_value_loss", "max_grad_norm", "normalize_advantage"}
    )
    unsweepable: ClassVar[Mapping[str, str]] = MappingProxyType(
        {
            "log_std_init": (
                "construction builds it into the networks' settings, which no"
                " member rebuilds yet."
            )
        }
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
    supported_extension_phases = LOOP_PHASES.union(
        POLICY_NOISE_PHASES,
        {
            "reward",
            "on_target",
            "critic_loss",
            "critic_objective",
            "actor_loss",
            "transform_action",
            "actuate",
        },
    )
    # Unannotated, as the whole contract, so the dataclass makes it no field.
    phase_batch_keys = {  # noqa: RUF012
        "reward": frozenset({"observations", "raw_observations", "actions"}),
        "on_target": frozenset({"terminated", "truncated", "gae", "values"}),
        "critic_loss": frozenset({"critic_params", "critic_state"}),
        "actor_loss": frozenset(
            {"actor_state", "observations", "raw_observations", "pi_mean"}
        ),
    }

    # -- How the options reach the networks and optimisers -------------------
    # These methods read PPO's own fields (memory, unroll_length, ...).
    def actor_critic_args(self: Any) -> dict[str, Any]:
        if self.encoder_kernel_init is None:
            return {"encoder_kernel_init": PPO_HIDDEN_INIT}
        return {}

    def reference_share_encoder(self: Any) -> bool:
        """share_encoder=None: shared with images only, as ppo2 does on
        Atari. With memory ppo2 shares too, but a shared memory fails Ajax's
        memory probe, so recurrent PPO keeps them apart."""
        return self.cnn_image_shape is not None

    def clips_value_loss(self: Any) -> Any:
        """clip_value_loss, where None clips except with unroll_length
        (brax's PPO does not clip); a sweep member's 0 or 1 as it is."""
        if self.clip_value_loss is None:
            return self.unroll_length is None
        return self.clip_value_loss

    def sweepable_fields(self: Any) -> frozenset[str]:
        # With unroll_length the minibatches carry no values from the
        # collection to clip around (check).
        fields: frozenset[str] = super().sweepable_fields()
        if self.unroll_length is None:
            return fields
        return fields.difference({"clip_value_loss"})

    def network_settings(self: Any) -> dict[str, Any]:
        """With memory, the reference's head: each network reads the memory
        through a 128-unit ReLU layer of its own. head_architecture and
        head_kernel_init, when given, take precedence."""
        if self.memory is None:
            return {}
        return {
            "head_architecture": ("128", "relu"),
            "head_kernel_init": "orthogonal(2)",
        }

    def optimizer_settings(self: Any) -> dict[str, Any]:
        # TensorFlow 1's Adam as ppo2; optax's with memory or unroll_length,
        # as PureJaxRL and brax. The update clips both networks' gradients
        # together, so neither optimiser clips on its own.
        tf1 = self.memory is None and self.unroll_length is None
        rule = "tf1_adam" if tf1 else "adam"
        return {"eps": self.adam_eps, "max_grad_norm": None, "optimizer": rule}

    # -- Refusing what cannot run --------------------------------------------
    def check(self: Any) -> None:
        if self.clip_value_loss and self.unroll_length is not None:
            raise ValueError(
                "clip_value_loss clips each value around the one the rollout was"
                " collected with; with unroll_length (brax's PPO, which does not clip"
                " it) the minibatches carry no such values."
            )

    def setup(self: Any) -> None:
        # Checked here, not in check(): n_envs and the memory are known once built.
        check_minibatch_scheme(
            self, self.env_args.n_envs, self.network_args.memory is not None
        )


# -- The extensions' terms, in the shape PPO's update and losses call them --
def adjust_value_targets_by_extensions(
    agent_state: Any,
    steps: dict,
    gae: jax.Array,
    values: jax.Array,
    next_values: jax.Array,
    value_targets: jax.Array,
    gamma: float,
    key: jax.Array,
    context: TrainContext,
) -> tuple[jax.Array, dict, tuple]:
    """value_targets as the extensions' on_target phase adjusts them, their
    metrics and their states. They read more of the steps than GAE does."""
    target_batch = {
        "observations": as_read(steps["obs"]),
        "next_observations": as_read(steps["next_obs"]),
        "rewards": steps["rewards"],
        "terminated": steps["terminated"],
        "truncated": steps["truncated"],
        "gae": gae,
        "values": values,
        "next_values": next_values,
        "gamma": gamma,
    }
    value_targets, metrics, extension_states = context.extensions.adjust_value_targets(
        agent_state,
        target_batch,
        value_targets,
        agent_state.collector_state.timestep,
        key,
        context.total_timesteps,
    )
    return value_targets, metrics, extension_states


def make_extensions_critic_loss(
    extensions: ExtensionStack,
    agent_state: Any,
    key: jax.Array,
    total_timesteps: int,
    critic_params: FrozenDict,
    critic_state: LoadedTrainState,
) -> Optional[Callable]:
    """compute_value_loss's compute_extensions_loss: (observations,
    value_targets) -> (term, metrics), the extensions' additive critic-loss
    term for the critic at critic_params; None without extensions."""
    if not extensions:
        return None

    def compute_extensions_critic_loss(observations, value_targets):
        critic_batch = {
            "observations": observations,
            "targets": value_targets,
            "critic_params": critic_params,
            "critic_state": critic_state,
        }
        return extensions.compute_extensions_critic_loss(
            agent_state,
            critic_batch,
            agent_state.collector_state.timestep,
            key,
            total_timesteps,
        )

    return compute_extensions_critic_loss


def make_extensions_actor_loss(
    extensions: ExtensionStack,
    agent_state: Any,
    key: jax.Array,
    total_timesteps: int,
    actor_params: FrozenDict,
    actor_state: LoadedTrainState,
    raw_observations: Optional[jax.Array] = None,
) -> Optional[Callable]:
    """compute_policy_loss's compute_extensions_loss: (observations,
    pi_mean) -> (term, metrics), the extensions' additive actor-loss term for
    the actor at actor_params; None without extensions."""
    if not extensions:
        return None

    def compute_extensions_actor_loss(observations, pi_mean):
        actor_batch = {
            "observations": observations,
            "raw_observations": raw_observations,
            "pi_mean": pi_mean,
            "actor_params": actor_params,
            "actor_state": actor_state,
        }
        return extensions.compute_extensions_actor_loss(
            agent_state,
            actor_batch,
            agent_state.collector_state.timestep,
            key,
            total_timesteps,
        )

    return compute_extensions_actor_loss


# -- State and logged metrics -------------------------------------------------
@struct.dataclass
class PPOState(BaseAgentState):
    """PPO's state: the base state's fields."""

    #: Both networks' gradients are clipped together; a checkpoint from when
    #: each clipped its own still restores (ajax.checkpoint).
    joint_gradient_clip: ClassVar[bool] = True


@struct.dataclass
class PolicyAuxiliaries:
    policy_loss: jax.Array
    log_probs: jax.Array
    old_log_probs: jax.Array
    clip_fraction: jax.Array
    entropy: jax.Array
    approx_kl: jax.Array
    policy_std: jax.Array
    # The loss builds these metrics before the gradient exists; the update
    # fills it in after the step.
    grad_norm: jax.Array | float = jnp.nan


@struct.dataclass
class ValueAuxiliaries:
    critic_loss: jax.Array
    predictions: jax.Array
    targets: jax.Array
    explained_variance: jax.Array
    residual_mean: jax.Array  # V - target, signed, before any clip
    residual_var: jax.Array
    grad_norm: jax.Array | float = jnp.nan  # filled in after the step, as the policy's


@struct.dataclass
class AuxiliaryLogs:
    policy: PolicyAuxiliaries
    value: ValueAuxiliaries
    extensions: dict  # the extensions' training metrics

"""What SAC needs beside its algorithm: the families it belongs to, what it
declares to the framework and the extensions, how its settings reach the
replay, networks and optimisers, and its state and metrics.

SAC.py holds the algorithm and its hyperparameters; docs/algorithms/sac.md
gives each default's source.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar, Optional

import jax
import jax.numpy as jnp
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
from ajax.buffers.utils import get_buffer
from ajax.state import LoadedTrainState
from ajax.types import BufferType

#: The reference's initialiser of every kernel, Glorot-uniform.
GLOROT = "xavier_uniform"


@dataclass(kw_only=True, eq=False, repr=False)
class SACWiring(
    EntropyTemperature,
    PolicyUpdateStart,
    GradientClipping,
    ObservationNormalization,
    RewardNormalization,
    ExpertGuided,
    EncoderSharing,
    RecurrentReplayAgent,
):
    """SAC's base: the families it belongs to and its declarations."""

    #: The replay family's phases, and its critics' loss in place of their
    #: mean squared error (critic_objective).
    supported_extension_phases = RecurrentReplayAgent.supported_extension_phases.union(
        {"critic_objective"}
    )

    # -- Declarations: what the framework and the extensions read ------------
    name = "SAC"
    #: The numbers a sweep may vary in one program (ActorCritic.train's sweep).
    sweepable: ClassVar[frozenset[str]] = frozenset(
        {
            "actor_learning_rate",
            "critic_learning_rate",
            "gamma",
            "tau",
            "reward_scale",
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
            "target_critic",
            "reward_learning",
            "warmup",
        }
    )
    # MCPretrain's and PhiRefresh's (the expert critic phi*, SACState's
    # fields), and BellmanPretrain's.
    extension_context = RecurrentReplayAgent.extension_context.union(
        BELLMAN_CONTEXT
    ).union({"critic_optimizer_args", "extensions", "network_args", "num_critics"})
    stores_expert_actions = True
    supported_buffer_fields = RecurrentReplayAgent.supported_buffer_fields.union(
        {"raw_next_obs", "return_to_go"}
    )

    def sweepable_fields(self: Any) -> frozenset[str]:
        # An n-step replay sums its rewards with the gamma it was built with.
        fields = super().sweepable_fields()
        if self.n_step > 1:
            return fields.difference({"gamma"})
        return fields

    def run_capabilities(self: Any) -> frozenset[str]:
        capabilities = super().run_capabilities()
        if self.n_step == 1:
            return capabilities
        return capabilities.difference({"one_step_target"})

    # -- The replay, and when the updates start -------------------------------
    def make_replay_buffer(self: Any) -> BufferType:
        if self.n_step == 1:
            return super().make_replay_buffer()
        batch_size = self.batch_size
        assert batch_size is not None  # resolved before the agent is built
        return get_buffer(
            self.buffer_size,
            batch_size,
            self.n_envs,
            n_step=self.n_step,
            gamma=self.gamma,
        )

    def replay_window(self: Any) -> Optional[int]:
        return self.n_step if self.n_step > 1 else super().replay_window()

    def update_start(self: Any) -> int:
        """learning_starts, or later: a window needs n_step rows per env."""
        return max(self.learning_starts, self.n_step * self.n_envs)

    def uniform_steps(self: Any) -> Optional[int]:
        """As the family's, whatever update_start waits for."""
        return self.learning_starts

    # -- How the options reach the networks and optimisers -------------------
    def actor_critic_args(self: Any) -> dict[str, Any]:
        """The reference's initialisation: Glorot-uniform kernels and zero
        biases in both networks. The reference draws the mean and the log-std
        from one output layer; here each head takes Glorot's bound for its
        own width. Recurrent SAC (memory set) starts as its reference, Ni et
        al.'s."""
        args: dict[str, Any] = {"squash": True}
        if self.memory is not None:
            args.update(ni_initialisation())
            return args
        args.update(
            {
                "encoder_kernel_init": GLOROT,
                "value_kernel_init": GLOROT,
                "mean_kernel_init": GLOROT,
                "log_std_kernel_init": GLOROT,
                "log_std_init": 0.0,
            }
        )
        return args

    def optimizer_settings(self: Any) -> dict[str, Any]:
        # Adam's eps is TensorFlow's default, as the reference keeps it;
        # recurrent SAC's reference keeps torch's, the same 1e-8.
        return {"eps": self.adam_eps}

    # -- Refusing what cannot run --------------------------------------------
    def check(self: Any) -> None:
        if self.n_step < 1:
            raise ValueError(f"SAC's n_step is at least 1, got {self.n_step}.")
        if self.n_step > 1 and self.memory is not None:
            raise ValueError(
                "SAC's n_step folds windows of feedforward rows: a run with"
                " memory replays windows of its own, so it takes n_step=1."
            )


# -- State and logged metrics -------------------------------------------------
@struct.dataclass(kw_only=True)
class SACState(SoftActorCriticState):
    """SAC's state, with the frozen expert critic phi* its extensions fill."""

    expert_critic_params: Optional[Any] = None
    expert_v_min: Optional[Any] = None
    expert_v_max: Optional[Any] = None
    # Mutable phi* state for periodic self-consistent refresh (None when
    # refresh disabled).
    expert_critic_state: Optional[LoadedTrainState] = None


@struct.dataclass
class PolicyAuxiliaries:
    policy_loss: jax.Array  # alpha log pi - Q, before the extensions' terms
    log_pi: jax.Array  # entropy proxy; tracks target_entropy
    policy_std: jax.Array  # mean unsquashed std; lower = more deterministic
    q_min: jax.Array  # Q(s, pi(s)): what the policy optimises
    # Before clipping; the loss builds these metrics before the gradient
    # exists, update_actor fills it in.
    grad_norm: jax.Array | float = jnp.nan


@struct.dataclass
class ValueAuxiliaries:
    critic_loss: jax.Array
    q_pred_min: jax.Array  # min over ensemble
    var_preds: jax.Array  # inter-critic variance
    residual_mean: jax.Array  # Q - target, signed
    residual_var: jax.Array  # each critic's over the batch, averaged
    grad_norm: jax.Array  # before clipping


@struct.dataclass
class AuxiliaryLogs:
    temperature: TemperatureAuxiliaries
    policy: PolicyAuxiliaries
    value: ValueAuxiliaries
    extensions: dict  # the extensions' training metrics

"""What SAC needs beside its algorithm: the families it belongs to, what it
declares to the framework and the extensions, how its settings reach the
replay, networks and optimisers, and its state and metrics.

SAC.py holds the algorithm and its hyperparameters; docs/algorithms/sac.md
gives each default's source.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, ClassVar, Optional

import jax
import jax.numpy as jnp
from flax import struct

from ajax.agents.families import (
    BELLMAN_CONTEXT,
    RecurrentReplayAgent,
    refuse_counts_below,
)
from ajax.agents.soft_actor_critic import (
    SOFT_ACTOR_CRITIC_CAPABILITIES,
    SoftActorCriticLogs,
    SoftActorCriticWiring,
    every_layer_from,
    make_soft_networks,
)
from ajax.agents.temperature import SoftActorCriticState
from ajax.agents.update_steps import PRIORITY_BATCH_KEYS
from ajax.buffers.utils import get_buffer
from ajax.networks.ensembles import ENSEMBLE_TARGETS
from ajax.random_keys import derive_key
from ajax.state import LoadedTrainState, network_variables
from ajax.types import BufferType

#: The reference's initialiser of every kernel, Glorot-uniform.
GLOROT = "xavier_uniform"


@dataclass(kw_only=True, eq=False, repr=False)
class SACWiring(SoftActorCriticWiring):
    """SAC's base: the families it belongs to and its declarations."""

    #: The replay family's phases, its critics' loss in place of their mean
    #: squared error (critic_objective, critic_head), and a prioritised
    #: replay's.
    supported_extension_phases = RecurrentReplayAgent.supported_extension_phases.union(
        {"critic_objective", "critic_head"}, PRIORITY_BATCH_KEYS
    )
    phase_batch_keys = {  # noqa: RUF012
        **RecurrentReplayAgent.phase_batch_keys,
        **PRIORITY_BATCH_KEYS,
    }

    # -- Declarations: what the framework and the extensions read ------------
    name = "SAC"
    capabilities = SOFT_ACTOR_CRITIC_CAPABILITIES.union(
        {"discounted", "replay", "target_critic", "warmup"}
    )
    # MCPretrain's and PhiRefresh's (the expert critic phi*, SACState's
    # fields), BellmanPretrain's, and HeldMembers's (SAC's equations).
    extension_context = (
        RecurrentReplayAgent.extension_context.union(BELLMAN_CONTEXT)
        .union({"critic_optimizer_args", "extensions", "network_args", "num_critics"})
        .union({"soft_target_fn", "temperature_loss_fn"})
    )
    supported_buffer_fields = SoftActorCriticWiring.supported_buffer_fields.union(
        {"return_to_go"}
    )

    #: Declared by a base, refused here (ActorCritic.unsweepable).
    unsweepable: ClassVar[Mapping[str, str]] = MappingProxyType(
        {
            "critic_prior_scale": (
                "a Python branch reads it while the program is built (0 builds"
                " no prior)."
            ),
        }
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
    def build_networks(self: Any, key: jax.Array, context: Any) -> tuple:
        """A squashed Gaussian actor and num_critics Q critics, from key."""
        return make_soft_networks(context, key, self.num_critics)

    def with_critic_prior(
        self: Any, critic_state: LoadedTrainState, key: jax.Array, context: Any
    ) -> LoadedTrainState:
        """critic_state with its randomized prior (critic_prior_scale): the
        variables of critics built as critic_state's on key's critic_prior
        branch, which leaves every other draw of key as it was, each
        member's its own."""
        _, prior = self.build_networks(derive_key(key, "critic_prior"), context)
        return critic_state.replace(
            prior_variables=network_variables(prior, prior.params),
            prior_scale=self.critic_prior_scale,
        )

    def reference_initialisation(self: Any) -> dict[str, Any]:
        """The reference's initialisation: Glorot-uniform kernels and zero
        biases in both networks. The reference draws the mean and the log-std
        from one output layer; here each head takes Glorot's bound for its
        own width."""
        return every_layer_from(GLOROT, 0.0)

    # -- Refusing what cannot run --------------------------------------------
    def check(self: Any) -> None:
        refuse_counts_below("SAC", 1, num_critic_updates=self.num_critic_updates)
        if self.n_step < 1:
            raise ValueError(f"SAC's n_step is at least 1, got {self.n_step}.")
        if self.n_step > 1 and self.memory is not None:
            raise ValueError(
                "SAC's n_step folds windows of feedforward rows: a run with"
                " memory replays windows of its own, so it takes n_step=1."
            )
        if self.ensemble_target not in ENSEMBLE_TARGETS:
            raise ValueError(
                f"SAC's ensemble_target is one of {ENSEMBLE_TARGETS}, got"
                f" {self.ensemble_target!r}."
            )
        if self.critic_prior_scale < 0:
            raise ValueError(
                "SAC's critic_prior_scale is at least 0, got"
                f" {self.critic_prior_scale}."
            )
        if self.critic_prior_scale and self.memory is not None:
            raise ValueError(
                "SAC's critic prior (critic_prior_scale) is read by a"
                " feedforward critic only; this run has memory."
            )
        heads = [e.name for e in self.extensions if e.critic_head() is not None]
        if self.critic_prior_scale and heads:
            raise ValueError(
                f"SAC's critic prior (critic_prior_scale) adds to the critics'"
                f" values, and {heads} trains their logits: a prior added to"
                " the logits would not add to Q. Leave critic_prior_scale at 0."
            )
        if self.ensemble_target == "own":
            reading = [
                extension.name
                for extension in self.extensions
                if extension.implemented_phases().intersection(
                    {"on_target", "critic_loss", "critic_objective"}
                )
            ]
            if reading:
                raise ValueError(
                    f"{reading} read or replace one target per row, which"
                    " SAC's ensemble_target='own' gives each critic apart."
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
    # mean log pi(a|s): minus the entropy, which the temperature drives
    # towards -target_entropy
    log_pi: jax.Array
    policy_std: jax.Array  # mean unsquashed std; lower = more deterministic
    # the critics' reduced value at the actor's actions (min, or mean when
    # ensemble_target is not "min")
    q_min: jax.Array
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


AuxiliaryLogs = SoftActorCriticLogs

"""What DAgger needs beside its algorithm: the options it shares with other
agents, what it declares to the framework and the extensions, how its
settings reach the networks and optimisers, and its state and metrics.

DAgger.py holds the algorithm and its hyperparameters;
docs/algorithms/dagger.md gives each default's source.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
from flax import struct

from ajax.agents.families import (
    ExpertGuided,
    GradientClipping,
    ObservationNormalization,
    ReplayAgent,
)
from ajax.agents.loop import LOOP_PHASES
from ajax.agents.update_steps import ACTOR_STEP_KEYS
from ajax.state import BaseAgentState

#: The hidden layers' initialiser of the reference's policy, SB3's
#: ActorCriticPolicy with ortho_init: orthogonal with gain sqrt(2). Its
#: action head's gain, 0.01, is Actor's default, and its log-std parameter
#: starts at 0.
REFERENCE_HIDDEN_INIT = "orthogonal(np.sqrt(2))"


@dataclass(kw_only=True, eq=False, repr=False)
class DAggerWiring(
    GradientClipping, ObservationNormalization, ExpertGuided, ReplayAgent
):
    """DAgger's base: the families it belongs to, the replay loop's options
    it sets itself, and its declarations."""

    #: Not a keyword: the first update waits for a batch (setup).
    learning_starts: int = dataclasses.field(init=False)
    #: Not a keyword: an IterationFit fits once per iteration (setup).
    train_frequency: int = dataclasses.field(init=False)

    # -- Declarations: what the framework and the extensions read ------------
    name = "DAgger"
    action_space = "any"
    #: The numbers a sweep may vary in one program (ActorCritic.sweepable),
    #: each checked against separate runs by tests/agents/test_sweep_every_agent.py.
    sweepable: ClassVar[frozenset[str]] = frozenset(
        {
            "actor_learning_rate",
        }
    )
    #: Declared by its family, refused here (ActorCritic.unsweepable).
    unsweepable: ClassVar[Mapping[str, str]] = MappingProxyType(
        {
            "bootstrap_truncations": "DAgger fits the expert's actions: it never bootstraps."
        }
    )
    capabilities = frozenset({"actor", "obs_networks", "off_policy", "replay"})
    supported_extension_phases = LOOP_PHASES.union({"actor_loss"})
    # Unannotated, as the whole contract, so the dataclass makes it no field.
    phase_batch_keys = {  # noqa: RUF012
        "actor_loss": ACTOR_STEP_KEYS.union(
            {"observations", "raw_observations", "a_expert"}
        ),
    }
    # Its replay is not handed to pretraining: it stores the expert's next
    # action, which a transition dataset does not hold (PriorData).
    pretrain_context = frozenset({"env_args", "seed_index"})
    stores_expert_actions = True

    # -- How the options reach the networks and optimisers -------------------
    def actor_critic_args(self: Any) -> dict[str, Any]:
        # The critic built beside the actor is never stepped.
        arguments: dict[str, Any] = {
            "critic_learning_rate": self.actor_learning_rate,
            "critic_architecture": self.actor_architecture,
        }
        if self.fits_whole_replay():
            # SB3's ActorCriticPolicy, the reference's: its log-std is one
            # parameter per action dimension, starting at 0, never clipped.
            arguments.update(
                {
                    "encoder_kernel_init": REFERENCE_HIDDEN_INIT,
                    "log_std_state_independent": True,
                    "log_std_init": 0.0,
                    "log_std_bounds": None,
                }
            )
        return arguments

    def optimizer_settings(self) -> dict[str, Any]:
        return {"eps": self.adam_eps}  # torch's Adam, as the reference

    # -- Refusing what cannot run --------------------------------------------
    def check(self) -> None:
        if self.expert_policy is None:
            raise ValueError("DAgger imitates an expert: give it an expert_policy.")

    def setup(self: Any) -> None:
        # The replay's first batch, as the reference fits once it holds one.
        self.learning_starts = self.batch_size
        # An IterationFit's update runs on the step that ends an iteration.
        if self.fits_whole_replay():
            self.train_frequency = self.iteration_steps
        else:
            self.train_frequency = 1


# -- State and logged metrics -------------------------------------------------
@struct.dataclass(kw_only=True)
class DAggerState(BaseAgentState):
    """DAgger carries its actor and collector; its critic is unused."""


@struct.dataclass
class PolicyAuxiliaries:
    imitation_loss: jax.Array  # an IterationFit's: the mean over its steps
    grad_norm: jax.Array | float = jnp.nan  # before clipping


@struct.dataclass
class DAggerAuxiliaries:
    beta: jax.Array  # the iteration's beta_i
    expert_frac: float | jax.Array  # the share of envs the expert drove last step


@struct.dataclass
class AuxiliaryLogs:
    policy: PolicyAuxiliaries
    dagger: DAggerAuxiliaries
    extensions: dict  # the extensions' training metrics

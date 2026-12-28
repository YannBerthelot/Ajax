"""What FB needs beside its algorithm: the families it belongs to, what it
declares to the framework and the extensions, its checks, and its metrics.

FB.py holds the algorithm and its hyperparameters; docs/algorithms/fb.md
gives each default's source.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import jax
from flax import struct
from flax.training.train_state import TrainState

from ajax.agents.families import GradientClipping, ReplayAgent
from ajax.agents.loop import LOOP_PHASES
from ajax.agents.update_steps import REPLAY_ACTOR_KEYS
from ajax.networks.ensembles import ENSEMBLE_TARGETS
from ajax.state import BaseAgentState
from ajax.zero_shot import ReplayRewardTask, infer_task_from_measure


@dataclass(kw_only=True, eq=False, repr=False)
class FBWiring(GradientClipping, ReplayAgent):
    """FB's base: the families it belongs to and its declarations."""

    # -- Declarations: what the framework and the extensions read ------------
    name = "FB"
    capabilities = frozenset({"actor", "discounted", "off_policy", "replay"})
    trains_online = False
    # B(s') counts the state each step reached, a termination's too.
    keeps_terminal_obs = True
    # The measure loss is no critic's regression on a value target: the
    # extensions' actor terms and optimiser settings reach FB (the critic's
    # settings F's optimiser, not B's), their critic phases do not.
    supported_extension_phases = LOOP_PHASES.union({"actor_loss"})
    phase_batch_keys = {"actor_loss": REPLAY_ACTOR_KEYS}  # noqa: RUF012
    refuses_sweeps = "FB trains offline only, its fields fixed when built."

    # -- Refusing what cannot run --------------------------------------------
    def check(self: Any) -> None:
        if self.torch_linear_init or not self.bootstrap_truncations:
            raise ValueError(
                "FB builds its own networks and trains offline on its"
                " dataset's flags: torch_linear_init and bootstrap_truncations"
                " do not reach it."
            )
        if not 0.0 <= self.goal_ratio <= 1.0:
            raise ValueError(f"FB's goal_ratio is in [0, 1], got {self.goal_ratio}.")
        # Task inference and the sampled z live on the sphere, as TD-JEPA's.
        if self.backward_architecture[-1] != "sphere":
            raise ValueError(
                "FB's backward map B ends on the sphere: add 'sphere' last to"
                f" backward_architecture, got {self.backward_architecture}."
            )
        if self.n_forward < 1:
            raise ValueError(f"FB needs a forward map, got n_forward={self.n_forward}.")
        if self.ensemble_target not in ENSEMBLE_TARGETS:
            raise ValueError(
                f"FB's ensemble_target is one of {ENSEMBLE_TARGETS}, got"
                f" {self.ensemble_target!r}."
            )
        if self.forward_prior_scale < 0:
            raise ValueError(
                "FB's forward_prior_scale is at least 0, got"
                f" {self.forward_prior_scale}."
            )
        budget = self.conservative_budget
        if budget is not None and not math.isfinite(budget):
            raise ValueError(
                f"FB's conservative_budget is None or a finite number, got {budget}."
            )
        if not 0 <= self.actor_members <= self.n_forward:
            raise ValueError(
                "FB's actor_members is between 0 (every member) and n_forward"
                f" ({self.n_forward}), got {self.actor_members}."
            )

    # -- How the options reach the evaluation --------------------------------
    def evaluation_options(self: Any) -> dict[str, Any]:
        # The evaluation's task is the one whose rewards the replay holds.
        return {
            "command": ReplayRewardTask(
                self.buffer,
                self.backward,
                self.inference_samples,
                infer_task_from_measure,
            )
        }


# -- Logged metrics -----------------------------------------------------------
@struct.dataclass(kw_only=True)
class FBState(BaseAgentState):
    """FB's state under VC-FB's penalty (conservative_budget): the base one
    plus the penalty's Lagrange multiplier, params["log_alpha"]."""

    conservative_alpha: TrainState


@struct.dataclass
class MeasureAuxiliaries:
    fb_loss: jax.Array
    fb_diagonal: jax.Array
    fb_off_diagonal: jax.Array
    orthonormality: jax.Array
    backward_norm: jax.Array
    task_norm: jax.Array
    # VC-FB's penalty and its multiplier (conservative_budget); 0 without.
    conservative_penalty: jax.Array
    conservative_alpha: jax.Array


@struct.dataclass
class PolicyAuxiliaries:
    actor_loss: jax.Array
    value: jax.Array


@struct.dataclass
class AuxiliaryLogs:
    measure: MeasureAuxiliaries
    policy: PolicyAuxiliaries
    extensions: dict  # the extensions' training metrics

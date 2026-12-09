"""What TD-JEPA needs beside its algorithm: the families it belongs to,
what it declares to the framework and the extensions, how its networks and
optimisers are built, its checks, and its state and metrics.

TDJEPA.py holds the algorithm and its hyperparameters;
docs/algorithms/tdjepa.md gives each default's source.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, ClassVar, Optional

import jax
import jax.numpy as jnp
import optax
from flax import struct
from flax.core import FrozenDict
from flax.traverse_util import path_aware_map

from ajax.agents.families import GradientClipping, ReplayAgent
from ajax.agents.loop import LOOP_PHASES
from ajax.agents.TDJEPA.networks import EncoderAndPredictor
from ajax.networks.utils import get_adam_tx
from ajax.state import BaseAgentState, LoadedTrainState
from ajax.zero_shot import ReplayRewardTask


@dataclass(kw_only=True, eq=False, repr=False)
class TDJEPAWiring(GradientClipping, ReplayAgent):
    """TD-JEPA's base: the families it belongs to and its declarations."""

    # -- Declarations: what the framework and the extensions read ------------
    name = "TDJEPA"
    capabilities = frozenset({"actor", "discounted", "off_policy", "replay"})
    trains_online = False
    # psi-(s') is the predictor's target on every row, a termination's too.
    keeps_terminal_obs = True
    # Its losses are no critic's Bellman regression: the extensions' actor
    # terms reach it, the critic's do not. Its optimisers are its own.
    supported_extension_phases = LOOP_PHASES.union({"actor_loss"}).difference(
        {"optimizer_settings"}
    )
    sweepable: ClassVar[frozenset[str]] = frozenset()
    #: Declared by its bases, refused here (ActorCritic.unsweepable).
    unsweepable: ClassVar[Mapping[str, str]] = MappingProxyType(
        dict.fromkeys(
            ("max_grad_norm", "adam_eps", "bootstrap_truncations", "torch_linear_init"),
            "TD-JEPA trains offline only, its fields fixed when built.",
        )
    )

    # -- Refusing what cannot run --------------------------------------------
    def check(self: Any) -> None:
        if self.torch_linear_init or not self.bootstrap_truncations:
            raise ValueError(
                "TD-JEPA builds its own networks and trains offline on its"
                " dataset's flags: torch_linear_init and bootstrap_truncations"
                " do not reach it."
            )
        if not 0.0 <= self.goal_ratio <= 1.0:
            raise ValueError(
                f"TD-JEPA's goal_ratio is in [0, 1], got {self.goal_ratio}."
            )
        if self.n_predictors < 1:
            raise ValueError(
                f"TD-JEPA needs a predictor, got n_predictors={self.n_predictors}."
            )
        architectures = (self.phi_architecture, self.task_architecture())
        if any(a[-1] != "sphere" for a in architectures):
            raise ValueError(
                "TD-JEPA's encoders end on the sphere (the forward-backward"
                " networks'): end phi_architecture and psi_architecture with"
                f" 'sphere', got {architectures}."
            )

    # -- How the options reach the networks, optimisers and evaluation -------
    def evaluation_options(self: Any) -> dict[str, Any]:
        # The evaluation's task is the one whose rewards the replay holds.
        return {
            "command": ReplayRewardTask(
                self.buffer, self.task_features, self.inference_samples
            )
        }

    def task_architecture(self: Any) -> tuple[str, ...]:
        """psi's layers: phi's in the symmetric variant."""
        return (
            self.phi_architecture
            if self.psi_architecture is None
            else self.psi_architecture
        )

    def make_encoder_and_predictor(
        self: Any,
        key: jax.Array,
        inputs: tuple[jax.Array, ...],
        encoder_architecture: tuple[str, ...],
        prediction_dim: int,
        encoder_learning_rate: float,
    ) -> LoadedTrainState:
        """An encoder and its ensemble of predictors, each part on its own
        Adam (the reference's optimisers), with an EMA target."""
        network = EncoderAndPredictor(
            encoder_architecture,
            self.embedding_architecture,
            self.predictor_architecture,
            prediction_dim,
            self.n_predictors,
        )
        params: FrozenDict[str, Any] = FrozenDict(network.init(key, *inputs))
        rates = {
            "encoder": encoder_learning_rate,
            "predictor": self.predictor_learning_rate,
        }
        tx = optax.multi_transform(
            {
                part: get_adam_tx(rate, self.max_grad_norm, eps=self.adam_eps)
                for part, rate in rates.items()
            },
            FrozenDict(path_aware_map(lambda path, _: path[1], params)),
        )
        return LoadedTrainState.create(
            params=params, tx=tx, apply_fn=network.apply, target_params=params
        )

    def task_features(
        self, agent_state: TDJEPAState, observations: jax.Array
    ) -> jax.Array:
        """psi(s), the task encoder a reward is regressed on."""
        state = task_encoder_state(agent_state)
        return state.apply_fn(state.params, observations, method="encode")


def task_encoder_state(agent_state: TDJEPAState) -> LoadedTrainState:
    """psi's train state: phi's in the symmetric variant."""
    task_state = agent_state.task_state
    return agent_state.critic_state if task_state is None else task_state


# -- State and logged metrics -------------------------------------------------
@struct.dataclass(kw_only=True)
class TDJEPAState(BaseAgentState):
    """critic_state is phi with T_phi, task_state psi with T_psi (None in
    the symmetric variant), task_covariance psi's running second moment."""

    task_state: Optional[LoadedTrainState] = None
    task_covariance: jax.Array = struct.field(default_factory=lambda: jnp.eye(1))


@struct.dataclass
class RepresentationAuxiliaries:
    phi_loss: jax.Array
    psi_loss: jax.Array
    phi_orthonormality: jax.Array
    psi_orthonormality: jax.Array
    phi_norm: jax.Array
    task_norm: jax.Array


@struct.dataclass
class PolicyAuxiliaries:
    actor_loss: jax.Array
    value: jax.Array


@struct.dataclass
class AuxiliaryLogs:
    representation: RepresentationAuxiliaries
    policy: PolicyAuxiliaries
    extensions: dict  # the extensions' training metrics

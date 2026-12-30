"""What TD-JEPA needs beside its algorithm: the families it belongs to,
what it declares to the framework and the extensions, how its networks and
optimisers are built, its checks, and its state and metrics.

TDJEPA.py holds the algorithm and its hyperparameters;
docs/algorithms/tdjepa.md gives each default's source.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Optional

import jax
import jax.numpy as jnp
import optax
from flax import struct
from flax.core import FrozenDict
from flax.traverse_util import path_aware_map

from ajax.agents.families import GradientClipping, ReplayAgent
from ajax.agents.loop import LOOP_PHASES
from ajax.agents.TDJEPA.networks import EncoderAndPredictor
from ajax.agents.update_steps import REPLAY_ACTOR_KEYS
from ajax.networks.utils import get_adam_tx
from ajax.state import BaseAgentState, LoadedTrainState
from ajax.zero_shot import ReplayRewardTask, infer_task_from_rewards

#: The keys of the on_target batch TD-JEPA hands its extensions, once per
#: predictor and update (TDJEPA.step_predictor): those every agent passes
#: (rewards None: no target reads one), the batch's actions, dones (where
#: the bootstrap is cut, its terminations) and terminated, its task vectors
#: (tasks) and a' (next_actions), the other encoder's next target latent
#: (target_latents) and the predictor's bootstrap before the discount
#: (next_values), and readers of the predictor at the step's parameters:
#: member_predictions() (members, batch, width) and member_features()
#: (members, batch, hidden), what each member's output layer reads.
#: predictor names it: "phi" (T_phi, on critic_state) or "psi" (T_psi, on
#: task_state).
PREDICTOR_TARGET_KEYS = frozenset(
    {
        "observations",
        "next_observations",
        "rewards",
        "gamma",
        "actions",
        "dones",
        "terminated",
        "tasks",
        "next_actions",
        "target_latents",
        "next_values",
        "member_predictions",
        "member_features",
        "predictor",
    }
)


@dataclass(kw_only=True, eq=False, repr=False)
class TDJEPAWiring(GradientClipping, ReplayAgent):
    """TD-JEPA's base: the families it belongs to and its declarations."""

    # -- Declarations: what the framework and the extensions read ------------
    name = "TDJEPA"
    # The predictors are its critics: each regresses on a vector target, the
    # other encoder's next latent plus its own bootstrap.
    capabilities = frozenset(
        {"actor", "discounted", "off_policy", "replay", "vector_critic"}
    )
    trains_online = False
    # psi-(s') is the predictor's target on every row, a termination's too.
    keeps_terminal_obs = True
    # The extensions' target and objective reach each predictor's step, their
    # optimiser settings the predictors' and the policy's optimisers (not the
    # encoders'), their actor terms the policy's. There is no critic_loss term
    # yet.
    supported_extension_phases = LOOP_PHASES.union(
        {"actor_loss", "on_target", "critic_objective"}
    )
    phase_batch_keys = {  # noqa: RUF012
        "on_target": PREDICTOR_TARGET_KEYS,
        "actor_loss": REPLAY_ACTOR_KEYS,
    }
    refuses_sweeps = "TD-JEPA trains offline only, its fields fixed when built."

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
        predictor_settings: Mapping[str, Any],
        members: int,
    ) -> LoadedTrainState:
        """An encoder and its ensemble of predictors, each part on its own
        Adam (the reference's optimisers), with an EMA target. The
        predictor's takes predictor_settings, get_adam_tx's arguments over
        its own (an extension's critic optimiser settings), and is laid out
        for the members a program trains at once (moments_by_size): every
        predictor array leads with the ensemble's axis."""
        network = EncoderAndPredictor(
            encoder_architecture,
            self.embedding_architecture,
            self.predictor_architecture,
            prediction_dim,
            self.n_predictors,
        )
        params: FrozenDict[str, Any] = FrozenDict(network.init(key, *inputs))
        own = {"max_grad_norm": self.max_grad_norm, "eps": self.adam_eps}
        settings = {
            "encoder": {"learning_rate": encoder_learning_rate, **own},
            "predictor": {
                "learning_rate": self.predictor_learning_rate,
                **own,
                "ensemble": True,
                "members": members,
                **predictor_settings,
            },
        }
        tx = optax.multi_transform(
            {part: get_adam_tx(**options) for part, options in settings.items()},
            FrozenDict(path_aware_map(lambda path, _: path[1], params)),
        )
        return LoadedTrainState.create(
            params=params, tx=tx, apply_fn=network.apply, target_params=params
        )

    # -- A trained state's networks, on any batch ----------------------------
    def task_features(
        self, agent_state: TDJEPAState, observations: jax.Array
    ) -> jax.Array:
        """psi(s) [N, d] at observations [N, obs_dim]: the task features a
        reward is regressed on. These readers take one seed's state:
        train_offline's holds its seeds on a leading axis (take one with
        jax.tree.map(lambda x: x[i], state), or map a reader over them with
        jax.vmap)."""
        state = task_encoder_state(agent_state)
        return state.apply_fn(state.params, observations, method="encode")

    def successor_features(
        self,
        agent_state: TDJEPAState,
        observations: jax.Array,
        actions: jax.Array,
        tasks: jax.Array,
    ) -> jax.Array:
        """T_phi(phi(s), a, z) [n_predictors, N, d], each predictor's, at
        observations [N, obs_dim], actions [N, action_dim] (the policy's
        scale, in [-1, 1]) and task vectors tasks [N, d]: pi_z's successor
        features of psi, counted from the next state on. Times a reward's
        least-squares weights (r = psi^T w), pi_z's value for that reward;
        the policy maximises it at w = z, over the predictors' mean less
        actor_pessimism times their spread."""
        phi = agent_state.critic_state
        latents = phi.apply_fn(phi.params, observations, method="encode")
        return phi.apply_fn(phi.params, latents, actions, tasks, method="predict")

    def task_actions(
        self, agent_state: TDJEPAState, observations: jax.Array, tasks: jax.Array
    ) -> jax.Array:
        """pi(phi(s), z) [N, action_dim]: the policy's action at observations
        [N, obs_dim] for task vectors tasks [N, d], with no noise, in
        [-1, 1]."""
        phi, actor = agent_state.critic_state, agent_state.actor_state
        latents = phi.apply_fn(phi.params, observations, method="encode")
        return actor.apply(actor.params, latents, tasks, method="from_latent").mean()

    def infer_task(
        self,
        agent_state: TDJEPAState,
        observations: jax.Array,
        rewards: jax.Array,
    ) -> jax.Array:
        """The task vector [d] whose policy is the reward's: the least-squares
        weights of rewards [N] on psi at observations [N, obs_dim], projected
        on the sphere of radius sqrt(d) (ajax.zero_shot.infer_task_from_rewards).
        The observations should be states drawn from the training data, as
        the replay's next observations are."""
        return infer_task_from_rewards(
            self.task_features(agent_state, observations), rewards
        )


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

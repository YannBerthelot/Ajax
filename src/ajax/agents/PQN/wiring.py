"""What PQN needs beside its algorithm: the options it shares with other
agents, what it declares to the framework and the extensions, how its
settings reach the network and optimiser, and its state and metrics.

PQN.py holds the algorithm and its hyperparameters; docs/algorithms/pqn.md
gives each default's source.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, ClassVar

import jax
import optax
from flax import struct

from ajax.agents.critics import ValueAuxiliaries
from ajax.agents.families import (
    ExpertGuided,
    GradientClipping,
    ImageObservations,
    ObservationNormalization,
    OnPolicyAgent,
    RewardNormalization,
    TrainContext,
)
from ajax.agents.loop import LOOP_PHASES
from ajax.buffers.utils import as_read
from ajax.evaluate import ValueEstimate
from ajax.networks.networks import reference_cnn
from ajax.networks.q_networks import q_network_value
from ajax.state import BaseAgentState, OptimizerConfig, Transition


@dataclass(kw_only=True, eq=False, repr=False)
class PQNWiring(
    GradientClipping,
    ObservationNormalization,
    RewardNormalization,
    ExpertGuided,
    ImageObservations,
    OnPolicyAgent,
):
    """PQN's base: the families it belongs to and its declarations."""

    # -- Declarations: what the framework and the extensions read ------------
    name = "PQN"
    action_space = "discrete"
    #: The numbers a sweep may vary in one program (ActorCritic.sweepable),
    #: each checked against separate runs by tests/agents/test_sweep_every_agent.py.
    sweepable: ClassVar[frozenset[str]] = frozenset(
        {
            "epsilon_start",
            "learning_rate",
            "reward_scale",
        }
    )
    #: Declared by its family, refused here (ActorCritic.unsweepable).
    unsweepable: ClassVar[Mapping[str, str]] = MappingProxyType(
        {
            "torch_linear_init": (
                "its Q-network names a torch layer apart from a flax one"
                " (TorchLinear_0, Dense_0): one train call per value."
            )
        }
    )
    capabilities = frozenset(
        {
            "discounted",
            "next_action_target",
            "obs_networks",
            "off_policy",
            "q_critic",
            "reward_learning",
        }
    )
    supported_extension_phases = LOOP_PHASES.union({"on_target", "critic_loss"})
    # Unannotated, as the whole contract, so the dataclass makes it no field.
    phase_batch_keys = {  # noqa: RUF012
        "on_target": frozenset(
            {"actions", "dones", "reward_scale", "terminated", "truncated"}
        ),
        "critic_loss": frozenset({"actions", "q_state"}),
    }
    # The rollout keeps its observations compact (collect_experience's
    # compact_observations); the update reads them back with as_read.
    reads_compact_observations = True

    # -- How the options reach the network and optimiser ---------------------
    # These methods read PQN's own fields (learning_rate, architecture, ...).
    def actor_critic_args(self: Any) -> dict[str, Any]:
        # PQN has a single Q-network: both of ActorCritic's slots take it.
        args: dict[str, Any] = {
            "actor_learning_rate": self.learning_rate,
            "critic_learning_rate": self.learning_rate,
            "actor_architecture": self.architecture,
            "critic_architecture": self.architecture,
        }
        # The reference's image network: Mnih et al.'s, or MinAtar's for
        # images too small for it (reference_cnn), each layer he_normal and
        # followed by a LayerNorm, reading the image divided by 255,
        # MinAtar's 0/1 images too.
        # The image is resolved by now ("auto" read); str narrows the type.
        image = self.cnn_image_shape
        if image is not None and not isinstance(image, str) and self.cnn_spec is None:
            args["cnn_spec"] = reference_cnn(image)._replace(
                kernel_init="he_normal", layer_norm=True, image_divisor=255.0
            )
        return args

    def optimizer_settings(self: Any) -> dict[str, Any]:
        # The reference's optax.radam (its eps 1e-8), after the family's
        # global clip.
        return {"optimizer": "radam", "eps": self.adam_eps}

    def decayed_optimizer_args(self: Any, context: TrainContext) -> OptimizerConfig:
        """The Q-network's optimiser, its rate falling linearly from
        learning_rate to 1e-20 over the run's gradient steps when
        learning_rate_decay is "linear": its updates (total_timesteps over a
        rollout's n_steps * n_envs), each n_epochs of num_minibatches steps.
        The schedule counts the optimiser's steps, so a run split into calls
        passes its whole horizon to each."""
        optimizer_args = context.critic_optimizer_args
        if self.learning_rate_decay is None or callable(self.learning_rate):
            return optimizer_args
        rollout_size = self.n_steps * context.env_args.n_envs
        updates = context.total_timesteps // rollout_size
        gradient_steps = updates * self.n_epochs * self.num_minibatches
        schedule = optax.linear_schedule(
            init_value=self.learning_rate,
            end_value=1e-20,
            transition_steps=max(gradient_steps, 1),
        )
        return optimizer_args.replace(learning_rate=schedule)

    def value_estimate(self: Any) -> ValueEstimate:
        # The greedy policy's max_a Q(s, a), not a critic's Q at an actor's
        # action (the family's choice for a q_critic).
        return ValueEstimate(q_network_value, self.gamma, self.reward_scale)

    # -- Refusing what cannot run --------------------------------------------
    def check(self: Any) -> None:
        if self.learning_rate_decay not in (None, "linear"):
            raise ValueError(
                "PQN's learning_rate_decay is 'linear' or None, got"
                f" {self.learning_rate_decay!r}."
            )

    def setup(self: Any) -> None:
        if self.n_steps * self.env_args.n_envs % self.num_minibatches != 0:
            raise ValueError(
                f"the rollout's n_steps * n_envs ({self.n_steps} *"
                f" {self.env_args.n_envs}) rows must be divisible by"
                f" num_minibatches ({self.num_minibatches})."
            )


# -- The extensions' targets, in the shape PQN's update calls them -----------
def adjust_value_targets_by_extensions(
    agent_state: Any,
    rollout: Transition,
    actions: jax.Array | None,
    targets: jax.Array,
    gamma: float,
    reward_scale: float,
    key: jax.Array,
    context: TrainContext,
) -> tuple[jax.Array, dict, tuple]:
    """targets as the extensions' on_target phase adjusts them, their
    metrics and their states."""
    target_batch = {
        "observations": as_read(rollout.obs),
        "actions": actions,
        "next_observations": as_read(rollout.next_obs),
        "rewards": rollout.reward,
        # Where the target cut the bootstrap, as the replay agents pass.
        "dones": rollout.terminated,
        "terminated": rollout.terminated,
        "truncated": rollout.truncated,
        "gamma": gamma,
        "reward_scale": reward_scale,
    }
    return context.extensions.adjust_value_targets(
        agent_state,
        target_batch,
        targets,
        agent_state.collector_state.timestep,
        key,
        context.total_timesteps,
    )


# -- State and logged metrics -------------------------------------------------
@struct.dataclass(kw_only=True)
class PQNState(BaseAgentState):
    """PQN carries a single Q-network -- no replay buffer, no target network.

    The Q-network train state is stored in actor_state so the shared
    evaluation loop (hard-wired to agent_state.actor_state) works
    unchanged; critic_state mirrors it at init and is left inert.
    """


@struct.dataclass
class PolicyAuxiliaries:
    epsilon: jax.Array  # the rate the update's rollout explored at


@struct.dataclass
class AuxiliaryLogs:
    # Nested one level deep so ajax.log.flatten_dict names the metrics
    # value/ then the field's name, as the other agents' auxiliaries are named.
    value: ValueAuxiliaries
    policy: PolicyAuxiliaries
    extensions: dict  # the extensions' training metrics

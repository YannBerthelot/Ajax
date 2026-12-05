"""What APO needs beside its algorithm: the options it shares with other
agents, what it declares to the framework and the extensions, how its
settings reach the networks and optimisers, and its state and metrics.

APO.py holds the algorithm and its hyperparameters; docs/algorithms/apo.md
gives each default's source.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar, Optional, Union

import jax
import jax.numpy as jnp
from flax import struct
from flax.core import FrozenDict

from ajax.agents.families import (
    EncoderSharing,
    ExpertGuided,
    ObservationNormalization,
    OnPolicyAgent,
    RewardNormalization,
    TrainContext,
)
from ajax.agents.loop import LOOP_PHASES, POLICY_NOISE_PHASES
from ajax.state import BaseAgentState, LoadedTrainState, Transition
from ajax.types import InitializationFunction

#: What torch's clip_grad_norm_ adds to the norm before dividing by it.
TORCH_CLIP_EPS = 1e-6


@dataclass(kw_only=True, eq=False, repr=False)
class APOWiring(
    ObservationNormalization,
    RewardNormalization,
    ExpertGuided,
    EncoderSharing,
    OnPolicyAgent,
):
    """APO's base: the families it belongs to, the generic options it
    exposes at their usual defaults, and its declarations."""

    actor_bias_init: Optional[Union[str, InitializationFunction]] = None
    critic_bias_init: Optional[Union[str, InitializationFunction]] = None

    # -- Declarations: what the framework and the extensions read ------------
    name = "APO"
    action_space = "any"
    #: The numbers a sweep may vary in one program (ActorCritic.sweepable),
    #: each checked against separate runs by tests/agents/test_sweep_every_agent.py.
    sweepable: ClassVar[frozenset[str]] = frozenset(
        {
            "actor_learning_rate",
            "critic_learning_rate",
            "gae_lambda",
            "nu",
            "vf_coef",
        }
    )
    capabilities = frozenset(
        {"actor", "obs_networks", "policy_density", "v_critic", "reward_learning"}
    )
    supported_extension_phases = LOOP_PHASES.union(
        POLICY_NOISE_PHASES,
        {"on_target", "critic_loss", "actor_loss", "transform_action", "actuate"},
    )
    # Unannotated, as the whole contract, so the dataclass makes it no field.
    phase_batch_keys = {  # noqa: RUF012
        "on_target": frozenset({"terminated", "truncated", "gae", "values"}),
        "critic_loss": frozenset({"critic_params", "critic_state"}),
        "actor_loss": frozenset(
            {"actor_state", "observations", "raw_observations", "pi_mean", "a_expert"}
        ),
    }
    extension_context = frozenset({"actor_optimizer_args", "env_args", "expert_policy"})
    #: Collection stores the expert's action at each row, which the
    #: ImitationLoss extension reads as a_expert.
    stores_expert_actions = True

    # -- How the options reach the networks and optimisers -------------------
    # These methods read APO's own fields (n_steps, adam_eps, ...).
    def actor_critic_args(self: Any) -> dict[str, Any]:
        """The reference's continuous head: the Gaussian's mean is tanh of
        the mean layer and one learned log-std per action dimension starts
        at 0, unclipped. The sample is not squashed, so its log-probability
        and entropy are the Gaussian's. Discrete APO ignores the head.

        Not the reference's: the lecun_uniform mean layer (torch's Linear
        init there), whose moderate initial actions keep evaluation close
        to training; orthogonal 0.01 makes the deterministic action
        essentially zero."""
        return {
            "squash": False,
            "tanh_mean": True,
            "log_std_state_independent": True,
            "log_std_init": 0.0,
            "mean_kernel_init": "lecun_uniform",
        }

    def optimizer_settings(self: Any) -> dict[str, Any]:
        # The update clips both networks' gradients together, so neither
        # optimiser clips on its own.
        return {"eps": self.adam_eps, "max_grad_norm": None}

    def evaluation_options(self: Any) -> dict[str, Any]:
        return {"avg_reward_mode": True}  # each evaluation measures rho too

    # -- Refusing what cannot run --------------------------------------------
    def check(self: Any) -> None:
        n_steps, batch_size = self.n_steps, self.batch_size
        samples = n_steps * self.n_envs
        if self.num_minibatches > 0 and samples % self.num_minibatches:
            raise ValueError(
                f"n_steps * n_envs ({n_steps} * {self.n_envs} = {samples}) must be"
                f" a multiple of num_minibatches ({self.num_minibatches}), or set"
                " num_minibatches=0 to cut the rollout by batch_size."
            )
        if self.num_minibatches <= 0 and max(n_steps, batch_size) % min(
            n_steps, batch_size
        ):
            raise ValueError(
                f"n_steps ({n_steps}) and batch_size ({batch_size}) must divide"
                " one another: the rollout splits into max // min minibatches"
                " (or set num_minibatches)."
            )


# -- The extensions' terms, in the shape APO's update and loss call them -----
def adjust_value_targets_by_extensions(
    agent_state: Any,
    rollout: Transition,
    gae: jax.Array,
    values: jax.Array,
    average_reward: jax.Array,
    value_targets: jax.Array,
    key: jax.Array,
    context: TrainContext,
) -> tuple[jax.Array, dict, tuple]:
    """value_targets as the extensions' on_target phase adjusts them, their
    metrics and their states."""
    target_batch = {
        "observations": rollout.obs,
        "next_observations": rollout.next_obs,
        "rewards": rollout.reward,
        "terminated": rollout.terminated,
        "truncated": rollout.truncated,
        "gae": gae,
        "values": values,
        "average_reward": average_reward,
        "gamma": None,  # APO is average-reward (differential V)
    }
    return context.extensions.adjust_value_targets(
        agent_state,
        target_batch,
        value_targets,
        agent_state.collector_state.timestep,
        key,
        context.total_timesteps,
    )


def extensions_critic_term(
    agent_state: Any,
    minibatch: dict,
    critic_params: FrozenDict,
    critic_state: LoadedTrainState,
    key: jax.Array,
    context: TrainContext,
) -> tuple[jax.Array | float, dict]:
    """The extensions' additive critic-loss term for the critic at
    critic_params, and their metrics."""
    critic_batch = {
        "observations": minibatch["obs"],
        "targets": minibatch["targets"],
        "critic_params": critic_params,
        "critic_state": critic_state,
    }
    return context.extensions.compute_extensions_critic_loss(
        agent_state,
        critic_batch,
        agent_state.collector_state.timestep,
        key,
        context.total_timesteps,
    )


def extensions_actor_term(
    agent_state: Any,
    minibatch: dict,
    pi_mean: Optional[jax.Array],
    actor_params: FrozenDict,
    actor_state: LoadedTrainState,
    key: jax.Array,
    context: TrainContext,
) -> tuple[jax.Array | float, dict]:
    """The extensions' additive actor-loss term for the actor at
    actor_params, and their metrics. a_expert is the expert's action
    collection stored at each row (None without an expert)."""
    actor_batch = {
        "observations": minibatch["obs"],
        "raw_observations": minibatch["raw_obs"],
        "pi_mean": pi_mean,
        "actor_params": actor_params,
        "actor_state": actor_state,
        "a_expert": minibatch["a_expert"],
    }
    return context.extensions.compute_extensions_actor_loss(
        agent_state,
        actor_batch,
        agent_state.collector_state.timestep,
        key,
        context.total_timesteps,
    )


# -- State and logged metrics -------------------------------------------------
@struct.dataclass(kw_only=True)
class APOState(BaseAgentState):
    """APO's state: the base state's, the reward rate and the value bias."""

    average_reward: float
    b: float

    #: Both networks' gradients are clipped together; a checkpoint from when
    #: each clipped its own still restores (ajax.checkpoint).
    joint_gradient_clip: ClassVar[bool] = True
    #: How to restore a checkpoint of APO's former default network, added to
    #: a shape mismatch's error (ajax.checkpoint). Expand-then-contract
    #: (CLAUDE.md, refactoring rule 10): delete it once no such checkpoint
    #: remains.
    restore_hint: ClassVar[str] = (
        '. APO\'s default hidden layers were ("128", "tanh", "128", "tanh")'
        " before they became its reference code's two of 64 units: an APO"
        ' checkpoint saved then restores into APO(..., actor_architecture=("128",'
        ' "tanh", "128", "tanh"), critic_architecture=("128", "tanh", "128",'
        ' "tanh")), its other settings unchanged.'
    )


@struct.dataclass
class PolicyAuxiliaries:
    policy_loss: jax.Array
    log_probs: jax.Array
    old_log_probs: jax.Array
    clip_fraction: jax.Array
    entropy: jax.Array
    approx_kl: jax.Array
    policy_std: jax.Array
    # The loss builds these metrics before the gradient exists; the step
    # fills it in after.
    grad_norm: jax.Array | float = jnp.nan


@struct.dataclass(kw_only=True)
class ValueAuxiliaries:
    """The critic's metrics, the value bias b the loss used and the
    reward rate rho the targets used (filled in after the step)."""

    critic_loss: jax.Array
    predictions: jax.Array
    targets: jax.Array
    explained_variance: jax.Array
    grad_norm: jax.Array | float = jnp.nan  # filled in after the step, as the policy's
    value_bias: jax.Array
    average_reward: jax.Array | float = jnp.nan


@struct.dataclass
class AuxiliaryLogs:
    policy: PolicyAuxiliaries
    value: ValueAuxiliaries
    extensions: dict  # the extensions' training metrics

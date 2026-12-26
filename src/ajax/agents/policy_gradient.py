"""What the policy-gradient agents (PPO, its average-reward descendant APO,
and REINFORCE) share beside their equations: the update's logs, the
policy metrics of the two clipped-surrogate agents, the initial state of
those two, the extensions' loss
terms in the shape their losses add them, and PPO's and REINFORCE's
normalisation of the advantages. APO normalises its own way, its
reference's (APO.update).

Each agent keeps its own critic metrics (PPO logs the residual, APO the
value bias and the reward rate), and REINFORCE its own policy metrics: its
loss has no ratio and no clip to log."""

from __future__ import annotations

from typing import Any, Optional

import jax
import jax.numpy as jnp
from flax import struct
from flax.core import FrozenDict

from ajax.agents.families import TrainContext
from ajax.environments.utils import check_if_environment_has_continuous_actions
from ajax.extensions.base import ExtensionStack
from ajax.state import LoadedTrainState


@struct.dataclass
class PolicyAuxiliaries:
    """The policy metrics of PPO and APO, whose losses are both the clipped
    surrogate with an entropy bonus."""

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
class AuxiliaryLogs:
    """One update's logs: the policy's and the critic's metrics, each in the
    agent's own class, and the extensions' training metrics."""

    policy: Any
    value: Any
    extensions: dict


def initial_fields(key: jax.Array, context: TrainContext) -> dict[str, Any]:
    """The fields PPO's and APO's states start from, drawn from key as PPO
    splits it: the actor and the critic, the collector (holding a stateful
    expert's initial state), the updates' and the evaluations' keys, and no
    update yet."""
    training_key, init_key, collector_key, evaluation_key = jax.random.split(key, 4)
    env_args = context.env_args
    continuous = check_if_environment_has_continuous_actions(
        env_args.env, env_params=env_args.env_params
    )
    actor_state, critic_state = context.make_actor_critic(
        init_key,
        continuous=continuous,
        action_value=False,
        squash=context.network_args.squash,
        num_critics=1,
    )
    return {
        "rng": training_key,
        "eval_rng": evaluation_key,
        "actor_state": actor_state,
        "critic_state": critic_state,
        "collector_state": context.make_collector(collector_key),
        "n_updates": 0,
    }


def normalise_advantages(
    advantages: jax.Array, weights: Optional[jax.Array] = None
) -> jax.Array:
    """The advantages less their mean, over their standard deviation, both
    over the steps that weigh (every step without weights): PPO's over each
    minibatch, REINFORCE's over the rollout. The 1e-8 added to the deviation
    keeps a batch of equal advantages finite."""
    if weights is None:
        weights = jnp.ones_like(advantages)
    count = jnp.maximum(weights.sum(), 1.0)
    mean = (weights * advantages).sum() / count
    std = jnp.sqrt((weights * (advantages - mean) ** 2).sum() / count)
    return (advantages - mean) / (std + 1e-8)


def extensions_critic_term(
    extensions: ExtensionStack,
    agent_state: Any,
    observations: jax.Array,
    targets: jax.Array,
    critic_params: FrozenDict,
    critic_state: LoadedTrainState,
    key: jax.Array,
    total_timesteps: int,
) -> tuple[jax.Array | float, dict]:
    """The extensions' additive critic-loss term for the critic at
    critic_params, the parameters the loss differentiates, regressing on
    targets, and their metrics."""
    critic_batch = {
        "observations": observations,
        "targets": targets,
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


def extensions_actor_term(
    extensions: ExtensionStack,
    agent_state: Any,
    observations: jax.Array,
    raw_observations: Optional[jax.Array],
    pi_mean: Optional[jax.Array],
    actor_params: FrozenDict,
    actor_state: LoadedTrainState,
    key: jax.Array,
    total_timesteps: int,
    stores_expert_actions: bool = False,
    a_expert: Optional[jax.Array] = None,
) -> tuple[jax.Array | float, dict]:
    """The extensions' additive actor-loss term for the actor at
    actor_params, the parameters the loss differentiates, and their
    metrics. pi_mean is None for a discrete policy, which has no mean
    action. An agent whose collection stores the expert's action at each
    row (stores_expert_actions, as APO) passes it as a_expert, None without
    an expert; the other agents' batches carry no such key."""
    actor_batch = {
        "observations": observations,
        "raw_observations": raw_observations,
        "pi_mean": pi_mean,
        "actor_params": actor_params,
        "actor_state": actor_state,
    }
    if stores_expert_actions:
        actor_batch["a_expert"] = a_expert
    return extensions.compute_extensions_actor_loss(
        agent_state,
        actor_batch,
        agent_state.collector_state.timestep,
        key,
        total_timesteps,
    )

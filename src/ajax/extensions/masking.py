"""Invalid-action masking for discrete policies.

Board-game and scheduling suites (pgx, Jumanji) give the actions legal at
each step. ActionMask follows Huang and Ontanon, "A Closer Look at Invalid
Action Masking in Policy Gradient Algorithms" (FLAIRS 2022): each illegal
action's logit is replaced by a large negative number before the softmax
(ajax.networks.distributions.masked_categorical), for sampling, the greedy
action, log-probabilities and entropy alike.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ClassVar

import jax
import jax.numpy as jnp

from ajax.controller import ObserveInputs
from ajax.environments.utils import get_action_dim, get_state_action_shapes
from ajax.extensions.base import Extension


@dataclass(frozen=True)
class ActionMask(Extension):
    """Mask the actions legal_actions marks illegal out of a discrete policy.

    legal_actions maps the environment's own observations, (n_envs, ...)
    before any normalisation, to a boolean (n_envs, n_actions) mask, True
    where an action is legal: obs[..., -9:] > 0 for a task that writes its
    mask into the observation's last columns. The mask is read off the
    observation, not the environment's state, because the observation is
    what every collected row stores: the mask joins it as raw columns, so the
    update reads each row's log-probabilities under the mask the row was
    collected with, never one rebuilt from another state. The policy also
    reads those columns as inputs.

    It runs on agents with a stochastic discrete policy over the
    observation (PPO, APO, REINFORCE, UDRL) and on the greedy Q-network
    agents (DQN, PQN), whose network gives each illegal action a value of
    ILLEGAL_LOGIT, so the greedy action and the bootstrap's max over the
    next actions (under the mask the next observation stores) skip it, and
    whose epsilon and warm-up draws are uniform over the legal actions
    (ajax.networks.q_networks.GreedyQPolicy). Continuous actions are refused.
    """

    legal_actions: Callable[[jax.Array], jax.Array]
    name: str = "action_mask"
    observes_normalised: ClassVar[bool] = False
    masks_actions: ClassVar[bool] = True
    requires: ClassVar[frozenset[str]] = frozenset(
        {"discrete_actions", "legal_action_mask", "obs_networks"}
    )

    def observation_width(self, env_args: Any) -> int:
        n_actions = get_action_dim(env_args.env, env_args.env_params)
        obs_shape = get_state_action_shapes(env_args.env)[0]
        # Shapes only: no observation is computed.
        one_row = jax.ShapeDtypeStruct((1, *obs_shape), jnp.float32)
        shape = jax.eval_shape(self.legal_actions, one_row).shape
        if shape != (1, n_actions):
            # A mask over other columns would silently mask the wrong actions.
            raise ValueError(
                f"legal_actions maps one observation to a mask of shape {shape};"
                f" the task has {n_actions} actions: (1, {n_actions}) expected."
            )
        return n_actions

    def observe(self, inputs: ObserveInputs, state: Any) -> tuple[jax.Array, Any]:
        legal = jnp.asarray(self.legal_actions(inputs.raw_obs))
        return legal.astype(jnp.float32), state

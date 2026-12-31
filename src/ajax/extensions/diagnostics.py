"""ResearchDiagnostics: the research set of training diagnostics, as one
opt-in extension.

A study asks the same few questions of every run (what is the value scale,
does the critic's level drift, how far does the policy move per update, what
step size does the optimiser take in each layer), and each one needs a
quantity the update already holds or can get with a few operations.
extensions=[ResearchDiagnostics()] logs them, on any agent with a critic,
and turns on what a study's reading needs beside them: each training
metric's mean over the updates since the last log, and every test episode's
return (docs/guide/logging.md, "The research set").
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
from flax.traverse_util import flatten_dict

from ajax.extensions.base import Extension, ExtensionContext
from ajax.extensions.instrumentation import is_ensemble_critic
from ajax.networks.utils import CRITIC_OUTPUT_BIAS, map_optimizer_moments

PREFIX = "diagnostics"


def critic_train_state(agent_state: Any) -> Any:
    """The network holding the agent's value estimates: its ensemble critic,
    else its Q-network, which DQN and PQN keep as their actor."""
    critic_state = getattr(agent_state, "critic_state", None)
    if is_ensemble_critic(critic_state):
        return critic_state
    return agent_state.actor_state


def has_own_actor(agent_state: Any) -> bool:
    """Whether the policy is a network of its own, not the Q-network."""
    return critic_train_state(agent_state) is not agent_state.actor_state


def critic_output_bias(params: Any) -> Any:
    """The mean, over the critics, of the value layer's bias (the constant
    every value estimate carries); None for a critic without that one layer
    (a Q-network, a head named otherwise)."""
    biases = [
        leaf
        for path, leaf in flatten_dict(params, sep="/").items()
        if path.endswith(CRITIC_OUTPUT_BIAS)
    ]
    return jnp.mean(biases[0]) if len(biases) == 1 else None


def tree_distance(new: Any, old: Any) -> jax.Array:
    """The Euclidean norm of new - old over every array of the two trees."""
    squares = jax.tree.map(lambda a, b: jnp.sum(jnp.square(a - b)), new, old)
    return jnp.sqrt(sum(jax.tree.leaves(squares)))


def second_moment_roots(train_state: Any) -> dict[str, jax.Array]:
    """Per parameter array of train_state, by its path, the mean of the root
    of the optimiser's second-moment estimate (Adam's sqrt(v), RMSProp's):
    the scale its step divides the gradient by. Empty for an optimiser that
    keeps no moments."""
    moments: list = []

    def read(moment: Any) -> Any:
        moments.append(moment)
        return moment

    map_optimizer_moments(train_state.opt_state, train_state.params, read)
    if not moments:
        return {}
    # The optimisers hold the first moment, when they keep one, before the
    # second (optax's ScaleByAdamState).
    second = flatten_dict(moments[-1], sep="/")
    return {path: jnp.mean(jnp.sqrt(leaf)) for path, leaf in second.items()}


@dataclass(frozen=True)
class ResearchDiagnostics(Extension):
    """Logs the research set of diagnostics and has the run log window means
    and per-episode returns.

    At each update, under diagnostics/: target_mean and target_std (the
    value targets of the batch, after the earlier extensions of the stack),
    terminal_rate (the share of the batch's steps that end an episode by
    termination), critic_output_bias (the value layer's bias, averaged over
    the critics; on agents whose critic has one) and actor_update_norm (the
    norm of the change of the actor's parameters since the previous time
    the targets were computed: the previous update's step on a replay
    agent, the previous iteration's on PPO and APO; on agents whose policy
    is a network of its own).

    At each evaluation, with second_moments, under
    diagnostics/sqrt_second_moment/NETWORK/PATH: the mean root of the
    optimiser's second-moment estimate of each parameter array, a snapshot
    (the estimate is itself a running average).

    The measures read the update's values and change none.
    """

    second_moments: bool = True
    name: str = "research_diagnostics"
    batch_keys: ClassVar[Any] = {"on_target": frozenset({"terminated"})}
    logs_episode_returns: ClassVar[bool] = True
    logs_window_means: ClassVar[bool] = True

    def init_state(self, agent_state: Any, rng: jax.Array) -> Any:
        """The actor's parameters as the last target computation saw them."""
        del rng
        if not has_own_actor(agent_state):
            return ()
        return {"actor_params": agent_state.actor_state.params}

    def on_target(
        self,
        agent_state: Any,
        ext_state: Any,
        batch: Any,
        target: jax.Array,
        context: ExtensionContext,
    ) -> Any:
        del context
        metrics = {
            f"{PREFIX}/target_mean": jnp.mean(target),
            f"{PREFIX}/target_std": jnp.std(target),
            f"{PREFIX}/terminal_rate": jnp.mean(
                jnp.asarray(batch["terminated"], jnp.float32)
            ),
        }
        critic = critic_train_state(agent_state)
        # Under a critic head (HL-Gauss) the value layer's outputs are logits:
        # their bias is no constant of the values.
        has_head = getattr(critic, "critic_head", None) is not None
        bias = None if has_head else critic_output_bias(critic.params)
        if bias is not None:
            metrics[f"{PREFIX}/critic_output_bias"] = bias
        if not has_own_actor(agent_state):
            return target, metrics, ext_state
        actor_params = agent_state.actor_state.params
        metrics[f"{PREFIX}/actor_update_norm"] = tree_distance(
            actor_params, ext_state["actor_params"]
        )
        return target, metrics, {"actor_params": actor_params}

    def eval_metrics(
        self,
        agent_state: Any,
        ext_state: Any,
        rng: jax.Array,
        context: ExtensionContext,
    ) -> dict:
        del ext_state, rng, context
        if not self.second_moments:
            return {}
        networks = {"critic": critic_train_state(agent_state)}
        if has_own_actor(agent_state):
            networks["actor"] = agent_state.actor_state
        return {
            f"{PREFIX}/sqrt_second_moment/{network}/{path}": root
            for network, train_state in networks.items()
            for path, root in second_moment_roots(train_state).items()
        }

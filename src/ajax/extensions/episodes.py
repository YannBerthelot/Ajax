"""Records of the training episodes, logged at each evaluation.

* TrainingEpisodes — per finished training episode: its end, length and
  return, and the autocorrelation of the actions it executed at a few lags,
  so that how long an action persists within an episode can be read.

An episode is recorded once it ends, in a ring of the last capacity
episodes (EpisodeRing), which every evaluation logs whole: an episode
appears in each evaluation until capacity newer ones have ended, and its end
step and env tell its records apart. The ring's count says how many ended
in all, so a reader can tell whether some were overwritten between two
evaluations.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
from flax import struct

from ajax.environments.utils import get_state_action_shapes
from ajax.extensions.base import Extension, ExtensionContext


@struct.dataclass
class EpisodeRing:
    """The last episodes' records, one column per field, each (capacity,):
    NaN (-1 in an integer column) in a slot no episode filled; count is the
    episodes recorded since the run began."""

    columns: dict[str, jax.Array]
    count: jax.Array


def empty_ring(capacity: int, integer: tuple[str, ...], real: tuple[str, ...]):
    """A ring of capacity slots with the integer and real columns named."""
    columns = {name: jnp.full((capacity,), -1, jnp.int32) for name in integer}
    columns.update({name: jnp.full((capacity,), jnp.nan) for name in real})
    return EpisodeRing(columns=columns, count=jnp.zeros((), jnp.int32))


def record_episodes(ring: EpisodeRing, ended: jax.Array, values: dict) -> EpisodeRing:
    """ring with a record of each env whose episode ended (ended, (n_envs,)),
    in env order, over the oldest records: values holds each column's value
    for every env, (n_envs,)."""
    capacity = next(iter(ring.columns.values())).shape[0]
    order = jnp.cumsum(ended) - 1
    # An env whose episode goes on writes out of bounds: dropped.
    slots = jnp.where(ended, (ring.count + order) % capacity, capacity)
    columns = {
        name: column.at[slots].set(values[name].astype(column.dtype), mode="drop")
        for name, column in ring.columns.items()
    }
    return EpisodeRing(columns=columns, count=ring.count + ended.sum())


def ring_metrics(ring: EpisodeRing, prefix: str) -> dict:
    """The ring's columns and count as metrics named prefix/column."""
    metrics = {f"{prefix}/{name}": column for name, column in ring.columns.items()}
    metrics[f"{prefix}/count"] = ring.count
    return metrics


def episode_ends(transition: Any) -> jax.Array:
    """Where the step ended each env's episode, (n_envs,)."""
    done = jnp.logical_or(transition.terminated > 0, transition.truncated > 0)
    return done.reshape(done.shape[0])


def autocorrelation(actions: jax.Array, length: jax.Array, lag: int) -> jax.Array:
    """The sample autocorrelation at lag of the first length actions,
    (horizon, action_dim): sum_t (a_t - m)(a_{t+lag} - m) / sum_t (a_t - m)^2
    over those actions, m their mean (Box and Jenkins' estimator), averaged
    over the action's dimensions. NaN for an episode of at most lag steps or
    a constant action."""
    kept = (jnp.arange(actions.shape[0]) < length)[:, None]
    mean = jnp.sum(actions * kept, axis=0) / jnp.maximum(length, 1)
    centred = (actions - mean) * kept
    spread = jnp.sum(centred**2, axis=0)
    paired = jnp.sum(centred[:-lag] * centred[lag:], axis=0)
    defined = (length > lag) & (spread > 0)
    ratio = paired / jnp.where(spread > 0, spread, 1.0)
    return jnp.where(defined, ratio, jnp.nan).mean()


@struct.dataclass
class TrainingEpisodesState:
    """Each env's actions so far in its episode, (n_envs, horizon,
    action_dim), and their count; the ended episodes' records."""

    actions: jax.Array
    length: jax.Array
    records: EpisodeRing


@dataclass(frozen=True)
class TrainingEpisodes(Extension):
    """Records each finished training episode (warm-up ones included): the
    collector's timestep at its end (end_step), its env, its length, its
    return in the env's units (the Train return's) and the
    autocorrelation of its executed actions at each lag of lags
    (autocorrelation), read from its first horizon actions. Each evaluation
    logs the last capacity records, training_episodes/<field>, each
    (capacity,), and training_episodes/count (the module docstring).

    Args:
        lags: The autocorrelation's lags, each below horizon.
        horizon: The actions kept per episode.
        capacity: The episodes each evaluation logs, at least n_envs.
    """

    lags: tuple[int, ...] = (1, 10, 50)
    horizon: int = 1000
    capacity: int = 256
    name: str = "training_episodes"
    env_args: Any = None
    requires: ClassVar[frozenset[str]] = frozenset({"continuous_actions"})
    context: ClassVar[frozenset[str]] = frozenset({"env_args"})

    def __post_init__(self) -> None:
        if not self.lags or min(self.lags) < 1 or max(self.lags) >= self.horizon:
            raise ValueError(
                f"TrainingEpisodes.lags are between 1 and horizon - 1"
                f" ({self.horizon - 1}), got {self.lags}."
            )

    def bind_to_agent(self, **agent_context: Any) -> "TrainingEpisodes":
        """Copy the agent's env_args, which size the actions kept."""
        env_args = agent_context.get("env_args")
        if self.env_args is not None or env_args is None:
            return self
        if env_args.n_envs > self.capacity:
            raise ValueError(
                f"TrainingEpisodes.capacity ({self.capacity}) holds at least"
                f" one episode per env ({env_args.n_envs})."
            )
        return replace(self, env_args=env_args)

    def fields(self) -> tuple[str, ...]:
        return ("return", "length", *(f"autocorrelation_{lag}" for lag in self.lags))

    def init_state(self, agent_state: Any, rng: jax.Array) -> TrainingEpisodesState:
        del agent_state, rng
        if self.env_args is None:
            raise ValueError("TrainingEpisodes records once bound to its agent.")
        n_envs = self.env_args.n_envs
        _, action_shape = get_state_action_shapes(self.env_args.env)
        return TrainingEpisodesState(
            actions=jnp.zeros((n_envs, self.horizon, *action_shape)),
            length=jnp.zeros((n_envs,), jnp.int32),
            records=empty_ring(self.capacity, ("end_step", "env"), self.fields()),
        )

    def after_collect(
        self,
        agent_state: Any,
        ext_state: TrainingEpisodesState,
        transition: Any,
        context: ExtensionContext,
    ) -> TrainingEpisodesState:
        """The step's executed actions kept, and a record of each episode
        it ended."""
        envs = jnp.arange(ext_state.length.shape[0])
        # Past the horizon, an action writes out of bounds: dropped.
        actions = ext_state.actions.at[envs, ext_state.length].set(
            transition.executed_action, mode="drop"
        )
        length = ext_state.length + 1
        ended = episode_ends(transition)
        kept = jnp.minimum(length, self.horizon)
        returns = agent_state.collector_state.episodic_return_state.last_return
        values = {
            "end_step": jnp.broadcast_to(context.step, ended.shape),
            "env": envs,
            "return": returns.reshape(ended.shape),
            "length": length,
        }
        for lag in self.lags:
            values[f"autocorrelation_{lag}"] = jax.vmap(
                lambda a, n, lag=lag: autocorrelation(a, n, lag)
            )(actions, kept)
        return TrainingEpisodesState(
            actions=actions,
            length=jnp.where(ended, 0, length),
            records=record_episodes(ext_state.records, ended, values),
        )

    def eval_metrics(
        self,
        agent_state: Any,
        ext_state: TrainingEpisodesState,
        rng: jax.Array,
        context: ExtensionContext,
    ) -> dict:
        del agent_state, rng, context
        return ring_metrics(ext_state.records, self.name)


__all__ = [
    "EpisodeRing",
    "TrainingEpisodes",
    "TrainingEpisodesState",
    "autocorrelation",
]

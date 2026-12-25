"""Transition datasets: logged or recorded transitions, kept on disk and
added to a replay.

A :class:`TransitionDataset` holds whole episodes as flat rows in time
order, each episode contiguous (the replay agents read single transitions;
TD-MPC2's offline datasets, :mod:`ajax.agents.TDMPC2.dataset`, hold
``[N, L, ...]`` episodes for its sequence sampler):

================  ==========  ===============================================
field             shape       content
================  ==========  ===============================================
``obs``           [N, O] f32  the env's own observation (not normalised)
``action``        [N, A] f32  the action taken, in agent units ([-1, 1])
``reward``        [N] f32     the env's own reward
``terminated``    [N] bool    a true terminal (no bootstrap)
``truncated``     [N] bool    a time limit (bootstrap on ``next_obs``)
``next_obs``      [N, O] f32  the next observation, the final one at an end
``is_expert``     [N] bool    whether the expert chose ``action``
``a_expert``      [N, A] f32  the expert's action at ``obs`` (NaN: unknown)
``return_to_go``  [N] f32     sum_k gamma^k r_{t+k} to the episode's end
``episode``       [N] i32     the episode's index
================  ==========  ===============================================

``return_to_go`` and ``episode`` follow from the others. ``return_to_go``
is Cal-QL's Monte-Carlo return (Nakamoto et al. 2023), cut at a time limit.

:func:`record` rolls an expert out, :func:`export` reads a run's replay,
:func:`fill_replay` adds a dataset to one. :func:`save` and :func:`load`
follow TD-MPC2's file conventions: an uncompressed ``.npz`` of plain arrays
and a JSON ``meta`` string, no pickle.
"""

from __future__ import annotations

import dataclasses
import json
import os
from typing import Any, Optional

import jax
import jax.numpy as jnp
import numpy as np

from ajax.buffers.utils import add_rows, row_schema, whole_rows
from ajax.environments.expert_collection import collect_experience_from_expert_policy
from ajax.state import EnvironmentConfig

#: Identifies :func:`save`'s file format (bump the version on any change of
#: the stored fields).
FORMAT, VERSION = "ajax.transition_dataset", 1
FIELDS = (
    *("obs", "action", "reward", "terminated", "truncated", "next_obs"),
    *("is_expert", "a_expert", "return_to_go", "episode"),
)
_FLAGS = ("terminated", "truncated", "is_expert")


@dataclasses.dataclass(frozen=True, eq=False)
class TransitionDataset:
    """Whole episodes of transitions (the module docstring's schema).

    ``is_expert`` defaults to False and ``a_expert`` to NaN (logged data);
    ``gamma`` discounts ``return_to_go``; ``env`` names the environment.
    """

    # Array-likes, kept as numpy arrays of the schema's dtypes.
    obs: Any
    action: Any
    reward: Any
    terminated: Any
    truncated: Any
    next_obs: Any
    is_expert: Any = None
    a_expert: Any = None
    gamma: float = 0.99
    env: str = "env"
    return_to_go: np.ndarray = dataclasses.field(init=False)
    episode: np.ndarray = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        n, set_attribute = len(self.reward), object.__setattr__  # frozen
        defaults = {
            "is_expert": np.zeros(n),
            "a_expert": np.full(np.shape(self.action), np.nan),
        }
        for field_name in FIELDS[:8]:
            given = getattr(self, field_name)
            values = defaults[field_name] if given is None else given
            dtype = bool if field_name in _FLAGS else np.float32
            set_attribute(self, field_name, np.asarray(values, dtype))
            rows = len(getattr(self, field_name))
            if rows != n:
                raise ValueError(f"{field_name} has {rows} rows, reward {n}")
        obs_shape, action_shape = self.obs.shape, self.action.shape
        if self.next_obs.shape != obs_shape or self.a_expert.shape != action_shape:
            raise ValueError(
                f"next_obs, a_expert must be shaped as obs {obs_shape},"
                f" action {action_shape}"
            )
        ends = self.terminated | self.truncated
        if n == 0 or not ends[-1]:
            raise ValueError("a dataset holds whole episodes: its last row ends one")
        set_attribute(
            self, "return_to_go", returns_to_go(self.reward, ends, self.gamma)
        )
        set_attribute(self, "episode", np.cumsum(np.r_[0, ends[:-1]]).astype(np.int32))

    @property
    def n_episodes(self) -> int:
        return int(self.episode[-1]) + 1


def returns_to_go(reward: np.ndarray, ends: np.ndarray, gamma: float) -> np.ndarray:
    """``sum_k gamma^k reward[t + k]`` to the end of ``t``'s episode."""
    out, running_return = np.zeros_like(reward), 0.0
    for t in range(len(reward) - 1, -1, -1):
        running_return = reward[t] + gamma * running_return * (not ends[t])
        out[t] = running_return
    return out


def _whole_episodes(
    streams: dict, gamma: float, env: str, cut: bool
) -> TransitionDataset:
    """The dataset of per-env streams ``[n_envs, T, ...]`` in time order,
    env after env: each env's rows to its last episode end, from its first
    row or, if ``cut`` (its first episode may lack its start), from the row
    after its first episode end."""
    keep = []
    for episode_ends in streams["terminated"] | streams["truncated"]:
        (end_rows,) = np.nonzero(episode_ends)
        keep.append(
            slice(end_rows[0] + 1 if cut else 0, end_rows[-1] + 1)
            if len(end_rows)
            else slice(0)
        )
    rows = {
        f: np.concatenate([r[s] for r, s in zip(x, keep, strict=True)])
        for f, x in streams.items()
    }
    if not len(rows["reward"]):
        raise ValueError("no whole episode to keep")
    return TransitionDataset(**rows, gamma=gamma, env=env)


def record(
    expert_policy: Any,
    env_args: EnvironmentConfig,
    key: jax.Array,
    n_steps: int,
    gamma: float = 0.99,
    env: str = "env",
) -> TransitionDataset:
    """The whole episodes of ``n_steps`` steps per env of ``expert_policy``
    (Ajax's expert collector, so its state is kept for a stateful one): the
    actions in agent units, as a replay keeps them. Each env's last
    episode, cut by the end of the recording, is left out."""
    t = collect_experience_from_expert_policy(
        expert_policy,
        rng=key,
        mode=env_args.mode,
        env_args=env_args,
        n_timesteps=n_steps,
    )
    rows = {"obs": t.raw_obs, "action": t.action, "reward": t.reward[..., 0]}
    rows.update(
        {
            "terminated": t.terminated[..., 0] > 0,
            "truncated": t.truncated[..., 0] > 0,
        }
    )
    rows.update({"next_obs": t.raw_next_obs, "a_expert": t.a_expert})
    streams = {f: np.swapaxes(np.asarray(x), 0, 1) for f, x in rows.items()}
    streams["is_expert"] = np.ones_like(streams["reward"], bool)
    return _whole_episodes(streams, gamma, env, cut=False)


def export(
    state: Any, gamma: float = 0.99, env: str = "env", seed_index: Optional[int] = None
) -> TransitionDataset:
    """The whole episodes in a replay agent's replay (``state`` as its
    ``train`` returned it; ``seed_index`` picks a seed), oldest first, env
    after env. A ring that wrapped has lost its oldest episode's start:
    that episode is left out. The observations are the replay's
    ``raw_obs`` and ``raw_next_obs`` where it keeps them (else, after a
    termination, ``next_obs`` is the reset observation it stores)."""
    replay = state.collector_state.buffer_state
    experience = {k: np.asarray(v) for k, v in whole_rows(replay).items()}
    index, full = np.asarray(replay.current_index), np.asarray(replay.is_full)
    if (index.ndim == 1) != (seed_index is not None):
        raise ValueError("pass seed_index exactly when the state has a seed axis")
    if seed_index is not None:
        experience = {k: v[seed_index] for k, v in experience.items()}
        index, full = index[seed_index], full[seed_index]
    rows, wrapped = int(index), bool(full)
    order = (
        np.roll(np.arange(experience["obs"].shape[1]), -rows)
        if wrapped
        else np.arange(rows)
    )
    flag = lambda k: experience[k][..., 0] > 0  # noqa: E731
    no_expert = np.zeros(experience["reward"].shape[:-1], bool)
    streams = {
        "obs": experience.get("raw_obs", experience["obs"]),
        "action": experience["action"],
        "reward": experience["reward"][..., 0],
        "terminated": flag("terminated"),
        "truncated": flag("truncated"),
        "next_obs": experience.get("raw_next_obs", experience["next_obs"]),
        "is_expert": flag("is_expert") if "is_expert" in experience else no_expert,
        "a_expert": experience.get(
            "a_expert", np.full_like(experience["action"], np.nan)
        ),
    }
    return _whole_episodes(
        {f: x[:, order] for f, x in streams.items()}, gamma, env, wrapped
    )


def _replay_rows(
    data: TransitionDataset, keep_terminal_obs: bool = False
) -> dict[str, np.ndarray]:
    """``data``'s rows in the fields a replay keeps (:func:`init_buffer`)."""
    col = lambda x: np.asarray(x, np.float32)[:, None]  # noqa: E731
    # After a termination collection stores the reset observation
    # (interaction.bootstrap_obs), which ASAC's differential target
    # continues from: here the next episode's first. With
    # keep_terminal_obs, the terminal one, as collection then does.
    after_end = np.roll(data.obs, -1, axis=0)
    reset = data.terminated[:, None] & (not keep_terminal_obs)
    next_obs = np.where(reset, after_end, data.next_obs)
    return {
        "obs": data.obs,
        "action": data.action,
        "reward": col(data.reward),
        "terminated": col(data.terminated),
        "truncated": col(data.truncated),
        "next_obs": next_obs,
        "raw_obs": data.obs,
        "is_expert": col(data.is_expert),
        "a_expert": data.a_expert,
        "raw_next_obs": data.next_obs,
        "return_to_go": col(data.return_to_go),
        "next_action": next_actions(data),
        "seam": np.zeros((len(data.reward), 1), np.float32),
        # No policy of the agent's drew a dataset's actions (BEHAVIOUR_FIELDS).
        "behaviour_loc": np.full(data.action.shape, np.nan, np.float32),
        "behaviour_log_scale": np.full(data.action.shape, np.nan, np.float32),
        "behaviour_log_prob": col(np.full(len(data.reward), np.nan)),
    }


def next_actions(data: TransitionDataset) -> np.ndarray:
    """Each row's next action, its episode's next row's; NaN on an episode's
    last row (a terminal one needs none; a time limit's is unknown)."""
    ends = data.terminated | data.truncated
    after = np.roll(data.action, -1, axis=0)
    return np.where(ends[:, None], np.nan, after).astype(np.float32)


def fill_replay(
    buffer_state: Any, data: TransitionDataset, keep_terminal_obs: bool = False
) -> Any:
    """``buffer_state`` with ``data``'s rows added where adding them one row
    per env at a time, as collection adds its own, would put them: each
    env's replay row gets a contiguous run of ``data``, so a sequence replay
    reads its episodes whole, and its last row is a seam (init_buffer's
    include_seam). A replay already holding rows drops its oldest when full,
    as collection does. After a termination the replay's next observation
    is the reset one, or with ``keep_terminal_obs`` the terminal one
    (``EnvironmentConfig.keep_terminal_obs``).

    The rows go in with one call of flashbax's trajectory add (add_rows,
    which a replay in host memory takes too), the add a replay's ``add``
    makes one row at a time, given each env's whole run: a loop of one add
    per row cost about 20 us per row on a GPU (20 s for a million rows).

    Raises ``ValueError`` when the replay keeps fields ``data`` does not
    hold or of another width, when ``data``'s rows do not divide among its
    envs (flashbax advances every env's row together), or when they
    outnumber its capacity."""
    schema = row_schema(buffer_state)
    rows = _replay_rows(data, keep_terminal_obs)
    n_envs, capacity = jax.tree.leaves(schema)[0].shape[:2]
    missing = sorted(set(schema).difference(set(rows)))
    if missing:
        raise ValueError(f"the replay keeps {missing}, which a dataset does not hold")
    for k, x in schema.items():
        if rows[k].shape[1:] != x.shape[2:]:
            raise ValueError(
                f"replay {k} rows {x.shape[2:]}, dataset {rows[k].shape[1:]}:"
                " the dataset's rows do not fit this agent's environment (was"
                " it recorded in another one?)"
            )
    n = len(data.reward)
    if n % n_envs:
        raise ValueError(f"{n} dataset rows do not divide among {n_envs} envs")
    if n > n_envs * capacity:
        raise ValueError(f"{n} dataset rows, a replay of {n_envs * capacity}")

    def stream(k: str) -> jax.Array:  # [n_envs, n // n_envs, ...]
        x = rows[k].reshape(n_envs, n // n_envs, *rows[k].shape[1:])
        return jnp.asarray(x, schema[k].dtype)

    streams = {k: stream(k) for k in schema}
    if "seam" in streams:
        streams["seam"] = streams["seam"].at[:, -1].set(1.0)
    return add_rows(buffer_state, streams)


def save(data: TransitionDataset, path: str) -> None:
    """Write ``data`` to ``path``, through a temporary file renamed, so an
    interrupted save leaves no partial file there."""
    meta = {"format": FORMAT, "version": VERSION, "gamma": data.gamma, "env": data.env}
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(f"{path}.tmp", "wb") as f:
        arrays = {k: getattr(data, k) for k in FIELDS}
        np.savez(f, meta=np.asarray(json.dumps(meta)), **arrays)
    os.replace(f"{path}.tmp", path)


def load(path: str) -> TransitionDataset:
    """The dataset :func:`save` wrote to ``path``; raises ``ValueError`` on
    another format or version. ``return_to_go`` and ``episode`` are
    recomputed from the rows."""
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(str(archive["meta"]))
        if (meta.get("format"), meta.get("version")) != (FORMAT, VERSION):
            raise ValueError(f"{path} is not a {FORMAT} v{VERSION} file")
        rows = {k: archive[k] for k in FIELDS[:8]}
    return TransitionDataset(**rows, gamma=float(meta["gamma"]), env=str(meta["env"]))


__all__ = ["TransitionDataset", "export", "fill_replay", "load", "record", "save"]

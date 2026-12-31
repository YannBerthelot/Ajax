"""Replay rows that store each observation once.

A row's next observation is, almost always, the observation of the row its
env writes next: only where the two differ (an episode cut by a time limit,
whose row keeps the final observation; a dataset's terminal row; the seam
after a prefill) must the row keep its own. So the ring keeps obs alone
and, per row, final_slot: 0 where the next observation is the following
row's, else 1 + its place in a small ring of final observations per env
(FinalObservations). The newest row's next observation, whose
successor is not written yet, waits in pending. Reading a row rebuilds
its next_obs from those, the same values the row was given: batches are
those of a replay storing next_obs whole.

Which rows need their own is found when the next row is written, by
comparing its observation with the pending one bit for bit, so every writer
(collection, a prefill, a dataset) is served alike. The final observations
kept per env are bounded (final_share of the ring's rows): a run whose
rows need more would read wrong next observations, so the replay counts it
(overflow) and the train call refuses its result
(check_final_observations).
"""

from __future__ import annotations

import math
from typing import Any, Optional

import chex
import jax
import jax.numpy as jnp
import numpy as np
from flashbax.buffers.trajectory_buffer import TrajectoryBufferState
from flax import struct

from ajax.buffers.host import is_on_host
from ajax.buffers.packed import PackedRows
from ajax.user_warnings import warn_user

#: The ring field naming each row's final observation (0: none).
FINAL_SLOT = "final_slot"
#: The row fields holding an observation, which a ring of packed pixels
#: keeps 8 cells to a byte.
OBSERVATION_FIELDS = ("obs", "next_obs")


class FinalObservations(struct.PyTreeNode):
    """The next observations a replay's rows cannot read off the row after.

    Attributes:
        pending: [n_envs, dim] the newest row's next observation.
        values: [n_envs, K, dim] the final observations, a ring per env.
        owner: [n_envs, K] the slot of the row each belongs to (-1: none).
        head: [n_envs] the next position each env's ring writes.
        overflow: whether a final observation was overwritten while its row
            was still in the replay (check_final_observations).
    """

    pending: jax.Array
    values: jax.Array
    owner: jax.Array
    head: jax.Array
    overflow: jax.Array


class PackedPixels(struct.PyTreeNode):
    """A ring keeping boolean observations (MinAtar's images) 8 cells to a
    byte, jnp.packbits' order: an eighth of their bytes, the same cells.

    Attributes:
        width: The cells of one observation, which its packed bytes cannot
            tell (a last byte's padding bits are zeros, as cells may be).
    """

    width: int = struct.field(pytree_node=False)


#: int16's largest magnitude: clip times 10 to the power of decimals must fit it.
INT16_MAX = 32767
#: float16's largest finite value: a clip beyond it would store infinities.
FLOAT16_MAX = 65504.0


class RoundedObservations(struct.PyTreeNode):
    """A ring keeping float observations rounded to a number of decimal places,
    after a clamp to [-clip, clip], as int16 fixed point (the value times
    10 to the power of decimals): half float32's bytes, read back as float32
    (Grossman and Plancher, "Just Round", ICRA 2023, its SAC setting by
    default). decimals
    None keeps them as float16 instead: the same bytes, a step relative to
    the value (2^-11 of it) rather than fixed, for observations too large
    for int16's range at a useful step (Humanoid's contact forces, in the
    thousands). The stored values are not the env's: an exploratory option,
    which confirmatory runs leave off.

    Attributes:
        clipped: [dim] the values the clamp changed so far, per dimension,
            counted on each written row's obs.
    """

    clipped: jax.Array
    decimals: Optional[int] = struct.field(pytree_node=False, default=2)
    clip: float = struct.field(pytree_node=False, default=127.0)

    def __post_init__(self) -> None:
        if self.decimals is None:
            if not 0 < self.clip <= FLOAT16_MAX:
                raise ValueError(
                    f"float16 observations keep clip within float16's"
                    f" {FLOAT16_MAX}: clip={self.clip}."
                )
        elif not self.clip > 0 or self.clip * 10**self.decimals > INT16_MAX:
            raise ValueError(
                f"Rounded observations keep clip * 10**decimals within int16's"
                f" {INT16_MAX}: clip={self.clip}, decimals={self.decimals}."
            )

    @property
    def dtype(self) -> Any:
        return jnp.int16 if self.decimals is not None else jnp.float16

    def describe(self) -> str:
        kept = (
            "as float16"
            if self.decimals is None
            else f"rounded to {self.decimals} decimals"
        )
        return f"{kept} within +-{self.clip}"


def round_observations(
    x: Any, decimals: Optional[int], clip: float, xp: Any = jnp
) -> Any:
    """x clamped to [-clip, clip], as int16 hundredths (decimals=2), or as
    float16 (decimals None); xp: the array module (NumPy for a checkpoint's
    rows, read host-side)."""
    clamped = xp.clip(xp.asarray(x, xp.float32), -clip, clip)
    if decimals is None:
        return clamped.astype(xp.float16)
    return xp.round(clamped * xp.float32(10**decimals)).astype(xp.int16)


def unround_observations(q: Any, decimals: Optional[int], xp: Any = jnp) -> Any:
    """The float32 values q stands for. For int16 fixed point, a product,
    which NumPy and XLA round alike (XLA computes a division by a constant
    as a product by its reciprocal, an ulp from NumPy's quotient)."""
    if decimals is None:
        return q.astype(xp.float32)
    return q.astype(xp.float32) * xp.float32(10.0**-decimals)


@chex.dataclass(frozen=True)
class ReplayState(TrajectoryBufferState):
    """A replay's ring, with how its rows are laid out beyond flashbax's.

    Attributes:
        finals: the final observations of a ring storing each observation
            once (None: its rows keep next_obs whole).
        pixels: how a ring packs boolean observations (None: as they are).
        rounded: how a ring rounds float observations (None: float32).
        priorities: each row's priority, a prioritised replay's
            (ajax.buffers.priorities.SumTree; None: rows drawn uniformly).
    """

    finals: Optional[FinalObservations] = None
    pixels: Optional[PackedPixels] = None
    rounded: Optional[RoundedObservations] = None
    priorities: Optional[Any] = None


def stores_obs_once(buffer_state: Any) -> bool:
    """Whether a replay's rows take their next observation from the next row."""
    return getattr(buffer_state, "finals", None) is not None


def packs_pixels(buffer_state: Any) -> bool:
    """Whether a replay keeps its boolean observations 8 cells to a byte."""
    return getattr(buffer_state, "pixels", None) is not None


def rounds_obs(buffer_state: Any) -> bool:
    """Whether a replay keeps its observations rounded (RoundedObservations)."""
    return getattr(buffer_state, "rounded", None) is not None


def has_own_layout(buffer_state: Any) -> bool:
    """Whether a replay's rows are written and read through this module."""
    return (
        stores_obs_once(buffer_state)
        or packs_pixels(buffer_state)
        or rounds_obs(buffer_state)
    )


def pack_rows(buffer_state: Any, rows: dict) -> dict:
    """rows' observations as the replay keeps them: packed where it packs
    pixels (each cell a bit, of a row's value cast to bool), rounded where it
    rounds them."""
    if rounds_obs(buffer_state):
        spec = buffer_state.rounded
        pack = lambda x: round_observations(x, spec.decimals, spec.clip)  # noqa: E731
    elif packs_pixels(buffer_state):
        pack = lambda x: jnp.packbits(x.astype(jnp.bool_), axis=-1)  # noqa: E731
    else:
        return rows
    return {k: pack(v) if k in OBSERVATION_FIELDS else v for k, v in rows.items()}


def count_clipped(buffer_state: Any, rows: dict) -> Any:
    """buffer_state, its count of clamped values (RoundedObservations) raised
    by those of rows' obs [n_envs, T, dim]."""
    if not rounds_obs(buffer_state):
        return buffer_state
    spec = buffer_state.rounded
    clipped = jnp.sum(jnp.abs(rows["obs"]) > spec.clip, axis=(0, 1))
    return buffer_state.replace(
        rounded=spec.replace(clipped=spec.clipped + clipped.astype(spec.clipped.dtype))
    )


def unpack_rows(buffer_state: Any, rows: dict) -> dict:
    """rows read from the replay, their observations unpacked to bool, or
    back to float32 where it rounds them."""
    if rounds_obs(buffer_state):
        decimals = buffer_state.rounded.decimals
        unround = lambda x: unround_observations(x, decimals)  # noqa: E731
        return {
            k: unround(v) if k in OBSERVATION_FIELDS else v for k, v in rows.items()
        }
    if not packs_pixels(buffer_state):
        return rows
    width = buffer_state.pixels.width

    def unpack(x: jax.Array) -> jax.Array:
        return jnp.unpackbits(x, axis=-1, count=width).astype(jnp.bool_)

    return {k: unpack(v) if k in OBSERVATION_FIELDS else v for k, v in rows.items()}


#: The rows per env up to which a ring keeps a final observation for every
#: row, so that it never overflows: small rings (short runs, tests, probes)
#: may end an episode at every row, and cost little.
EVERY_ROW_UP_TO = 4096
#: The final observations kept beyond the share: where an expert's prefill
#: stops and collection starts, up to two more than the time limit accounts
#: for (the prefill's last row, an episode cut soon after the one before).
SEAM_ROOM = 16


def final_rows(rows_per_env: int, share: float) -> int:
    """The final observations a ring of rows_per_env rows keeps per env:
    share of its rows and SEAM_ROOM, and one per row up to EVERY_ROW_UP_TO
    rows."""
    shared = math.ceil(rows_per_env * share) + SEAM_ROOM
    return max(min(rows_per_env, EVERY_ROW_UP_TO), shared)


def empty_finals(n_envs: int, kept: int, observation: jax.Array) -> FinalObservations:
    """No final observation yet, kept of them per env, shaped as observation."""
    return FinalObservations(
        pending=jnp.zeros((n_envs, *observation.shape), observation.dtype),
        values=jnp.zeros((n_envs, kept, *observation.shape), observation.dtype),
        owner=jnp.full((n_envs, kept), -1, jnp.int32),
        head=jnp.zeros((n_envs,), jnp.int32),
        overflow=jnp.zeros((), jnp.bool_),
    )


def _same_bits(a: jax.Array, b: jax.Array) -> jax.Array:
    """Whether a and b hold the same bits along their last axis (NaNs and
    signed zeros included: the rebuilt value must be the stored one)."""
    if not jnp.issubdtype(a.dtype, jnp.floating):  # bool, packed pixels
        return jnp.all(a == b, axis=-1)
    unsigned = {2: jnp.uint16, 4: jnp.uint32, 8: jnp.uint64}[a.dtype.itemsize]
    bits = lambda x: jax.lax.bitcast_convert_type(x, unsigned)  # noqa: E731
    return jnp.all(bits(a) == bits(b), axis=-1)


def _read(ring: jax.Array, rows: jax.Array) -> jax.Array:
    """A device ring's rows at flat indices env * C + slot."""
    return ring.reshape(-1, *ring.shape[2:])[rows]


def record_successors(before: Any, after: Any, rows: dict) -> Any:
    """after, the device replay before with rows [n_envs, T, ...] written
    after each env's newest row (all but their final_slot), given the rows'
    next observations: those that are not their successor's observation (the
    newest row's before them included) kept as final observations, the last
    one pending (successor_names). final_slot is read once, then written
    once, from what was read: XLA copies the whole column at every step
    otherwise, not knowing that the read comes first."""
    final_slot = before.experience[FINAL_SLOT]
    n_envs, length = rows["obs"].shape[:2]
    finals, positions, names = successor_names(
        before, rows, lambda at: _read(final_slot, at)[..., 0]
    )
    final_slot = final_slot.at[
        jnp.repeat(jnp.arange(n_envs), length + 1), positions.reshape(-1)
    ].set(
        names.reshape(-1, 1).astype(final_slot.dtype), mode="drop", unique_indices=True
    )
    experience = {**after.experience, FINAL_SLOT: final_slot}
    return after.replace(experience=experience, finals=finals)


def successor_names(before: Any, rows: dict, read_names: Any) -> tuple:
    """The final observations of the replay before once rows [n_envs, T,
    ...] are written after each env's newest row, and the final_slot to
    write, [n_envs, T + 1] each: positions, the row before them (or past
    the ring, writing nothing, where it keeps its name) then the new rows,
    and their names. read_names(at) reads before's final_slot at flat
    rows at [n_envs, T + 1], once, before any write."""
    finals: FinalObservations = before.finals
    obs, nexts = rows["obs"], rows["next_obs"]  # [n_envs, T, dim]
    n_envs, held = jax.tree.leaves(before.experience)[0].shape[:2]
    length = obs.shape[1]
    # Each candidate: a next observation, the row it belongs to, and the
    # observation that follows it. The first is the newest row before the add.
    had_rows = before.is_full | (before.current_index > 0)
    # The rows' slots: the add writes them from before's write position on.
    slots = (before.current_index + jnp.arange(length)) % held
    previous_slot = (before.current_index - 1) % held
    values = jnp.concatenate([finals.pending[:, None], nexts[:, :-1]], axis=1)
    owners = jnp.concatenate([previous_slot[None], slots[:-1]])
    owners = jnp.broadcast_to(owners, (n_envs, length))
    differs = ~_same_bits(values, obs)  # [n_envs, T]
    differs = differs.at[:, 0].set(differs[:, 0] & had_rows)
    rank = jnp.cumsum(differs, axis=1) - 1
    kept = finals.owner.shape[1]
    places = (finals.head[:, None] + rank) % kept
    envs = jnp.broadcast_to(jnp.arange(n_envs)[:, None], (n_envs, length))
    # A place is still in use where its row is in the replay and names it.
    previous_owner = jnp.take_along_axis(finals.owner, places, axis=1)
    owner_rows = envs * held + jnp.maximum(previous_owner, 0)
    # The first one twice: XLA repeats a read of a single value in each of its
    # uses whatever the barrier below (jaxlib 0.10.2), one env's case.
    owner_rows = jnp.concatenate([owner_rows, owner_rows[:, :1]], axis=1)
    named = read_names(owner_rows)
    written_over = (previous_owner - before.current_index) % held < length
    # One read, not one fused into each of its uses, some after the write.
    named = jax.lax.optimization_barrier(named)[:, :length]
    in_use = (previous_owner >= 0) & ~written_over & (named == places + 1)
    added = jnp.sum(differs, axis=1)
    overflow = jnp.any(differs & in_use) | jnp.any(added > kept)
    # A place in use keeps its final observation (the run is refused), which
    # makes the write of the names depend on the read above.
    recorded = differs & ~in_use
    # Each new row names its final observation, or none (0). The row before
    # them is written only where it has one now, else past the ring: nothing
    # (so too where the rows fill the ring and one took its slot).
    names = jnp.where(recorded, places + 1, 0)
    names = jnp.concatenate([names, jnp.zeros_like(names[:, :1])], axis=1)
    before_them = jnp.where(recorded[:, :1] & (length < held), previous_slot, held)
    new = jnp.broadcast_to(slots, (n_envs, length))
    drop = jnp.where(recorded, places, kept)  # past the ring: dropped
    finals = finals.replace(
        pending=nexts[:, -1],
        values=finals.values.at[envs, drop].set(values, mode="drop"),
        owner=finals.owner.at[envs, drop].set(owners, mode="drop"),
        head=(finals.head + added) % kept,
        overflow=finals.overflow | overflow,
    )
    return finals, jnp.concatenate([before_them, new], axis=1), names


def read_rows(buffer_state: Any, rows: jax.Array) -> dict:
    """The fields of the rows at flat indices env * C + slot (any shape),
    with each row's next observation as it was written. A ring of words in
    host memory (ajax.buffers.packed) is read in one gather, the rows' next
    ones included."""
    experience = buffer_state.experience
    packed = isinstance(experience, PackedRows)
    if not stores_obs_once(buffer_state):
        if packed:
            return unpack_rows(buffer_state, dict(experience.gathered(rows)))
        return unpack_rows(
            buffer_state, {k: _read(v, rows) for k, v in experience.items()}
        )
    finals: FinalObservations = buffer_state.finals
    held = jax.tree.leaves(experience)[0].shape[1]
    env, slot = rows // held, rows % held
    after = env * held + (slot + 1) % held
    if packed:
        both = experience.gathered(jnp.stack([rows, after]))
        fields = {k: v[0] for k, v in both.items()}
        following = both["obs"][1]
    else:
        fields = {k: _read(v, rows) for k, v in experience.items()}
        following = _read(experience["obs"], after)
    named = fields.pop(FINAL_SLOT)[..., 0]
    newest = slot == (buffer_state.current_index - 1) % held
    final = finals.values[env, jnp.maximum(named - 1, 0)]
    pending = finals.pending[env]
    expand = lambda m: m.reshape(m.shape + (1,) * (following.ndim - m.ndim))  # noqa: E731
    next_obs = jnp.where(
        expand(named > 0), final, jnp.where(expand(newest), pending, following)
    )
    return unpack_rows(buffer_state, {**fields, "next_obs": next_obs})


#: The share of its rows a replay keeps final observations for where its env
#: declares no time limit, and the most automatic_share gives.
UNKNOWN_LIMIT_SHARE = 0.1


def automatic_share(time_limit: Optional[int]) -> Optional[float]:
    """The share of a ring's rows that can need a final observation on an env
    whose time limit cuts an episode after time_limit steps: two cut
    episodes of an env end at least that many rows apart, so a ring of C
    rows holds at most ceil(C / time_limit) of their ends (final_rows adds
    room for seams). UNKNOWN_LIMIT_SHARE, a heuristic, for a limit of None,
    not known. None, next_obs stored whole, for a limit under 10 steps,
    whose final observations, kept on the device, would cost too much."""
    if time_limit is None:
        return UNKNOWN_LIMIT_SHARE
    share = 1 / max(time_limit, 1)
    return share if share <= UNKNOWN_LIMIT_SHARE else None


def check_final_observations(buffer_state: Any) -> None:
    """Raise once a replay's rows needed more final observations than it
    keeps: its batches may then read wrong next observations. It waits for
    the state. Reads it through callbacks: the training loop calls it
    between its chunks, under the seeds' vmap."""
    if not stores_obs_once(buffer_state):
        return
    overflowed: list = []
    jax.debug.callback(
        lambda x: overflowed.append(np.any(x)), buffer_state.finals.overflow
    )
    jax.effects_barrier()
    if not any(overflowed):
        return
    rows = buffer_state.experience
    held, kept = rows["truncated"].shape[-2], buffer_state.finals.owner.shape[-1]

    def flagged(name: str) -> jax.Array:
        flags = rows[name]
        if is_on_host(flags):
            flags = jax.device_put(flags, jax.memory.Space.Device)
        return flags[..., 0] > 0

    cut = jnp.sum(flagged("truncated") & ~flagged("terminated"), axis=-1)
    written = jnp.where(buffer_state.is_full, held, buffer_state.current_index)
    rates: list = []
    jax.debug.callback(
        lambda cut, written: rates.append(
            np.max(np.maximum(np.max(cut, axis=-1), kept + 1) / written)
        ),
        cut,
        written,
    )
    jax.effects_barrier()
    # Half as much again: the rows to come may end episodes more often.
    enough = math.ceil(150 * max(rates)) / 100
    advice = "None (each row then stores its next_obs)"
    if enough <= 0.5:
        advice = f"{enough} or more, or {advice}"
    raise ValueError(
        f"This run's replay keeps final observations for {kept} of its {held} rows"
        " per env, and its episodes were cut more often than that: the env"
        " truncates them more often than its time limit does, or"
        " replay_final_share is set too low. Some next observations were"
        " overwritten, so the run stops. Pass replay_final_share="
        f"{advice}. A run saved before this (checkpoint_path) resumes with it."
    )


def clipped_observations(buffer_state: Any) -> Optional[np.ndarray]:
    """The values each observation dimension's clamp changed in a rounding
    replay (RoundedObservations), summed over seeds; None for another."""
    if not rounds_obs(buffer_state):
        return None
    clipped = np.asarray(buffer_state.rounded.clipped)
    return clipped.reshape(-1, clipped.shape[-1]).sum(axis=0)


def warn_clipped_observations(buffer_state: Any) -> None:
    """Warn, naming the dimensions, when a rounding replay clamped values:
    their stored rows differ from the env's by more than the rounding."""
    clipped = clipped_observations(buffer_state)
    if clipped is None or not clipped.any():
        return
    spec = buffer_state.rounded
    dims = {int(d): int(clipped[d]) for d in np.flatnonzero(clipped)}
    warn_user(
        f"The replay clamped observation values to +-{spec.clip} before"
        f" storing them {spec.describe()}: values clamped per dimension"
        f" {dims}. Raise replay_obs_clip, store float16, or store float32."
    )

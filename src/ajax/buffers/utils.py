from typing import Any, Callable, NamedTuple, Optional

import chex
import flashbax as fbx
import jax
import jax.numpy as jnp
import numpy as np
from flashbax.buffers import trajectory_buffer
from flashbax.buffers.trajectory_buffer import (
    TrajectoryBufferSample,
)
from flashbax.buffers.trajectory_buffer import init as init_ring
from jax.tree_util import Partial as partial

from ajax.buffers.host import HOST, is_on_host
from ajax.buffers.packed import PackedRows, empty_packed_rows, host_fields, packed_like
from ajax.buffers.priorities import draw_leaves, empty_tree, grown_tree, set_leaves
from ajax.buffers.successors import (
    FINAL_SLOT,
    FLOAT16_MAX,
    OBSERVATION_FIELDS,
    PackedPixels,
    ReplayState,
    RoundedObservations,
    count_clipped,
    empty_finals,
    final_rows,
    has_own_layout,
    pack_rows,
    packs_pixels,
    read_rows,
    record_successors,
    rounds_obs,
    stores_obs_once,
    successor_names,
)
from ajax.controller import feature_width
from ajax.environments.utils import check_env_is_gymnax, get_state_action_shapes
from ajax.random_keys import derive_key, split_carry_first
from ajax.state import EnvironmentConfig
from ajax.types import BufferType, NormalizationInfo
from ajax.utils import REWARD_CLIP, online_normalize


@chex.dataclass(frozen=True)
class TwoBufferState(ReplayState):
    """A replay's ring, which collection writes and evicts from, beside a ring
    of rows that stay for the whole run (RLPD's offline buffer, DDPGfD's
    demonstrations). The readers of a replay see the first ring; sampling
    reads both (sample_two_buffers).

    Attributes:
        retained: The ring of kept rows, with the first ring's fields.
        share: The share of each batch drawn from it, exact in every batch;
            None: each row of a batch is drawn over the rows of both rings
            alike, so the share falls as the first ring fills.
    """

    retained: Any = None
    share: Optional[float] = None


def written_rows(buffer_state: Any) -> jax.Array:
    """The rows per env a ring holds: those written, up to its length."""
    held = jax.tree.leaves(buffer_state.experience)[0].shape[1]
    return jnp.where(buffer_state.is_full, held, buffer_state.current_index)


def empty_ring_like(buffer_state: Any, rows_per_env: int) -> Any:
    """An empty ring of rows_per_env rows, with buffer_state's row fields,
    each row keeping its next observation whole (ajax.buffers.successors):
    rows written in one go (a dataset, an expert's prefill) seldom follow
    each other."""

    def empty(values: jax.Array) -> jax.Array:
        shape = (values.shape[0], rows_per_env, *values.shape[2:])
        return jnp.zeros(shape, values.dtype)

    state = buffer_state.replace(
        experience=jax.tree.map(empty, row_schema(buffer_state)),
        current_index=jnp.zeros_like(buffer_state.current_index),
        is_full=jnp.zeros_like(buffer_state.is_full),
    )
    if isinstance(state, ReplayState):
        state = state.replace(finals=None, pixels=None, rounded=None, priorities=None)
    return state


def whole_rows(buffer_state: Any) -> dict:
    """Every slot's fields, each row with its next_obs (rebuilt where the
    ring takes it from the next row), over the seed axes of current_index:
    the ring as a replay storing next_obs whole holds it. Host-side."""
    if not has_own_layout(buffer_state):
        return dict(buffer_state.experience)

    def one(state: Any) -> dict:
        n_envs, held = jax.tree.leaves(state.experience)[0].shape[:2]
        rows = read_rows(state, jnp.arange(n_envs * held).reshape(n_envs, held))
        # A slot not written yet holds zeros, as a stored ring's does.
        written = state.is_full | (jnp.arange(held) < state.current_index)
        next_obs = rows["next_obs"]
        mask = written.reshape((1, held) + (1,) * (next_obs.ndim - 2))
        return {**rows, "next_obs": jnp.where(mask, next_obs, jnp.zeros_like(next_obs))}

    for _ in range(jnp.ndim(buffer_state.current_index)):
        one = jax.vmap(one)
    return one(buffer_state)


def row_schema(buffer_state: Any) -> dict:
    """The fields a replay's writers give each row, by a value of their shape
    and dtype: its ring's, with next_obs where the ring takes it from
    the next row and observations unpacked where it packs them
    (ajax.buffers.successors)."""
    experience = buffer_state.experience
    if isinstance(experience, PackedRows):  # its shapes: no row is read
        experience = experience.schema()
    experience = dict(experience)
    if FINAL_SLOT in experience:
        del experience[FINAL_SLOT]
        experience["next_obs"] = experience["obs"]
    if packs_pixels(buffer_state):
        width = buffer_state.pixels.width
        for name in OBSERVATION_FIELDS:
            shape = (*experience[name].shape[:-1], width)
            experience[name] = jax.ShapeDtypeStruct(shape, jnp.bool_)
    if rounds_obs(buffer_state):
        for name in OBSERVATION_FIELDS:
            experience[name] = jax.ShapeDtypeStruct(experience[name].shape, jnp.float32)
    return experience


def with_retained_rows(
    buffer_state: Any, retained: Any, share: Optional[float]
) -> TwoBufferState:
    """buffer_state, its next batches also drawing from the ring retained."""
    if isinstance(buffer_state, TwoBufferState):
        raise ValueError("A replay keeps one ring of retained rows.")
    return TwoBufferState(
        experience=buffer_state.experience,
        current_index=buffer_state.current_index,
        is_full=buffer_state.is_full,
        finals=getattr(buffer_state, "finals", None),
        pixels=getattr(buffer_state, "pixels", None),
        rounded=getattr(buffer_state, "rounded", None),
        retained=retained,
        share=share,
    )


def sample_two_buffers(
    sample: Callable, state: Any, key: jax.Array
) -> TrajectoryBufferSample:
    """sample(state, key) on a plain ring. On a TwoBufferState, one draw from
    each ring, kept row by row: the first rows of the batch from the retained
    ring where a share is fixed (RLPD's N/2 from each), else each row with the
    retained ring's share of the rows held."""
    online = sample(state, key).experience
    if not isinstance(state, TwoBufferState):
        return TrajectoryBufferSample(experience=online)
    retained_key = derive_key(key, "retained_rows")
    retained = sample(state.retained, retained_key).experience
    if REPLAY_SLOT in retained:
        # Below the first ring's slots, which name other rows.
        retained = {**retained, REPLAY_SLOT: -1 - retained[REPLAY_SLOT]}
    size = jax.tree.leaves(online)[0].shape[0]
    if state.share is None:
        kept, written = written_rows(state.retained), written_rows(state)
        share_key = derive_key(key, "retained_share")
        from_retained = jax.random.uniform(share_key, (size,)) < kept / (kept + written)
    else:
        from_retained = jnp.arange(size) < jnp.round(state.share * size)

    def choose(new: jax.Array, old: jax.Array) -> jax.Array:
        mask = from_retained.reshape((size,) + (1,) * (new.ndim - 1))
        return jnp.where(mask, old, new)

    return TrajectoryBufferSample(experience=jax.tree.map(choose, online, retained))


#: A row's fields about the state its target looks ahead to, which an n-step
#: row takes from the step that state follows.
_FIELDS_AHEAD = (
    "terminated",
    "truncated",
    "next_obs",
    "next_a_expert",
    "raw_next_obs",
    "next_action",
)


def n_step_rows(
    window: Any, gamma: float, reward_stats: Optional[NormalizationInfo] = None
) -> dict:
    """One row per window of consecutive steps (batch, n, ...): the first step's
    state and action, the discounted sum of the rewards from there, and the
    state n steps ahead or at the episode's end, whichever comes first, as the
    row's next state and flags. A seam ends a window as an episode's end does.
    bootstrap_discount is gamma to the power of the steps summed, which the
    target's bootstrap takes in place of gamma. With reward_stats, a
    reward normaliser's statistics, each reward is divided by them and
    clipped before the sum, as collection clips each one (SB3's
    NStepReplayBuffer normalises its rewards before summing them)."""
    ended = (window["terminated"] > 0) | (window["truncated"] > 0)
    if "seam" in window:
        ended = ended | (window["seam"] > 0)
    # The rows the sum reaches: up to the first end, included.
    before_end = jnp.logical_not(ended).astype(jnp.float32)
    reached = jnp.cumprod(
        jnp.concatenate([jnp.ones_like(before_end[:, :1]), before_end[:, :-1]], axis=1),
        axis=1,
    )
    powers = gamma ** jnp.arange(reached.shape[1], dtype=jnp.float32)
    steps = jnp.sum(reached, axis=1)
    last = steps[:, 0].astype(jnp.int32) - 1
    rows = jax.tree.map(lambda field: field[:, 0], window)
    for name in _FIELDS_AHEAD:
        if name in window:
            rows[name] = window[name][jnp.arange(last.shape[0]), last]
    rewards = window["reward"]
    if reward_stats is not None:
        rewards = normalized_rewards(rewards, reward_stats)
    rows["reward"] = jnp.sum(reached * powers[None, :, None] * rewards, axis=1)
    rows["bootstrap_discount"] = gamma**steps
    return rows


def rows_on_host(buffer_state: Any) -> bool:
    """Whether a replay keeps its rows in host memory (ajax.buffers.host)."""
    return is_on_host(jax.tree.leaves(buffer_state.experience)[0])


def add_rows(buffer_state: Any, rows: Any) -> Any:
    """flashbax's trajectory add of rows [n_envs, T, ...] after each env's
    last row, on a ring in device or host memory. On the host, the rows are
    scattered into its ring of words (ajax.buffers.packed) at the slots
    flashbax writes, and the write position advances as flashbax's does. A
    ring storing each observation once takes the rows' next_obs apart, and
    one packing pixels packs the rows' observations, and one rounding them
    rounds them and counts the values its clamp changed
    (ajax.buffers.successors). A prioritised replay gives the rows the
    largest priority so far (Schaul et al. 2016, Algorithm 1, line 6)."""
    if prioritises(buffer_state):
        length = jax.tree.leaves(rows)[0].shape[1]
        stored = add_rows(buffer_state.replace(priorities=None), rows)
        return stored.replace(
            priorities=_new_rows_at_max_priority(buffer_state, length)
        )
    buffer_state = count_clipped(buffer_state, rows)
    rows = pack_rows(buffer_state, rows)
    if isinstance(buffer_state.experience, PackedRows):
        return _add_packed_rows(buffer_state, rows)
    if stores_obs_once(buffer_state):
        stored = {k: v for k, v in rows.items() if k != "next_obs"}
        fields = {k: v for k, v in buffer_state.experience.items() if k != FINAL_SLOT}
        after = trajectory_buffer.add(buffer_state.replace(experience=fields), stored)
        return record_successors(buffer_state, after, rows)
    return trajectory_buffer.add(buffer_state, rows)


def _add_packed_rows(buffer_state: Any, rows: dict) -> Any:
    """add_rows on a ring of words in host memory: the rows in one scatter.
    A ring storing each observation once first reads the final observations'
    names in use (successor_names) in one gather, then writes the new rows'
    names with their rows, and the name of the row before them in a scatter
    of its own, made first: it depends on the read, so that both writes
    follow it (a write XLA may order before the read copies the whole ring;
    one row's own name is a constant 0)."""
    packed: PackedRows = buffer_state.experience
    n_envs, held = packed.words.shape[:2]
    length = jax.tree.leaves(rows)[0].shape[1]
    slots = (jnp.arange(length) + buffer_state.current_index) % held
    envs = jnp.repeat(jnp.arange(n_envs), length)
    once = stores_obs_once(buffer_state)
    if once:
        finals, positions, names = successor_names(
            buffer_state, rows, lambda at: packed.gathered(at)[FINAL_SLOT][..., 0]
        )
        before = positions[:, 0]  # past the ring where it keeps its name
        packed = packed.word_written(
            FINAL_SLOT, jnp.arange(n_envs), before, names[:, 0]
        )
        rows = {k: v for k, v in rows.items() if k != "next_obs"}
        name_dtype = packed.schema()[FINAL_SLOT].dtype
        rows[FINAL_SLOT] = names[:, 1:, None].astype(name_dtype)
    flat = jax.tree.map(lambda x: x.reshape(n_envs * length, *x.shape[2:]), rows)
    packed = packed.written(envs, jnp.tile(slots, n_envs), flat)
    index = buffer_state.current_index + length
    after = buffer_state.replace(
        experience=packed,
        current_index=index % held,
        is_full=buffer_state.is_full | (index >= held),
    )
    return after.replace(finals=finals) if once else after


def prioritises(buffer_state: Any) -> bool:
    """Whether a replay draws its rows by priority (with_priorities)."""
    return getattr(buffer_state, "priorities", None) is not None


def with_priorities(buffer_state: Any) -> ReplayState:
    """buffer_state, its rows drawn by priority from now on: a leaf per
    slot of its ring (ajax.buffers.priorities), every one empty, as the ring
    holds no row yet."""
    if not isinstance(buffer_state, ReplayState):  # flashbax's own: rows only
        buffer_state = ReplayState(
            experience=buffer_state.experience,
            current_index=buffer_state.current_index,
            is_full=buffer_state.is_full,
        )
    n_envs, held = jax.tree.leaves(buffer_state.experience)[0].shape[:2]
    return buffer_state.replace(priorities=empty_tree(n_envs * held))


def _new_rows_at_max_priority(buffer_state: Any, length: int) -> Any:
    """buffer_state's priorities with the leaves of the length rows per env
    written after each env's last at the largest leaf so far."""
    n_envs, held = jax.tree.leaves(buffer_state.experience)[0].shape[:2]
    slots = (buffer_state.current_index + jnp.arange(length)) % held
    leaves = (slots[:, None] * n_envs + jnp.arange(n_envs)).reshape(-1)
    tree = buffer_state.priorities
    return set_leaves(tree, leaves, jnp.full(leaves.shape, tree.max_leaf))


def with_row_priorities(buffer_state: Any, slots: jax.Array, leaves: jax.Array) -> Any:
    """buffer_state, the rows at REPLAY_SLOT slots given the leaves leaves
    (their priorities to the power alpha)."""
    return buffer_state.replace(
        priorities=set_leaves(buffer_state.priorities, slots, leaves)
    )


def drawn_rows(
    buffer_state: Any, key: jax.Array, batch_size: int, length: int
) -> jax.Array:
    """The rows flashbax's trajectory sample (period 1) reads for key, as
    the flat index env * C + slot of each window's rows, [batch_size,
    length]: its draws, in its order, from its keys (its two splits, each
    split(key)[1], are fold_in(key, 1) under partitionable threefry)."""
    n_envs, held = jax.tree.leaves(buffer_state.experience)[0].shape[:2]
    max_time = jnp.where(buffer_state.is_full, held, buffer_state.current_index)
    head = jnp.where(buffer_state.is_full, buffer_state.current_index, 0)
    max_start = max_time - length
    num_valid_items = jnp.where(max_start >= 0, max_start + 1, 0)
    key, items_key = split_carry_first(key, 1)
    _, batch_key = split_carry_first(key, 1)
    item = jax.random.randint(items_key, (batch_size,), 0, num_valid_items)
    env = jax.random.randint(batch_key, (batch_size,), 0, n_envs)
    slots = ((head + item) % held)[:, None] + jnp.arange(length)
    return env[:, None] * held + slots % held


#: The field a sample of rows alone adds: each row's place in its ring, slot *
#: n_envs + env, the same each time the row is drawn, whatever its values
#: round to. A ring's growth (size_ring) keeps it; after a wrap, the row
#: written over the slot takes it. A draw per row seeds on it (CHEQ's masks).
REPLAY_SLOT = "replay_slot"

#: The field a prioritised replay's sample adds: the probability P(i) each
#: row was drawn with (Schaul et al. 2016, eq. 1).
REPLAY_PROBABILITY = "replay_probability"


def ring_slots(buffer_state: Any) -> jax.Array:
    """Each slot's REPLAY_SLOT, [n_envs, C], laid out as the ring's rows."""
    n_envs, held = jax.tree.leaves(buffer_state.experience)[0].shape[:2]
    return jnp.arange(held)[None, :] * n_envs + jnp.arange(n_envs)[:, None]


def slots_of(buffer_state: Any, rows: jax.Array) -> jax.Array:
    """ring_slots of the rows at flat indices env * C + slot, computed from
    them: building the whole ring's at every sample costs time with its length."""
    n_envs, held = jax.tree.leaves(buffer_state.experience)[0].shape[:2]
    return (rows % held) * n_envs + rows // held


def get_buffer(
    buffer_size: int,
    batch_size: int,
    n_envs: int = 1,
    sequence_length: Optional[int] = None,
    n_step: int = 1,
    gamma: float = 1.0,
):
    """Replay buffer factory: a trajectory buffer of buffer_size // n_envs
    rows per env, whose add takes the single-step (n_envs, ...)
    transitions the collector writes. A run's state may hold fewer, the rows
    it writes (init_buffer's rows_per_env): add and sample read the ring's
    length from the state.

    sequence_length=None (default) samples rows alone, uniformly over every
    stored one: a row holds its next observation, so it needs no successor
    (flashbax's flat buffer samples a row with its successor, which leaves
    each env's newest row out). When set (recurrent agents), sample
    yields contiguous per-env sequences of that length, shaped
    (batch_size, sequence_length, ...). Rows alone, a TwoBufferState also
    draws from its retained ring (sample_two_buffers); no window
    reads one, as a run with memory refuses the extensions that write it.
    Rows alone also hold their REPLAY_SLOT, a retained row's below 0.

    n_step above 1 samples rows as well, each one n_step steps long
    (n_step_rows, at gamma), both rings' alike: a window never crosses
    a ring's write position, so a ring needs n_step rows per env first.
    """
    from flashbax.utils import add_dim_to_args

    buffer = fbx.make_trajectory_buffer(
        add_batch_size=n_envs,
        sample_batch_size=batch_size,
        sample_sequence_length=sequence_length or n_step,
        period=1,
        min_length_time_axis=max(
            min_replay_rows(batch_size, n_envs, sequence_length), n_step
        ),
        max_length_time_axis=buffer_size // n_envs,
    )
    # The collector adds one transition of shape (n_envs, ...) per call;
    # the trajectory buffer expects (n_envs, time, ...): insert time axis.
    add_with_time_axis = add_dim_to_args(
        buffer.add, axis=1, starting_arg_index=1, ending_arg_index=2
    )

    def add_fn(state: Any, row: dict) -> Any:
        # The fields the replay keeps as bool (stored_observation_dtype) take
        # the row's 0/1 values as bool. Only those: any other dtype mismatch
        # still fails flashbax's check.
        def kept(value: jax.Array, stored: jax.Array) -> jax.Array:
            if stored.dtype == jnp.bool_:
                return value.astype(jnp.bool_)
            return value

        row = jax.tree.map(kept, row, row_schema(state))
        if rows_on_host(state) or has_own_layout(state) or prioritises(state):
            return add_rows(state, jax.tree.map(lambda x: jnp.expand_dims(x, 1), row))
        return add_with_time_axis(state, row)

    def sample_ring(
        state: Any, key: jax.Array, numbered: bool = False
    ) -> TrajectoryBufferSample:
        # numbered: each row also holds its REPLAY_SLOT, read by the draw
        # that reads the row (a second draw would reuse the key).
        if prioritises(state):  # Schaul et al.'s proportional draw
            if (sequence_length or n_step) != 1:
                raise ValueError("A prioritised replay draws single rows.")
            leaves, probability = draw_leaves(state.priorities, key, batch_size)
            n_envs, held = jax.tree.leaves(state.experience)[0].shape[:2]
            rows = ((leaves % n_envs) * held + leaves // n_envs)[:, None]
            experience = read_rows(state, rows)
            experience[REPLAY_PROBABILITY] = probability[:, None, None]
            if numbered:  # the leaf is the slot (ajax.buffers.priorities)
                experience[REPLAY_SLOT] = leaves[:, None]
            return TrajectoryBufferSample(experience=experience)
        if has_own_layout(state):  # flashbax's draws, read back as stored
            rows = drawn_rows(state, key, batch_size, sequence_length or n_step)
            experience = read_rows(state, rows)
            if numbered:
                experience[REPLAY_SLOT] = slots_of(state, rows)
            return TrajectoryBufferSample(experience=experience)
        if not isinstance(state.experience, PackedRows):
            if numbered:  # a field of the slots, gathered with the rows
                slots = {REPLAY_SLOT: ring_slots(state)}
                state = state.replace(experience={**state.experience, **slots})
            return buffer.sample(state, key)
        # A ring in host memory: flashbax's draws, read in one gather.
        rows = drawn_rows(state, key, batch_size, sequence_length or n_step)
        experience = dict(state.experience.gathered(rows))
        if numbered:
            experience[REPLAY_SLOT] = slots_of(state, rows)
        return TrajectoryBufferSample(experience=experience)

    if sequence_length is not None:

        def sample_windows(state: Any, key: jax.Array) -> TrajectoryBufferSample:
            experience = sample_ring(state, key).experience
            return TrajectoryBufferSample(experience=as_read(experience))

        return buffer.replace(add=add_fn, sample=sample_windows)  # type: ignore[attr-defined]

    def numbered_ring(state: Any, key: jax.Array) -> TrajectoryBufferSample:
        return sample_ring(state, key, numbered=True)

    def sample_rows(
        state: Any, key: jax.Array, reward_stats: Optional[NormalizationInfo] = None
    ) -> TrajectoryBufferSample:
        # (B, n_step, ...)
        experience = sample_two_buffers(numbered_ring, state, key).experience
        if n_step > 1:
            rows = n_step_rows(experience, gamma, reward_stats)
        else:
            rows = jax.tree.map(lambda x: x[:, 0], experience)
            if reward_stats is not None:
                reward = normalized_rewards(rows["reward"], reward_stats)
                rows = {**rows, "reward": reward}
        return TrajectoryBufferSample(experience=as_read(rows))

    return buffer.replace(add=add_fn, sample=sample_rows)  # type: ignore[attr-defined]


def stored_observation_dtype(env_args: EnvironmentConfig) -> Any:
    """The dtype a replay keeps its observations in: bool where the env's
    observation space is boolean (MinAtar's images) and the replay keeps the
    env's own observations, the same values, 0.0 and 1.0 (as_read reads
    them back), which init_buffer then keeps 8 cells to a byte
    (PackedPixels: a 32nd of float32's memory); float32 otherwise, for
    observations normalised or extended with feature columns and every other
    space."""
    if env_args.store_normalized_obs or feature_width(env_args):
        return jnp.float32
    env = env_args.env
    if not check_env_is_gymnax(env):
        return jnp.float32
    # Read at trace time: a space's bounds may be arrays (Pendulum's), whose
    # operations would otherwise join the training program, unused. Its
    # dtype does not depend on the params: the env's defaults, as
    # get_state_action_shapes reads its shape (env_args may hold none).
    with jax.ensure_compile_time_eval():
        space = env.observation_space(env.default_params)
    if jnp.dtype(space.dtype) == jnp.bool_:
        return jnp.bool_
    return jnp.float32


def as_read(experience: Any) -> Any:
    """Replayed fields as the agent reads them: observations kept as bool
    (stored_observation_dtype) in float32, 0.0 and 1.0."""

    def read(values: jax.Array) -> jax.Array:
        if values.dtype == jnp.bool_:
            return values.astype(jnp.float32)
        return values

    return jax.tree.map(read, experience)


def min_replay_rows(
    batch_size: int, n_envs: int, sequence_length: Optional[int] = None
) -> int:
    """The rows per env a replay (get_buffer) holds before it can sample: a
    sample's own, plus one."""
    return (sequence_length or batch_size // n_envs) + 1


def count_replay_rows(buffer_state: Any) -> tuple[int, int]:
    """The rows per env a replay's ring holds, and those written to it (the
    most over the seeds): the rows before its write position, plus the
    ring's once it has filled. The ring axis follows the env axis, after
    the seed axes of current_index."""
    index = jnp.asarray(buffer_state.current_index)
    values = jax.tree.leaves(buffer_state.experience)[0]
    held = int(jnp.shape(values)[jnp.ndim(index) + 1])
    written = index + jnp.where(buffer_state.is_full, held, 0)
    return held, int(jnp.max(written))


def grow_replay(
    buffer_state: Any, rows: int, final_share: Optional[float] = None
) -> Any:
    """A replay that has overwritten none of its rows, its ring lengthened to
    rows per env: row a stays at slot a, so it is the ring a replay of rows
    per env holds after the same rows; a ring filled exactly writes its next
    row past its old end. A ring storing each observation once keeps the
    final observations a ring of rows per env keeps at final_share (none
    overwritten either, so each stays where that ring holds it). Host-side,
    before a resumed run."""
    index = jnp.asarray(buffer_state.current_index)
    held, _ = count_replay_rows(buffer_state)
    axis = jnp.ndim(index) + 1

    def pad(values: jax.Array) -> jax.Array:
        widths = [(0, 0)] * jnp.ndim(values)
        widths[axis] = (0, rows - held)
        if is_on_host(values):  # padded in NumPy: never staged on the device
            return jax.device_put(np.pad(np.asarray(values), widths), values.sharding)
        return jnp.pad(values, widths)

    grown = buffer_state.replace(
        experience=jax.tree.map(pad, buffer_state.experience),
        current_index=jnp.where(buffer_state.is_full, held, index).astype(index.dtype),
        is_full=jnp.zeros_like(buffer_state.is_full),
    )
    if prioritises(grown):  # a slot's leaf follows the slots before it
        n_envs = jax.tree.leaves(buffer_state.experience)[0].shape[axis - 1]
        tree = grown_tree(grown.priorities, n_envs * rows, n_envs * held)
        grown = grown.replace(priorities=tree)
    return with_final_room(grown, final_share)


def with_final_room(buffer_state: Any, final_share: Optional[float]) -> Any:
    """buffer_state, a replay storing each observation once whose store of
    final observations is shorter than its ring keeps at final_share (a
    checkpoint converted into the layout, a grown ring, a larger share)
    lengthened to it. The free places open where the next one is written:
    after the last one, before the oldest ones of a store that has wrapped,
    whose rows then name them by their new places. Host-side."""
    if not stores_obs_once(buffer_state) or final_share is None:
        return buffer_state
    held, _ = count_replay_rows(buffer_state)
    finals = buffer_state.finals
    axis = jnp.ndim(buffer_state.current_index) + 1
    extra = final_rows(held, final_share) - finals.owner.shape[axis]
    if extra <= 0:
        return buffer_state

    head = finals.head[..., None]
    places = jnp.arange(finals.owner.shape[axis] + extra)
    free = (places >= head) & (places < head + extra)
    source = jnp.where(places < head, places, jnp.maximum(places - extra, 0))

    def lengthen(values: jax.Array, fill: int) -> jax.Array:
        wide = free.shape + (1,) * (jnp.ndim(values) - free.ndim)
        moved = jnp.take_along_axis(values, source.reshape(wide), axis=axis)
        return jnp.where(free.reshape(wide), jnp.asarray(fill, values.dtype), moved)

    fields = _fields(buffer_state.experience)
    names = np.asarray(fields[FINAL_SLOT])  # 1 + the place, 0: none
    renamed = names + extra * (names > np.asarray(head)[..., None])
    fields[FINAL_SLOT] = renamed.astype(names.dtype)
    return buffer_state.replace(
        experience=_with_fields(buffer_state.experience, fields),
        finals=finals.replace(
            values=lengthen(finals.values, 0), owner=lengthen(finals.owner, -1)
        ),
    )


def _fields(experience: Any) -> dict:
    """A ring's fields, by name: a ring of words' as NumPy arrays. Host-side."""
    if isinstance(experience, PackedRows):
        return host_fields(experience)
    return dict(experience)


def _with_fields(experience: Any, fields: dict) -> Any:
    """fields, experience's own arrays or NumPy ones, kept as experience
    keeps its rows: a ring of words packed anew, or a ring per field, the
    NumPy ones placed beside the others. Host-side."""
    placement = jax.tree.leaves(experience)[0].sharding
    if isinstance(experience, PackedRows):
        return packed_like(fields, experience.words.ndim - 1, placement)
    return {
        k: v if isinstance(v, jax.Array) else jax.device_put(v, placement)
        for k, v in fields.items()
    }


def with_whole_next_obs(buffer_state: Any) -> Any:
    """buffer_state, a replay storing each observation once, with each row's
    next_obs in its ring instead. Host-side, before a resumed run whose
    agent keeps no final observations."""
    if not stores_obs_once(buffer_state):
        return buffer_state
    experience, finals = _fields(buffer_state.experience), buffer_state.finals
    names = np.asarray(experience.pop(FINAL_SLOT))[..., 0]
    obs = np.asarray(experience["obs"])  # [..., n_envs, C, dim]
    nexts = np.roll(obs, -1, axis=-2)
    newest = (np.asarray(buffer_state.current_index) - 1) % obs.shape[-2]
    newest = np.broadcast_to(newest[..., None], names.shape[:-1])[..., None, None]
    np.put_along_axis(nexts, newest, np.asarray(finals.pending)[..., None, :], axis=-2)
    *envs, slots = np.nonzero(names)
    places = names[(*envs, slots)] - 1
    nexts[(*envs, slots)] = np.asarray(finals.values)[(*envs, places)]
    experience["next_obs"] = nexts
    return buffer_state.replace(
        experience=_with_fields(buffer_state.experience, experience), finals=None
    )


def placed_replay(buffer_state: Any, on_host: bool) -> Any:
    """buffer_state with its rows in host memory (on_host) or on the device,
    for a resumed run whose state may come from either; buffer_state itself
    when they already are there. Host-side. Where they are is read off the
    arrays' placement too: a host ring indexed (a seed picked out of a state)
    is on the device under a type that says host (ajax.buffers.host.rows_of).
    In host memory, the rows are one ring of words (ajax.buffers.packed),
    packed in NumPy, never staged on the device; on it, a ring per field.
    """
    experience = buffer_state.experience
    sharding = getattr(jax.tree.leaves(experience)[0], "sharding", None)
    packed = isinstance(experience, PackedRows)
    there = rows_on_host(buffer_state) == on_host and packed == on_host
    if sharding is None:  # a state copied to NumPy: it has no placement
        target = HOST if on_host else jax.memory.Space.Device
    else:
        kind = "pinned_host" if on_host else "device"
        there = there and sharding.memory_kind == kind
        target = sharding.with_memory_kind(kind)
    if there:
        return buffer_state
    if packed == on_host:  # laid out as it is kept: only moved
        return buffer_state.replace(experience=jax.device_put(experience, target))
    if on_host:
        axes = jnp.ndim(buffer_state.current_index) + 2  # the seeds', envs', slots'
        return buffer_state.replace(
            experience=packed_like(host_fields(experience), axes, target)
        )
    return buffer_state.replace(
        experience=jax.device_put(host_fields(experience), target)
    )


#: The fields a replay row may keep of the distribution its stored action was
#: drawn from, the behaviour policy an off-policy correction reweights
#: (Retrace's traces, ReF-ER's and V-trace's ratios). An agent whose actor is
#: a tanh-squashed diagonal Gaussian stores those an extension names in its
#: buffer_fields, in agent units, as the actor that acted built them:
#: - behaviour_loc, behaviour_log_scale: the pre-tanh Gaussian's mean and log
#:   standard deviation, [action_dim] each (gSDE's: the Gaussian of one step,
#:   whose log-prob it trains on);
#: - behaviour_log_prob: the actor's log-density of the stored action, the
#:   tanh's Jacobian included (REDQ's and ASAC's guarded one), summed over the
#:   action's dimensions, [1].
#: A row stores an action the actor drew, the uniform warm-up's draw, or
#: another, and holds respectively the actor's three values; NaN, NaN and
#: -action_dim * log 2 (the uniform density on [-1, 1]^action_dim); or NaN in
#: all three. Which draw a row stores is read off its bits, a continuous draw
#: being unique: an expert's or a warm-up chooser's action, one an action,
#: transform_action or choose_replay_action extension put there, and the
#: rows of a prefill or a dataset hold NaN. Gain mode, a residual policy and
#: CHEQ store the draw itself, executing another action made from it: that
#: draw's values.
BEHAVIOUR_FIELDS = frozenset(
    {"behaviour_loc", "behaviour_log_scale", "behaviour_log_prob"}
)


def init_buffer(
    buffer: fbx.flat_buffer.TrajectoryBuffer,
    env_args: EnvironmentConfig,
    include_expert_fields: bool = False,
    actor_carry_dim: int = 0,
    include_raw_next_obs: bool = False,
    include_raw_obs: bool = False,
    include_is_expert: bool = False,
    include_return_to_go: bool = False,
    include_next_action: bool = False,
    include_policy_action: bool = False,
    include_seam: bool = False,
    include_behaviour: frozenset = frozenset(),
    rows_per_env: Optional[int] = None,
    on_host: bool = False,
    final_share: Optional[float] = None,
    obs_decimals: Optional[int] = None,
    obs_float16: bool = False,
    obs_clip: Optional[float] = None,
) -> fbx.flat_buffer.TrajectoryBufferState:
    """
    Initialize the flashbax buffer state with correctly shaped dummy transitions.

    Observations are flat (build_env_from_id flattens gymnax ones).

    The observations are as wide as the agent's, their features
    (env_args.observers) included, in stored_observation_dtype: bool for
    a boolean space, which sampling reads back as float32.
    include_raw_obs, include_raw_next_obs: also keep the environment's own
      observation, raw_obs, and next observation (the final one where
      an episode ended), raw_next_obs, for an expert to read.
    include_is_expert: also keep whether an expert acted, is_expert.
    include_return_to_go: also keep a dataset row's return to its episode's
      end, return_to_go (a collected row's is -inf: unknown).
    include_next_action: also keep a dataset row's next action, its
      episode's next row's, next_action (NaN where unknown).
    include_policy_action: also keep the action the policy chose,
      policy_action, where it differs from the executed one (a residual
      policy's, for an actor fitting its own actions: IQL's).
    include_seam: also keep seam, set on a row the next one written does
      not follow in time: the last row a prefill or a dataset writes, which
      the first step collected comes after. For a replay reading a row's
      successors (n_step_rows).
    include_behaviour: the BEHAVIOUR_FIELDS to keep, the distribution each
      row's action was drawn from.
    rows_per_env: the ring's length, the rows a run writes to it
      (ajax.buffers.ring); None: the buffer's capacity.
    on_host: keep the rows in pinned host memory (ajax.buffers.host), in
      one ring of words (ajax.buffers.packed); the replay's add and sample
      then write and read them there, in one scatter and one gather.
    final_share: store each observation once (ajax.buffers.successors), a
      row's next observation read off the next row's, with final
      observations kept for this share of the ring's rows; None: each row
      keeps its next_obs.
    obs_decimals: keep float observations rounded to this many decimal
      places, clamped to [-obs_clip, obs_clip] first (127 when None), as
      int16 (ajax.buffers.successors.RoundedObservations); None: float32.
    obs_float16: keep float observations as float16, clamped to
      [-obs_clip, obs_clip] first (float16's largest when None).

    A field is stored only for a reader: a row is about 40% raw
    observation, which a run without an expert never reads.
    """
    observation_shape, action_shape = get_state_action_shapes(env_args.env)
    raw_observation_shape = observation_shape
    # The observation features (env_args.observers) are stored with it.
    extra = feature_width(env_args)
    if extra:
        observation_shape = (*observation_shape[:-1], observation_shape[-1] + extra)

    action_dtype = jnp.float32 if env_args.continuous else jnp.int32
    # The expert acts in the env's actions (a_expert); so does the policy,
    # except under gain mode, where it chooses the expert's gains.
    env_action = jnp.zeros((action_shape[0],), dtype=action_dtype)
    action = env_action
    if env_args.policy_action_dim is not None:
        action = jnp.zeros((env_args.policy_action_dim,), dtype=action_dtype)
    obsv = jnp.zeros((observation_shape[0],), stored_observation_dtype(env_args))
    # Boolean observations (MinAtar's images) are kept 8 cells to a byte.
    pixels = None
    if obsv.dtype == jnp.bool_:
        pixels = PackedPixels(width=observation_shape[0])
        obsv = jnp.packbits(obsv)
    rounded = None
    if obs_decimals is not None and obs_float16:
        raise ValueError(
            "replay_obs_decimals and replay_obs_float16 are two ways to store"
            " observations in 16 bits: choose one."
        )
    if (obs_decimals is not None or obs_float16) and obsv.dtype == jnp.float32:
        clip = obs_clip or (FLOAT16_MAX if obs_float16 else 127.0)
        clipped = jnp.zeros(obsv.shape, jnp.int32)
        rounded = RoundedObservations(clipped, decimals=obs_decimals, clip=clip)
        obsv = obsv.astype(rounded.dtype)
    raw_obsv = jnp.zeros((raw_observation_shape[0],))
    reward = jnp.zeros((1,), dtype=jnp.float32)
    done = jnp.zeros((1,), dtype=jnp.float32)

    schema = {
        "obs": obsv,
        "action": action,
        "reward": reward,
        "terminated": done,
        "truncated": done,
        "next_obs": obsv,
    }
    if include_raw_obs:
        schema["raw_obs"] = raw_obsv
    if include_is_expert:
        schema["is_expert"] = jnp.zeros((1,), dtype=jnp.float32)
    if include_expert_fields:
        schema["a_expert"] = schema["next_a_expert"] = env_action
    if include_raw_next_obs:
        schema["raw_next_obs"] = raw_obsv
    if include_return_to_go:
        schema["return_to_go"] = jnp.zeros((1,), dtype=jnp.float32)
    if include_next_action:
        schema["next_action"] = jnp.zeros(action.shape, dtype=jnp.float32)
    if include_policy_action:
        schema["policy_action"] = action
    if include_seam:
        schema["seam"] = jnp.zeros((1,), dtype=jnp.float32)
    for name in sorted(include_behaviour):
        width = (1,) if name == "behaviour_log_prob" else action.shape
        schema[name] = jnp.zeros(width, dtype=jnp.float32)
    if actor_carry_dim > 0:
        # R2D2-style stored-state replay: the actor's flattened carry at
        # each step (see ajax.networks.memory.flatten_carry).
        schema["actor_carry"] = jnp.zeros((actor_carry_dim,), dtype=jnp.float32)
    if final_share is not None:  # next_obs read off the next row
        del schema["next_obs"]
        schema[FINAL_SLOT] = jnp.zeros((1,), dtype=jnp.int32)
    if rows_per_env is None:
        state = buffer.init(schema)
    else:
        state = init_ring(schema, env_args.n_envs, rows_per_env)
    # flashbax allocates the ring with jnp.empty_like, uninitialised memory
    # since JAX 0.11: the rows never written (which nothing samples) then
    # differed from one run to the next, and with them a saved state's bytes.
    # Its ring, replaced unread, leaves the program (init runs jitted).
    # In host memory, one ring of words (ajax.buffers.packed).
    zeros = empty_packed_rows if on_host else partial(jax.tree.map, jnp.zeros_like)
    state = state.replace(experience=zeros(state.experience))
    if final_share is None and pixels is None and rounded is None:
        return state
    finals = None
    if final_share is not None:
        held = jax.tree.leaves(state.experience)[0].shape[1]
        finals = empty_finals(env_args.n_envs, final_rows(held, final_share), obsv)
    return ReplayState(
        experience=state.experience,
        current_index=state.current_index,
        is_full=state.is_full,
        finals=finals,
        pixels=pixels,
        rounded=rounded,
    )


class ReplayBatch(NamedTuple):
    """One replay sample: its rows' fields, the optional ones None where
    the buffer does not store them (init_buffer)."""

    obs: jax.Array
    terminated: jax.Array
    truncated: jax.Array
    next_obs: jax.Array
    reward: jax.Array
    action: jax.Array
    raw_obs: Optional[jax.Array] = None
    is_expert: Optional[jax.Array] = None
    # The expert's action at s and s' (include_expert_fields).
    a_expert: Optional[jax.Array] = None
    next_a_expert: Optional[jax.Array] = None
    # The env's own next observation (include_raw_next_obs).
    raw_next_obs: Optional[jax.Array] = None
    # A dataset row's return to its episode's end (include_return_to_go).
    return_to_go: Optional[jax.Array] = None
    # A dataset row's next action (include_next_action).
    next_action: Optional[jax.Array] = None
    # The action the policy chose (include_policy_action).
    policy_action: Optional[jax.Array] = None
    # An n-step row's gamma to the power of its steps (n_step_rows).
    bootstrap_discount: Optional[jax.Array] = None
    # Each row's place in the replay (REPLAY_SLOT), a sample of rows alone's.
    replay_slot: Optional[jax.Array] = None
    # The distribution the row's action was drawn from (BEHAVIOUR_FIELDS).
    behaviour_loc: Optional[jax.Array] = None
    behaviour_log_scale: Optional[jax.Array] = None
    behaviour_log_prob: Optional[jax.Array] = None
    # The probability each row was drawn with (REPLAY_PROBABILITY), a
    # prioritised replay's, and each row's weight in the critics' loss, None
    # here: the agent's update sets it (update_steps.weigh_rows). Last, so a
    # batch built by position keeps its fields.
    replay_probability: Optional[jax.Array] = None
    importance_weight: Optional[jax.Array] = None


def mean_of_written_rows(buffer_state: Any, field: str) -> jax.Array:
    """The mean of a replay field over the rows written so far, every env's
    (all of them once the replay is full): for a 0/1 field (is_expert), the
    share of the rows where it is set. 0 before any row is written."""
    values = buffer_state.experience[field]  # (n_envs, capacity, ...)
    capacity = values.shape[1]
    written = jnp.logical_or(
        jnp.arange(capacity) < buffer_state.current_index, buffer_state.is_full
    )
    written = written.reshape((1, capacity) + (1,) * (values.ndim - 2))
    written = jnp.broadcast_to(written, values.shape)
    total = jnp.sum(jnp.where(written, values, 0.0))
    return total / jnp.maximum(jnp.sum(written), 1)


def normalized_rewards(reward: jax.Array, stats: NormalizationInfo) -> jax.Array:
    """The env's own reward divided by a reward normaliser's statistics,
    which it leaves as they are, and clipped as collection clips it; while
    they are empty (no step yet), the reward as it is."""
    normed = online_normalize(
        reward, stats.count, stats.mean, stats.mean_2, train=False, shift=False
    )[0]
    normed = jnp.clip(normed, -REWARD_CLIP, REWARD_CLIP)
    normed = jnp.where(jnp.sum(stats.count) > 0, normed, reward)
    # A sweep member normalising no reward learns from the env's own.
    return (
        normed
        if stats.swept is None
        else jnp.where(stats.swept.applied, normed, reward)
    )


@partial(jax.jit, static_argnames=["buffer"])
def get_batch_from_buffer(
    buffer: BufferType,
    buffer_state,
    key,
    reward_stats: Optional[NormalizationInfo] = None,
) -> ReplayBatch:
    """A replay batch. The replay keeps the env's own rewards; with
    reward_stats, a reward normaliser's current statistics
    (ajax.environments.interaction.reward_statistics), they come
    divided by them, as SB3's replay buffer does under VecNormalize."""
    if reward_stats is None:
        return as_replay_batch(buffer.sample(buffer_state, key).experience)
    # The buffer normalises: an n-step row's rewards one by one, before the sum.
    return as_replay_batch(buffer.sample(buffer_state, key, reward_stats).experience)


def as_replay_batch(
    rows: dict, reward_stats: Optional[NormalizationInfo] = None
) -> ReplayBatch:
    """rows, a replay's fields as an agent reads them (as_read), as a
    ReplayBatch: a sample's, or the rows an agent picks itself (DAgger's
    passes over the whole replay); their rewards as get_batch_from_buffer's."""
    reward = rows["reward"]
    if reward_stats is not None:
        reward = normalized_rewards(reward, reward_stats)
    return ReplayBatch(
        obs=rows["obs"],
        # Not the next row's obs: after a time limit that is the reset one,
        # and the target bootstraps on the final one (interaction.bootstrap_obs).
        next_obs=rows["next_obs"],
        terminated=rows["terminated"],
        truncated=rows["truncated"],
        reward=reward,
        action=rows["action"],
        raw_obs=rows.get("raw_obs"),
        is_expert=rows.get("is_expert"),
        a_expert=rows.get("a_expert"),
        next_a_expert=rows.get("next_a_expert"),
        raw_next_obs=rows.get("raw_next_obs"),
        return_to_go=rows.get("return_to_go"),
        next_action=rows.get("next_action"),
        policy_action=rows.get("policy_action"),
        bootstrap_discount=rows.get("bootstrap_discount"),
        replay_slot=rows.get(REPLAY_SLOT),
        replay_probability=rows.get(REPLAY_PROBABILITY),
        behaviour_loc=rows.get("behaviour_loc"),
        behaviour_log_scale=rows.get("behaviour_log_scale"),
        behaviour_log_prob=rows.get("behaviour_log_prob"),
    )


@partial(jax.jit, static_argnames=["buffer"])
def get_sequence_batch_from_buffer(
    buffer: BufferType,
    buffer_state,
    key,
):
    """Sample contiguous sequences from a trajectory buffer (see
    get_buffer(sequence_length=...)) and return them time-major.

    Returns a dict of arrays shaped (sequence_length, batch_size, ...),
    ready for the recurrent (scan-based) network path.
    """
    batch = buffer.sample(buffer_state, key).experience  # (B, L, ...)
    return jax.tree_util.tree_map(lambda x: jnp.swapaxes(x, 0, 1), batch)

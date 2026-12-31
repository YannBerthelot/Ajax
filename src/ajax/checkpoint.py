"""Checkpoint save/restore for Ajax agents.

Serializes the pytree *data* of a BaseAgentState (arrays, counters,
and other leaves) while discarding non-data fields such as optax
GradientTransformation closures and flax apply_fn callables.
Those closures are rebuilt at load time by re-initializing a skeleton
state from the same agent config; the loaded data is then grafted onto
the skeleton via flax.serialization.from_state_dict.

Typical resume flow (docs/guide/checkpoints.md, Saving by hand; resume in
tests/probing/runs.py runs it):
    skeleton, _ = agent.train(seed=seeds, n_timesteps=0)       # init only
    if checkpoint_exists(path):
        skeleton = restore_into(skeleton, path)
    final, _ = agent.train(..., initial_state=skeleton, ...)
    save_checkpoint(final, path)

load_checkpoint(agent, path) builds that skeleton itself, for as many seeds
as the file holds. agent.save(state, path) also writes the agent's class and
its plain constructor arguments, from which load(path) builds the agent.
"""

from __future__ import annotations

import dataclasses
import inspect
import mmap
import os
import pickle
import struct
from collections.abc import Iterator
from typing import Any, Optional

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

from ajax.networks.memory import MemoryConfig
from ajax.random_keys import derive_key
from ajax.state import CollectorState
from ajax.wrappers import NON_FINITE_STEPS_KEY


def _to_host_numpy(state: Any) -> Any:
    return jax.tree.map(
        lambda x: np.asarray(x) if hasattr(x, "shape") else x,
        state,
    )


#: The key under which a checkpoint of a pytree states its format, and the
#: format written now. 1: a replay keeps the environment's own observations
#: and rewards. 2: collection draws on its own stream of keys. 3: an env
#: whose resets are keyed by episode keeps its episode counters. A
#: checkpoint without the key is older (0).
FORMAT_KEY = "ajax_checkpoint_format"
FORMAT = 3


#: The key under which agent.save records the agent: its class's name, the
#: constructor arguments stored as written ("arguments") and the names of
#: those that are objects, which load is given again ("to_pass_again").
AGENT_KEY = "ajax_agent"

#: The key under which train(checkpoint_path=...) records the call it
#: interrupted and its evaluations so far (read_call).
CALL_KEY = "ajax_interrupted_call"

#: Arrays of at least this many bytes are stored after the pickle stream
#: (pickle's out-of-band buffers), each at a page boundary, so that a restore
#: maps them from the file and copies each one once, to where the state keeps
#: it: a replay held in host memory is not also held whole as a NumPy array.
#: A checkpoint without such an array stays one pickle stream, as all were.
_MAPPED_BYTES = 16 * 2**20
#: The last bytes of a checkpoint that stores arrays after its pickle stream.
_MAPPED_MAGIC = b"AJAXMAP1"
_PAGE = 4096


def _write(state_dict: Any, path: str) -> None:
    """Write state_dict at path, atomically: its pickle stream, then the
    bytes of its arrays of _MAPPED_BYTES or more, then their offsets and
    sizes, their count and _MAPPED_MAGIC."""
    large: list[memoryview] = []

    def in_band(buffer: pickle.PickleBuffer) -> bool:
        data = buffer.raw()
        if data.nbytes < _MAPPED_BYTES:
            return True
        large.append(data)
        return False

    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(state_dict, f, protocol=5, buffer_callback=in_band)
        table: list[int] = []
        for data in large:
            f.write(bytes(-f.tell() % _PAGE))
            table += [f.tell(), data.nbytes]
            f.write(data)
        if large:
            f.write(struct.pack(f"<{len(table) + 1}Q", *table, len(large)))
            f.write(_MAPPED_MAGIC)
        # Without the sync, some filesystems (XFS, NFS, ext4 without
        # auto_da_alloc) may commit the rename before the data, so a power
        # loss could leave an empty file where the last good save was.
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    # The rename itself lives in the directory, which is synced so that it
    # survives a power loss too. Windows opens no directory as a file.
    if os.name != "nt":
        directory = os.open(os.path.dirname(path) or ".", os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)


def _read(path: str) -> Any:
    """What save_checkpoint wrote at path. The arrays stored after the pickle
    stream view the file, mapped read-only: their pages are read as they are
    used, and an array restored onto a CPU device may keep viewing them. So
    a file is replaced while its arrays are in use, never written into
    (save_checkpoint writes a new file and renames it)."""
    with open(path, "rb") as f:
        end = f.seek(0, os.SEEK_END)
        f.seek(max(end - 16, 0))
        tail = f.read(16)
        f.seek(0)
        if len(tail) < 16 or tail[8:] != _MAPPED_MAGIC:
            return pickle.load(f)  # one pickle stream: a pickle ends with "."
        (count,) = struct.unpack("<Q", tail[:8])
        f.seek(end - 16 - 16 * count)
        table = struct.unpack(f"<{2 * count}Q", f.read(16 * count))
        f.seek(0)
        mapped = memoryview(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ))
        buffers = [
            mapped[offset : offset + size]
            for offset, size in zip(table[::2], table[1::2], strict=True)
        ]
        return pickle.load(f, buffers=buffers)


def _plain(value: Any) -> bool:
    """Whether a constructor argument is stored as written: numbers,
    strings, None, and lists, tuples and string-keyed dicts of them."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return True
    if isinstance(value, (tuple, list)):
        return all(_plain(item) for item in value)
    if isinstance(value, dict):
        return all(isinstance(key, str) and _plain(item) for key, item in value.items())
    return False


def agent_record(agent: Any) -> dict:
    """What agent.save records of agent: each constructor argument as
    the agent was given it (its run config), when it is plain. An argument
    that is an object or a function (a prebuilt environment, extensions, an
    expert policy, a learning-rate schedule, a custom initialiser or loss)
    is not stored: it is recorded by name only, to be passed again."""
    arguments, to_pass_again = {}, []
    for name in inspect.signature(type(agent)).parameters:
        value = agent.config.get(name, agent)  # agent: absent from the config
        if isinstance(value, MemoryConfig):
            value = dataclasses.asdict(value)  # every agent takes it as a dict
        if value is not agent and _plain(value):
            arguments[name] = value
        else:
            to_pass_again.append(name)
    return {
        "class": type(agent).__name__,
        "arguments": arguments,
        "to_pass_again": to_pass_again,
    }


def save_checkpoint(state: Any, path: str, agent: Any = None, call: Any = None) -> None:
    """Save the pytree data of state to path. Atomic write. With
    agent, its record too (agent_record), which load
    builds the agent from; with call, an interrupted call's record
    (read_call)."""
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    host_state = _to_host_numpy(state)
    state_dict = serialization.to_state_dict(host_state)
    if isinstance(state_dict, dict):
        state_dict = {**state_dict, FORMAT_KEY: FORMAT}
    if agent is not None:
        state_dict = {**state_dict, AGENT_KEY: agent_record(agent)}
    if call is not None:
        state_dict = {**state_dict, CALL_KEY: _to_host_numpy(call)}
    _write(state_dict, path)


def read_call(path: str) -> Any:
    """The interrupted call's record save_checkpoint stored at path, with
    the agent's record (agent_record) under "agent", None when the file
    holds none.

    Raises ValueError on a file that holds no interrupted call, such as one
    agent.save wrote."""
    saved = _read(os.path.abspath(path))
    if not isinstance(saved, dict) or CALL_KEY not in saved:
        raise ValueError(
            f"{path} holds no interrupted train call (agent.save or"
            " save_checkpoint wrote it): load it with ajax.load or"
            " load_checkpoint and pass the state as initial_state, or give"
            " checkpoint_path a new file."
        )
    record = dict(saved[CALL_KEY])
    record["agent"] = saved.get(AGENT_KEY)
    return record


#: Arguments a resume may change: they decide only where and how the
#: replay keeps its rows, restore_into lays the saved rows out anew, and the
#: batches stay the run's. replay_final_share's overflow error asks for a
#: resume at a larger share.
CHANGEABLE_ON_RESUME = frozenset({"replay_final_share", "replay_on_host"})


def changed_arguments(record: dict, agent: Any) -> list[str]:
    """Each constructor argument of agent whose value differs from the one
    record (agent_record) stored, as "name: saved X, new Y". An argument
    that is an object or a function is not compared: neither record holds
    its value. Nor is one the record does not hold (a file written before
    the agent took it), nor one of CHANGEABLE_ON_RESUME."""
    now = agent_record(agent)
    if record["class"] != now["class"]:
        return [f"class: saved {record['class']}, new {now['class']}"]
    return [
        f"{name}: saved {value!r}, new {now['arguments'][name]!r}"
        for name, value in record["arguments"].items()
        if name in now["arguments"]
        and name not in CHANGEABLE_ON_RESUME
        and now["arguments"][name] != value
    ]


def restore_into(skeleton: Any, path: str, replay_rounding_change: bool = False) -> Any:
    """Load path and graft its data onto skeleton.

    skeleton is a freshly-initialized agent state with the same
    structure as the saved one. The optimizer transformations and apply
    functions come from skeleton; only the pytree data (params,
    optimizer mu/nu/count, buffer arrays, rngs, counters) is replaced.
    A replay restores only into the observation rounding it was saved with
    (ReplayAgent.replay_obs_decimals), so that runs storing rounded and
    float32 observations are not mixed unawares; replay_rounding_change
    converts it to the skeleton's.
    """
    path = os.path.abspath(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"No checkpoint file at {path}")
    state_dict = _read(path)
    saved_format = 0
    if isinstance(state_dict, dict):
        state_dict = dict(state_dict)
        saved_format = state_dict.pop(FORMAT_KEY, 0)
        state_dict.pop(AGENT_KEY, None)
        state_dict.pop(CALL_KEY, None)
        _check_raw_replay(skeleton, state_dict, saved_format)
    skeleton_dict = serialization.to_state_dict(skeleton)
    _check_episode_keys(skeleton_dict, state_dict, saved_format)
    _check_memory_final_norm(skeleton_dict, state_dict)
    _check_log_std_head(skeleton_dict, state_dict)
    state_dict = _without_removed_fields(skeleton, state_dict)
    state_dict = _with_added_fields(skeleton, state_dict)
    state_dict = _with_replay_next_obs(skeleton, state_dict)
    state_dict = _with_replay_rounding(skeleton, state_dict, replay_rounding_change)
    state_dict = _with_obs_once_replay(skeleton, state_dict)
    state_dict = _with_packed_replay_rows(skeleton, state_dict)
    state_dict = _with_replay_priorities(skeleton, state_dict)
    state_dict = _with_new_empty_fields(skeleton_dict, state_dict)
    if _took_a_joint_clip(skeleton):
        state_dict = _without_own_gradient_clip(skeleton_dict, state_dict)
    state_dict = _with_flat_moments(skeleton_dict, state_dict)
    state_dict = _with_agent_obs_stats(skeleton, state_dict)
    state_dict = _with_carry_template(skeleton, state_dict)
    restored = serialization.from_state_dict(skeleton, state_dict)
    _check_leaf_shapes(skeleton, restored)
    if saved_format < 2:
        restored = _with_collection_stream(restored)
    # Each array goes where the skeleton keeps it (a ring the agent holds in
    # host memory is restored there, never staged on the device, and one
    # stored after the pickle stream is copied there from the file), and is
    # committed to it as the skeleton's is: a jit compiles a program per
    # commitment of its arguments. An uncommitted array, as a fresh train
    # call returns most, and a field the skeleton lacks go to the default
    # device, uncommitted.
    placements = {
        path: leaf.sharding
        for path, leaf in jax.tree_util.tree_leaves_with_path(skeleton)
        if isinstance(leaf, jax.Array) and leaf.committed
    }
    return jax.tree_util.tree_map_with_path(
        lambda path, x: (
            jax.device_put(x, placements.get(path)) if isinstance(x, np.ndarray) else x
        ),
        restored,
    )


def load_checkpoint(agent: Any, path: str, **train_options: Any) -> Any:
    """The state saved at path (save_checkpoint(state, path)), restored into
    agent, an agent built with the same arguments: restore_into on a 0-step
    train of as many seeds as the file holds, which rebuilds what the file
    does not keep (the optimisers' update rules, the networks' functions).
    It refuses what restore_into refuses. train_options go to that train
    call: a run whose options shape its update rule (APG's learning-rate
    schedule over total_timesteps, its optimiser kept on resume) passes
    them, so the loaded state resumes as the run would have gone on."""
    _, rng_shape = _saved_header(path)
    return _load_checkpoint(agent, path, rng_shape, **train_options)


def _load_checkpoint(
    agent: Any, path: str, rng_shape: tuple | None, **train_options: Any
) -> Any:
    """load_checkpoint, given the shape of the saved keys that _saved_header
    read from path (None: the file holds no agent state at its top), so that
    load, which reads that header already, does not read the file again."""
    if rng_shape is None:
        raise ValueError(
            f"{path} holds no agent state at its top (save_checkpoint(state,"
            " path) writes one): restore it with restore_into(skeleton, path)."
        )
    seeds = list(range(int(rng_shape[0])))
    skeleton, _ = agent.train(seed=seeds, n_timesteps=0, **train_options)
    return restore_into(skeleton, path)


def _saved_header(path: str) -> tuple[Any, tuple | None]:
    """The agent record saved at path (agent_record), or None, and the shape
    of the saved state's keys, whose first axis counts its seeds, or None
    when the file holds no agent state at its top. A function of its own so
    that what it reads is freed before the restore reads the file again: a
    file of one pickle stream is read whole."""
    saved = _read(os.path.abspath(path))
    if not isinstance(saved, dict):
        return None, None
    rng_shape = np.shape(saved["rng"]) if "rng" in saved else None
    return saved.get(AGENT_KEY), rng_shape


def load(
    path: str,
    agent_class: Any = None,
    train_options: Any = None,
    **arguments: Any,
) -> tuple[Any, Any]:
    """The agent and the state that agent.save(state, path) wrote, as
    (agent, state).

    The agent is built from the recorded arguments, then the state is
    restored into it (load_checkpoint, given train_options).
    The keyword arguments (arguments) are constructor arguments. An argument
    that is an object or a function (a prebuilt environment, extensions, an
    expert policy, a learning-rate schedule, a custom initialiser or loss) is
    not stored, so it must be passed again; any other given here replaces the
    recorded one.
    agent_class: the class to build, which must be the one saved
    (PPO.load(path)); None: the class of that name exported by ajax.

    Raises ValueError on a file save_checkpoint wrote without an
    agent, on another class's file, and on an argument to pass again that
    is missing.
    """
    record, rng_shape = _saved_header(path)
    if record is None:
        raise ValueError(
            f"{path} records no agent (agent.save(state, path) writes one):"
            " build the agent and use load_checkpoint(agent, path)."
        )
    if agent_class is None:
        import ajax  # here: ajax imports this module's users

        agent_class = getattr(ajax, record["class"], None)
        if agent_class is None or record["class"] not in ajax.__all__:
            raise ValueError(
                f"{path} holds a {record['class']}, which ajax does not export:"
                " load it from its class, as in MyAgent.load(path)."
            )
    elif agent_class.__name__ != record["class"]:
        raise ValueError(
            f"{path} holds a {record['class']}, not a {agent_class.__name__}."
        )
    missing = [name for name in record["to_pass_again"] if name not in arguments]
    if missing:
        raise ValueError(
            f"{path} could not store the {record['class']}'s {', '.join(missing)}"
            " (objects, not plain values): pass them again, as in"
            f" load(path, {missing[0]}=...)."
        )
    agent = agent_class(**{**record["arguments"], **arguments})
    return agent, _load_checkpoint(agent, path, rng_shape, **(train_options or {}))


def _with_collection_stream(state: Any) -> Any:
    """A state saved before collection had its own stream of keys (format
    2) kept as its collector's key the carry of its last collection, an
    ancestor of the updates' key: resumed as it is, collection would hand
    out keys the updates already drew. Its stream restarts on a key derived
    from the updates' ("collector"). The world models' row collectors had a
    stream of their own already."""
    if type(state) in (tuple, list) and state:  # (state, logs) as saved
        return type(state)([_with_collection_stream(state[0]), *state[1:]])
    collector = getattr(state, "collector_state", None)
    if type(collector) is not CollectorState:
        return state
    keys = jnp.asarray(state.rng)
    seeds = keys.reshape(-1, keys.shape[-1])  # one key per seed
    derived = jax.vmap(lambda key: derive_key(key, "collector"))(seeds)
    collector = collector.replace(rng=derived.reshape(keys.shape))
    return state.replace(collector_state=collector)


def _check_leaf_shapes(skeleton: Any, restored: Any) -> None:
    """Refuse a checkpoint whose network parameters or optimizer states do
    not fit the skeleton's, saved by an agent with other networks: flax
    grafts any array, and the run would fail later, far from the cause, or
    broadcast silently. Only those leaves, which the agent's configuration
    fixes, are compared: a replay legitimately outgrows its skeleton (the
    world models size theirs to the run, a resumed run's skeleton covers no
    step yet)."""

    def shapes(tree: Any) -> dict[str, tuple]:
        flat = jax.tree_util.tree_flatten_with_path(tree)[0]
        return {jax.tree_util.keystr(path): np.shape(leaf) for path, leaf in flat}

    want, got = shapes(skeleton), shapes(restored)
    bad = [
        f"{path} is {got[path]} in the checkpoint, {shape} in this agent"
        for path, shape in want.items()
        if ("params" in path or "opt_state" in path)
        and path in got
        and got[path] != shape
    ]
    if bad:
        raise ValueError(
            "The checkpoint does not fit this agent's state: "
            + "; ".join(bad[:5])
            + (f"; and {len(bad) - 5} more" if len(bad) > 5 else "")
            # A state class's ClassVar: how to restore its former layouts.
            + getattr(skeleton, "restore_hint", "")
        )


#: Next-observation fields a replay buffer gained, by the field each is
#: rebuilt from in a checkpoint saved before it.
_REPLAY_SUCCESSORS = {"next_obs": "obs", "raw_next_obs": "raw_obs"}


def _with_replay_next_obs(skeleton: Any, state_dict: Any) -> Any:
    """Give a replay buffer saved before it stored next_obs (or
    raw_next_obs) that field, rebuilt as each row's successor: the
    observation its replay read then (the reset one, not the final one, at
    a time limit).

    Deliberate expand-then-contract shim (CLAUDE.md, refactoring rule 10),
    so a run resumes across the change; delete it once no checkpoint from
    before it remains. The buffer state is pickled whole (flashbax's state
    is no flax-serialisable node), hence the attribute access.
    """
    buffer = getattr(getattr(skeleton, "collector_state", None), "buffer_state", None)
    wanted = [k for k in _REPLAY_SUCCESSORS if k in getattr(buffer, "experience", {})]
    if not wanted:  # no replay buffer (no collector, or an on-policy one)
        return state_dict
    saved = state_dict["collector_state"]["buffer_state"]
    missing = [k for k in wanted if k not in saved.experience]
    if not missing:
        return state_dict
    # Rows run along the second-to-last axis, the ring wrapping round.
    rebuilt = {
        k: np.roll(saved.experience[_REPLAY_SUCCESSORS[k]], -1, axis=-2)
        for k in missing
    }
    saved = saved.replace(experience={**saved.experience, **rebuilt})
    collector = {**state_dict["collector_state"], "buffer_state": saved}
    return {**state_dict, "collector_state": collector}


def _with_obs_once_replay(skeleton: Any, state_dict: Any) -> Any:
    """Give a replay saved in an earlier layout the skeleton's
    (ajax.buffers.successors): its boolean observations packed 8 cells to a
    byte where the skeleton packs them, and, where the skeleton stores each
    observation once, the rows saved with their next_obs (or, from before
    that, without it: each row's successor, as the next-observation shim does)
    with the next observations that are not the next row's kept as final
    observations, oldest first, the newest pending. The rows read back the
    same observations.

    Deliberate expand-then-contract shim (CLAUDE.md, refactoring rule 10),
    so a run resumes across the change; delete it once no checkpoint from
    before it remains.
    """
    from ajax.buffers.successors import (
        FINAL_SLOT,
        OBSERVATION_FIELDS,
        FinalObservations,
        has_own_layout,
        packs_pixels,
        stores_obs_once,
    )

    collector = getattr(skeleton, "collector_state", None)
    buffer: Any = getattr(collector, "buffer_state", None)
    if not has_own_layout(buffer):
        return state_dict
    saved = state_dict["collector_state"]["buffer_state"]
    to_pack = packs_pixels(buffer) and np.asarray(saved.experience["obs"]).dtype == bool
    to_once = stores_obs_once(buffer) and FINAL_SLOT not in saved.experience
    if not (to_pack or to_once):
        return state_dict
    experience = {k: np.asarray(v) for k, v in saved.experience.items()}
    if to_pack:  # compared and kept packed, as the replay does
        for name in OBSERVATION_FIELDS:
            if name in experience:
                experience[name] = np.packbits(experience[name], axis=-1)
    rounded = getattr(saved, "rounded", None)
    if not to_once:
        return _with_replay_layout(buffer, state_dict, saved, experience, None, rounded)
    obs = experience["obs"]  # [..., n_envs, C, dim]
    # Rebuilt only when not saved: a whole copy of the observations, which a
    # run converting its large ring has no room to spare.
    nexts = experience.pop("next_obs", None)
    if nexts is None:
        nexts = np.roll(obs, -1, axis=-2)
    index = np.asarray(saved.current_index)
    full = np.asarray(saved.is_full)
    n_envs, held, width = obs.shape[-3:]
    lead = index.shape
    pending = np.zeros((*lead, n_envs, width), obs.dtype)
    # Each env's rows whose next observation is not the next row's, oldest
    # first (a wrapped ring starts at its write position), compared bit for
    # bit as the replay compares them.
    bits = lambda x: np.ascontiguousarray(x).view(np.uint8)  # noqa: E731
    ends: dict = {}
    for at in np.ndindex(*lead):
        written = held if full[at] else int(index[at])
        if not written:
            continue
        start = int(index[at]) if full[at] else 0
        order = (np.arange(written) + start) % held
        rows, following = order[:-1], order[1:]
        for env in range(n_envs):
            row_nexts, row_obs = nexts[at][env], obs[at][env]
            pending[at][env] = row_nexts[order[-1]]
            same = (bits(row_nexts[rows]) == bits(row_obs[following])).all(axis=-1)
            ends[at, env] = rows[~same]
    # Sized by the final observations present, and a free place, so that
    # none is overwritten and the place the next one takes is free: the
    # skeleton (a 0-step call's) may hold a far shorter ring. A resumed run
    # gives the store its share of the ring (ReplayAgent.resumed_state).
    most = max((len(e) for e in ends.values()), default=0)
    kept = max(buffer.finals.owner.shape[-1], most + 1)
    final_slot = np.zeros((*obs.shape[:-1], 1), np.int32)
    values = np.zeros((*lead, n_envs, kept, width), obs.dtype)
    owner = np.full((*lead, n_envs, kept), -1, np.int32)
    head = np.zeros((*lead, n_envs), np.int32)
    for (at, env), env_ends in ends.items():
        values[at][env, : len(env_ends)] = nexts[at][env][env_ends]
        owner[at][env, : len(env_ends)] = env_ends
        final_slot[at][env, env_ends, 0] = np.arange(1, len(env_ends) + 1)
        head[at][env] = len(env_ends)
    finals = FinalObservations(
        pending=jnp.asarray(pending),
        values=jnp.asarray(values),
        owner=jnp.asarray(owner),
        head=jnp.asarray(head),
        overflow=jnp.zeros(lead, bool),
    )
    experience[FINAL_SLOT] = final_slot
    return _with_replay_layout(buffer, state_dict, saved, experience, finals, rounded)


def _with_packed_replay_rows(skeleton: Any, state_dict: Any) -> Any:
    """state_dict, its replay's rows laid out as the skeleton keeps them: in
    one ring of words where it keeps them in host memory
    (ajax.buffers.packed), a ring per field otherwise, the bits unchanged.
    The shims before it read and write a ring per field, a ring of words
    reading as one.

    Deliberate expand-then-contract shim (CLAUDE.md, refactoring rule 10):
    a checkpoint from before the ring of words keeps a ring per field, and
    a resume may change replay_on_host; delete the per-field case once no
    checkpoint from before it remains.
    """
    from ajax.buffers.packed import PackedRows, host_fields, layout_of, pack

    collector = getattr(skeleton, "collector_state", None)
    buffer: Any = getattr(collector, "buffer_state", None)
    if not hasattr(buffer, "experience"):
        return state_dict
    saved = state_dict["collector_state"]["buffer_state"]
    want = isinstance(buffer.experience, PackedRows)
    have = isinstance(saved.experience, PackedRows)
    if want == have:
        return state_dict
    fields = host_fields(saved.experience)
    if want:  # the rows' axes: the seeds', the envs' and the slots'
        layout = layout_of(fields, np.ndim(saved.current_index) + 2)
        experience: Any = PackedRows(pack(fields, layout), layout)
    else:
        experience = fields
    saved = saved.replace(experience=experience)
    saved_collector = {**state_dict["collector_state"], "buffer_state": saved}
    return {**state_dict, "collector_state": saved_collector}


def _with_replay_rounding(skeleton: Any, state_dict: Any, change: bool) -> Any:
    """state_dict, its replay's observations (rows and final ones) in the
    skeleton's rounding (RoundedObservations): refused unless change, which
    decodes rounded ones to float32 and rounds float32 ones, counting the
    values the clamp changes."""
    from ajax.buffers.successors import (
        OBSERVATION_FIELDS,
        round_observations,
        unround_observations,
    )

    buffer = getattr(getattr(skeleton, "collector_state", None), "buffer_state", None)
    if not hasattr(buffer, "experience"):
        return state_dict
    saved = state_dict["collector_state"]["buffer_state"]
    want, have = getattr(buffer, "rounded", None), getattr(saved, "rounded", None)

    def mode(spec: Any) -> str:
        return "float32" if spec is None else spec.describe()

    if mode(want) == mode(have):
        return state_dict
    if not change:
        raise ValueError(
            f"This checkpoint's replay stores observations {mode(have)}, the"
            f" agent's {mode(want)}: resume with the replay_obs_decimals,"
            " replay_obs_float16 and replay_obs_clip it was saved with, or convert it with"
            " restore_into(skeleton, path, replay_rounding_change=True)."
        )

    def convert(x: Any) -> np.ndarray:
        x = np.asarray(x)
        if have is not None:
            x = unround_observations(x, have.decimals, np)
        if want is not None:
            x = round_observations(x, want.decimals, want.clip, np)
        return x

    experience = dict(saved.experience)
    rounded = None
    if want is not None:
        obs = np.asarray(experience["obs"])
        if have is not None:
            obs = unround_observations(obs, have.decimals, np)
        clipped = (np.abs(obs) > want.clip).sum(axis=(-3, -2)).astype(np.int32)
        rounded = want.replace(clipped=clipped)
    for name in OBSERVATION_FIELDS:
        if name in experience:
            experience[name] = convert(experience[name])
    finals = getattr(saved, "finals", None)
    if finals is not None:
        finals = finals.replace(
            pending=convert(finals.pending), values=convert(finals.values)
        )
    return _with_replay_layout(buffer, state_dict, saved, experience, finals, rounded)


def _with_replay_layout(
    buffer: Any,
    state_dict: Any,
    saved: Any,
    experience: dict,
    finals: Any,
    rounded: Any = None,
) -> Any:
    """state_dict with saved's replay rebuilt as the skeleton's buffer: its
    class and pixel packing, the rows experience, the final observations
    finals (None: saved's, packed where the skeleton packs pixels), and the
    observation rounding rounded."""
    if finals is None and getattr(saved, "finals", None) is not None:
        finals = saved.finals
        pixels = getattr(buffer, "pixels", None)
        if pixels is not None and np.asarray(finals.pending).dtype == bool:
            pack = lambda x: jnp.asarray(np.packbits(np.asarray(x), axis=-1))  # noqa: E731
            finals = finals.replace(
                pending=pack(finals.pending), values=pack(finals.values)
            )
    fields = {
        "experience": experience,
        "current_index": saved.current_index,
        "is_full": saved.is_full,
        "finals": finals,
        "pixels": getattr(buffer, "pixels", None),
        "rounded": rounded,
        "priorities": getattr(saved, "priorities", None),
    }
    if hasattr(saved, "retained"):  # a TwoBufferState: its kept ring as saved
        fields.update(retained=saved.retained, share=saved.share)
    if not hasattr(buffer, "rounded"):  # flashbax's own: rows only
        fields = {k: fields[k] for k in ("experience", "current_index", "is_full")}
    restored = type(buffer)(**fields)
    collector = {**state_dict["collector_state"], "buffer_state": restored}
    return {**state_dict, "collector_state": collector}


def _with_replay_priorities(skeleton: Any, state_dict: Any) -> Any:
    """state_dict, its replay prioritised where the skeleton's is
    (PrioritisedReplay): a replay saved without priorities gets every row it
    holds at priority 1, the priority a new row starts from
    (ajax.buffers.priorities), and one saved with them restores into an
    agent drawing uniformly without them."""
    from ajax.buffers.priorities import tree_of_leaves
    from ajax.buffers.successors import ReplayState
    from ajax.buffers.utils import prioritises

    buffer = getattr(getattr(skeleton, "collector_state", None), "buffer_state", None)
    collector: dict = {}
    if isinstance(state_dict, dict):
        collector = state_dict.get("collector_state") or {}
    saved = collector.get("buffer_state")
    if buffer is None or saved is None or prioritises(buffer) == prioritises(saved):
        return state_dict
    if not prioritises(buffer):
        restored = saved.replace(priorities=None)
    else:
        index, full = np.asarray(saved.current_index), np.asarray(saved.is_full)
        n_envs, held = np.shape(jax.tree.leaves(saved.experience)[0])[index.ndim :][:2]
        written = full[..., None] | (np.arange(held) < index[..., None])
        leaves = np.repeat(written, n_envs, axis=-1).astype(np.float32)
        tree = tree_of_leaves(jnp.asarray(leaves), jnp.ones(index.shape, jnp.float32))
        if not isinstance(saved, ReplayState):  # flashbax's own: rows only
            saved = ReplayState(
                experience=saved.experience,
                current_index=saved.current_index,
                is_full=saved.is_full,
            )
        restored = saved.replace(priorities=tree)
    return {**state_dict, "collector_state": {**collector, "buffer_state": restored}}


def _saved_obs_normalised(saved_agent: dict) -> bool:
    """Whether a saved agent state's environment normalised observations:
    its state holds their statistics."""
    env = (saved_agent.get("collector_state") or {}).get("_env_state") or {}
    stats = env.get("normalization_info") or env.get("info", {}).get(
        "normalization_info"
    )
    return bool(stats) and stats.get("obs") is not None


def _with_new_empty_fields(skeleton: Any, saved: Any) -> Any:
    """Give a checkpoint saved before a field was added the fields its
    skeleton holds empty, at any depth: None, as Transition.raw_next_obs
    in every rollout the collector and the last-rollout placeholder hold,
    or a mapping holding nothing, as the entry in ext_state of a stateless
    extension appended to a stack the checkpoint was saved without (SAC's
    expert prefill, which joins its stack as ExpertPrefill). An empty field
    has no data to restore; a field with data stays required, so a
    mismatched checkpoint still fails. The count of non-finite steps comes
    from the skeleton too, at 0: the run that saved it never counted.

    Expand-then-contract shim (CLAUDE.md, refactoring rule 10), as the
    next-observation replay shim.
    """
    if not isinstance(skeleton, dict) or not isinstance(saved, dict):
        return saved
    out = dict(saved)
    for key, value in skeleton.items():
        if key in out:
            out[key] = _with_new_empty_fields(value, out[key])
        elif (
            value is None
            or (isinstance(value, dict) and not value)
            or key == NON_FINITE_STEPS_KEY
        ):
            out[key] = value
    return out


def _took_a_joint_clip(skeleton: Any) -> bool:
    """Whether skeleton's class declares joint_gradient_clip (a
    ClassVar[bool]): PPO's and APO's networks each clipped their own
    gradient until one clip over both took its place
    (update_steps.apply_gradients_clipped_together).
    Another agent's optimiser saved behind a clip is refused, as flax
    refuses any other optimiser layout."""
    return getattr(skeleton, "joint_gradient_clip", False)


def _without_removed_fields(skeleton: Any, saved: Any) -> Any:
    """Drop the saved fields a state class deleted and lists in its
    removed_fields (a ClassVar[frozenset[str]]), at any depth, so a
    checkpoint saved with them restores. Flax refuses a field its class
    lacks; a field the class does not list still fails, so a checkpoint of
    another agent or layout stays a mismatch.

    Expand-then-contract shim (CLAUDE.md, refactoring rule 10): a class
    drops a name from removed_fields once no checkpoint holding that
    field remains.
    """
    if not isinstance(saved, dict):
        return saved
    removed: frozenset[str] = getattr(skeleton, "removed_fields", frozenset())
    children = dict(_children(skeleton))
    return {
        key: _without_removed_fields(children[key], value) if key in children else value
        for key, value in saved.items()
        if key not in removed
    }


def _with_added_fields(skeleton: Any, saved: Any) -> Any:
    """Give a checkpoint saved before a state class gained the fields it
    lists in added_fields (a ClassVar[frozenset[str]]) those fields,
    at any depth, in the skeleton's structure, as NaN (-1 in integer
    leaves, as ajax.log.unevaluated): the run that saved it never computed
    them. A field the skeleton holds as None stays for
    _with_new_empty_fields. A missing field the class does not list still
    fails, so a checkpoint of another agent or layout stays a mismatch.

    Expand-then-contract shim (CLAUDE.md, refactoring rule 10): a class
    drops a name from added_fields once no checkpoint without that
    field remains.
    """
    if not isinstance(saved, dict):
        return saved
    children = dict(_children(skeleton))
    out = {
        key: _with_added_fields(children[key], value) if key in children else value
        for key, value in saved.items()
    }
    added: frozenset[str] = getattr(skeleton, "added_fields", frozenset())
    for name in added.difference(out.keys()):
        if children.get(name) is not None:
            never_computed = jax.tree.map(_never_computed, children[name])
            out[name] = serialization.to_state_dict(never_computed)
    return out


def _never_computed(leaf: Any) -> np.ndarray:
    """NaN in leaf's shape and type; -1 in an integer leaf."""
    leaf = np.asarray(leaf)
    return np.full_like(leaf, -1 if np.issubdtype(leaf.dtype, np.integer) else np.nan)


def _children(node: Any) -> Iterator[tuple[str, Any]]:
    """node's children by their keys in its state dict: jax's key paths
    name a class's or NamedTuple's field, a dict's key and a list's or
    tuple's index as flax's state dict does."""
    children, _ = jax.tree_util.tree_flatten_with_path(
        node, is_leaf=lambda child: child is not node
    )
    for path, child in children:
        if path:  # empty when node is itself a leaf
            yield jax.tree_util.keystr(path, simple=True), child


def _with_flat_moments(skeleton: Any, saved: Any) -> Any:
    """Give an optimiser state saved in one of get_adam_tx's layouts the
    skeleton's: one moment array per parameter array; its rule on the
    parameters raveled into one vector (optax.flatten), each moment's
    arrays, behind any leading seed axes, raveled and joined in the
    parameters' order; or moments_by_size's two groups, that vector over
    some arrays and the others alone. They are read as flax reads a state:
    by the parameters' keys, any other ignored, a missing one refused; an
    empty entry is a parameter another transformation steps (an
    optax.multi_transform group). A group labelled by the module it steps
    (FB's and TD-JEPA's parts) converts on that module's arrays alone
    (_part_views).

    Expand-then-contract shim (CLAUDE.md, refactoring rule 10), and the
    conversion between moments_by_size's layouts, which change with the
    members a program trains at once.
    """
    if not isinstance(skeleton, dict) or not isinstance(saved, dict):
        return saved
    out = dict(saved)
    for key, value in skeleton.items():
        if key not in out:
            continue
        if key == "opt_state" and "params" in skeleton:
            out[key] = _moments_like(value, out[key], skeleton["params"])
        else:
            out[key] = _with_flat_moments(value, out[key])
    return out


def _grouped(node: Any) -> bool:
    """Whether node is moments_by_size's two groups' state."""
    groups = node.get("inner_states") if isinstance(node, dict) else None
    return isinstance(groups, dict) and groups.keys() == {"joined", "per_array"}


def _part_views(node: Any, params: Any) -> Optional[dict]:
    """For an optax.multi_transform's state whose labels name the module
    each part steps (path[1] in FB's and TD-JEPA's), each part's params as
    optax.masked hands them to it: another part's arrays empty, so a
    moment's vector is split over the part's arrays alone. None for any
    other state, whose groups convert on every array as before."""
    groups = node.get("inner_states") if isinstance(node, dict) else None
    if not isinstance(groups, dict) or _grouped(node):
        return None
    flat, structure = jax.tree_util.tree_flatten_with_path(params)
    names = [[getattr(key, "key", None) for key in path] for path, _ in flat]
    owners = [next((name for name in path if name in groups), None) for path in names]
    if not flat or None in owners:
        return None
    return {
        label: jax.tree_util.tree_unflatten(
            structure,
            [
                leaf if owner == label else {}
                for (_, leaf), owner in zip(flat, owners, strict=False)
            ],
        )
        for label in groups
    }


def _moments_like(skeleton: Any, saved: Any, params: Any) -> Any:
    """saved with its moments laid out as skeleton lays them
    (_with_flat_moments)."""
    views = _part_views(skeleton, params)
    if views is not None and isinstance(saved, dict) and "inner_states" in saved:
        groups = skeleton["inner_states"]
        return {
            **saved,
            "inner_states": {
                label: _moments_like(groups[label], value, views[label])
                if label in groups
                else value
                for label, value in saved["inner_states"].items()
            },
        }
    if _grouped(saved) and not _same_keys(skeleton, saved):
        saved = _ungrouped(saved, params)
    if _grouped(skeleton) and not _grouped(saved):
        return _grouped_like(skeleton, saved, params)
    if isinstance(skeleton, dict) and isinstance(saved, dict):
        return {
            key: _moments_like(skeleton[key], value, params)
            if key in skeleton
            else value
            for key, value in saved.items()
        }
    if (
        isinstance(skeleton, dict)
        and np.ndim(saved) >= 1
        and _same_keys(params, skeleton)
    ):
        return _per_array(saved, params)
    if isinstance(skeleton, dict) or not isinstance(saved, dict):
        return saved
    return _joined_moments(skeleton, saved, params)


def _ungrouped(grouped: Any, params: Any) -> Any:
    """moments_by_size's state as its rule's, each moment one array per
    parameter: the joined group's vector split onto the arrays the other
    group leaves empty. A step count or hyperparameter, which both groups
    hold, is the per-array group's."""

    def merged(own: Any, joined: Any) -> Any:
        if isinstance(own, dict) and not isinstance(joined, dict):  # a moment
            return _per_array(joined, params, own)
        if isinstance(own, dict):
            return {key: merged(value, joined[key]) for key, value in own.items()}
        return own

    groups = grouped["inner_states"]
    return merged(groups["per_array"]["inner_state"], groups["joined"]["inner_state"])


def _grouped_like(skeleton: Any, saved: Any, params: Any) -> Any:
    """saved, its rule's state (each moment one vector or one array per
    parameter), as skeleton's moments_by_size groups hold it."""

    def masked(arrays: Any, own: Any, keep: bool) -> Any:
        # arrays with the entries of the other group empty.
        if isinstance(own, dict) and own:
            return {key: masked(arrays[key], own[key], keep) for key in own}
        return arrays if (not isinstance(own, dict)) == keep else {}

    def parts(own: Any, joined: Any, saved: Any) -> tuple[Any, Any]:
        if isinstance(own, dict) and not isinstance(joined, dict):  # a moment
            arrays = saved if isinstance(saved, dict) else _per_array(saved, params)
            whole = _joined_moments(joined, masked(arrays, own, False), params)
            return masked(arrays, own, True), whole
        if not isinstance(own, dict):
            return saved, saved
        if not isinstance(saved, dict) or not own.keys() <= saved.keys():
            raise ValueError(
                "The checkpoint's optimiser state does not hold this agent's"
                " moments: it was saved by an agent with another optimiser."
            )
        pairs = {key: parts(own[key], joined[key], saved[key]) for key in own}
        return {k: p[0] for k, p in pairs.items()}, {k: p[1] for k, p in pairs.items()}

    groups = skeleton["inner_states"]
    own, joined = parts(
        groups["per_array"]["inner_state"], groups["joined"]["inner_state"], saved
    )
    return {
        "inner_states": {
            "joined": {"inner_state": joined},
            "per_array": {"inner_state": own},
        }
    }


def _per_array(vector: Any, params: Any, own: Any = None) -> Any:
    """vector's pieces as one array per parameter, behind its leading seed
    axes, in the parameters' order; with own, a moment holding some arrays
    and empty entries, only the empty ones taken from vector. An empty
    parameter, another part's (_part_views), stays empty."""
    seed_axes = np.shape(vector)[:-1]
    out: dict = {}
    offset = 0
    for path, leaf in jax.tree_util.tree_flatten_with_path(params, is_leaf=_empty)[0]:
        keys = [key.key for key in path]
        entry = own
        for key in keys:
            entry = entry.get(key, {}) if isinstance(entry, dict) else {}
        if _empty(leaf):
            entry = {}
        elif own is None or (isinstance(entry, dict) and not entry):
            if np.shape(leaf)[: len(seed_axes)] != seed_axes:
                raise ValueError(
                    f"The checkpoint holds {seed_axes} seeds of moments, this"
                    f" agent {np.shape(leaf)[: len(seed_axes)]}."
                )
            shape = np.shape(leaf)[len(seed_axes) :]
            size = int(np.prod(shape))
            entry = np.reshape(
                vector[..., offset : offset + size], (*seed_axes, *shape)
            )
            offset += size
        node = out
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        node[keys[-1]] = entry
    if offset != np.shape(vector)[-1]:
        raise ValueError(
            "The checkpoint's optimiser moments do not fit this agent's"
            " parameters: it was saved by an agent with other networks."
        )
    return out


def _empty(node: Any) -> bool:
    return isinstance(node, dict) and not node


def _joined_moments(skeleton: Any, saved: Any, params: Any) -> Any:
    """saved with every moment held per array where skeleton holds
    one vector joined into that vector (_with_flat_moments)."""
    if isinstance(skeleton, dict) and isinstance(saved, dict):
        return {
            key: _joined_moments(skeleton[key], value, params)
            if key in skeleton
            else value
            for key, value in saved.items()
        }
    if isinstance(skeleton, dict) or not isinstance(saved, dict):
        return saved
    seed_axes = np.shape(skeleton)[:-1]
    parts: list[np.ndarray] = []
    for path, _ in jax.tree_util.tree_flatten_with_path(params)[0]:
        entry = saved
        for key in path:
            if not isinstance(entry, dict) or key.key not in entry:
                raise ValueError(
                    "The checkpoint's optimiser state has no moment for the "
                    f"parameter {jax.tree_util.keystr(path)}: it was saved by"
                    " an agent with other networks."
                )
            entry = entry[key.key]
            if isinstance(entry, dict) and not entry:  # another group's
                break
        if isinstance(entry, dict):
            continue
        if np.shape(entry)[: len(seed_axes)] != seed_axes:
            raise ValueError(
                f"The checkpoint holds {np.shape(entry)[: len(seed_axes)]} seeds"
                f" of moments for {jax.tree_util.keystr(path)}, this agent"
                f" {seed_axes}."
            )
        parts.append(np.reshape(entry, (*seed_axes, -1)))
    if not parts:
        raise ValueError(
            "The checkpoint's optimiser state holds no moment for this"
            " agent's parameters: it was saved by an agent with other networks."
        )
    return np.concatenate(parts, axis=-1)


def _without_own_gradient_clip(skeleton: Any, saved: Any) -> Any:
    """Give an optimiser state saved when its optimiser clipped the
    gradient first (get_adam_tx's max_grad_norm: a chain whose clip holds an
    empty state) the layout of the unclipped optimiser restoring it. The
    clip holds no data, so every moment and step count is kept. PPO's and
    APO's networks clipped their own gradients until each took its
    reference code's one clip over both
    (update_steps.apply_gradients_clipped_together); only their states take
    it (their classes declare joint_gradient_clip).

    Expand-then-contract shim (CLAUDE.md, refactoring rule 10), as the one
    that gives an old replay buffer its next observations.
    """
    if not isinstance(skeleton, dict) or not isinstance(saved, dict):
        return saved
    out = dict(saved)
    for key, value in skeleton.items():
        if key not in out:
            continue
        old = out[key]
        if key == "opt_state" and _behind_a_clip(value, old, skeleton.get("params")):
            out[key] = old["1"]
        else:
            out[key] = _without_own_gradient_clip(value, old)
    return out


def _behind_a_clip(new: Any, old: Any, params: Any = None) -> bool:
    """Whether old is new's layout chained after a clip's empty
    state; a moment held per array in old stands for one vector in
    new when it nests the keys of params (_with_flat_moments)."""
    if not isinstance(old, dict) or old.keys() != {"0", "1"}:
        return False
    empty = isinstance(old["0"], dict) and not old["0"]
    return empty and _same_keys(new, old["1"], params)


def _same_keys(new: Any, old: Any, params: Any = None) -> bool:
    """Whether two state dicts nest the same keys, a leaf of new
    matching a dict of old nesting the keys of params, when given."""
    if params is not None and not isinstance(new, dict) and isinstance(old, dict):
        return _same_keys(params, old)
    if not isinstance(new, dict) or not isinstance(old, dict):
        return not isinstance(new, dict) and not isinstance(old, dict)
    return new.keys() == old.keys() and all(
        _same_keys(new[key], old[key], params) for key in new
    )


def _check_memory_final_norm(skeleton: Any, saved: Any) -> None:
    """Refuse, saying how to restore it, a checkpoint whose transformer or
    mamba memory core lacks the final LayerNorm (ln_f) of the network
    restoring it, or has one that network lacks: flax reports a missing key
    without its cause and drops an extra one silently, and the norm with it.
    A checkpoint saved before the cores ended with ln_f restores into
    the network it was trained with (final_norm=False).

    Expand-then-contract (CLAUDE.md, refactoring rule 10): delete this
    check with MemoryConfig.final_norm once no such checkpoint remains.
    """
    if not isinstance(skeleton, dict) or not isinstance(saved, dict):
        return
    if "ln_f" in skeleton and "ln_f" not in saved:
        raise ValueError(
            "This checkpoint was saved before the transformer and mamba memory"
            " cores ended with a final LayerNorm (ln_f). Restore it into an"
            " agent built with memory=MemoryConfig(..., final_norm=False), its"
            " other settings unchanged. An APG Controller's parameters also map"
            " exactly onto the new network, its LayerNorm becoming the core's"
            " ln_f: ajax.agents.APG.networks.controller_params_with_final_norm."
            " It maps the parameters only, so a resumed training state must"
            " restart its optimizer."
        )
    if "ln_f" in saved and "ln_f" not in skeleton:
        raise ValueError(
            "This checkpoint's transformer or mamba memory core ends with a final"
            " LayerNorm (ln_f), which the agent restoring it, built with"
            " memory=MemoryConfig(..., final_norm=False), lacks. Restore it into"
            " an agent built with final_norm=True, the default."
        )
    for key, value in skeleton.items():
        if key in saved:
            _check_memory_final_norm(value, saved[key])


def _with_carry_template(skeleton: Any, saved: Any) -> Any:
    """Give a checkpoint whose actor carry template has another layout the
    skeleton's: an APG checkpoint saved before its transformer memory cached
    keys and values held each layer's inputs and validity flags, where the
    skeleton holds keys, values and flags. A state class whose actor carry
    is only the zero carry its rollouts start from (actor_carry_is_template,
    a ClassVar[bool]: APG) has nothing in it to restore, so the
    skeleton's template is the right one; any other actor carry is live
    state and still has to match.

    Expand-then-contract shim (CLAUDE.md, refactoring rule 10): delete it
    once no APG checkpoint saved with the older transformer memory
    layout remains.
    """
    if not getattr(skeleton, "actor_carry_is_template", False):
        return saved
    actor = saved.get("actor_state") if isinstance(saved, dict) else None
    if not isinstance(actor, dict) or "hidden_state" not in actor:
        return saved
    template = serialization.to_state_dict(skeleton.actor_state.hidden_state)
    if _same_keys(template, actor["hidden_state"]):
        return saved
    return {**saved, "actor_state": {**actor, "hidden_state": template}}


def _check_log_std_head(skeleton: Any, saved: Any) -> None:
    """Refuse, saying how to restore it, a checkpoint whose actor has the
    other log-std head than the network restoring it: a Dense layer over the
    features (log_std) or one parameter per action dimension
    (log_std_param). flax reports the missing head without its cause and
    drops the extra one silently. PPO's checkpoints saved before it learned
    the parameter, as its reference code does, hold the Dense head.

    Expand-then-contract (CLAUDE.md, refactoring rule 10): delete this
    check once no such checkpoint remains.
    """
    if not isinstance(skeleton, dict) or not isinstance(saved, dict):
        return
    if "log_std_param" in skeleton and "log_std_param" not in saved:
        if "log_std" in saved:
            raise ValueError(
                "This checkpoint's actor computes its log-std from the"
                " observation (a Dense head, log_std), PPO's default before it"
                " learned one log-std per action dimension. Restore it into an"
                " agent built with log_std_state_independent=False and"
                " log_std_init=-1.0, the network it was saved from, its other"
                " settings unchanged."
            )
    if "log_std_param" in saved and "log_std_param" not in skeleton:
        if "log_std" in skeleton:
            raise ValueError(
                "This checkpoint's actor learns one log-std per action dimension"
                " (log_std_param), which the agent restoring it, built with"
                " log_std_state_independent=False, lacks. Restore it into an"
                " agent built with log_std_state_independent=True, PPO's"
                " default."
            )
    for key, value in skeleton.items():
        if key in saved:
            _check_log_std_head(value, saved[key])


def _with_agent_obs_stats(skeleton: Any, state_dict: Any) -> Any:
    """Give an on-policy agent's checkpoint saved while its observation
    statistics lived in its env's normaliser (an earlier layout) those
    statistics in its collector, where they live now: a gymnax env's sets,
    one per env, merged into one (the parallel variance of Chan, Golub and
    LeVeque, 1979, Stanford report STAN-CS-79-773), a brax batch's rows, all the same,
    read once. The env state keeps its reward statistics, and a brax one
    its raw observation (its info's, else un-normalised from the saved
    statistics). The saved last observation stays as the env normalised
    it: one step acts on it.

    Expand-then-contract shim (CLAUDE.md, refactoring rule 10), as the
    next-observation replay shim.
    """
    from ajax.utils import online_denormalize
    from ajax.wrappers import RAW_OBS_KEY

    collector = getattr(skeleton, "collector_state", None)
    stats = getattr(collector, "obs_norm_info", None)
    saved = state_dict.get("collector_state") if isinstance(state_dict, dict) else None
    if stats is None or not isinstance(saved, dict) or saved.get("obs_norm_info"):
        return state_dict
    env = dict(saved["_env_state"])
    brax = isinstance(env.get("info"), dict)
    holder = dict(env["info"]) if brax else env
    norm = holder.get("normalization_info")
    if not isinstance(norm, dict) or norm.get("obs") is None:
        return state_dict
    count, mean, mean_2 = (
        np.asarray(norm["obs"][k]) for k in ("count", "mean", "mean_2")
    )
    if brax:
        raw = holder.pop(RAW_OBS_KEY, None)
        if raw is None:
            raw = online_denormalize(env["obs"], count, mean, mean_2)
        env["obs"] = np.asarray(raw, np.asarray(env["obs"]).dtype)
        count, mean, mean_2 = count[..., :1, :], mean[..., :1, :], mean_2[..., :1, :]
    else:
        seeds = np.ndim(stats.count) - 2  # the leading axes of a seed batch
        c = count.reshape(count.shape[: seeds + 1])  # (*seeds, n_envs)
        m = mean.reshape(*c.shape, -1)
        m2 = mean_2.reshape(*c.shape, -1)
        total = c.sum(-1, keepdims=True)[..., None]  # (*seeds, 1, 1)
        merged = (c[..., None] * m).sum(-2, keepdims=True) / total
        mean_2 = (m2 + c[..., None] * (m - merged) ** 2).sum(-2, keepdims=True)
        count, mean = total, merged
    assert collector is not None  # it holds the statistics
    env_state = collector._env_state
    kept = env_state.info if brax else vars(env_state)
    if "normalization_info" in kept:
        holder["normalization_info"] = {**norm, "obs": None}
    else:
        del holder["normalization_info"]
    if brax:
        env["info"] = holder
    arrays = {"var": mean_2 / count, "count": count, "mean": mean, "mean_2": mean_2}
    moved: dict[str, Any] = {k: v.astype(np.float32) for k, v in arrays.items()}
    moved["returns"] = None
    moved["swept"] = None  # no sweep's member reading: none was saved then
    collector_dict = {**saved, "_env_state": env, "obs_norm_info": moved}
    return {**state_dict, "collector_state": collector_dict}


def _check_raw_replay(skeleton: Any, saved: dict, saved_format: int) -> None:
    """Refuse a checkpoint of a replay agent written before its replay kept
    the environment's own observations and rewards (format 0), when its rows
    were normalised: the rewards when the environment normalises them, the
    observations when the saved environment state holds their statistics.
    Each row was normalised with the statistics of its collection, which
    are gone, so no migration recovers them, and this agent would normalise
    them again.

    Expand-then-contract (CLAUDE.md, refactoring rule 10): delete this check
    once no such checkpoint remains.
    """
    from ajax.environments.interaction import reward_statistics

    if saved_format >= 1:
        return
    agent, saved_agent = skeleton, saved
    if isinstance(skeleton, (tuple, list)) and skeleton:
        agent, saved_agent = skeleton[0], saved.get("0", {})
    collector = getattr(agent, "collector_state", None)
    if collector is None or collector.buffer_state is None:
        return
    obs_normalised = _saved_obs_normalised(saved_agent)
    if obs_normalised or reward_statistics(collector.env_state) is not None:
        raise ValueError(
            "This checkpoint was saved before a replay agent kept the"
            " environment's own observations and rewards in its replay: its"
            " rows were normalised with the statistics of their collection,"
            " which are not saved, and this agent would normalise them again."
            " Resume the run with the Ajax version that wrote it, or start it"
            " afresh."
        )


def _check_episode_keys(skeleton: Any, saved: Any, saved_format: int) -> None:
    """Refuse a checkpoint whose envs kept no episode counters for an agent
    whose envs key their resets by episode (ajax.wrappers.episode_start_key):
    resumed, every env's count would restart and replay the starts of its
    first episodes. Refuse the reverse too, which flax would report as an
    unknown field."""
    from ajax.wrappers import EPISODE_ROOT_KEY

    keyed = _holds_key(skeleton, EPISODE_ROOT_KEY)
    saved_keyed = _holds_key(saved, EPISODE_ROOT_KEY)
    if keyed and not saved_keyed:
        when = (
            f"before environment resets were keyed by episode (format {saved_format})"
            if saved_format < 3
            else "with episode keys off"
        )
        raise ValueError(
            f"This checkpoint was saved {when}: it holds no episode counters, so"
            " a resumed run would restart every environment's episode count and"
            " replay the starts of its first episodes. Resume it with episode"
            " keys off, as it was trained: build_env_from_id(env_id, ...,"
            " episode_keys=False), or"
            " ajax.environments.create.with_episode_keys(env, on=False) for an"
            " environment you built. Or start the run afresh."
        )
    if saved_keyed and not keyed:
        raise ValueError(
            "This checkpoint's environments keyed their resets by episode (it"
            " holds their episode counters), which the agent restoring it,"
            " built with episode_keys=False, lacks. Restore it into an agent"
            " whose environment keeps episode keys on, the default."
        )


def _holds_key(state_dict: Any, name: str) -> bool:
    """Whether a state dict holds name as a key, at any depth."""
    if not isinstance(state_dict, dict):
        return False
    return name in state_dict or any(_holds_key(v, name) for v in state_dict.values())


def checkpoint_exists(path: str) -> bool:
    """Whether a file exists at path; its contents are checked only when it
    is restored."""
    return os.path.isfile(os.path.abspath(path))

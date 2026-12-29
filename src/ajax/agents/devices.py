"""Training a run's members (its seeds, or a sweep's configurations over the
seeds) on several devices, each device training a slice of them as one
device would train them all (ActorCritic.train(devices=...)), or in
groups, one group after another (ActorCritic.train(runs_at_once=...))."""

import os
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Optional

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import SingleDeviceSharding

from ajax.buffers.host import is_on_host, rows_of


def checked_devices(
    devices: Optional[Sequence[Any]], in_python: bool, logging_config: Any
) -> Optional[list]:
    """train's devices as a list (None stays None), refusing
    an empty one, an environment that steps in Python and an
    evaluation_device."""
    if devices is None:
        return None
    devices = list(devices)
    if not devices:
        raise ValueError("devices is empty: pass None, or at least one")
    if in_python:
        raise ValueError(
            "A Gymnasium environment steps in this process, one seed after"
            " another: it takes no devices."
        )
    if getattr(logging_config, "evaluation_device", None) is not None:
        raise ValueError(
            "Members split over devices evaluate where they train: devices"
            " takes no evaluation_device."
        )
    return devices


def _members_may_split(
    n_members: int,
    in_python: bool,
    logging_config: Any,
    backend: str,
    runs_at_once: Optional[int],
) -> bool:
    """Whether a call's members may split over CPU devices: several members
    on the CPU (the backend), and nothing keeping them on one device (an
    environment stepping in Python, an evaluation_device, runs_at_once)."""
    if backend != "cpu" or n_members < 2 or in_python:
        return False
    if getattr(logging_config, "evaluation_device", None) is not None:
        return False
    return runs_at_once is None


def cpu_devices_to_split(
    n_members: int,
    in_python: bool,
    logging_config: Any,
    backend: str,
    cpu_devices: Sequence[Any],
    runs_at_once: Optional[int] = None,
) -> Optional[list]:
    """The devices a call given none splits its members over: every CPU
    device, when JAX shows several (asked for before it starts, with
    JAX_NUM_CPU_DEVICES) and the members may split (several of them on the
    CPU, nothing keeping them on one device); else None, the default device
    for all.

    XLA runs most of a small program on one core of a CPU device: one
    device per core lets a call use them all."""
    if len(cpu_devices) < 2:
        return None
    if not _members_may_split(
        n_members, in_python, logging_config, backend, runs_at_once
    ):
        return None
    return list(cpu_devices)


def cpu_split_hint(
    n_members: int,
    in_python: bool,
    logging_config: Any,
    backend: str,
    cpu_devices: Sequence[Any],
    runs_at_once: Optional[int],
    usable_cores: int,
    count_chosen: bool,
) -> Optional[str]:
    """What a call given no devices says when its members may split but
    share JAX's one CPU device, the process can use several cores, and
    nobody chose that count (count_chosen: JAX_NUM_CPU_DEVICES=1 keeps one
    device without the hint): how to ask JAX for one device per core. Else
    None."""
    if len(cpu_devices) != 1 or usable_cores < 2 or count_chosen:
        return None
    if not _members_may_split(
        n_members, in_python, logging_config, backend, runs_at_once
    ):
        return None
    return (
        f"These seeds share one CPU device. Set JAX_NUM_CPU_DEVICES={usable_cores}"
        f" before Python starts to split them over the {usable_cores} cores this"
        ' process can use (performance guide: "Every CPU core").'
    )


def usable_cores() -> int:
    """The cores this process can run on: its CPU affinity where the system
    keeps one (Linux, where taskset sets it), else every core."""
    affinity = getattr(os, "sched_getaffinity", None)
    if affinity is None:
        return os.cpu_count() or 1
    return len(affinity(0))


def cpu_device_count_chosen() -> bool:
    """Whether JAX was told how many CPU devices to show: with
    JAX_NUM_CPU_DEVICES (jax_num_cpu_devices) or XLA's
    --xla_force_host_platform_device_count."""
    if jax.config.jax_num_cpu_devices > 0:
        return True
    return "xla_force_host_platform_device_count" in os.environ.get("XLA_FLAGS", "")


def member_slices(n_members: int, n_devices: int) -> list[slice]:
    """Consecutive slices of n_members rows, one per device, whose sizes
    differ by one at most, the larger first; fewer members than devices use
    as many devices as there are members."""
    if n_members < 1 or n_devices < 1:
        raise ValueError(
            f"{n_members} members cannot be split over {n_devices} devices:"
            " both must be at least 1"
        )
    used = min(n_members, n_devices)
    size, larger = divmod(n_members, used)
    slices, start = [], 0
    for position in range(used):
        stop = start + size + (1 if position < larger else 0)
        slices.append(slice(start, stop))
        start = stop
    return slices


def train_on_devices(
    train: Callable, batched: tuple, devices: Optional[Sequence[Any]]
) -> Any:
    """Train applied to the batched arguments: on the default device without
    devices, else with the members of batched (pytrees whose leaves have the
    members on their first axis) split over devices (member_slices,
    member_parts), the members' results back in their order on devices[0].

    The slices are cut before any trains. Each is put on its device, where
    JAX then runs train, in a thread of its own: a training program's
    host-side steps (its logging callbacks, its evaluations between chunks)
    would otherwise make the devices take turns.
    """
    if devices is None:
        return train(*batched)
    n_members = int(jax.tree.leaves(batched)[0].shape[0])
    parts = member_parts(batched, member_slices(n_members, len(devices)))

    def put(tree: Any, device: Any) -> Any:
        # A ring in host memory stays there, beside its new device.
        def target(leaf: Any) -> Any:
            if not is_on_host(leaf):
                return device
            return SingleDeviceSharding(device, memory_kind=leaf.sharding.memory_kind)

        return jax.device_put(tree, jax.tree.map(target, tree))

    def train_part(part: tuple, device: Any) -> Any:
        return jax.block_until_ready(train(*put(part, device)))

    with ThreadPoolExecutor(max_workers=len(parts)) as pool:
        futures = [
            pool.submit(train_part, part, device)
            for part, device in zip(parts, devices, strict=False)
        ]
        results = [future.result() for future in futures]
    return joined([put(result, devices[0]) for result in results])


def members_at_once(
    n_members: int,
    in_python: bool,
    runs_at_once: Optional[int],
    devices: Optional[Sequence[Any]],
) -> int:
    """The most members one program trains at once: one where an env steps
    in Python (seed by seed), a group of runs_at_once, each device's largest
    slice (member_slices), else all."""
    if in_python:
        return 1
    if runs_at_once is not None:
        return min(runs_at_once, n_members)
    if devices is not None:
        first = member_slices(n_members, len(devices))[0]
        return first.stop - first.start
    return n_members


def checked_runs_at_once(
    runs_at_once: Optional[int], devices: Optional[list], in_python: bool
) -> Optional[int]:
    """train's runs_at_once, refusing a count below 1, devices
    and an environment that steps in Python."""
    if runs_at_once is None:
        return None
    if isinstance(runs_at_once, bool) or not isinstance(runs_at_once, int):
        raise ValueError(f"runs_at_once={runs_at_once!r}: pass a whole number")
    if runs_at_once < 1:
        raise ValueError(f"runs_at_once={runs_at_once}: pass at least 1, or None")
    if devices is not None:
        raise ValueError(
            "runs_at_once takes no devices: each device trains its slice of the"
            " runs at once."
        )
    if in_python:
        raise ValueError(
            "A Gymnasium environment steps in this process, one seed after"
            " another: it takes no runs_at_once."
        )
    return runs_at_once


def member_groups(n_members: int, size: int) -> list[slice]:
    """Consecutive slices of n_members rows, size rows each, the last
    smaller when size does not divide n_members."""
    return [
        slice(start, min(start + size, n_members))
        for start in range(0, n_members, size)
    ]


def train_in_groups(train: Callable, batched: tuple, size: int) -> Any:
    """Train applied to the batched arguments, size members at a time: each
    group of consecutive rows trains at once, one group after another, and the
    results come back in the members' order. A group can fit a GPU cache
    that all the members overflow (docs/guide/performance.md, "Seeds in
    groups"). batched's arrays are the call's: they are freed as the
    groups are cut from them."""
    n_members = int(jax.tree.leaves(batched)[0].shape[0])
    if size >= n_members:
        return train(*batched)

    groups = member_parts(batched, member_groups(n_members, size), consume=True)
    # Each group ends before the next starts: dispatched at once, the CPU
    # would run them side by side.
    return joined([jax.block_until_ready(train(*group)) for group in groups])


def member_batched(tree: Any) -> list[bool]:
    """Whether each leaf of tree (the members on its leaves' first axis)
    holds a row per member, by vmap's own rule: what a member sees of the
    leaf under jax.vmap is one dimension smaller. A pytree may keep
    leaves every member shares, which vmap never batches: MuJoCo Warp's
    DataWarp keeps one contact buffer and its counters for all worlds
    (mujoco.mjx.warp.types.DATA_NON_VMAP)."""
    leaves, structure = jax.tree.flatten(tree)
    layout = (structure, tuple(np.shape(leaf) for leaf in leaves))
    try:
        known = _MEMBER_BATCHED.get(layout)
    except TypeError:  # a node whose static data cannot be hashed
        return _member_batched(tree, leaves)
    if known is None:
        known = _member_batched(tree, leaves)
        if len(_MEMBER_BATCHED) >= KEPT_LAYOUTS:
            _MEMBER_BATCHED.pop(next(iter(_MEMBER_BATCHED)))
        _MEMBER_BATCHED[layout] = known
    return list(known)


def _member_batched(tree: Any, leaves: list) -> list[bool]:
    seen: list[tuple] = []

    def record(member: Any) -> int:
        seen.extend(np.shape(leaf) for leaf in jax.tree.leaves(member))
        return 0

    if leaves:
        jax.eval_shape(jax.vmap(record), tree)
    return [np.shape(leaf) != shape for leaf, shape in zip(leaves, seen, strict=True)]


#: member_batched's answers by the tree's structure and shapes, which alone
#: decide them: a resumed call asks it of its state every call.
_MEMBER_BATCHED: dict[Any, list[bool]] = {}
KEPT_LAYOUTS = 64


def member_parts(
    batched: Any, parts: Sequence[int | slice], consume: bool = False
) -> list:
    """batched cut into the members of each part (a slice, or one member
    by its index): its rows of each leaf with a row per member
    (member_batched), and a copy of each leaf the members share,
    whole. Each part's training takes over the arrays it is given (a resumed
    state is donated). With consume they replace batched's, which are
    freed: kept, the whole would hold the state a second time beside its
    parts. A ring in host memory stays there, and goes as soon as it is cut,
    before the next one is."""
    leaves, structure = jax.tree.flatten(batched)
    columns = []
    for leaf, row in zip(leaves, member_batched(batched), strict=True):
        cuts = [rows_of(leaf, part) if row else jnp.copy(leaf) for part in parts]
        if consume and is_on_host(leaf):
            _free([leaf], jax.block_until_ready(cuts))
        columns.append(cuts)
    if consume:
        _free(leaves, columns)
    return [jax.tree.unflatten(structure, cuts) for cuts in zip(*columns, strict=True)]


def _free(arrays: Sequence[Any], successors: Any) -> None:
    """Frees arrays, whose rows successors hold, but for those successors
    themselves keep (an index that returned the array it was given)."""
    kept = {id(leaf) for leaf in jax.tree.leaves(successors)}
    for array in arrays:
        if isinstance(array, jax.Array) and id(array) not in kept:
            if not array.is_deleted():
                array.delete()


def joined_rows(rows: Sequence[Any], join: Callable) -> Any:
    """join(rows) (a stack, a concatenation), rows in host memory freed
    once joined: a run's rings, joined leaf by leaf, are then never held
    twice whole."""
    whole = join(rows)
    if is_on_host(whole):
        _free(rows, jax.block_until_ready(whole))
    return whole


def joined(results: list) -> Any:
    """The results of consecutive slices of the members, as one result.

    Leaf by leaf, into the first result's structure: each call builds its own
    networks and optimisers, which a state carries as static fields that do
    not compare equal between calls. A leaf with a row per member
    (member_batched) joins the slices' rows; a leaf the members share
    is the first slice's, one as in a run of all the members at once
    (MuJoCo Warp's contact buffer, which each step refills)."""
    rows = member_batched(results[0])
    columns = zip(*(jax.tree.leaves(result) for result in results), strict=True)
    members = [
        joined_rows(leaves, jnp.concatenate) if row else leaves[0]
        for leaves, row in zip(columns, rows, strict=True)
    ]
    return jax.tree.unflatten(jax.tree.structure(results[0]), members)

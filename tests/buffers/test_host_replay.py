"""A replay keeping its rows in host memory (ReplayAgent.replay_on_host,
ajax.buffers.host).

Contract (the option's docstring: "the same batches for the same keys"):
- after the same adds, a host ring holds the rows, write position and
  fullness a device ring holds;
- for a key, a host ring's batch is the one flashbax samples from the same
  rows on the device: rows alone, a sequence replay's windows, n-step rows;
- a resumed run's replay goes where the agent keeps it and grows there,
  keeping its rows;
- an agent trained with the option ends in the state its device run does,
  its ring in pinned host memory.
The reference is flashbax's add and sample on a device ring, the code every
replay agent ran before the option.
"""

from __future__ import annotations

from typing import Optional

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ajax import SAC
from ajax.buffers.host import is_on_host
from ajax.buffers.utils import (
    add_rows,
    get_buffer,
    grow_replay,
    init_buffer,
    placed_replay,
)
from ajax.environments.create import build_env_from_id
from ajax.state import EnvironmentConfig

#: Rows per env each ring holds: 5 steps fill part of it, 13 wrap it.
RING = 8


def _env_args(n_envs: int) -> EnvironmentConfig:
    env, env_params = build_env_from_id("Pendulum-v1")
    return EnvironmentConfig(
        env=env, env_params=env_params, continuous=True, n_envs=n_envs
    )


def _rows(experience: dict, key: jax.Array, length: Optional[int] = None) -> dict:
    """Random rows for every field, one per env ([n_envs, ...]), or length
    per env ([n_envs, length, ...]): a row read from the wrong slot or env
    differs."""
    rows = {}
    for name, ring in experience.items():
        shape = (ring.shape[0], *(() if length is None else (length,)), *ring.shape[2:])
        key, draw = jax.random.split(key)
        rows[name] = jax.random.normal(draw, shape).astype(ring.dtype)
    return rows


def _filled(buffer, n_envs: int, steps: int) -> tuple:
    """A device ring and a host ring, each given the same steps rows."""
    device = init_buffer(buffer, _env_args(n_envs), rows_per_env=RING)
    host = init_buffer(buffer, _env_args(n_envs), rows_per_env=RING, on_host=True)
    add = jax.jit(buffer.add)
    for step in range(steps):
        row = _rows(device.experience, jax.random.PRNGKey(step))
        device, host = add(device, row), add(host, row)
    return device, host


def _assert_same(ours, theirs) -> None:
    for got, want in zip(jax.tree.leaves(ours), jax.tree.leaves(theirs), strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


@pytest.mark.parametrize("n_envs", [1, 3])
@pytest.mark.parametrize("steps", [5, 13], ids=["filling", "wrapped"])
@pytest.mark.parametrize(
    "sampled",
    [{}, {"sequence_length": 3}, {"n_step": 3, "gamma": 0.9}],
    ids=["rows", "windows", "n-step"],
)
def test_a_host_ring_holds_and_samples_the_rows_a_device_ring_does(
    n_envs, steps, sampled
):
    """Catches a host add writing another slot than flashbax's (or leaving
    its write position behind), and a host draw of other rows than
    flashbax's for the same key: the window's start off its ring's oldest
    row once it has wrapped, an env index or a key taken in another order."""
    buffer = get_buffer(RING * n_envs, 4, n_envs, **sampled)
    device, host = _filled(buffer, n_envs, steps)
    assert all(is_on_host(ring) for ring in jax.tree.leaves(host.experience))
    _assert_same(host, device)

    sample = jax.jit(buffer.sample)
    for key in jax.random.split(jax.random.PRNGKey(1), 16):
        _assert_same(sample(host, key), sample(device, key))


def test_rows_added_together_land_where_flashbax_puts_them():
    """A dataset's rows go in with one add of a run of rows per env
    (seed_replay): catches a host add writing them at slots that do not
    wrap round the ring, or advancing its position by one row."""
    buffer = get_buffer(RING * 2, 4, 2)
    device, host = _filled(buffer, 2, 6)
    rows = _rows(device.experience, jax.random.PRNGKey(7), length=5)
    _assert_same(jax.jit(add_rows)(host, rows), jax.jit(add_rows)(device, rows))


def test_a_resumed_replay_moves_where_it_is_kept_and_grows_there():
    """Host-side, as a resume does before it trains: a device ring moves to
    the host, grows there keeping its rows, and comes back. Catches a move
    or a growth that loses rows, and a growth staging a host ring on the
    device (its result would come back in device memory)."""
    buffer = get_buffer(RING * 2, 4, 2)
    device, _ = _filled(buffer, 2, 5)
    assert placed_replay(device, on_host=False) is device

    moved = placed_replay(device, on_host=True)
    grown = grow_replay(moved, RING + 4)
    back = placed_replay(grown, on_host=False)
    assert all(is_on_host(ring) for ring in jax.tree.leaves(grown.experience))
    assert not any(is_on_host(ring) for ring in jax.tree.leaves(back.experience))
    for name, ring in device.experience.items():
        for state in (moved, grown, back):
            stored = np.asarray(state.experience[name])
            np.testing.assert_array_equal(stored[:, :5], np.asarray(ring)[:, :5])
            np.testing.assert_array_equal(stored[:, 5:], 0)
        assert back.experience[name].shape[1] == RING + 4
    assert int(grown.current_index) == 5 and not bool(grown.is_full)


def test_sac_with_its_replay_on_the_host_trains_as_on_the_device():
    """The option changes no number: two seeds of SAC, a call given no
    further horizon and a resumed call that grows the ring to the run's,
    end in the device run's state, leaf by leaf
    (NaN where both are NaN: the returns of episodes not yet ended), the
    ring in pinned host memory; the device run's state resumed with the
    option moves there. Catches the run's replay left on the device (the
    option ignored at init or on resume) and any batch other than the
    device run's."""
    options = {
        "n_envs": 2,
        "buffer_size": 200,
        "batch_size": 8,
        "learning_starts": 20,
        "actor_architecture": ("8",),
        "critic_architecture": ("8",),
    }
    on_device = SAC("Pendulum-v1", **options)
    on_host = SAC("Pendulum-v1", replay_on_host=True, **options)
    first = {"seed": [0, 1], "logging_config": None}
    run = {**first, "total_timesteps": 200}

    def ring(state):
        return state.collector_state.buffer_state.experience["obs"]

    def assert_same(ours, theirs):
        for got, want in zip(
            jax.tree.leaves(ours), jax.tree.leaves(theirs), strict=True
        ):
            np.testing.assert_array_equal(np.asarray(got), np.asarray(want))

    host, _ = on_host.train(n_timesteps=40, **first)
    device, _ = on_device.train(n_timesteps=40, **first)
    assert is_on_host(ring(host))
    assert_same(host, device)

    host, _ = on_host.train(n_timesteps=60, initial_state=host, **run)
    device, _ = on_device.train(n_timesteps=60, initial_state=device, **run)
    assert is_on_host(ring(host)) and ring(host).shape == ring(device).shape
    assert_same(host, device)

    moved, _ = on_host.train(n_timesteps=40, initial_state=device, **run)
    assert is_on_host(ring(moved))
    assert jnp.shape(ring(moved)) == (2, 2, 100, 3)  # buffer_size // n_envs

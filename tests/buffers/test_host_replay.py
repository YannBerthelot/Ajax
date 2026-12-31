"""A replay keeping its rows in host memory (ReplayAgent.replay_on_host,
ajax.buffers.host).

Contract (the option's docstring: "the same batches for the same keys"):
- after the same adds, a host ring holds the rows, write position and
  fullness a device ring holds;
- for a key, a host ring's batch is the one flashbax samples from the same
  rows on the device: rows alone, a sequence replay's windows, n-step rows;
- a resumed run's replay goes where the agent keeps it and grows there,
  keeping its rows;
- a checkpoint restores its rows as the agent keeps them, one ring of words
  in host memory (ajax.buffers.packed) or a ring per field on the device,
  whichever layout it was saved in (a ring per field before the words);
- an agent trained with the option ends in the state its device run does,
  its ring in pinned host memory;
- a sampled field reads as any device array: on a GPU, a [B, 1] field
  reshaped to [B], indexed or kept compiles (large tests, skipped without one).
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
from ajax.buffers.host import HOST, host_gather, is_on_host
from ajax.buffers.packed import PackedRows
from ajax.buffers.utils import (
    BEHAVIOUR_FIELDS,
    add_rows,
    get_buffer,
    grow_replay,
    init_buffer,
    placed_replay,
)
from ajax.environments.create import build_env_from_id
from ajax.extensions.base import Extension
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


def _by_field(tree):
    """tree with a host ring of words (ajax.buffers.packed) read as its
    fields, as a device ring holds them."""
    packed = lambda x: isinstance(x, PackedRows)  # noqa: E731
    return jax.tree.map(lambda x: dict(x) if packed(x) else x, tree, is_leaf=packed)


def _assert_same(ours, theirs) -> None:
    ours, theirs = _by_field(ours), _by_field(theirs)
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
    # In host memory, one ring of words, which the add and sample read.
    assert isinstance(moved.experience, PackedRows)
    assert isinstance(grown.experience, PackedRows)
    for name, ring in device.experience.items():
        for state in (moved, grown, back):
            stored = np.asarray(state.experience[name])
            np.testing.assert_array_equal(stored[:, :5], np.asarray(ring)[:, :5])
            np.testing.assert_array_equal(stored[:, 5:], 0)
        assert back.experience[name].shape[1] == RING + 4
    assert int(grown.current_index) == 5 and not bool(grown.is_full)


@pytest.mark.parametrize("on_host", [True, False], ids=["host", "device"])
def test_a_replay_copied_to_numpy_resumes_where_the_agent_keeps_it(on_host):
    """Catches a resume asking a NumPy ring (a state copied off the device to
    keep it) for its placement, which only a JAX array has."""
    device, _ = _filled(get_buffer(RING * 2, 4, 2), 2, 5)

    placed = placed_replay(jax.tree.map(np.asarray, device), on_host=on_host)

    for name, ring in device.experience.items():
        np.testing.assert_array_equal(placed.experience[name], ring)
        assert is_on_host(placed.experience[name]) == on_host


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

    assert_same = _assert_same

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


@pytest.mark.parametrize(
    "saved_on_host, resumed_on_host",
    [(False, True), (True, False), (True, True)],
    ids=["fields-to-words", "words-to-device", "words-to-words"],
)
def test_a_checkpoint_restores_its_rows_as_the_agent_keeps_them(
    tmp_path, saved_on_host, resumed_on_host
):
    """A ring per field is what a host replay saved before the ring of words
    (or any device replay) holds on disk. Catches it restored as it was into
    an agent keeping its replay in host memory, whose add and sample read
    one ring of words, or restored onto the device; a ring of words restored
    as words into an agent keeping its replay on the device (replay_on_host
    changed on resume); and a row changed on the way. The resumed call
    trains on it."""
    from ajax.checkpoint import load_checkpoint, save_checkpoint

    options = {
        "n_envs": 2,
        "buffer_size": 200,
        "batch_size": 8,
        "learning_starts": 20,
        "actor_architecture": ("8",),
        "critic_architecture": ("8",),
    }
    call = {"seed": [0, 1], "logging_config": None}
    saver = SAC("Pendulum-v1", replay_on_host=saved_on_host, **options)
    state, _ = saver.train(n_timesteps=40, **call)
    path = str(tmp_path / "run.pkl")
    save_checkpoint(state, path)
    agent = SAC("Pendulum-v1", replay_on_host=resumed_on_host, **options)

    restored = load_checkpoint(agent, path)

    replay = restored.collector_state.buffer_state
    kind = "pinned_host" if resumed_on_host else "device"
    assert isinstance(replay.experience, PackedRows) == resumed_on_host
    assert {x.sharding.memory_kind for x in jax.tree.leaves(replay.experience)} == {
        kind
    }
    _assert_same(replay, state.collector_state.buffer_state)
    resumed, _ = agent.train(n_timesteps=20, initial_state=restored, **call)
    assert int(resumed.collector_state.buffer_state.current_index[0]) == 30


#: Ways an agent or an extension reads a [B, 1] field: as [B], by its one
#: column, as it is.
READS = {
    "reshaped": lambda rows: rows.reshape(rows.shape[0]),
    "indexed": lambda rows: rows[..., 0],
    "kept": lambda rows: rows * jnp.ones((rows.shape[0], 1)),
}


@pytest.mark.parametrize("read", list(READS))
@pytest.mark.parametrize("members", [1, 4], ids=["one", "vmapped"])
def test_a_one_wide_field_from_a_host_ring_reads_like_a_device_array(
    read: str, members: int
) -> None:
    """Catches the GPU compile error of a [B, 1] field read as [B] (the
    behaviour log-probability, read so by the EVarEst study's RatioMSE:
    "Bitcast cannot have different memory spaces"): the reshape became a
    bitcast of the gather still in host memory. On the CPU, which compiled
    it, it checks the rows."""
    # Member m's ring holds m * 64 + r in row r; each member reads rows
    # 0, 2, ..., 62, whose sum is 32 * 64 * m + 992.
    ring = np.arange(members * 64.0, dtype=np.float32).reshape(members, 1, 64, 1)
    rows = jnp.tile(jnp.arange(0, 64, 2), (members, 1))

    def total(ring: jax.Array, rows: jax.Array) -> jax.Array:
        return jnp.sum(READS[read](host_gather(ring, rows)))

    got = jax.jit(jax.vmap(total))(jax.device_put(ring, HOST), rows)

    np.testing.assert_array_equal(np.asarray(got), 2048.0 * np.arange(members) + 992)


class ReadsTheBehaviourLogProb(Extension):
    """A critic loss of zero times the stored log-probability, read as [B]
    as the EVarEst study's RatioMSE reads it, so that its gather stays in
    the program."""

    name = "reads_behaviour_log_prob"
    buffer_fields = BEHAVIOUR_FIELDS
    keys = frozenset({"actions", "critic_params", *BEHAVIOUR_FIELDS})
    batch_keys = {"critic_loss": keys}

    def critic_loss(self, agent_state, ext_state, batch, context):
        log_b = batch["behaviour_log_prob"].reshape(batch["actions"].shape[0])
        known = jnp.where(jnp.isfinite(log_b), log_b, 0.0)
        params = sum(jnp.sum(x) for x in jax.tree.leaves(batch["critic_params"]))
        return 0.0 * jax.lax.stop_gradient(jnp.mean(known)) * params


@pytest.mark.large
@pytest.mark.skipif(jax.default_backend() != "gpu", reason="needs a GPU")
def test_sac_reading_a_behaviour_field_from_a_host_replay_trains_on_a_gpu() -> None:
    """Catches the study's failure itself: SAC with its replay on the host,
    two seeds and an extension reading behaviour_log_prob as [B] did not
    compile on a GPU. Its warm-up rows hold the uniform density's log."""
    agent = SAC(
        "Pendulum-v1",
        n_envs=1,
        buffer_size=200,
        batch_size=8,
        learning_starts=20,
        replay_on_host=True,
        extensions=(ReadsTheBehaviourLogProb(),),
    )

    state, _ = agent.train(seed=[0, 1], n_timesteps=40, logging_config=None)

    replay = state.collector_state.buffer_state
    assert replay is not None
    ring = replay.experience["behaviour_log_prob"]
    uniform = np.float32(-np.log(2.0))  # Pendulum's one action dimension on [-1, 1]
    np.testing.assert_array_equal(np.asarray(ring)[:, 0, :20, 0], uniform)


@pytest.mark.large
@pytest.mark.skipif(jax.default_backend() != "gpu", reason="needs a GPU")
@pytest.mark.parametrize(
    "env, options",
    [("gymnasium:Pendulum-v1", {}), ("Pendulum-v1", {"runs_at_once": 2})],
    ids=["seed by seed", "in groups of two, then one"],
)
def test_a_resume_seed_by_seed_never_puts_a_host_replay_on_the_gpu(env, options):
    """Catches each seed's rows cut from the host ring onto the GPU, where
    the seeds then trained and were joined: TD-JEPA on a Gymnasium
    environment held 2.6 times its replay there, resumed, and ran out of
    memory. A CPU keeps such a cut on the host, so only a GPU shows it. The
    fresh run, whose rings never leave the host, gives the memory training
    itself takes; a quarter of the rings is far above what the resume's few
    other programs may add to it."""
    rows = 1_000_000
    agent = SAC(
        env,
        n_envs=1,
        buffer_size=rows,
        batch_size=8,
        learning_starts=16,
        actor_architecture=("8", "relu"),
        critic_architecture=("8", "relu"),
        replay_on_host=True,
    )
    call = {"seed": [0, 1, 2], "n_timesteps": 32, "total_timesteps": rows, **options}

    def peak() -> int:
        return jax.devices()[0].memory_stats()["peak_bytes_in_use"]

    fresh, _ = agent.train(logging_config=None, **call)
    before = peak()
    state, _ = agent.train(logging_config=None, initial_state=fresh, **call)

    rings = jax.tree.leaves(state.collector_state.buffer_state.experience)
    assert {ring.sharding.memory_kind for ring in rings} == {"pinned_host"}
    assert peak() - before < sum(ring.nbytes for ring in rings) / 4
    np.testing.assert_array_equal(state.collector_state.timestep, [64] * 3)


@pytest.mark.large
@pytest.mark.skipif(jax.default_backend() != "gpu", reason="needs a GPU")
def test_one_seed_picked_out_of_a_state_resumes_with_its_replay_on_the_host():
    """Catches a resume that believes the type of a host ring the caller
    indexed, which says host while its rows are on the GPU, and so leaves
    them there for the whole run."""
    options = {"n_envs": 1, "buffer_size": 200, "batch_size": 8, "learning_starts": 16}
    agent = SAC("Pendulum-v1", replay_on_host=True, **options)
    call = {"n_timesteps": 32, "total_timesteps": 64, "logging_config": None}
    both, _ = agent.train(seed=[0, 1], **call)
    picked = jax.tree.map(lambda leaf: leaf[1:], both)
    rows = np.asarray(both.collector_state.buffer_state.experience["obs"])[1:, :, :32]

    state, _ = agent.train(seed=[1], initial_state=picked, **call)

    rings = state.collector_state.buffer_state.experience
    assert {x.sharding.memory_kind for x in jax.tree.leaves(rings)} == {"pinned_host"}
    np.testing.assert_array_equal(np.asarray(rings["obs"])[:, :, :32], rows)

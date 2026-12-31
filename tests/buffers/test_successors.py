"""A replay storing each observation once (ajax.buffers.successors,
ReplayAgent.replay_final_share).

Contract (the option's docstring: "its batches are those of a replay storing
next_obs whole"):
- after the same adds, the rows read back (whole_rows) are those a replay
  storing next_obs holds, the next observations that are not the next
  row's (an episode's end, a seam) included, on a device or a host ring;
- for a key, its batch is the stored replay's: rows alone, a sequence
  replay's windows, n-step rows;
- rows added together (a dataset) and a ring grown for a resumed run keep
  their next observations;
- rows needing more final observations than it keeps are counted, and the
  check refuses them, never silently;
- a checkpoint storing next_obs resumes into it with the same rows.
The reference is the replay storing next_obs whole, which every replay
agent ran before the option.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ajax.buffers.successors import EVERY_ROW_UP_TO, check_final_observations
from ajax.buffers.utils import (
    add_rows,
    get_buffer,
    grow_replay,
    init_buffer,
    rows_on_host,
    whole_rows,
    with_final_room,
    with_whole_next_obs,
)
from ajax.environments.create import build_env_from_id
from ajax.state import EnvironmentConfig

#: Rows per env each ring holds: 5 steps fill part of it, 13 wrap it.
RING = 8
SHARE = 0.25


def _env_args(n_envs: int) -> EnvironmentConfig:
    env, env_params = build_env_from_id("Pendulum-v1")
    return EnvironmentConfig(
        env=env, env_params=env_params, continuous=True, n_envs=n_envs
    )


def _stream(n_envs: int, steps: int, ends: tuple, key: jax.Array) -> list:
    """steps rows per env, each row's next_obs the next row's obs except
    after the steps in ends (an episode's end: the next row starts anew)."""
    width = 3  # Pendulum's observation
    obs = jax.random.normal(key, (steps + 1, n_envs, width))
    rows = []
    for step in range(steps):
        key, draw = jax.random.split(jax.random.fold_in(key, step))
        next_obs = obs[step + 1]
        if step in ends:  # the final observation, not the next row's
            next_obs = jax.random.normal(draw, (n_envs, width))
        rows.append(
            {
                "obs": obs[step],
                "next_obs": next_obs,
                "action": jax.random.normal(draw, (n_envs, 1)),
                "reward": jax.random.normal(jax.random.fold_in(draw, 1), (n_envs, 1)),
                "terminated": jnp.zeros((n_envs, 1)),
                "truncated": jnp.full((n_envs, 1), float(step in ends)),
            }
        )
    return rows


def _filled(buffer, n_envs: int, steps: int, ends: tuple, on_host: bool) -> tuple:
    """A ring storing next_obs and one storing each observation once, each
    given the same rows."""
    args = _env_args(n_envs)
    stored = init_buffer(buffer, args, rows_per_env=RING, on_host=on_host)
    once = init_buffer(
        buffer, args, rows_per_env=RING, on_host=on_host, final_share=SHARE
    )
    add = jax.jit(buffer.add)
    for row in _stream(n_envs, steps, ends, jax.random.PRNGKey(0)):
        stored, once = add(stored, row), add(once, row)
    return stored, once


def _assert_same(ours, theirs) -> None:
    assert str(jax.tree.structure(ours)) == str(jax.tree.structure(theirs))
    for got, want in zip(jax.tree.leaves(ours), jax.tree.leaves(theirs), strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


@pytest.mark.parametrize("on_host", [False, True], ids=["device", "host"])
@pytest.mark.parametrize("n_envs", [1, 3])
@pytest.mark.parametrize("steps", [5, 13], ids=["filling", "wrapped"])
@pytest.mark.parametrize(
    "sampled",
    [{}, {"sequence_length": 3}, {"n_step": 3, "gamma": 0.9}],
    ids=["rows", "windows", "n-step"],
)
def test_a_ring_storing_each_observation_once_samples_the_stored_batches(
    on_host, n_envs, steps, sampled
):
    """Catches a next observation read off the wrong row: the slot after
    the newest row (the oldest one once wrapped) instead of the pending
    one, a final observation lost or read for another row, a successor
    that does not wrap round the ring, and a draw of other rows than the
    stored replay's for the same key."""
    buffer = get_buffer(RING * n_envs, 4, n_envs, **sampled)
    stored, once = _filled(buffer, n_envs, steps, ends=(1, 6, 11), on_host=on_host)
    _assert_same(whole_rows(once), dict(stored.experience))

    sample = jax.jit(buffer.sample)
    for key in jax.random.split(jax.random.PRNGKey(1), 16):
        _assert_same(sample(once, key), sample(stored, key))


def test_rows_added_together_keep_their_next_observations():
    """A dataset's rows go in with one add of a run of rows per env
    (seed_replay): catches the run's own ends, or the end between the
    ring's newest row and the run's first, left out."""
    buffer = get_buffer(RING * 2, 4, 2)
    stored, once = _filled(buffer, 2, 6, ends=(2,), on_host=False)
    run = _stream(2, 5, ends=(0, 3), key=jax.random.PRNGKey(9))
    rows = {k: jnp.stack([row[k] for row in run], axis=1) for k in run[0]}
    stored = add_rows(stored, rows)
    once = jax.jit(add_rows)(once, rows)
    _assert_same(whole_rows(once), dict(stored.experience))


def test_rows_filling_the_whole_ring_keep_their_next_observations():
    """One add of as many rows as the ring holds overwrites the row before
    them: catches its final observation read for the new row in its slot."""
    buffer = get_buffer(RING * 2, 4, 2)
    stored, once = _filled(buffer, 2, 5, ends=(4,), on_host=False)
    run = _stream(2, RING, ends=(3,), key=jax.random.PRNGKey(9))
    rows = {k: jnp.stack([row[k] for row in run], axis=1) for k in run[0]}
    stored, once = add_rows(stored, rows), jax.jit(add_rows)(once, rows)
    _assert_same(whole_rows(once), dict(stored.experience))


@pytest.mark.parametrize("on_host", [False, True], ids=["device", "host"])
@pytest.mark.parametrize("n_envs", [1, 2])
def test_a_training_step_needs_no_more_memory_for_a_longer_ring(n_envs, on_host):
    """Adding a row then sampling, in a loop: catches a step copying a whole
    ring column, whose time then grows with the ring (about 19 ms a step for
    50 runs of 300k rows). The copy needs the column's bytes as
    scratch memory: 40 kB per env at 10,000 rows, 400 kB at 100,000."""
    row = _stream(n_envs, 1, (), jax.random.PRNGKey(0))[0]

    def scratch_bytes(length: int) -> int:
        buffer = get_buffer(length * n_envs, 4, n_envs)
        ring = init_buffer(
            buffer,
            _env_args(n_envs),
            rows_per_env=length,
            on_host=on_host,
            final_share=0.01,
        )

        def step(ring, key):
            ring = buffer.add(ring, row)
            return ring, buffer.sample(ring, key)

        def loop(ring, keys):
            return jax.lax.scan(step, ring, keys)

        keys = jax.random.split(jax.random.PRNGKey(1), 5)
        program = jax.jit(loop, donate_argnums=0).lower(ring, keys).compile()
        memory = program.memory_analysis()
        assert memory is not None
        return memory.temp_size_in_bytes

    # A column of 1-byte cells would already add 90,000 bytes.
    assert scratch_bytes(100_000) - scratch_bytes(10_000) < 90_000


@pytest.mark.parametrize("on_host", [False, True], ids=["device", "host"])
def test_a_ring_grown_for_a_resumed_run_keeps_its_next_observations(on_host):
    """Host-side, as a resume does before it trains: catches a growth that
    pads the rows' final-observation slots with a value naming one, or
    loses the pending next observation."""
    buffer = get_buffer(RING * 2, 4, 2)
    stored, once = _filled(buffer, 2, 6, ends=(1, 3), on_host=on_host)
    _assert_same(
        whole_rows(grow_replay(once, 2 * RING, SHARE)),
        dict(grow_replay(stored, 2 * RING).experience),
    )


@pytest.mark.parametrize("on_host", [False, True], ids=["device", "host"])
def test_a_ring_given_its_next_observations_back_holds_the_stored_rows(on_host):
    """Host-side, as a resume by an agent keeping no final observations does
    (replay_final_share=None): catches a final observation put on another
    row, the pending one lost, and rows moved off where the replay keeps
    them."""
    buffer = get_buffer(RING * 3, 4, 3)
    stored, once = _filled(buffer, 3, 13, ends=(1, 6, 11), on_host=on_host)

    whole = with_whole_next_obs(once)

    assert whole.finals is None
    assert rows_on_host(whole) == on_host
    _assert_same(dict(whole.experience), dict(stored.experience))


def _ending_rows(n: int, key: jax.Array) -> dict:
    """n rows of one env, every one ending an episode: no row's next
    observation is the next row's."""
    obs_key, next_key = jax.random.split(key)
    return {
        "obs": jax.random.normal(obs_key, (1, n, 3)),
        "next_obs": jax.random.normal(next_key, (1, n, 3)),
        "action": jnp.zeros((1, n, 1)),
        "reward": jnp.zeros((1, n, 1)),
        "terminated": jnp.zeros((1, n, 1)),
        "truncated": jnp.ones((1, n, 1)),
    }


def test_more_ends_than_final_observations_are_refused():
    """Every row ends an episode, in a ring of 5000 rows keeping a final
    observation for 4096 of them: catches a replay overwriting a final
    observation its row still needs without counting it, and a check that
    lets it pass."""
    rows = 5000
    buffer = get_buffer(rows, 4, 1)
    once = init_buffer(buffer, _env_args(1), rows_per_env=rows, final_share=1e-6)
    assert once.finals.owner.shape[1] == EVERY_ROW_UP_TO
    add = jax.jit(add_rows)
    # 4096 rows' ends kept, the newest one pending: all still fit.
    once = add(once, _ending_rows(EVERY_ROW_UP_TO + 1, jax.random.PRNGKey(3)))
    check_final_observations(once)
    once = add(once, _ending_rows(2, jax.random.PRNGKey(4)))
    with pytest.raises(ValueError, match="replay_final_share"):
        check_final_observations(once)


def test_a_small_ring_keeps_a_final_observation_for_every_row():
    """A ring of at most EVERY_ROW_UP_TO rows (short runs, tests, probes),
    every row ending an episode and wrapping it twice: catches a small ring
    sized by the share alone, which a run of short episodes overflows."""
    buffer = get_buffer(RING, 4, 1)
    once = init_buffer(buffer, _env_args(1), rows_per_env=RING, final_share=1e-6)
    add = jax.jit(add_rows)
    for wrap in range(3):
        once = add(once, _ending_rows(RING, jax.random.PRNGKey(wrap)))
    check_final_observations(once)


@pytest.mark.parametrize("on_host", [False, True], ids=["device", "host"])
def test_a_wrapped_store_given_more_room_goes_on_where_it_writes(monkeypatch, on_host):
    """A replay saved at one share resumes at a larger one once its store of
    final observations has wrapped: catches room added at the store's end,
    not where it writes next, whose next final observations overwrite the
    oldest ones their rows still need, and rows left naming the old places."""
    for floor in ("EVERY_ROW_UP_TO", "SEAM_ROOM"):
        monkeypatch.setattr(f"ajax.buffers.successors.{floor}", 0)
    rows = 40
    buffer = get_buffer(rows, 4, 1)
    args = _env_args(1)
    stored = init_buffer(buffer, args, rows_per_env=rows, on_host=on_host)
    once = init_buffer(
        buffer, args, rows_per_env=rows, on_host=on_host, final_share=0.1
    )
    add = jax.jit(buffer.add)
    # An end every 10 rows: 6 in 65 rows, the ring and the store of 4 wrapped.
    for row in _stream(1, 65, tuple(range(9, 65, 10)), jax.random.PRNGKey(6)):
        stored, once = add(stored, row), add(once, row)
    check_final_observations(once)
    once = with_final_room(once, 0.5)
    _assert_same(whole_rows(once), dict(stored.experience))
    for row in _stream(1, 10, tuple(range(10)), jax.random.PRNGKey(7)):
        stored, once = add(stored, row), add(once, row)
    check_final_observations(once)
    _assert_same(whole_rows(once), dict(stored.experience))


def test_a_replay_agent_s_train_traces_under_eval_shape():
    """jax.eval_shape traces train without running it (the probes in
    tests/probing/test_episode_ends.py do): catches a check of the run's
    result that reads a traced value, which raises TracerBoolConversionError."""
    from ajax.agents.SAC.SAC import SAC

    net = ("8", "relu")
    agent = SAC(
        env_id="Pendulum-v1",
        actor_architecture=net,
        critic_architecture=net,
        learning_starts=16,
        batch_size=8,
        buffer_size=64,
    )
    shapes, _ = jax.eval_shape(
        lambda: agent.train(seed=[0], n_timesteps=32, logging_config=None)
    )
    assert shapes.collector_state.buffer_state.finals.overflow.dtype == jnp.bool_

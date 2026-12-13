from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gymnax import make as make_gymnax_env

from ajax.buffers.utils import (
    get_batch_from_buffer,
    get_buffer,
    init_buffer,
    with_retained_rows,
)
from ajax.environments.create import build_env_from_id
from ajax.environments.utils import get_state_action_shapes
from ajax.extensions.observe import ExpertStateInput, TrainingProgressInput
from ajax.state import EnvironmentConfig


@pytest.fixture(scope="module")
def setup():
    """A CartPole replay of 100 rows over 2 envs, batches of 10."""
    buffer_size, batch_size, n_envs = 100, 10, 2
    buffer = get_buffer(buffer_size, batch_size, n_envs)
    env, env_params = build_env_from_id("CartPole-v1")
    env_args = EnvironmentConfig(
        env=env, env_params=env_params, continuous=False, n_envs=n_envs
    )
    obs_shape, action_shape = get_state_action_shapes(env)
    return SimpleNamespace(
        buffer=buffer,
        state=init_buffer(
            buffer, env_args, include_raw_obs=True, include_is_expert=True
        ),
        buffer_size=buffer_size,
        batch_size=batch_size,
        n_envs=n_envs,
        obs_shape=obs_shape,
        action_shape=action_shape,
    )


def test_get_buffer(setup):
    buffer, n_envs = setup.buffer, setup.n_envs
    assert buffer.init.keywords["add_batch_size"] == n_envs
    assert buffer.init.keywords["max_length_time_axis"] == setup.buffer_size // n_envs
    min_length = buffer.can_sample.keywords["min_length_time_axis"]
    assert min_length == setup.batch_size // n_envs + 1


def test_init_buffer(setup):
    rows = (setup.n_envs, setup.buffer_size // setup.n_envs)
    experience = setup.state.experience
    expected = {
        "obs": setup.obs_shape,
        "next_obs": setup.obs_shape,
        "action": setup.action_shape,
        "reward": (1,),
        "terminated": (1,),
        "truncated": (1,),
    }
    assert set(expected) <= set(experience)
    for key, trailing in expected.items():
        assert experience[key].shape == (*rows, *trailing), key


def test_get_batch_from_buffer(setup):
    b = get_batch_from_buffer(setup.buffer, setup.state, jax.random.PRNGKey(0))
    for sample, trailing in (
        (b.obs, setup.obs_shape),
        (b.next_obs, setup.obs_shape),
        (b.raw_obs, setup.obs_shape),
        (b.action, setup.action_shape),
        (b.terminated, (1,)),
        (b.truncated, (1,)),
        (b.reward, (1,)),
        (b.is_expert, (1,)),
    ):
        assert sample.shape == (setup.batch_size, *trailing)
    # Fields the buffer does not store come back None.
    assert b.a_expert is None and b.next_a_expert is None and b.raw_next_obs is None


@pytest.mark.parametrize("steps", [3, 6])  # 4 rows per env: filling, then wrapped
def test_every_stored_row_is_sampled(steps: int) -> None:
    """Each env's newest row too: a row stores its next observation, so the
    replay draws rows alone, not a row with its successor."""
    buffer = get_buffer(8, 6, n_envs=2)
    env, env_params = build_env_from_id("CartPole-v1")
    env_args = EnvironmentConfig(
        env=env, env_params=env_params, continuous=False, n_envs=2
    )
    state = init_buffer(buffer, env_args)
    for t in range(steps):
        row = jax.tree.map(lambda x: jnp.zeros_like(x[:, 0]), state.experience)
        row["obs"] = row["obs"] + jnp.array([[t], [100 + t]], jnp.float32)
        state = buffer.add(state, row)
    keys = jax.random.split(jax.random.PRNGKey(0), 64)
    obs = jax.vmap(lambda k: get_batch_from_buffer(buffer, state, k).obs)(keys)
    kept = range(max(0, steps - 4), steps)
    assert set(np.asarray(obs[..., 0]).ravel().tolist()) == {
        t + env for t in kept for env in (0, 100)
    }


def _numbered_rows(buffer: Any, steps: int) -> Any:
    """A Pendulum replay of 2 envs after steps rows, each row's obs holding
    its step t and its env e as (t, e)."""
    env, env_params = build_env_from_id("Pendulum-v1")
    env_args = EnvironmentConfig(
        env=env, env_params=env_params, continuous=True, n_envs=2
    )
    state = init_buffer(buffer, env_args)
    for t in range(steps):
        row = jax.tree.map(lambda x: jnp.zeros_like(x[:, 0]), state.experience)
        row["obs"] = row["obs"].at[:, :2].set(jnp.array([[t, 0.0], [t, 1.0]]))
        state = buffer.add(state, row)
    return state


@pytest.mark.parametrize("steps, n_step", [(3, 1), (6, 1), (6, 2)])
def test_a_sample_names_each_row_by_its_slot(steps: int, n_step: int) -> None:
    """Catches a sample numbering its rows otherwise than by where they were
    read (their place in the batch, another draw's rows): a draw per row
    seeded on the number (CHEQ's masks) would change each time the row is
    drawn. A ring of C rows per env keeps env e's row t at slot t mod C, and
    names it slot * n_envs + e, after a wrap (6 rows in 4) as before."""
    buffer = get_buffer(8, 6, n_envs=2, n_step=n_step)
    state = _numbered_rows(buffer, steps)
    keys = jax.random.split(jax.random.PRNGKey(0), 64)
    batches = jax.vmap(lambda k: get_batch_from_buffer(buffer, state, k))(keys)
    t, e = np.asarray(batches.obs[..., 0]), np.asarray(batches.obs[..., 1])
    np.testing.assert_array_equal(batches.replay_slot, (t % 4) * 2 + e)


def test_a_retained_rows_slot_is_apart_from_the_first_rings() -> None:
    """Catches a retained ring's rows numbered as the first ring's: a row of
    each would share every draw seeded on the number. Half of each batch
    comes from the retained ring (share 0.5), its numbers -1 - slot."""
    buffer = get_buffer(8, 6, n_envs=2)
    state = _numbered_rows(buffer, 3)
    two = with_retained_rows(state, _numbered_rows(buffer, 4), share=0.5)
    batch = get_batch_from_buffer(buffer, two, jax.random.PRNGKey(0))
    t, e = np.asarray(batch.obs[:, 0]), np.asarray(batch.obs[:, 1])
    slot = (t % 4) * 2 + e
    np.testing.assert_array_equal(batch.replay_slot[:3], -1 - slot[:3])
    np.testing.assert_array_equal(batch.replay_slot[3:], slot[3:])


@pytest.mark.parametrize(
    "env_id, action_dtype", [("Pendulum-v1", jnp.float32), ("CartPole-v1", jnp.int32)]
)
def test_init_buffer_schema_follows_its_options(env_id, action_dtype):
    """A row holds the transition; each option adds its fields or widens
    the stored observations (never the raw ones)."""
    env, params = make_gymnax_env(env_id)
    env_args = EnvironmentConfig(
        env=env, env_params=params, n_envs=1, continuous=env_id == "Pendulum-v1"
    )
    obs_dim = env.observation_space(params).shape[0]
    buffer = get_buffer(buffer_size=8, batch_size=2)

    def row(args=env_args, **options):
        rows = init_buffer(buffer, args, **options).experience
        return {k: (v.shape[2:], v.dtype) for k, v in rows.items()}

    plain = row()
    assert set(plain) == {
        "obs",
        "action",
        "reward",
        "terminated",
        "truncated",
        "next_obs",
    }
    assert plain["obs"] == plain["next_obs"] == ((obs_dim,), jnp.float32)
    assert plain["action"] == ((1,), action_dtype)
    # Observation features (one column, then two) widen the observations.
    features = (TrainingProgressInput(), ExpertStateInput(width=2))
    full = row(
        env_args.replace(observers=features),
        include_expert_fields=True,
        actor_carry_dim=5,
        include_raw_next_obs=True,
        include_raw_obs=True,
        include_is_expert=True,
    )
    added = {"a_expert", "next_a_expert", "actor_carry", "is_expert"}
    added.update({"raw_obs", "raw_next_obs"})
    assert set(full) == set(plain).union(added)
    assert full["obs"] == full["next_obs"] == ((obs_dim + 1 + 2,), jnp.float32)
    assert full["raw_obs"] == full["raw_next_obs"] == ((obs_dim,), jnp.float32)
    assert full["is_expert"] == ((1,), jnp.float32)
    assert full["a_expert"] == full["next_a_expert"] == plain["action"]
    assert full["actor_carry"] == ((5,), jnp.float32)


# -- Observations kept in a byte ----------------------------------------------
# Contract (stored_observation_dtype, as_read): a replay keeps the observations
# of a boolean space (MinAtar's 0/1 channels) in one byte each, and hands them
# back as the float32 0.0 and 1.0 the collector wrote; any other observations
# (continuous ones, or MinAtar's with feature columns appended) are kept and
# returned exactly as written.


@pytest.mark.parametrize("rows_per_env", [None, 5], ids=["capacity", "run-sized"])
def test_the_rows_a_replay_has_not_written_are_zero(rows_per_env) -> None:
    """Contract (init_buffer): a fresh replay holds zeros, and a row stays
    zero until it is written, so two runs' replays, and the states saved
    from them, hold the same bytes. Catches a ring left as allocated:
    flashbax allocates it with jnp.empty_like, uninitialised memory since
    JAX 0.11 (often zero on a CPU, not on a GPU)."""
    env_args = _env_args("Pendulum-v1")
    buffer = get_buffer(16, 4, n_envs=2)
    state = init_buffer(buffer, env_args, rows_per_env=rows_per_env)
    for name, values in state.experience.items():
        np.testing.assert_array_equal(values, 0, err_msg=name)

    row = {k: jnp.ones(v[:, 0].shape, v.dtype) for k, v in state.experience.items()}
    state = buffer.add(buffer.add(state, row), row)
    for name, values in state.experience.items():
        np.testing.assert_array_equal(values[:, :2], 1, err_msg=name)
        np.testing.assert_array_equal(values[:, 2:], 0, err_msg=name)


def _env_args(env_id: str, observers: tuple = ()) -> EnvironmentConfig:
    env, env_params = build_env_from_id(env_id)
    return EnvironmentConfig(
        env=env,
        env_params=env_params,
        continuous=env_id == "Pendulum-v1",
        n_envs=2,
        observers=observers,
    )


def _round_trip(env_args: EnvironmentConfig, written: jax.Array) -> tuple:
    """Rows of written[t] (obs) and written[t] + 1 / 2 or 1 - written[t]
    (next_obs, keeping MinAtar's 0/1) added step by step, then 64 batches:
    the replay's state and the sampled (obs, next_obs)."""
    buffer = get_buffer(8, 6, n_envs=2)
    state = init_buffer(buffer, env_args)
    for t in range(written.shape[0]):
        row = {
            k: jnp.zeros(v[:, 0].shape, v.dtype) for k, v in state.experience.items()
        }
        row["obs"], row["next_obs"] = written[t], 1.0 - written[t]
        state = buffer.add(state, row)
    keys = jax.random.split(jax.random.PRNGKey(0), 64)
    batches = jax.vmap(lambda k: get_batch_from_buffer(buffer, state, k))(keys)
    return state, batches.obs, batches.next_obs


def _rows_written(written: jax.Array) -> set:
    flat = np.asarray(written).reshape(-1, written.shape[-1])
    return {tuple(row) for row in flat.tolist()}


def test_a_minatar_replay_keeps_each_observation_value_in_one_byte():
    """MinAtar's observations are 0/1 channels: a byte holds each value (the
    bug it catches: DQN's 1e5-row MinAtar replay taking four times the
    memory, 3.2 GB at 10 seeds on Breakout instead of 0.8)."""
    buffer = get_buffer(8, 2, n_envs=2)
    experience = init_buffer(buffer, _env_args("Breakout-MinAtar")).experience
    for field in ("obs", "next_obs"):
        assert experience[field].nbytes == experience[field].size, field


def test_minatar_rows_come_back_as_the_float32_observations_written():
    """Sampled rows are float32 and each is one written row, its next
    observation the one written with it (the bug it catches: a lossy or
    missing conversion back, the networks reading something else than the
    collector saw)."""
    key = jax.random.PRNGKey(1)
    written = (jax.random.uniform(key, (3, 2, 400)) < 0.3).astype(jnp.float32)
    _, obs, next_obs = _round_trip(_env_args("Breakout-MinAtar"), written)
    assert obs.dtype == next_obs.dtype == jnp.float32
    pairs = {
        (tuple(o), tuple(n))
        for o, n in zip(
            np.asarray(obs).reshape(-1, 400).tolist(),
            np.asarray(next_obs).reshape(-1, 400).tolist(),
            strict=True,
        )
    }
    expected = {(o, tuple(1.0 - np.asarray(o))) for o in _rows_written(written)}
    assert pairs <= expected and len(pairs) > 1


@pytest.mark.parametrize(
    "env_id, observers",
    [("Pendulum-v1", ()), ("Breakout-MinAtar", (TrainingProgressInput(),))],
)
def test_observations_that_are_not_zero_or_one_are_kept_exactly(env_id, observers):
    """Pendulum's observations, and MinAtar's with a feature column appended,
    hold fractions: the replay keeps them in float32 and returns them as
    written (the bug it catches: fractions cast to a byte, read back 0/1)."""
    env_args = _env_args(env_id, observers)
    width = (
        init_buffer(get_buffer(8, 2, n_envs=2), env_args).experience["obs"].shape[-1]
    )
    written = jax.random.uniform(jax.random.PRNGKey(2), (3, 2, width)) + 0.25
    state, obs, _ = _round_trip(env_args, written)
    assert state.experience["obs"].dtype == jnp.float32
    sampled = {tuple(row) for row in np.asarray(obs).reshape(-1, width).tolist()}
    assert sampled <= _rows_written(written) and len(sampled) > 1

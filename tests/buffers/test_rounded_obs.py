"""A replay keeping observations in 16 bits (ReplayAgent.replay_obs_decimals
and replay_obs_float16, ajax.buffers.successors.RoundedObservations).

Contract (the option's docstring, after Grossman and Plancher, "Just Round",
ICRA 2023): a stored observation is round(clamp(s, +-clip), decimals) kept as
int16 fixed point and read back as float32, so
- each value reads back within 0.5 * 10**-decimals of s where |s| <= clip,
  and as +-clip beyond, in every layout (next_obs stored or read off the next
  row, a device or a host ring), the final observations included;
- the values the clamp changes are counted per dimension, and the train call
  warns of them;
- the observation arrays take half float32's bytes;
- off (the default) the ring is float32 as before;
- a checkpoint restores only into its own mode, unless asked to convert.
replay_obs_float16 keeps clamp(s, +-clip) as float16 instead (clip 65504,
float16's largest, by default): read back within 2**-11 * |s| (float16's
round-to-nearest, 11 significant bits) where |s| >= 2**-14, so Humanoid's
contact forces (|s| up to ~5654) keep their value to 0.05%; the same bytes.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ajax.buffers.successors import clipped_observations, warn_clipped_observations
from ajax.buffers.utils import get_buffer, init_buffer, whole_rows
from ajax.checkpoint import restore_into, save_checkpoint
from ajax.environments.create import build_env_from_id
from ajax.state import EnvironmentConfig

RING, CLIP = 8, 127.0
#: Half a step of the last kept decimal, and float32's error at |s| <= 127
#: (q / 100 with q < 2**15: relative 2**-24, about 1e-5 absolute).
HALF_STEP, FLOAT32 = 0.5e-2, 1e-5


def _env_args() -> EnvironmentConfig:
    env, env_params = build_env_from_id("Pendulum-v1")
    return EnvironmentConfig(env=env, env_params=env_params, continuous=True, n_envs=2)


def _rows(steps: int, scale: float = 200.0) -> list:
    """steps rows of 2 envs, their 3 observation values spread over
    [-scale, scale] (beyond the clamp too), a time limit's final observation
    on row 2."""
    key = jax.random.PRNGKey(0)
    obs = scale * jax.random.uniform(key, (steps + 1, 2, 3), minval=-1.0, maxval=1.0)
    rows = []
    for step in range(steps):
        next_obs = obs[step + 1] + (7.0 if step == 2 else 0.0)
        rows.append(
            {
                "obs": obs[step],
                "next_obs": next_obs,
                "action": jnp.zeros((2, 1)),
                "reward": jnp.zeros((2, 1)),
                "terminated": jnp.zeros((2, 1)),
                "truncated": jnp.full((2, 1), float(step == 2)),
            }
        )
    return rows


def _filled(decimals, share=None, on_host=False, steps=6, float16=False, scale=200.0):
    buffer = get_buffer(RING * 2, 4, 2)
    state = init_buffer(
        buffer,
        _env_args(),
        rows_per_env=RING,
        on_host=on_host,
        final_share=share,
        obs_decimals=decimals,
        obs_float16=float16,
    )
    rows = _rows(steps, scale)
    add = jax.jit(buffer.add)
    for row in rows:
        state = add(state, row)
    return buffer, state, rows


@pytest.mark.parametrize("on_host", [False, True], ids=["device", "host"])
@pytest.mark.parametrize("share", [None, 0.25], ids=["next_obs", "obs-once"])
def test_observations_read_back_rounded_within_half_a_step_and_clamped(share, on_host):
    """Catches a wrong scale on write or read, truncation for rounding, a
    clamp at the wrong bound, and a final observation kept unrounded or
    lost: each moves a value read back past half a step from s."""
    buffer, state, rows = _filled(2, share, on_host)
    got = whole_rows(state)
    for name in ("obs", "next_obs"):
        want = np.stack([np.asarray(row[name]) for row in rows], axis=1)
        read = np.asarray(got[name])[:, : len(rows)]
        assert read.dtype == np.float32
        inside = np.abs(want) <= CLIP
        np.testing.assert_array_less(np.abs(read - want)[inside], HALF_STEP + FLOAT32)
        np.testing.assert_array_equal(read[~inside], np.sign(want[~inside]) * CLIP)
    batch = jax.jit(buffer.sample)(state, jax.random.PRNGKey(1)).experience
    assert batch["obs"].dtype == jnp.float32


def test_the_values_the_clamp_changed_are_counted_per_dimension():
    """Six rows of two envs; the counts are those of |obs| > 127 in each
    dimension (counted here from the rows given). Catches a clamp that
    goes uncounted, counts on the wrong axis, and a silent train call."""
    _, state, rows = _filled(2)
    obs = np.stack([np.asarray(row["obs"]) for row in rows])
    np.testing.assert_array_equal(
        clipped_observations(state), (np.abs(obs) > CLIP).sum(axis=(0, 1))
    )
    assert clipped_observations(state).sum() > 0
    with pytest.warns(UserWarning, match="clamped"):
        warn_clipped_observations(state)


@pytest.mark.parametrize(
    "decimals, float16", [(2, False), (None, True)], ids=["int16", "float16"]
)
def test_rounded_observations_take_half_the_bytes_and_off_is_float32(decimals, float16):
    """Catches 16-bit rows stored wider (the option's saving), final
    observations kept in float32, and a default that changes the ring."""
    _, off, _ = _filled(None, 0.25)
    _, on, _ = _filled(decimals, 0.25, float16=float16)
    assert off.experience["obs"].dtype == jnp.float32 and off.rounded is None
    assert on.experience["obs"].nbytes * 2 == off.experience["obs"].nbytes
    assert on.finals.values.nbytes * 2 == off.finals.values.nbytes


@pytest.mark.parametrize(
    "share, on_host",
    [(None, False), (0.25, True)],
    ids=["next_obs-device", "obs-once-host"],
)
def test_float16_observations_read_back_within_float16_rounding(share, on_host):
    """Values in the thousands, as Humanoid's contact forces: each reads
    back within 2**-11 of its magnitude, none clamped. Catches a clamp at
    int16's bound (127) or none (overflow to inf), a fixed-point scale
    applied to float16, and final observations kept otherwise."""
    _, state, rows = _filled(None, share, on_host, float16=True, scale=6000.0)
    got = whole_rows(state)
    for name in ("obs", "next_obs"):
        want = np.stack([np.asarray(row[name]) for row in rows], axis=1)
        read = np.asarray(got[name])[:, : len(rows)]
        assert read.dtype == np.float32
        np.testing.assert_array_less(
            np.abs(read - want), 2.0**-11 * np.abs(want) + 2.0**-25
        )
    assert np.abs(want).max() > 4000 and clipped_observations(state).sum() == 0


def test_float16_clamps_at_its_largest_value_and_counts_it():
    """|s| up to 1e5, beyond float16's 65504: those read back as +-65504
    and are counted. Catches a missing clamp, whose float16 is inf."""
    _, state, rows = _filled(None, float16=True, scale=1e5)
    obs = np.stack([np.asarray(row["obs"]) for row in rows], axis=1)
    read = np.asarray(whole_rows(state)["obs"])[:, : len(rows)]
    beyond = np.abs(obs) > 65504.0
    assert beyond.any()
    np.testing.assert_array_equal(read[beyond], np.sign(obs[beyond]) * 65504.0)
    np.testing.assert_array_equal(clipped_observations(state), beyond.sum(axis=(0, 1)))


def test_both_16_bit_modes_at_once_are_refused():
    """Catches one of the two silently winning."""
    with pytest.raises(ValueError, match="choose one"):
        _filled(2, float16=True)


def test_a_clamp_whose_fixed_point_overflows_int16_is_refused():
    """12,700 fits int16; 1270 * 100 does not. Catches a bound that lets
    the fixed point overflow and wrap round."""
    with pytest.raises(ValueError, match="int16"):
        init_buffer(
            get_buffer(16, 4, 2), _env_args(), rows_per_env=RING, obs_decimals=3
        )


@pytest.fixture(scope="module")
def rounded_run():
    from ajax.agents.SAC.SAC import SAC

    def agent(decimals, float16=False, clip=None):
        net = ("8", "relu")
        return SAC(
            env_id="Pendulum-v1",
            n_envs=2,
            actor_architecture=net,
            critic_architecture=net,
            learning_starts=30,
            batch_size=4,
            buffer_size=40,
            replay_obs_decimals=decimals,
            replay_obs_float16=float16,
            replay_obs_clip=clip,
        )

    run = {"seed": [0], "num_episode_test": 1, "logging_config": None}
    rounded = agent(2)
    state, _ = rounded.train(n_timesteps=40, **run)
    return agent, run, jax.device_get(state)


def test_a_rounded_run_resumes_rounded_and_refuses_another_mode(rounded_run, tmp_path):
    """Catches a checkpoint that drops the mode (rows restored as float32,
    counts reset), and a float32 agent silently resuming rounded rows."""
    agent, run, state = rounded_run
    path = str(tmp_path / "rounded.pkl")
    save_checkpoint(state, path)
    rounded = agent(2)
    skeleton, _ = rounded.train(n_timesteps=0, **run)
    restored = restore_into(skeleton, path)
    replay = restored.collector_state.buffer_state
    assert replay.experience["obs"].dtype == jnp.int16
    saved = state.collector_state.buffer_state
    np.testing.assert_array_equal(replay.rounded.clipped, saved.rounded.clipped)
    resumed, _ = rounded.train(n_timesteps=20, initial_state=restored, **run)
    assert resumed.collector_state.buffer_state.experience["obs"].dtype == jnp.int16

    stored = agent(None)
    skeleton, _ = stored.train(n_timesteps=0, **run)
    with pytest.raises(ValueError, match="replay_rounding_change"):
        restore_into(skeleton, path)


def test_a_mode_change_asked_for_converts_the_rows(rounded_run, tmp_path):
    """Rounded rows read back the same values as float32; float32 rows
    restored into a rounding agent read back as the rounding reads them.
    Catches a conversion that rescales or skips the final observations."""
    agent, run, state = rounded_run
    path = str(tmp_path / "rounded.pkl")
    save_checkpoint(state, path)
    skeleton, _ = agent(None).train(n_timesteps=0, **run)
    as_float = restore_into(skeleton, path, replay_rounding_change=True)
    want = whole_rows(state.collector_state.buffer_state)
    got = whole_rows(as_float.collector_state.buffer_state)
    for name in ("obs", "next_obs"):
        np.testing.assert_array_equal(np.asarray(got[name]), np.asarray(want[name]))

    back = str(tmp_path / "float.pkl")
    save_checkpoint(jax.device_get(as_float), back)
    skeleton, _ = agent(2).train(n_timesteps=0, **run)
    again = restore_into(skeleton, back, replay_rounding_change=True)
    rows = whole_rows(again.collector_state.buffer_state)
    for name in ("obs", "next_obs"):
        np.testing.assert_array_equal(np.asarray(rows[name]), np.asarray(want[name]))


def test_a_float16_run_resumes_as_float16_and_refuses_int16(rounded_run, tmp_path):
    """Catches a checkpoint restored across the two 16-bit modes unasked
    (int16 fixed point read as float16, or the reverse, is garbage), and a
    float16 run whose resume drops to another dtype."""
    agent, run, _ = rounded_run
    half = agent(None, float16=True)
    state, _ = half.train(n_timesteps=40, **run)
    path = str(tmp_path / "half.pkl")
    save_checkpoint(jax.device_get(state), path)
    skeleton, _ = half.train(n_timesteps=0, **run)
    resumed, _ = half.train(
        n_timesteps=20, initial_state=restore_into(skeleton, path), **run
    )
    assert resumed.collector_state.buffer_state.experience["obs"].dtype == jnp.float16
    skeleton, _ = agent(2).train(n_timesteps=0, **run)
    with pytest.raises(ValueError, match="as float16"):
        restore_into(skeleton, path)


def test_the_agents_clip_bounds_its_replay_and_the_run_warns(rounded_run):
    """replay_obs_clip=1 on Pendulum, whose observation is (cos, sin, angular
    velocity up to 8): only the velocity is clamped, and the train call
    warns. Catches the agent's bound not reaching the replay (float16's own
    65504 used) and a silent run."""
    agent, run, _ = rounded_run
    with pytest.warns(UserWarning, match="clamped"):
        state, _ = agent(None, float16=True, clip=1.0).train(n_timesteps=40, **run)
    clipped = clipped_observations(state.collector_state.buffer_state)
    assert clipped[2] > 0 and clipped[0] == clipped[1] == 0

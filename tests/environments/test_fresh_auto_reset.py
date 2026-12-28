"""Playground auto-reset: every episode must start from a fresh initial state.

``FreshAutoResetWrapper`` (the default; ``build_env_from_id(...,
fresh_reset=True)``) draws a new initial state per episode, as dm_control
does. Playground's ``BraxAutoResetWrapper`` (``full_reset=False``), kept
behind ``fresh_reset=False`` to reproduce earlier results, restarts every
episode of env i from the same cached first state, so a run sees only
``n_envs`` initial conditions. Rollouts are vmapped over seeds because that
is how every Ajax agent runs (``ajax.agents.base``), and it is the case the
wrapper's gating is designed for.
"""

import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import struct

from ajax.environments.create import build_env_from_id, build_record_of
from ajax.wrappers import FreshAutoResetWrapper, call_if_any

N_ENVS, EPISODE_LENGTH, N_STEPS, N_SEEDS = 2, 3, 9, 2  # 4 episode starts each


def _rollout(env, seeds):
    """Zero-action rollout of ``env`` vmapped over ``seeds``. Returns the reset
    observation and the per-step state fields the tests inspect, each with
    leading (seed, time, env) axes."""

    def run(seed):
        state = env.reset(jax.random.PRNGKey(seed))
        action = jnp.zeros((N_ENVS, env.action_size))

        def body(state, _):
            prev_rng = state.info["rng"]
            state = env.step(state, action)
            return state, {
                "obs": state.obs,
                "done": state.done,
                "truncation": state.info["truncation"],
                "final_obs": state.info["final_obs"],
                "episode_done": state.info["episode_done"],
                "episode_length": state.info["episode_metrics"]["length"],
                "rng_changed": jnp.any(state.info["rng"] != prev_rng, axis=-1),
            }

        _, out = jax.lax.scan(body, state, None, length=N_STEPS)
        return state.obs, out

    first_obs, out = jax.jit(jax.vmap(run))(seeds)
    return np.asarray(first_obs), jax.tree.map(np.asarray, out)


def _episode_starts(first_obs, out, seed, env_idx):
    """Initial observation of every episode of one env, in order."""
    done = out["done"][seed, :, env_idx] > 0
    later = [out["obs"][seed, t, env_idx] for t in np.flatnonzero(done)]
    return np.stack([first_obs[seed, env_idx], *later])


def _n_distinct(rows):
    return len(np.unique(np.round(rows, 6), axis=0))


def test_opting_out_restores_the_cached_reset():
    """``fresh_reset=False`` keeps playground's cached semantics, the setting
    playground results produced before fresh resets became the default were
    trained with: every episode of an env restarts from the same
    observation."""
    from mujoco_playground._src.wrapper import BraxAutoResetWrapper

    env, _ = build_env_from_id(
        "CartpoleBalance",
        n_envs=N_ENVS,
        episode_length=EPISODE_LENGTH,
        fresh_reset=False,
    )
    assert isinstance(env.env, BraxAutoResetWrapper)
    first_obs, out = _rollout(env, jnp.arange(N_SEEDS))
    starts = _episode_starts(first_obs, out, seed=0, env_idx=0)
    assert len(starts) == 4
    assert _n_distinct(starts) == 1


@pytest.fixture(scope="module")
def default_rollout():
    """The default stack (fresh resets, gated) and its rollout, shared: each
    rollout traces and compiles the MJX step anew."""
    env, _ = build_env_from_id(
        "CartpoleBalance", n_envs=N_ENVS, episode_length=EPISODE_LENGTH
    )
    return env, _rollout(env, jnp.arange(N_SEEDS))


def test_default_starts_every_episode_from_a_new_state(default_rollout):
    env, (first_obs, out) = default_rollout
    assert isinstance(env.env, FreshAutoResetWrapper)
    for seed in range(N_SEEDS):
        for env_idx in range(N_ENVS):
            starts = _episode_starts(first_obs, out, seed, env_idx)
            assert len(starts) == 4
            assert _n_distinct(starts) == 4, (seed, env_idx, starts)


def test_fresh_reset_keeps_the_transition_bookkeeping(default_rollout):
    """On a done step the new episode's state comes from the reset, but what
    describes the finished transition must survive it: ``truncation`` (else
    the time limit reads as a termination), ``final_obs`` (else V(s_T) is
    bootstrapped on the reset observation) and EpisodeWrapper's episode
    summary. The base env's own per-episode info (its ``rng``) is renewed."""
    _, (_, out) = default_rollout
    done = out["done"] > 0
    assert done.sum() == N_SEEDS * N_ENVS * (N_STEPS // EPISODE_LENGTH)
    assert np.all(out["truncation"][done] == 1)
    assert np.all(np.any(out["final_obs"][done] != out["obs"][done], axis=-1))
    assert np.all(out["final_obs"][~done] == out["obs"][~done])
    assert np.all(out["episode_done"][done] == 1)
    assert np.all(out["episode_length"][done] == EPISODE_LENGTH)
    np.testing.assert_array_equal(out["rng_changed"], done)


def test_fresh_reset_with_differentiable_reset_gives_the_same_rollout(
    default_rollout,
):
    """``differentiable_reset=True`` evaluates the reset on every step (for
    reverse mode through it, see ``build_env_from_id``) with the same keys,
    so the rollout is the same as the default's (gated): exactly in its
    discrete parts, and up to float rounding (the reset compiles differently
    outside the gate's while_loop) in its states."""
    gated_env, (first_gated, gated) = default_rollout
    assert gated_env.env.differentiable_reset is False
    env, _ = build_env_from_id(
        "CartpoleBalance",
        n_envs=N_ENVS,
        episode_length=EPISODE_LENGTH,
        fresh_reset=True,
        differentiable_reset=True,
    )
    assert env.env.differentiable_reset is True
    first_every, every = _rollout(env, jnp.arange(N_SEEDS))
    np.testing.assert_allclose(first_gated, first_every, rtol=1e-5, atol=1e-5)
    for name in ("done", "truncation", "rng_changed"):
        np.testing.assert_array_equal(gated[name], every[name])
    for name in ("obs", "final_obs"):
        np.testing.assert_allclose(gated[name], every[name], rtol=1e-5, atol=1e-5)


def test_eval_rebuild_keeps_the_reset_semantics():
    from ajax.evaluate import setup_environment

    for fresh_reset in (False, True):
        env, _ = build_env_from_id("CartpoleBalance", n_envs=1, fresh_reset=fresh_reset)
        eval_env, _, _ = setup_environment(env, None, num_episodes=2, norm_info=None)
        assert build_record_of(eval_env).fresh_reset is fresh_reset


@struct.dataclass
class _EndlessState:
    obs: jax.Array
    done: jax.Array
    data: jax.Array
    info: dict


class _EndlessEnv:
    """A batched env whose episodes never end, counting the resets it runs."""

    def __init__(self) -> None:
        self.resets: list = []
        self.unwrapped = self

    def reset(self, keys):
        jax.debug.callback(lambda: self.resets.append(1))
        zeros = jnp.zeros(keys.shape[:-1])
        return _EndlessState(zeros, zeros, zeros, {})

    def step(self, state, action):
        return state


def test_a_step_where_no_episode_ends_runs_no_reset_by_default():
    """Catches the reset running on every step, the cost this wrapper exists
    to avoid (about 180 times a step on CheetahRun): three steps add nothing
    to the first reset."""
    env = _EndlessEnv()
    wrapper = FreshAutoResetWrapper(env)
    state = wrapper.reset(jax.random.split(jax.random.PRNGKey(0), N_ENVS))
    step = jax.jit(wrapper.step)
    for _ in range(3):
        state = step(state, jnp.zeros(N_ENVS))
    jax.effects_barrier()
    assert len(env.resets) == 1


#: Rows of _BatchBufferEnv's buffer, not N_ENVS, so that merging it env by env
#: cannot line up.
BUFFER_ROWS = 5


class _BatchBufferEnv:
    """A batched env laid out as MuJoCo Warp lays out its physics: a position
    per env, and a contact buffer for the whole batch of envs, with the same
    shape for one env as for many. A reset puts the positions at 0 and the
    buffer at -1; a step moves every position by 1, writes the step's own
    value (7) into the buffer, and ends the episodes whose action is
    positive."""

    def __init__(self) -> None:
        self.unwrapped = self

    def reset(self, keys):
        positions = jnp.zeros(keys.shape[:-1])
        data = {"position": positions, "contacts": jnp.full(BUFFER_ROWS, -1.0)}
        return _EndlessState(positions, positions, data, {})

    def step(self, state, action):
        position = state.data["position"] + 1
        data = {"position": position, "contacts": jnp.full(BUFFER_ROWS, 7.0)}
        return state.replace(obs=position, done=action > 0, data=data)


def test_an_array_kept_for_the_whole_batch_passes_through_the_reset():
    """Catches merging MuJoCo Warp's contact buffer env by env, which made
    every agent fail on Warp physics: the buffer belongs to no env, so the
    step's passes through, while the env whose episode ended restarts at the
    reset's position and the other keeps its own. Vmapped over seeds, as
    agents run."""
    wrapper = FreshAutoResetWrapper(_BatchBufferEnv())
    keys = jax.random.split(jax.random.PRNGKey(0), (2, N_ENVS))
    ends_first_episode = jnp.array([1.0, 0.0])

    def first_step(keys):
        return wrapper.step(wrapper.reset(keys), ends_first_episode)

    state = jax.jit(jax.vmap(first_step))(keys)

    np.testing.assert_array_equal(state.data["position"], [[0.0, 1.0]] * 2)
    np.testing.assert_array_equal(state.data["contacts"], np.full((2, 5), 7.0))


def test_each_trace_of_a_step_stages_the_same_program():
    """Catches the first trace of a step holding ops the later ones lack:
    the reset the wrapper reads its shapes from was made, on the step's
    first trace, with a key built in that trace. The one-program sweep's
    check compares two traces of a member, so it refused every field on
    the Playground and gymnasium-mjx tasks (SAC on CartpoleBalance, and on
    Hopper with Warp physics)."""
    wrapper = FreshAutoResetWrapper(_BatchBufferEnv())
    state = wrapper.reset(jax.random.split(jax.random.PRNGKey(0), N_ENVS))
    ends_first_episode = jnp.array([1.0, 0.0])

    first = jax.make_jaxpr(wrapper.step)(state, ends_first_episode)
    second = jax.make_jaxpr(wrapper.step)(state, ends_first_episode)

    assert str(first) == str(second)


def _fn(keys):
    """Deterministic in ``keys``; returns a pytree to exercise the zeros."""
    return {"a": keys.astype(jnp.float32).sum(-1), "b": jnp.ones(keys.shape[0])}


def test_call_if_any_returns_fn_or_zeros_per_vmapped_element():
    keys = jax.random.split(jax.random.PRNGKey(0), 3)
    batched_keys = jnp.stack([keys, keys])
    pred = jnp.array([[False, True, False], [False, False, False]])
    out = jax.jit(jax.vmap(lambda p, k: call_if_any(p, _fn, k)))(pred, batched_keys)
    expected = _fn(jax.vmap(jax.random.split)(keys)[:, 1])
    for name in ("a", "b"):
        np.testing.assert_array_equal(out[name][0], expected[name])
        np.testing.assert_array_equal(out[name][1], 0.0)


def test_call_if_any_passes_fn_the_keys_advance_returns():
    """``advance(keys)`` returns ``(next_keys, subkeys)`` and ``fn`` gets
    ``subkeys``; ``AutoResetWrapper`` uses this to key its reset with the
    next value of its seed stream."""

    def advance(key):
        key = jax.random.split(key)[0]
        return key, key

    key = jax.random.PRNGKey(0)
    pred = jnp.array([[False, True], [False, False]])
    out = jax.jit(
        jax.vmap(lambda p, k: call_if_any(p, lambda s: s, k, advance=advance))
    )(pred, jnp.stack([key, key]))
    np.testing.assert_array_equal(out[0], jax.random.split(key)[0])
    np.testing.assert_array_equal(out[1], 0)


def test_call_if_any_does_not_evaluate_fn_when_nothing_is_set():
    """The point of the helper is cost: with an all-false (batched) predicate
    an expensive ``fn`` must not run. This catches both regressions measured
    while designing it: a ``lax.cond`` (lowered to ``select`` under vmap) and
    closing ``fn`` over constant keys (hoisted out of the loop by XLA). The
    real gap is orders of magnitude; the bound leaves wide margin."""

    def expensive(keys):
        x = jax.vmap(lambda k: jax.random.normal(k, (256,)))(keys)
        w = jax.random.normal(jax.random.PRNGKey(1), (256, 256)) / 16.0

        def layer(_, x):
            return jnp.tanh(x @ w)

        return jax.lax.fori_loop(0, 500, layer, x)

    keys = jnp.stack([jax.random.split(jax.random.PRNGKey(s), 64) for s in (0, 1)])
    nothing_set = jnp.zeros((2, 64), dtype=bool)
    gated = jax.jit(jax.vmap(lambda p, k: call_if_any(p, expensive, k)))
    always = jax.jit(jax.vmap(expensive))

    def best_time(f, *args):
        jax.block_until_ready(f(*args))
        times = []
        for _ in range(5):
            start = time.perf_counter()
            jax.block_until_ready(f(*args))
            times.append(time.perf_counter() - start)
        return min(times)

    assert best_time(gated, nothing_set, keys) < 0.1 * best_time(always, keys)

"""The "navix:<id>" environments: Navix's MiniGrid tasks (the navix extra).

Contract (Navix's README and documentation, Pignatelli et al., 2024;
MiniGrid's Empty task, which Navix reimplements; gymnax 1.0's step;
docs/guide/environments.md):

- "navix:Navix-Empty-5x5-v0" builds the task with Navix's symbolic
  observation, MiniGrid's full grid of (object, colour, state) triples,
  5 x 5 x 3 = 75 numbers flattened; MiniGrid's 7 actions; and MiniGrid's
  time limit, 4 x 5 x 5 = 100 steps, unless the caller gives one;
- reset and step run under jit and vmap over envs, with float32
  observations and rewards and bool flags, and Ajax's check_env passes;
- reaching the goal terminates with a positive reward; the time limit
  truncates and does not terminate;
- an unknown id is refused naming the closest Navix ids, and action
  repeat is refused;
- PPO trains on it.
"""

import chex
import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytest.importorskip("navix")

from ajax import PPO
from ajax.environments.check import check_env
from ajax.environments.create import build_env_from_id

EMPTY = "navix:Navix-Empty-5x5-v0"
#: MiniGrid's actions: turn left, turn right, move forward, ...
RIGHT, FORWARD = 1, 2


def test_the_id_builds_the_flat_symbolic_grid_with_minigrids_actions():
    """Catches an RGB or first-person observation built in place of the
    symbolic grid, an image left unflattened, which the MLP agents read
    cell by cell, and a time limit other than MiniGrid's."""
    env, params = build_env_from_id(EMPTY)

    assert env.observation_space(params).shape == (75,)
    assert env.action_space(params).n == 7
    assert params.max_steps_in_episode == 100


def test_reset_and_step_run_compiled_over_several_envs():
    """Catches a step that fails under jit or vmap, or a dtype the
    rollout buffers do not take (Navix's grid is uint8)."""
    env, params = build_env_from_id(EMPTY)
    keys = jax.random.split(jax.random.PRNGKey(0), 3)

    obs, state = jax.jit(jax.vmap(env.reset, in_axes=(0, None)))(keys, params)
    step = jax.jit(jax.vmap(env.step, in_axes=(0, 0, 0, None)))
    obs, _, reward, terminated, truncated, _ = step(
        keys, state, jnp.array([0, 1, 2]), params
    )

    assert obs.shape == (3, 75) and obs.dtype == jnp.float32
    assert reward.shape == (3,) and reward.dtype == jnp.float32
    assert terminated.dtype == jnp.bool_ and truncated.dtype == jnp.bool_


def test_ajaxs_environment_check_passes():
    """Catches a reset or step Ajax's training loop cannot run, across an
    episode's end."""
    env, params = build_env_from_id(EMPTY)

    check_env(env, params)


def test_reaching_the_goal_terminates_with_a_reward():
    """Catches Navix's step types read the wrong way round (a goal taken
    for a time limit would bootstrap from the next episode's start). In
    MiniGrid's Empty 5 x 5 the agent starts in the top left cell facing
    right, and the goal is two cells right and two down."""
    env, params = build_env_from_id(EMPTY)
    key = jax.random.PRNGKey(0)
    _, state = env.reset(key, params)
    step = jax.jit(env.step)

    for action in (FORWARD, FORWARD, RIGHT, FORWARD):
        _, state, _, terminated, truncated, _ = step(key, state, action, params)
        assert not bool(terminated) and not bool(truncated)
    _, _, reward, terminated, truncated, _ = step(key, state, FORWARD, params)

    assert bool(terminated) and not bool(truncated)
    assert float(reward) > 0


def test_the_time_limit_truncates_and_does_not_terminate():
    """Catches a time limit taken for the end of the task, which would
    stop the value bootstrap, and episode_length not reaching Navix."""
    env, params = build_env_from_id(EMPTY, episode_length=3)
    key = jax.random.PRNGKey(0)
    _, state = env.reset(key, params)
    step = jax.jit(env.step)
    left = jnp.array(0)

    flags = []
    for _ in range(3):
        _, state, _, terminated, truncated, _ = step(key, state, left, params)
        flags.append((bool(terminated), bool(truncated)))

    assert flags == [(False, False), (False, False), (False, True)]


def test_an_unknown_task_names_the_closest_navix_tasks():
    """Catches a mistyped id answered with Navix's NotImplementedError,
    which reads as a missing feature."""
    with pytest.raises(ValueError, match=r"Navix-Empty-5x5-v0"):
        build_env_from_id("navix:Navix-Empty-5x6-v0")


def test_action_repeat_is_refused():
    """Catches an action_repeat silently ignored."""
    with pytest.raises(NotImplementedError, match="Navix"):
        build_env_from_id(EMPTY, action_repeat=2)


def test_ppo_trains_on_navix_empty():
    """Catches a Navix task the vector agents cannot train on."""
    agent = PPO(EMPTY, n_envs=2, n_steps=16, batch_size=16)

    state, _ = agent.train(seed=0, n_timesteps=256, logging_config=None)

    chex.assert_tree_all_finite(state.actor_state.params)
    np.testing.assert_array_equal(state.n_updates, 8)

"""The "craftax:<id>" environments: Craftax's symbolic tasks (the craftax extra).

Contract (Craftax's README and paper, Matthews et al., ICML 2024; gymnax
1.0's step; docs/guide/environments.md):

- "craftax:Craftax-Symbolic-v1" builds Craftax with its flat symbolic
  observation, 8,268 floats in [0, 1], and its 43 actions; its time limit
  is Craftax's 100,000 steps unless the caller gives one;
  "craftax:Craftax-Classic-Symbolic-v1" builds Craftax-Classic (Crafter's
  rules), 1,345 floats and Crafter's 17 actions, 10,000 steps;
- reset and step run under jit and vmap over envs, with float32
  observations and rewards and bool flags, and Ajax's check_env passes;
- the time limit truncates and does not terminate;
- an unknown or pixel id is refused naming the symbolic ids, and action
  repeat is refused;
- PPO trains on it.
"""

import chex
import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytest.importorskip("craftax.craftax_env")

from ajax import PPO
from ajax.environments.check import check_env
from ajax.environments.create import build_env_from_id

CRAFTAX = "craftax:Craftax-Symbolic-v1"
CLASSIC = "craftax:Craftax-Classic-Symbolic-v1"


@pytest.mark.parametrize(
    ("env_id", "size", "n_actions", "time_limit"),
    [(CRAFTAX, 8268, 43, 100_000), (CLASSIC, 1345, 17, 10_000)],
)
def test_the_id_builds_the_flat_symbolic_task_with_its_actions_and_time_limit(
    env_id, size, n_actions, time_limit
):
    """Catches the pixel observation (an image the MLP agents cannot read)
    built in place of the symbolic one, the two games swapped, and a time
    limit other than Craftax's."""
    env, params = build_env_from_id(env_id)

    assert env.observation_space(params).shape == (size,)
    assert env.action_space(params).n == n_actions
    assert params.max_steps_in_episode == time_limit


def test_reset_and_step_run_compiled_over_several_envs():
    """Catches a step that fails under jit or vmap, or a dtype the
    rollout buffers do not take."""
    env, params = build_env_from_id(CLASSIC)
    keys = jax.random.split(jax.random.PRNGKey(0), 3)

    obs, state = jax.jit(jax.vmap(env.reset, in_axes=(0, None)))(keys, params)
    step = jax.jit(jax.vmap(env.step, in_axes=(0, 0, 0, None)))
    obs, _, reward, terminated, truncated, _ = step(
        keys, state, jnp.array([0, 1, 5]), params
    )

    assert obs.shape == (3, 1345) and obs.dtype == jnp.float32
    assert bool(((obs >= 0) & (obs <= 1)).all())
    assert reward.shape == (3,) and reward.dtype == jnp.float32
    assert terminated.dtype == jnp.bool_ and truncated.dtype == jnp.bool_


def test_ajaxs_environment_check_passes():
    """Catches a reset or step Ajax's training loop cannot run, across an
    episode's end (a short time limit, so the check rolls one out)."""
    env, params = build_env_from_id(CLASSIC, episode_length=4)

    check_env(env, params)


def test_the_time_limit_truncates_and_does_not_terminate():
    """Catches the time limit handed to Craftax, whose game over counts it
    as a death: the value bootstrap would stop there."""
    env, params = build_env_from_id(CLASSIC, episode_length=3)
    key = jax.random.PRNGKey(0)
    _, state = env.reset(key, params)
    step = jax.jit(env.step)
    noop = jnp.array(0)

    flags = []
    for _ in range(3):
        _, state, _, terminated, truncated, _ = step(key, state, noop, params)
        flags.append((bool(terminated), bool(truncated)))

    assert flags == [(False, False), (False, False), (False, True)]


@pytest.mark.parametrize(
    "task", ["Craftax-Symbolc-v1", "Craftax-Pixels-v1", "Craftax-Classic-Pixels-v1"]
)
def test_an_unknown_or_pixel_task_names_the_symbolic_tasks(task):
    """Catches a mistyped id passed on to Craftax, whose error names no
    task, and a pixel task built with images the MLP agents cannot read."""
    with pytest.raises(ValueError, match=r"Craftax-Classic-Symbolic-v1"):
        build_env_from_id(f"craftax:{task}")


def test_action_repeat_is_refused():
    """Catches an action_repeat silently ignored."""
    with pytest.raises(NotImplementedError, match="Craftax"):
        build_env_from_id(CLASSIC, action_repeat=2)


def test_ppo_trains_on_craftax_classic():
    """Catches a Craftax task the vector agents cannot train on."""
    agent = PPO(CLASSIC, n_envs=2, n_steps=16, batch_size=16)

    state, _ = agent.train(seed=0, n_timesteps=256, logging_config=None)

    chex.assert_tree_all_finite(state.actor_state.params)
    # 256 steps of 2 envs x 16 steps: eight rollouts.
    np.testing.assert_array_equal(state.n_updates, 8)

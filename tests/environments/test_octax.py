"""The "octax:<game>" environments: octax's arcade games (the octax extra).

Contract (octax's documentation, docs/environments/index.md and games.md at
riiswa/octax 3aa53b5; gymnax 1.0's step; docs/guide/environments.md):

- "octax:brix" builds Brix as a gymnax env with octax's settings: three
  actions (left, right, no key), a 4,500-step time limit unless the caller
  gives one, and an image of the 4 frames of a step, 32 rows of 64 pixels,
  flattened as every gymnax image env is, its space bool as MinAtar's;
- the image is height x width x frames: octax's screen pixel (x, y) of a
  frame is row y, column x of that frame's channel;
- reset and step run under jit and vmap over envs, with float32 0/1
  observations and rewards and bool flags;
- the time limit truncates and does not terminate;
- an unknown game is refused naming octax's games, and action repeat is
  refused;
- PQN trains two seeds in one program, and PPO trains, through the networks
  octax's own agents use, their defaults there
  (tests/agents/test_reference_networks.py holds the choice).
"""

import re

import chex
import jax
import jax.numpy as jnp
import numpy as np
import pytest

octax_games = pytest.importorskip("octax.environments")

from ajax import PPO, PQN  # noqa: E402
from ajax.environments.create import build_env_from_id  # noqa: E402
from ajax.environments.octax import OctaxGame  # noqa: E402
from ajax.environments.utils import get_raw_env  # noqa: E402

#: The image of a step: 32 rows of the 64 x 32 screen, a channel per frame.
IMAGE = (32, 64, 4)


def test_brix_builds_with_octaxs_actions_time_limit_and_image():
    """Catches a channels-first image (octax's own gymnax wrapper's), which
    the CNN would read with the wrong axes, and a time limit other than
    octax's."""
    env, params = build_env_from_id("octax:brix")
    raw = get_raw_env(env)

    assert env.action_space(params).n == 3
    assert params.max_steps_in_episode == 4500
    assert raw.observation_space(params).shape == IMAGE
    assert env.observation_space(params).shape == (32 * 64 * 4,)
    assert env.observation_space(params).dtype == jnp.bool_


def test_the_image_rows_are_the_screens_rows():
    """Catches a transposed screen: 64 rows of 32 pixels read as an image."""
    octax_env, _ = octax_games.create_environment("brix")
    _, frames, _ = octax_env.reset(jax.random.PRNGKey(0))  # (frame, x, y)

    image, _ = OctaxGame("brix").reset(jax.random.PRNGKey(0))

    lit = {(int(y), int(x)) for x, y in np.argwhere(np.asarray(frames[-1]))}
    assert lit  # Brix's bricks are on the screen
    assert {tuple(map(int, p)) for p in np.argwhere(np.asarray(image[..., -1]))} == lit


def test_reset_and_step_run_compiled_over_several_envs():
    """Catches a step that fails under jit or vmap, or a dtype the
    rollout buffers do not take."""
    env, params = build_env_from_id("octax:brix")
    keys = jax.random.split(jax.random.PRNGKey(0), 3)

    obs, state = jax.jit(jax.vmap(env.reset, in_axes=(0, None)))(keys, params)
    step = jax.jit(jax.vmap(env.step, in_axes=(0, 0, 0, None)))
    obs, _, reward, terminated, truncated, _ = step(
        keys, state, jnp.array([0, 1, 2]), params
    )

    assert obs.shape == (3, 32 * 64 * 4) and obs.dtype == jnp.float32
    assert set(np.unique(np.asarray(obs))) <= {0.0, 1.0}
    assert reward.shape == (3,) and reward.dtype == jnp.float32
    assert terminated.dtype == jnp.bool_ and truncated.dtype == jnp.bool_


def test_the_time_limit_truncates_and_does_not_terminate():
    """Catches a time limit taken for the game's end (octax's gymnax
    wrapper returns one done), which would stop the value bootstrap."""
    env, params = build_env_from_id("octax:brix", episode_length=3)
    key = jax.random.PRNGKey(0)
    _, state = env.reset(key, params)
    step = jax.jit(env.step)
    no_key = jnp.array(2)

    flags = []
    for _ in range(3):
        _, state, _, terminated, truncated, _ = step(key, state, no_key, params)
        flags.append((bool(terminated), bool(truncated)))

    assert flags == [(False, False), (False, False), (False, True)]


@pytest.mark.parametrize("game", ["brixx", "space_flight99"])
def test_an_unknown_game_names_octaxs_games(game):
    """Catches octax's own errors for a mistyped id and a missing level,
    which do not say what exists."""
    with pytest.raises(ValueError, match=r"No octax game .*brix.*space_flight3"):
        build_env_from_id(f"octax:{game}")


def test_a_game_with_levels_named_without_one_builds_or_names_the_games():
    """Catches octax's bare error for a game with levels named without one.
    octax 0.1 has no default level and Ajax names the games; octax 0.2
    builds the first level, and Ajax builds it too."""
    try:
        env, params = build_env_from_id("octax:space_flight")
    except ValueError as error:
        assert re.search(r"No octax game .*brix.*space_flight3", str(error))
    else:
        assert env.observation_space(params).shape == (32 * 64 * 4,)


def test_action_repeat_is_refused():
    """Catches an action_repeat silently ignored: octax's frame skip already
    holds each action for 4 frames."""
    with pytest.raises(NotImplementedError, match="octax"):
        build_env_from_id("octax:brix", action_repeat=2)


# octax's convolutions on a (32, 64, 4) image, SAME padding: 32 (8, 4) kernels
# on 4 channels (4,128 parameters with biases), 64 of 4 x 4 on 32 (32,832), 64
# of 3 x 3 on 64 (36,928): 73,888, leaving 8 x 32 then 4 x 16 cells of 64
# channels, 4,096 features. 256 units on them: 4,096 * 256 + 256 = 1,048,832.
CONVOLUTIONS = 73_888
DENSE_256 = 1_048_832


def _parameters(params) -> int:
    return sum(leaf.size for leaf in jax.tree.leaves(params))


def test_pqn_trains_two_seeds_through_octaxs_pqn_network():
    """Catches an image env the agents' CNN path cannot train on, and
    octax's PQN network (its 256 units' LayerNorm) not reaching the network
    built."""
    agent = PQN("octax:brix", cnn_image_shape=IMAGE, n_envs=4, num_minibatches=8)

    state, _ = agent.train(seed=[0, 1], n_timesteps=256, logging_config=None)

    # 256 steps of 4 envs x 32 steps: two iterations per seed.
    np.testing.assert_array_equal(state.n_updates, [2, 2])
    chex.assert_tree_all_finite(state.actor_state.params)
    # The convolutions, 256 units, their LayerNorm (2 * 256), and the Q-values,
    # 256 units into 3 actions (771). Per seed: 1,124,003.
    assert _parameters(state.actor_state.params) == 2 * (
        CONVOLUTIONS + DENSE_256 + 512 + 771
    )


def test_ppo_trains_through_octaxs_ppo_network():
    """Catches octax's PPO network not reaching the networks built: the
    shared convolutions (the critic's, PPO sharing its encoder on images),
    then 256 units of each network's own."""
    agent = PPO(
        "octax:brix", cnn_image_shape=IMAGE, n_envs=2, n_steps=16, batch_size=16
    )

    state, _ = agent.train(seed=0, n_timesteps=32, logging_config=None)

    chex.assert_tree_all_finite(state.critic_state.params)
    # The critic: the convolutions, its 256 units, the value (257).
    assert _parameters(state.critic_state.params) == CONVOLUTIONS + DENSE_256 + 257
    # The actor: its 256 units and 3 actions' logits (771).
    assert _parameters(state.actor_state.params) == DENSE_256 + 771

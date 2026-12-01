"""UDRL writes each env's episodes whole into the replay, on two envs of the
identity task (tests/environments/identity_env.py: the observation [t, c]
says which step of which episode a row is; an episode ends at t = 3 or 5
by its own draw, so the envs' ends fall apart):

(i) every kept episode is one env's episode, its rows its steps in order,
[0, c], [1, c], ..., and as long as its draw says (3 steps when c > 0,
else 5);
(ii) every command the sampler hands the actor is its row's hindsight: the
steps left in the row's episode, from the row on.
"""

import functools

import jax
import numpy as np

from ajax.agents.UDRL.UDRL import UDRL
from ajax.buffers.best_episodes import sample_trailing_segments
from tests.environments.identity_env import LIMIT, TERMINAL, IdentityEnv

N_ENVS = 2


@functools.cache
def _replay():
    env = IdentityEnv()
    agent = UDRL(
        env_id=env,
        env_params=env.default_params,
        n_envs=N_ENVS,
        n_steps=4,
        replay_size=64,
        batch_size=8,
        n_updates_per_iter=1,
        n_warm_up_episodes=2,
        n_episodes_per_iter=4,
        actor_architecture=("16", "relu"),
    )
    state = agent.train(seed=0, n_timesteps=48 * N_ENVS, logging_config=None)[0]
    return jax.tree.map(lambda x: x[0], state.replay)


def test_each_kept_episode_is_one_envs_steps_in_order() -> None:
    replay = _replay()
    kept = np.flatnonzero(np.asarray(replay.kept))
    assert len(kept) >= 10, len(kept)
    lengths = set()
    for slot in kept:
        length = int(replay.length[slot])
        rows = np.asarray(replay.observations[slot, :length])
        np.testing.assert_array_equal(rows[:, 0], np.arange(length))
        np.testing.assert_array_equal(rows[:, 1], rows[0, 1])
        assert length == (TERMINAL if rows[0, 1] > 0 else LIMIT)
        lengths.add(length)
    assert lengths == {TERMINAL, LIMIT}  # both kinds of episode ended


def test_each_sampled_command_is_its_rows_hindsight() -> None:
    observations, _, _, steps_to_go = sample_trailing_segments(
        _replay(), jax.random.PRNGKey(1), 256
    )
    t, c = np.asarray(observations[:, 0]), np.asarray(observations[:, 1])
    length = np.where(c > 0, TERMINAL, LIMIT)
    np.testing.assert_array_equal(np.asarray(steps_to_go), length - t)

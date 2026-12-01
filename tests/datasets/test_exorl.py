"""``ajax.datasets.exorl.load``'s contract (its docstring), on small episode
files written in ExORL's layout: step ``t``'s transition is
``(observation[t], action[t + 1], observation[t + 1])`` with ``reward[t +
1]``; the first ``n_episodes`` files in file-name order; each episode's last
row ends it, at a time limit unless it terminated; ``rewards`` replaces the
recorded rewards."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ajax.datasets import exorl

T = 4  # transitions per episode


def write_episode(folder: Path, index: int, terminal_at: int | None = None) -> None:
    """An episode whose values say where they come from: observation[t] =
    100 index + t, action[t] = 10 t, reward[t] = t."""
    steps = np.arange(T + 1, dtype=np.float32)[:, None]
    discount = np.ones((T + 1, 1), np.float32)
    if terminal_at is not None:
        discount[terminal_at] = 0.0
    np.savez(
        folder / f"episode_{index:06d}_{T}.npz",
        observation=np.repeat(100.0 * index + steps, 2, axis=1),
        action=10.0 * steps,
        reward=steps,
        discount=discount,
        physics=np.zeros((T + 1, 3)),
    )


def test_a_transition_pairs_an_observation_with_the_next_action(tmp_path):
    """Catches action[t] read for the step from t (it led into t): the
    action of step t's transition is action[t + 1]."""
    write_episode(tmp_path, 0)

    data = exorl.load(tmp_path)

    np.testing.assert_array_equal(data.obs[:, 0], [0, 1, 2, 3])
    np.testing.assert_array_equal(data.action[:, 0], [10, 20, 30, 40])
    np.testing.assert_array_equal(data.next_obs[:, 0], [1, 2, 3, 4])
    np.testing.assert_array_equal(data.reward, [1, 2, 3, 4])


def test_the_first_episodes_are_taken_in_file_name_order(tmp_path):
    """Catches a directory listing's order, which differs between file
    systems, so two runs would read different episodes."""
    for index in (2, 0, 1):
        write_episode(tmp_path, index)

    data = exorl.load(tmp_path, n_episodes=2)

    np.testing.assert_array_equal(np.unique(data.obs[:, 0] // 100), [0, 1])
    assert data.n_episodes == 2


def test_each_episode_ends_at_a_time_limit_unless_it_terminated(tmp_path):
    """Catches a time limit read as a termination (no bootstrap where the
    episode only stopped) or episodes run together."""
    write_episode(tmp_path, 0)
    write_episode(tmp_path, 1, terminal_at=T)

    data = exorl.load(tmp_path)

    np.testing.assert_array_equal(data.truncated, [0, 0, 0, 1, 0, 0, 0, 0])
    np.testing.assert_array_equal(data.terminated, [0, 0, 0, 0, 0, 0, 0, 1])


def test_given_rewards_replace_the_recorded_ones(tmp_path):
    """Catches relabelled rewards ignored or read off by a step."""
    write_episode(tmp_path, 0)
    write_episode(tmp_path, 1)
    rewards = np.array([[5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]])

    data = exorl.load(tmp_path, rewards=rewards)

    np.testing.assert_array_equal(data.reward, rewards.ravel())


def test_too_few_episodes_of_rewards_are_refused(tmp_path):
    """Catches rewards silently paired with the wrong episodes."""
    write_episode(tmp_path, 0)
    write_episode(tmp_path, 1)

    with pytest.raises(ValueError, match="episodes of rewards"):
        exorl.load(tmp_path, rewards=np.zeros((1, T)))


def test_an_empty_folder_is_refused(tmp_path):
    """Catches a wrong path read as an empty dataset."""
    with pytest.raises(FileNotFoundError, match="no episode files"):
        exorl.load(tmp_path)

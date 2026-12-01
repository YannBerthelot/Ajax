"""DeepMind Control's walker and cheetah tasks (ajax.environments.dmc) through
the doors users take: the Gymnasium ids Ajax trains and evaluates on, and the
relabelling of ExORL episodes. Their dynamics and rewards are checked against
dm_control's and TD-JEPA's in tests/conformance/test_dmc_tasks.py."""

from __future__ import annotations

import gymnasium
import jax
import numpy as np
import pytest

from ajax.datasets import exorl
from ajax.environments.dmc import EPISODE_STEPS, Simulation, rewards_at
from ajax.environments.gymnasium import GymnasiumEnv


def test_an_episode_ends_at_dm_controls_step_limit_and_never_terminates():
    """Catches another episode length than the 1,000 steps TD-JEPA's
    evaluation returns are summed over, or an early termination."""
    env = gymnasium.make("dmc/cheetah-run-v0")
    env.reset(seed=0)
    ends = []
    for _ in range(EPISODE_STEPS):
        _, reward, terminated, truncated, _ = env.step(np.zeros(6, np.float32))
        ends.append((terminated, truncated))
        assert 0.0 <= reward <= 1.0

    assert ends[-1] == (False, True)
    assert not any(terminated or truncated for terminated, truncated in ends[:-1])


@pytest.mark.parametrize(
    ("env_id", "obs_dim"),
    [("dmc/walker-spin-v0", 24), ("dmc/cheetah-walk_backward-v0", 17)],
)
def test_ajax_reads_a_task_through_the_gymnasium_prefix(env_id: str, obs_dim: int):
    """Catches an id left unregistered, or observations and actions of other
    shapes than ExORL's data (24 and 17 observations, 6 actions)."""
    env = GymnasiumEnv(env_id)
    obs, _ = env.reset(jax.random.PRNGKey(0), env.default_params)

    assert obs.shape == (obs_dim,)
    assert env.action_space(env.default_params).shape == (6,)


def _episode(folder, name: str, physics: np.ndarray) -> None:
    n = len(physics)
    np.savez(
        folder / name,
        observation=np.zeros((n, 17), np.float32),
        action=np.zeros((n, 6), np.float32),
        reward=np.zeros((n, 1), np.float32),
        discount=np.ones((n, 1), np.float32),
        physics=physics,
    )


def test_relabelled_rewards_are_those_of_the_states_each_transition_reaches(tmp_path):
    """Catches rewards of the states transitions start from (one step early),
    or episodes mixed up: each transition's reward is the task's at the
    recorded state it reaches, as load pairs it."""
    rng = np.random.default_rng(0)
    states = [
        np.concatenate([rng.normal(0, 0.3, (4, 9)), rng.normal(0, 3, (4, 9))], axis=1)
        for _ in range(2)
    ]
    _episode(tmp_path, "episode_0.npz", states[0])
    _episode(tmp_path, "episode_1.npz", states[1])

    rewards = exorl.relabel(tmp_path, "cheetah", "run_backward")
    data = exorl.load(tmp_path, rewards=rewards)

    expected = [
        rewards_at("cheetah", "run_backward", episode[1:]) for episode in states
    ]
    np.testing.assert_array_equal(rewards, np.stack(expected))
    np.testing.assert_allclose(data.reward, np.concatenate(expected), rtol=1e-6)


@pytest.mark.parametrize(
    ("domain", "task"), [("hopper", "hop"), ("walker", "backflip")]
)
def test_an_unknown_domain_or_task_is_refused(domain: str, task: str):
    """Catches a typo answered with another task's rewards."""
    with pytest.raises(ValueError, match="unknown"):
        rewards_at(domain, task, np.zeros((1, 18)))


def test_a_state_of_the_wrong_length_is_refused():
    """Catches a state of another domain set as this one's, shifting
    positions into velocities."""
    with pytest.raises(ValueError, match="qpos"):
        Simulation("walker").set_state(np.zeros(17))

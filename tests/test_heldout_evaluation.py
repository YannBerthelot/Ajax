"""agent.evaluate on another environment, or on other env params: the
base of generalisation and robustness studies.

Contract (from the feature's request, the review's idea A22-09):

- evaluate(state, env=..., env_params=...) runs the trained policy on that
  environment (an id, as the agent's constructor takes, or an env object)
  or on the training environment with those params, and returns what
  evaluate returns: a row of returns per member, a column per episode.
- Nothing given, or the training environment given again, gives the
  numbers evaluate gives on its own for the same seed.
- The policy meets the held-out environment's physics: a changed parameter
  changes the returns as that physics says.
- An environment whose observations or actions differ from the training
  environment's is refused before anything runs, naming what differs.

CartPole (gymnax) pays 1 per step taken from a state within its limits, so
a return is the episode's length.
"""

import numpy as np
import pytest

from ajax import PPO


@pytest.fixture(scope="module")
def cartpole():
    """A tiny PPO swept over two entropy weights, each with two seeds: four
    members, each with a policy of its own."""
    agent = PPO("CartPole-v1", n_envs=2, n_steps=8, n_epochs=1)
    state, _ = agent.train(
        seed=[0, 1],
        n_timesteps=64,
        sweep={"ent_coef": [0.0, 0.01]},
        logging_config=None,
    )
    return agent, state


def test_the_training_environment_given_again_scores_as_evaluate_does(cartpole):
    """Catches a held-out evaluation that draws other starts or acts
    otherwise than evaluate on the same environment and seed."""
    agent, state = cartpole
    own = np.asarray(agent.evaluate(state, episodes=4, seed=3))
    by_id = np.asarray(agent.evaluate(state, episodes=4, seed=3, env="CartPole-v1"))
    by_params = np.asarray(
        agent.evaluate(state, episodes=4, seed=3, env_params=agent.env_args.env_params)
    )
    np.testing.assert_array_equal(by_id, own)
    np.testing.assert_array_equal(by_params, own)


def test_a_pole_allowed_no_tilt_earns_nothing(cartpole):
    """Catches env_params that never reach the environment. A pole allowed
    no tilt at all is already past its limit at the start (it starts tilted,
    uniformly within 0.05 radians), and gymnax's CartPole pays a step 1 only
    from a state within its limits: the one step of each episode pays 0."""
    agent, state = cartpole
    upright_only = agent.env_args.env_params.replace(theta_threshold_radians=0.0)
    returns = np.asarray(
        agent.evaluate(state, episodes=4, seed=3, env_params=upright_only)
    )
    np.testing.assert_array_equal(returns, np.zeros((4, 4)))


def test_a_shorter_time_limit_cuts_each_members_episodes_there(cartpole):
    """Catches members mixed up, or a held-out horizon not read from the
    held-out params: with the same starts and policy, an episode under a
    time limit of 12 steps lasts what it lasted without it, cut at 12."""
    agent, state = cartpole
    own = np.asarray(agent.evaluate(state, episodes=4, seed=3))
    # The test means something only if some episodes outlast the limit and
    # some end before it.
    assert own.min() < 12 < own.max()
    limited = agent.env_args.env_params.replace(max_steps_in_episode=12)
    returns = np.asarray(agent.evaluate(state, episodes=4, seed=3, env_params=limited))
    assert returns.shape == (4, 4)  # 2 configurations x 2 seeds, 4 episodes
    np.testing.assert_array_equal(returns, np.minimum(own, 12))


def test_an_environment_with_other_observations_is_refused(cartpole):
    """Catches a policy run on observations of another width, which would
    fail deep in the networks or silently read the wrong features:
    Acrobot observes 6 numbers, CartPole 4."""
    agent, state = cartpole
    with pytest.raises(ValueError, match="observations"):
        agent.evaluate(state, env="Acrobot-v1")


def test_an_environment_with_other_actions_is_refused():
    """Catches a discrete policy run on a continuous action space:
    MountainCar and its continuous version observe the same 2 numbers, but
    the one takes 3 discrete actions and the other a force."""
    agent = PPO("MountainCar-v0", n_envs=2, n_steps=8, n_epochs=1)
    state, _ = agent.train(seed=0, n_timesteps=16, logging_config=None)
    with pytest.raises(ValueError, match="actions"):
        agent.evaluate(state, env="MountainCarContinuous-v0")

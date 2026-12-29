"""TrainingEpisodes: a record of each finished training episode.

Contract (the ensemble-diversity study's committed-exploration draft,
"What Ajax needs", item 7; the estimator, Box and Jenkins, Time Series
Analysis, 1970, section 2.1.5):

- autocorrelation(actions, length, lag) is the sample autocorrelation of
  the first length actions, sum_t (a_t - m)(a_{t+lag} - m) / sum_t
  (a_t - m)^2 with m their mean, averaged over the action's dimensions;
  NaN for at most lag actions or a constant action;
- record_episodes writes one record per ended episode, in env order, over
  the oldest of the ring's capacity, and counts every episode recorded;
- in training, each ended episode's record holds the collector's step at
  its end, its env, length and return, and the autocorrelations of the
  actions the env executed; each evaluation logs the ring.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from ajax import SAC
from ajax.extensions.episodes import (
    TrainingEpisodes,
    autocorrelation,
    empty_ring,
    record_episodes,
)
from ajax.extensions.exploration import PinkNoise
from ajax.logging.wandb_logging import LoggingConfig

ALTERNATING = jnp.array([1.0, -1.0, 1.0, -1.0])


def test_the_autocorrelation_takes_box_and_jenkins_values():
    """Catches a lag paired off by one, a normalisation by the pairs'
    count rather than the whole spread, or no centring. 1, -1, 1, -1 has
    mean 0 and spread 4: lag 1 pairs three products of -1 (-3 / 4), lag 2
    two of 1 (2 / 4)."""
    actions = ALTERNATING[:, None]
    np.testing.assert_allclose(autocorrelation(actions, 4, 1), -0.75)
    np.testing.assert_allclose(autocorrelation(actions, 4, 2), 0.5)
    shifted = actions + 3.0
    np.testing.assert_allclose(autocorrelation(shifted, 4, 1), -0.75, rtol=1e-6)


def test_the_autocorrelation_reads_only_the_episodes_actions():
    """Catches the actions past the episode's length (a former episode's,
    left in the buffer) read into its mean or pairs."""
    actions = jnp.concatenate([ALTERNATING, jnp.array([7.0, 9.0])])[:, None]
    np.testing.assert_allclose(autocorrelation(actions, 4, 1), -0.75, rtol=1e-6)


def test_the_autocorrelation_averages_over_the_actions_dimensions():
    """Catches one dimension read for all. Dimension 1, 1, 1, -1, -1: mean
    0, spread 4, lag 1 pairs 1 - 1 + 1 (1 / 4); with dimension 0's -0.75,
    the mean is -0.25."""
    actions = jnp.stack([ALTERNATING, jnp.array([1.0, 1.0, -1.0, -1.0])], axis=1)
    np.testing.assert_allclose(autocorrelation(actions, 4, 1), -0.25)


def test_the_autocorrelation_is_undefined_without_pairs_or_spread():
    """Catches 0 (a measured value) where nothing was measured: a constant
    action has no spread, an episode of lag steps no pair."""
    assert np.isnan(autocorrelation(jnp.ones((4, 1)), 4, 1))
    assert np.isnan(autocorrelation(ALTERNATING[:, None], 2, 2))


def test_the_ring_keeps_the_last_episodes_in_env_order_and_counts_all():
    """Catches records written at the envs' indices rather than after the
    last record, or an overwrite that does not wrap: capacity 3, envs 0 and
    2 end, then envs 0 and 1 (the fourth record overwrites the first)."""
    ring = empty_ring(3, ("env",), ("return",))
    first = {"env": jnp.arange(3), "return": jnp.array([10.0, 11.0, 12.0])}
    ring = record_episodes(ring, jnp.array([True, False, True]), first)
    second = {"env": jnp.arange(3), "return": jnp.array([20.0, 21.0, 22.0])}
    ring = record_episodes(ring, jnp.array([True, True, False]), second)
    np.testing.assert_array_equal(ring.columns["env"], [1, 2, 0])
    np.testing.assert_array_equal(ring.columns["return"], [21.0, 12.0, 20.0])
    assert int(ring.count) == 4


def test_each_finished_training_episode_is_logged_with_the_actions_executed():
    """Catches the policy's own sample recorded in place of the action the
    env executed, and records at the wrong steps. Pendulum's episodes last
    200 steps: one env, 400 steps, end at 200 and 400. After the warm-up the
    env executes red noise (PinkNoise at exponent 2), whose consecutive
    steps are nearly equal, so the second episode's lag-1 autocorrelation
    is near 1 (above 0.8); the policy's own white samples would be near 0.
    Each step's cost is at most pi^2 + 0.1 * 8^2 + 0.001 * 2^2 = 16.27, so
    a return lies in [-3254.7, 0]."""
    agent = SAC(
        "Pendulum-v1",
        actor_architecture=("8", "relu"),
        critic_architecture=("8", "relu"),
        buffer_size=64,
        batch_size=8,
        learning_starts=8,
        train_frequency=50,
        extensions=(
            PinkNoise(exponent=2.0, horizon=256),
            TrainingEpisodes(lags=(1,), horizon=256, capacity=4),
        ),
    )
    _, rows = agent.train(
        seed=0,
        n_timesteps=400,
        num_episode_test=2,
        logging_config=LoggingConfig(
            log_frequency=400, backends=(), episode_returns=True
        ),
    )

    def last(name: str) -> np.ndarray:
        column = np.asarray(rows[f"training_episodes/{name}"])
        return column.reshape(-1, column.shape[-1])[-1]

    np.testing.assert_array_equal(last("end_step"), [200, 400, -1, -1])
    np.testing.assert_array_equal(last("env"), [0, 0, -1, -1])
    np.testing.assert_array_equal(last("length")[:2], [200, 200])
    assert np.all(np.isnan(last("return")[2:]))
    returns = last("return")[:2]
    assert np.all((returns >= -3254.7) & (returns <= 0)) and returns[0] != returns[1]
    assert last("autocorrelation_1")[1] > 0.8
    assert int(np.asarray(rows["training_episodes/count"]).ravel()[-1]) == 2
    episode_returns = np.asarray(rows["Eval/episode returns"])
    assert episode_returns.shape[-1] == 2
    np.testing.assert_allclose(
        episode_returns.mean(-1),
        np.asarray(rows["Eval/episodic mean reward"]),
        rtol=1e-5,
    )

"""``ajax.zero_shot``'s contracts (its docstrings): task vectors on the sphere
of radius ``sqrt(d)``, a share ``goal_ratio`` of them the encoded goals of
other rows; a reward's task vector the least-squares fit of the reward on the
task features, on that sphere, or under a forward-backward measure the mean
of the reward times the features; the evaluation's command constant through
an episode. Expected values by hand or from the definitions."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from ajax.latent.normalisation import sphere
from ajax.zero_shot import (
    ReplayRewardTask,
    infer_task_from_measure,
    infer_task_from_rewards,
    reward_task_vector,
    sample_task_vectors,
)


def test_a_linear_rewards_task_vector_is_its_weights_direction():
    """Catches a regression on the wrong side (rewards on features
    transposed) or a vector left off the sphere."""
    features = jax.random.normal(jax.random.PRNGKey(0), (200, 4))
    weights = jnp.array([1.0, -2.0, 0.5, 0.0])

    task = infer_task_from_rewards(features, features @ weights)

    np.testing.assert_allclose(task, sphere(weights), atol=1e-4)


def test_task_vectors_lie_on_the_root_d_sphere():
    """Catches unit-length task vectors, which the predictors never saw."""
    goals = jax.random.normal(jax.random.PRNGKey(1), (64, 9)) * 3.0

    tasks = sample_task_vectors(jax.random.PRNGKey(2), goals, goal_ratio=0.5)

    np.testing.assert_allclose(jnp.linalg.norm(tasks, axis=-1), 3.0, rtol=1e-5)


def test_with_every_row_a_goal_the_tasks_are_the_goals_in_another_order():
    """Catches goals kept in their own rows (a row's own next state as its
    task) or not projected."""
    goals = jax.random.normal(jax.random.PRNGKey(3), (16, 4))

    tasks = sample_task_vectors(jax.random.PRNGKey(4), goals, goal_ratio=1.0)

    expected = np.sort(np.asarray(sphere(goals)), axis=0)
    np.testing.assert_allclose(np.sort(np.asarray(tasks), axis=0), expected, rtol=1e-5)
    assert not np.allclose(tasks, sphere(goals))


def test_without_goals_no_task_is_a_goal():
    """Catches goal_ratio ignored."""
    goals = jnp.ones((32, 4))

    tasks = sample_task_vectors(jax.random.PRNGKey(5), goals, goal_ratio=0.0)

    assert not np.any(np.all(np.isclose(tasks, sphere(goals)), axis=-1))


def test_a_goal_precision_whitens_the_goals_before_the_sphere():
    """Catches the whitening applied after the projection, or not at all."""
    goals = jnp.array([[1.0, 1.0]] * 4)
    precision = jnp.diag(jnp.array([1.0, 0.0]))

    tasks = sample_task_vectors(jax.random.PRNGKey(6), goals, 1.0, precision)

    np.testing.assert_allclose(tasks, [[math.sqrt(2.0), 0.0]] * 4, rtol=1e-6)


def test_the_evaluation_task_stays_the_same_through_an_episode():
    """Catches a command that drifts with the rewards (UDRL's does; a task
    vector does not)."""
    command = ReplayRewardTask(buffer=None, task_features=lambda s, x: x)
    task = jnp.ones((2, 3))

    np.testing.assert_array_equal(command.update(task, jnp.ones(2), jnp.zeros(2)), task)
    np.testing.assert_array_equal(
        command.actor_input(jnp.zeros((2, 4)), task),
        jnp.concatenate([jnp.zeros((2, 4)), task], -1),
    )


def test_a_rewards_measure_task_vector_is_its_mean_against_the_features():
    """Catches a sum where the mean belongs: F^T z_r is a value in the
    reward's units only with z_r = E_rho[r B] (Touati and Ollivier 2021,
    Theorem 2). By hand: (2 [1, 0] - 4 [0, 1]) / 2 = [1, -2]."""
    features = jnp.eye(2)

    vector = reward_task_vector(features, jnp.array([2.0, -4.0]))

    np.testing.assert_allclose(vector, [1.0, -2.0])


def test_orthonormal_features_recover_a_linear_rewards_weights():
    """Catches the features and rewards paired across rows: with
    E_rho[B B^T] = I, the reward B^T w has z_r = E[B B^T] w = w."""
    q, _ = jnp.linalg.qr(jax.random.normal(jax.random.PRNGKey(7), (64, 3)))
    features = math.sqrt(64) * q  # mean of features features^T is I
    weights = jnp.array([0.5, -1.0, 2.0])

    vector = reward_task_vector(features, features @ weights)

    np.testing.assert_allclose(vector, weights, atol=1e-5)


def test_the_measure_task_of_a_scaled_reward_is_the_same_on_the_sphere():
    """Catches the policy's task vector left off the root-d sphere, where
    a reward's scale would move it."""
    features = jax.random.normal(jax.random.PRNGKey(8), (50, 4))
    rewards = jax.random.normal(jax.random.PRNGKey(9), (50,))

    task = infer_task_from_measure(features, 3.0 * rewards)

    np.testing.assert_allclose(jnp.linalg.norm(task), 2.0, rtol=1e-6)
    np.testing.assert_allclose(
        task, infer_task_from_measure(features, rewards), rtol=1e-5
    )

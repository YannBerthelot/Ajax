"""``ajax.zero_shot``'s contracts (its docstrings): task vectors on the sphere
of radius ``sqrt(d)``, a share ``goal_ratio`` of them the encoded goals of
other rows; a reward's task vector the least-squares fit of the reward on the
task features, on that sphere; the evaluation's command constant through an
episode. Expected values by hand or from the definitions."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from ajax.latent.normalisation import sphere
from ajax.zero_shot import (
    ReplayRewardTask,
    infer_task_from_rewards,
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

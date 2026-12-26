"""TD-JEPA's readers of a trained state, on any batch.

Contract (the paper's Sec. 3.3 and the module docstring, not the readers'
bodies): task_features is psi(s), d wide (psi's width) and on the sphere of
radius sqrt(d); infer_task is the least-squares weights of a reward on psi,
projected on that sphere; task_actions is the policy the evaluation acts
with, at the observation and a task vector; successor_features is T_phi,
one prediction per predictor, in psi's space. SMALL gives phi a width of 8
and psi one of 4, so a reader on the wrong encoder shows in the shapes.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ajax import TDJEPA
from tests.agents.TDJEPA.test_TDJEPA import SMALL, rows

N = 32


@pytest.fixture(scope="module")
def trained():
    agent = TDJEPA("Pendulum-v1", **SMALL)
    state, _ = agent.train_offline(rows(), n_updates=5, seed=0)
    obs = jnp.asarray(rows().next_obs[:N])
    return agent, jax.tree.map(lambda x: x[0], state), obs


def test_task_features_are_psi_on_its_sphere(trained):
    """Catches phi read in psi's place (8 wide, not 4): a reward would be
    regressed on the state encoder."""
    agent, state, obs = trained
    features = agent.task_features(state, obs)
    assert features.shape == (N, 4)
    # float32 normalisation: each norm within a few ulps of sqrt(4) = 2.
    np.testing.assert_allclose(jnp.linalg.norm(features, axis=-1), 2.0, rtol=1e-5)


def test_a_reward_linear_in_psi_gives_its_weights_on_the_sphere(trained):
    """Catches an unprojected task vector, or one regressed on other
    features: for r = psi^T w with w = (1, -2, 0.5, 3), least squares recovers
    w exactly, and its projection is 2 w / |w|, |w| = sqrt(14.25)."""
    agent, state, obs = trained
    w = jnp.array([1.0, -2.0, 0.5, 3.0])
    rewards = agent.task_features(state, obs) @ w

    task = agent.infer_task(state, obs, rewards)

    # float32 least squares on a 32 x 4 system of features of norm 2.
    np.testing.assert_allclose(task, 2.0 * w / np.sqrt(14.25), atol=1e-3)


def test_task_actions_are_the_evaluations_policy(trained):
    """Catches a reader acting on the target encoder, or on the task alone:
    the evaluation acts with the actor on the observation with z appended
    (its own copy of phi), with no noise."""
    agent, state, obs = trained
    tasks = jnp.broadcast_to(jnp.array([2.0, 0.0, 0.0, 0.0]), (N, 4))

    actions = agent.task_actions(state, obs, tasks)

    actor = state.actor_state
    acted = actor.apply(actor.params, jnp.concatenate([obs, tasks], -1)).mean()
    assert actions.shape == (N, 1)
    np.testing.assert_allclose(actions, acted, rtol=1e-5, atol=1e-6)


def test_successor_features_are_each_predictors_in_psis_space(trained):
    """Catches T_psi read in T_phi's place (it predicts phi, 8 wide), or the
    predictors averaged away: T_phi predicts psi's successor features, one
    prediction for each of the 2 predictors."""
    agent, state, obs = trained
    tasks = jnp.broadcast_to(jnp.array([2.0, 0.0, 0.0, 0.0]), (N, 4))

    predicted = agent.successor_features(state, obs, jnp.zeros((N, 1)), tasks)

    assert predicted.shape == (2, N, 4)

"""The TD3BC extension: TD3+BC's actor loss (Fujimoto and Gu, NeurIPS 2021,
eq. 3), -lambda mean Q_1(s, pi(s)) + mean((pi(s) - a)^2) with lambda =
alpha / mean |Q_1(s, pi(s))| held constant, the actions in the env's units.

The term adds (lambda - 1) times the agent's own loss to it, so that on TD3,
whose own loss is -mean Q_1, the sum is the paper's. Expected values are
worked by hand below, on a critic whose Q_1 is the action itself.
"""

from __future__ import annotations

import dataclasses
import types
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ajax.agents.TD3.TD3 import TD3
from ajax.extensions.base import ExtensionContext
from ajax.extensions.expert import ImitationLoss
from ajax.extensions.offline import TD3BC

CTX = ExtensionContext(step=jnp.asarray(0), rng=jax.random.PRNGKey(0))
PI = jnp.array([[-0.5], [1.0]])  # mean |Q_1(s, pi)| = (0.5 + 1.0) / 2 = 0.75
DATA = jnp.array([[0.5], [0.0]])  # pi - a = (-1, 1): mean squared error 1


def critic() -> Any:
    """Two critics, Q_1(s, a) = a and Q_2 = 2 - a."""

    def apply(params: Any, x: jax.Array) -> jax.Array:
        a = x[..., -1:]
        return jnp.stack([a, 2.0 - a])

    return types.SimpleNamespace(apply_fn=apply, params=None)


def batch(pi_mean: jax.Array = PI, agent_loss: float = -0.25) -> dict:
    """TD3's own loss at PI is -mean Q_1 = -(-0.5 + 1.0) / 2 = -0.25."""
    return {
        "pi_mean": pi_mean,
        "observations": jnp.zeros((2, 3)),
        "actions": DATA,
        "critic_state": critic(),
        "agent_loss": jnp.asarray(agent_loss),
    }


def test_with_tds_own_loss_the_actor_loss_is_the_papers() -> None:
    """alpha 1.5 gives lambda = 1.5 / 0.75 = 2: TD3's -mean Q_1 plus the
    term is -2 * 0.25 + 1 = 0.5. Catches a lambda left out or not divided
    by the critic's scale."""
    term, metrics = TD3BC(alpha=1.5).actor_loss(None, (), batch(), CTX)
    np.testing.assert_allclose(float(term) + -0.25, 0.5, rtol=1e-6)
    np.testing.assert_allclose(float(metrics["td3bc/mse"]), 1.0, rtol=1e-6)


def test_the_actions_are_compared_in_the_envs_units() -> None:
    """Half-range 2 doubles pi - a: the squared error becomes 4 and the sum
    -0.5 + 4 = 3.5. Catches cloning in the agent's [-1, 1] units."""
    ext = dataclasses.replace(TD3BC(alpha=1.5), action_scale=(2.0,))
    term, _ = ext.actor_loss(None, (), batch(), CTX)
    np.testing.assert_allclose(float(term) + -0.25, 3.5, rtol=1e-6)


def test_lambda_is_held_constant_in_the_gradient() -> None:
    """With the agent's loss a constant, the term's gradient in pi is the
    cloning one alone, 2 (pi - a) / 2 = (-1, 1). Catches a lambda that lets
    the gradient flow through |Q_1|."""
    ext = TD3BC(alpha=1.5)
    grad = jax.grad(lambda p: ext.actor_loss(None, (), batch(p), CTX)[0])(PI)
    np.testing.assert_allclose(np.asarray(grad)[:, 0], [-1.0, 1.0], rtol=1e-6)


def test_binding_reads_the_envs_action_half_ranges() -> None:
    """Pendulum's torque is in [-2, 2]; MountainCarContinuous's box is
    [-1, 1], which needs no scale. Catches a binding that drops the units."""
    ext = TD3BC()
    pendulum = ext.bind_to_agent(env_args=TD3("Pendulum-v1").env_args)
    car = ext.bind_to_agent(env_args=TD3("MountainCarContinuous-v0").env_args)
    assert (pendulum.action_scale, car.action_scale) == ((2.0,), None)


def test_it_computes_what_imitation_losss_earlier_form_computes() -> None:
    """ImitationLoss(None, target="replay", alpha) stays as TD3+BC's earlier
    form: both give the same term. Catches the two forms drifting apart."""
    new = dataclasses.replace(TD3BC(alpha=1.5), action_scale=(2.0,))
    old = ImitationLoss(None, target="replay", alpha=1.5)
    old = dataclasses.replace(old, action_scale=(2.0,))
    got = new.actor_loss(None, (), batch(agent_loss=0.3), CTX)[0]
    want = old.actor_loss(None, (), batch(agent_loss=0.3), CTX)[0]
    np.testing.assert_allclose(float(got), float(want), rtol=1e-6)


def test_alpha_is_positive() -> None:
    """Catches an alpha of 0 or below, which drops or flips the critic's term
    and would train an actor that minimises Q."""
    with pytest.raises(ValueError, match="alpha"):
        TD3BC(alpha=0.0)

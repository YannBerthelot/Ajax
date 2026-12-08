"""EVarEst's critic objective, and the critic_objective phase it fills.

Contract, from the paper (Berthelot et al., EWRL 2025, eqs. 5-6) and the
authors' code for the scaling (the module docstring of
ajax.extensions.evarest): each critic's residuals delta = prediction -
target on the batch give L(alpha) = alpha * mean(delta)^2 + (1 - alpha) *
var(delta), the population variance; "twice" trains 2 L(alpha) and
"over_alpha" L(alpha) / alpha. So:

* alpha = 0.5 is the mean squared error, under either scaling;
* alpha = 0 ignores a constant added to a critic's predictions, each
  critic's own constant (the critics' levels are not pulled together);
* an agent whose critics regress by EVarEst at alpha = 0.5 trains as with
  its own mean squared error, its factors kept (TD3's sum over critics,
  PPO's vf_coef * 0.5), and at alpha = 0 trains otherwise.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import ajax
from ajax.extensions.base import ExtensionStack
from ajax.extensions.evarest import EVarEst, evarest_objective

#: float32 sums of 8-16 terms of order 1.
ROUNDING = 1e-5


def _predictions_and_targets() -> tuple[jax.Array, jax.Array]:
    """Two critics' predictions (ensemble axis first) and one target, (8, 1)."""
    keys = jax.random.split(jax.random.PRNGKey(0), 2)
    predictions = jax.random.normal(keys[0], (2, 8, 1))
    targets = jax.random.normal(keys[1], (8, 1)) + 3.0
    return predictions, targets


@pytest.mark.parametrize("scaling", ["twice", "over_alpha"])
def test_alpha_one_half_is_the_mean_squared_error(scaling: str) -> None:
    """Catches a wrong scale (a missing 2 or 1 / alpha): at alpha = 0.5
    either scaling gives bias^2 + variance, each critic's mean squared
    error, averaged over the critics."""
    predictions, targets = _predictions_and_targets()
    loss = evarest_objective(predictions, targets, 0.5, scaling)
    np.testing.assert_allclose(
        loss, jnp.mean((predictions - targets) ** 2), rtol=ROUNDING
    )


@pytest.mark.parametrize(
    "alpha, scaling, expected",
    [
        # residuals (1, 3): bias 2, population variance 1 (the sample
        # variance would be 2). L(1/4) = 4/4 + 3/4 * 1 = 1.75.
        (0.25, "twice", 3.5),
        (0.25, "over_alpha", 7.0),
        # L(0) = 1, the variance alone; L(1) = 4, the bias alone.
        (0.0, "twice", 2.0),
        (1.0, "twice", 8.0),
        (1.0, "over_alpha", 4.0),
    ],
)
def test_a_hand_computed_loss(alpha: float, scaling: str, expected: float) -> None:
    """Catches the sample variance (ddof 1) in place of the population
    variance, or bias and variance weights swapped."""
    predictions = jnp.array([[[1.0], [3.0]]])
    loss = evarest_objective(predictions, jnp.zeros((2, 1)), alpha, scaling)
    np.testing.assert_allclose(loss, expected, rtol=ROUNDING)


def test_alpha_zero_ignores_each_critics_own_level() -> None:
    """Catches the critics' residuals pooled into one variance (a term
    pulling their levels together) and any bias weight at alpha = 0:
    adding 5 to one critic and -7 to the other changes nothing."""
    predictions, targets = _predictions_and_targets()
    shifted = predictions + jnp.array([5.0, -7.0])[:, None, None]
    np.testing.assert_allclose(
        evarest_objective(shifted, targets, 0.0, "twice"),
        evarest_objective(predictions, targets, 0.0, "twice"),
        rtol=ROUNDING,
    )


@pytest.mark.parametrize(
    "fields",
    [{"alpha": -0.1}, {"alpha": 1.5}, {"alpha": 0.0, "scaling": "over_alpha"}],
    ids=["negative", "above-one", "zero-over-alpha"],
)
def test_an_alpha_outside_the_objective_is_refused(fields: dict) -> None:
    """Catches a loss that would train on a meaningless or infinite weight."""
    with pytest.raises(ValueError):
        EVarEst(**fields)


def test_one_stack_replaces_the_critics_loss_once() -> None:
    """Catches two critic objectives where one silently wins."""
    with pytest.raises(ValueError, match="critic_objective"):
        ExtensionStack((EVarEst(), EVarEst(alpha=0.1)))


OFF_POLICY: dict[str, Any] = {"n_envs": 2, "buffer_size": 64, "batch_size": 8}
OFF_POLICY.update({"learning_starts": 8})
ON_POLICY = {"n_envs": 2, "n_steps": 8, "batch_size": 8, "n_epochs": 1}
ON_POLICY.update({"clip_value_loss": False})
AGENTS = ["SAC", "TD3", "CrossQ", "PPO"]


def _trained(name: str, extensions: tuple) -> list[jax.Array]:
    settings = ON_POLICY if name == "PPO" else OFF_POLICY
    agent = getattr(ajax, name)("Pendulum-v1", **settings, extensions=extensions)
    state, _ = agent.train(seed=0, n_timesteps=32, logging_config=None)
    return [
        leaf
        for leaf in jax.tree_util.tree_leaves(state)
        if jnp.issubdtype(leaf.dtype, jnp.floating)
    ]


@pytest.mark.parametrize("name", AGENTS)
def test_an_agent_at_alpha_one_half_trains_as_with_its_own_loss(name: str) -> None:
    """Catches the objective placed outside the agent's factors (TD3's sum
    over critics, PPO's vf_coef * 0.5) or reading other predictions than
    the loss's."""
    own, evarest = _trained(name, ()), _trained(name, (EVarEst(alpha=0.5),))
    assert len(own) == len(evarest)
    for a, b in zip(own, evarest):
        # Adam divides by gradients' running scale: rounding grows a little
        # over the 12 updates.
        np.testing.assert_allclose(a, b, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("name", AGENTS)
def test_an_agent_at_alpha_zero_trains_otherwise(name: str) -> None:
    """Catches an agent declaring critic_objective without folding it."""
    own, evarest = _trained(name, ()), _trained(name, (EVarEst(alpha=0.0),))
    assert any(not np.allclose(a, b, atol=1e-3) for a, b in zip(own, evarest))


def test_ppo_refuses_it_with_a_clipped_value_loss() -> None:
    """Catches the objective silently dropping PPO's value clip, which acts
    on each squared error."""
    agent = ajax.PPO(
        "Pendulum-v1", **{**ON_POLICY, "clip_value_loss": True}, extensions=(EVarEst(),)
    )
    with pytest.raises(ValueError, match="clip_value_loss=False"):
        agent.train(seed=0, n_timesteps=16, logging_config=None)

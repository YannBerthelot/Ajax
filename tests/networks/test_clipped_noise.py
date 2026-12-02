"""``ajax.networks.distributions.clipped_noise_action``'s contract (its
docstring): ``mean + clip(std * noise, +-noise_clip)``, clamped into ``[-1 +
1e-6, 1 - 1e-6]`` with a straight-through gradient. Expected values by hand."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from ajax.networks.distributions import clipped_noise_action


def test_the_noise_is_scaled_then_clipped():
    """Catches the clip applied before the scale (DrQ-v2 clips the scaled
    noise) or a missing clip."""
    mean = jnp.zeros((1, 3))
    noise = jnp.array([[1.0, 2.0, -5.0]])

    out = clipped_noise_action(mean, noise, std=0.2, noise_clip=0.3)

    # 0.2, 0.4 -> 0.3, -1.0 -> -0.3.
    np.testing.assert_allclose(out, [[0.2, 0.3, -0.3]], rtol=1e-6)


def test_the_action_is_clamped_inside_the_box():
    """Catches an action past [-1, 1] reaching the predictors."""
    out = clipped_noise_action(
        jnp.array([[0.99, -0.99]]), jnp.array([[1.0, -1.0]]), 0.2, 0.3
    )

    np.testing.assert_allclose(out, [[1.0 - 1e-6, -1.0 + 1e-6]], rtol=1e-7)


def test_the_clamp_passes_the_gradient_straight_through():
    """Catches a plain clip, whose zero gradient at the bound stops the actor
    learning there (the reference's clamp is straight-through)."""
    grad = jax.grad(
        lambda m: jnp.sum(clipped_noise_action(m, jnp.ones((1, 1)), 0.2, 0.3))
    )(jnp.array([[0.95]]))

    np.testing.assert_allclose(grad, [[1.0]])

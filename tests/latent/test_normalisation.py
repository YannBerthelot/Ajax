"""``ajax.latent.normalisation.sphere``'s contract (its docstring): each
last-axis vector scaled to length ``sqrt(d)``, its direction kept, a zero
vector staying zero. Expected values worked by hand."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from ajax.latent.normalisation import sphere


def test_sphere_gives_length_root_d_and_keeps_the_direction():
    """Catches a unit-length projection (TD-JEPA's latents and task vectors
    have length sqrt(d)) or a direction changed by the scaling."""
    x = jnp.array([[3.0, 4.0, 0.0, 0.0]])

    out = sphere(x)

    # |x| = 5, so x / 5 * sqrt(4) = [1.2, 1.6, 0, 0].
    np.testing.assert_allclose(out, [[1.2, 1.6, 0.0, 0.0]], rtol=1e-6)


def test_sphere_keeps_a_zero_vector_finite():
    """Catches a division by the norm without its floor: NaN on a zero
    task vector."""
    np.testing.assert_array_equal(sphere(jnp.zeros((1, 3))), 0.0)

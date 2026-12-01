"""Losses that train latent models.

* :func:`symlog_mse`: a decoder's reconstruction of the observation, in
  symlog space (DreamerV3's vector decoder).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from ajax.distributional import symlog

#: Squared errors below this count as 0 in :func:`symlog_mse`
#: (``danijar/dreamerv3@2411f7d:jaxutils.py:179-207``, ``tol=1e-8``).
SYMLOG_MSE_TOLERANCE = 1e-8


def symlog_mse(prediction: jax.Array, target: jax.Array) -> jax.Array:
    """Squared error in symlog space, summed over the last axis.

    ``sum_i e_i`` with ``e_i = (pred_i - symlog(target_i))^2``, where squared
    errors below :data:`SYMLOG_MSE_TOLERANCE` count as 0 and there is no
    1/2 factor (``2411f7d:jaxutils.py:179-207`` ``TransformedMseDist``,
    ``tol=1e-8``, ``agg='sum'``; dreamerv3_spec 1.11, deviations.md section
    1). The prediction lives in symlog space; the target is raw and carries
    no gradient. Shape ``[...]`` for inputs ``[..., F]``.
    """
    target = jax.lax.stop_gradient(symlog(jnp.asarray(target, jnp.float32)))
    distance = (jnp.asarray(prediction, jnp.float32) - target) ** 2
    distance = jnp.where(distance < SYMLOG_MSE_TOLERANCE, 0, distance)
    return jnp.sum(distance, -1)


__all__ = ["SYMLOG_MSE_TOLERANCE", "symlog_mse"]

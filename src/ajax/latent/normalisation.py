"""Normalisations a latent state's last axis takes.

* :func:`simnorm`: a softmax over consecutive groups (TD-MPC2's SimNorm).
* :func:`unit_l2`: each feature vector scaled to unit length (the actor and
  critic encoders' ``penultimate_normalization``).
* :func:`sphere`: each feature vector projected on the sphere of radius
  ``sqrt(d)`` (the forward-backward networks' and TD-JEPA's encoders and task
  vectors).
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp


def simnorm(x: jax.Array, simnorm_dim: int = 8) -> jax.Array:
    """Simplicial normalisation: softmax over consecutive groups of ``simnorm_dim``.

    TD-MPC2 (Hansen et al., arXiv:2310.16828v2), ``nicklashansen/tdmpc2@5f6fade``
    ``tdmpc2/common/layers.py:65-82`` (tdmpc2_spec 1.3): ``x [..., D]`` is
    viewed as ``[..., D / V, V]``, softmaxed over the last axis and viewed
    back. No temperature (paper Eq. 5 and App. H contradict each other; the
    code has none).
    """
    shape = x.shape
    if shape[-1] % simnorm_dim:
        raise ValueError(
            f"SimNorm needs a width divisible by {simnorm_dim}, got {shape[-1]}"
        )
    groups = x.reshape(*shape[:-1], shape[-1] // simnorm_dim, simnorm_dim)
    # The softmax in float32 whatever the layers' compute dtype.
    groups = groups.astype(jnp.promote_types(groups.dtype, jnp.float32))
    return jax.nn.softmax(groups, axis=-1).reshape(shape)


def unit_l2(x: jax.Array) -> jax.Array:
    """Each feature vector (last axis) scaled to unit L2 norm, whatever the
    leading batch or time axes: flax's ``_l2_normalize`` formula and epsilon,
    ``x * rsqrt(sum(x^2) + 1e-12)``, bitwise equal to its ``axis=1`` on
    ``(B, F)`` inputs. A zero vector stays zero."""
    return x * jax.lax.rsqrt((x * x).sum(axis=-1, keepdims=True) + 1e-12)


def sphere(x: jax.Array) -> jax.Array:
    """Each feature vector (last axis, ``d`` wide) projected on the sphere of
    radius ``sqrt(d)``: ``sqrt(d) * x / max(|x|, 1e-12)``, torch's
    ``F.normalize`` scaled (``facebookresearch/td_jepa@840a745``,
    ``nn_models.py:597-602``, ``model.py:149-152``). Every coordinate then
    has mean square 1 whatever ``d``; a zero vector stays zero."""
    norm = jnp.sqrt(jnp.sum(jnp.square(x), axis=-1, keepdims=True))
    return math.sqrt(x.shape[-1]) * (x / jnp.maximum(norm, 1e-12))


__all__ = ["simnorm", "sphere", "unit_l2"]

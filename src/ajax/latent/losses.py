"""Losses that train latent models.

* :func:`latent_td_loss`: a predictor regressed on a latent target plus its
  own discounted bootstrap, so it learns the discounted sum of future latents
  (successor features in latent space; TD-JEPA); :func:`latent_td_target` and
  :func:`latent_regression_loss` are its two halves.
* :func:`orthonormality_loss`: pushes a batch of features towards
  orthonormality, which keeps them from collapsing (forward-backward
  representations, TD-JEPA).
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


def latent_td_loss(
    prediction: jax.Array,
    target_latent: jax.Array,
    bootstrap: jax.Array,
    discount: jax.Array,
) -> jax.Array:
    """``mean(sum_last((prediction - sg(target_latent + discount * bootstrap))^2))``.

    The temporal-difference latent-predictive loss (Bagatella et al., "TD-JEPA",
    arXiv 2510.00739, Eq. 9; ``facebookresearch/td_jepa@840a745``,
    ``agents/td_jepa/agent.py:298-327``): ``prediction [..., B, D]`` (an
    ensemble's members on leading axes) regresses on the next state's encoding
    ``target_latent [B, D]`` plus ``discount [B, 1]`` (zero at a termination)
    times ``bootstrap [B, D]``, the target predictor at the next state and
    action. The target carries no gradient. The squared error is summed over
    the latent and averaged over the rest, the code's scale: twice the
    paper's ``1/(2B)``. It is :func:`latent_regression_loss` on
    :func:`latent_td_target`, which an agent calls apart to hand the target
    to its extensions first (TD-JEPA).
    """
    target = latent_td_target(target_latent, bootstrap, discount)
    return latent_regression_loss(prediction, target)


def latent_td_target(
    target_latent: jax.Array, bootstrap: jax.Array, discount: jax.Array
) -> jax.Array:
    """``sg(target_latent + discount * bootstrap)``, :func:`latent_td_loss`'s
    target ``[B, D]``, which carries no gradient."""
    return jax.lax.stop_gradient(target_latent + discount * bootstrap)


def latent_regression_loss(prediction: jax.Array, target: jax.Array) -> jax.Array:
    """``mean(sum_last((prediction - target)^2))``: :func:`latent_td_loss`'s
    squared error of ``prediction [..., B, D]`` against ``target [B, D]``,
    summed over the latent and averaged over the rest."""
    return jnp.mean(jnp.sum(jnp.square(prediction - target), axis=-1))


def orthonormality_loss(features: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """``(loss, diagonal, off_diagonal)`` of a batch of features ``[B, d]``,
    with ``C = features features^T``::

        off_diagonal = sum_{i != j} C_ij^2 / (2 B (B - 1))
        diagonal     = -mean_i C_ii
        loss         = off_diagonal + diagonal

    Up to the constant d/2 and the factor 1/2, the loss is the sample form of
    |E[f f^T] - I|^2: the loss pushes the features' second moment towards the
    identity. For features of fixed norm, such as features on the sphere, the
    diagonal term is constant and the minimum over B <= d features is at
    mutually orthogonal rows (forward-backward representations, Touati and
    Ollivier,
    NeurIPS 2021; TD-JEPA's ``L_REG``, arXiv 2510.00739 Alg. 1;
    ``td_jepa@840a745``, ``agents/td_jepa/agent.py:265-270``).
    """
    batch = features.shape[0]
    covariance = features @ features.T
    off_diagonal_mask = 1.0 - jnp.eye(batch, dtype=features.dtype)
    off_diagonal = (
        0.5
        * jnp.sum(jnp.square(covariance * off_diagonal_mask))
        / jnp.sum(off_diagonal_mask)
    )
    diagonal = -jnp.mean(jnp.diagonal(covariance))
    return off_diagonal + diagonal, diagonal, off_diagonal


__all__ = [
    "SYMLOG_MSE_TOLERANCE",
    "latent_regression_loss",
    "latent_td_loss",
    "latent_td_target",
    "orthonormality_loss",
    "symlog_mse",
]

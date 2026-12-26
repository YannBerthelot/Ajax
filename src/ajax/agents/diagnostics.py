"""Training diagnostics an update logs, not part of its maths: shared by
PPO and APO, and the critics' residual by every agent that regresses them
(compute_q_regression_loss's and PPO's)."""

from typing import Any

import distrax
import jax
import jax.numpy as jnp

from ajax.networks.distributions import latent


def approximate_kl(log_ratio: jax.Array) -> jax.Array:
    """The mean of (r - 1) - log r, r the probability ratio: an
    estimate of KL(old || new) that is never negative (Schulman's "k3"), as
    CleanRL's ppo.py and SB3's PPO log it."""
    return jnp.mean(kl_estimate_terms(log_ratio))


def kl_estimate_terms(log_ratio: jax.Array) -> jax.Array:
    """approximate_kl's (r - 1) - log r for each sample, for a mean over
    some rows only (APO's valid rows)."""
    return (jnp.exp(log_ratio) - 1) - log_ratio


def regression_residual(
    predictions: jax.Array, targets: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """The signed residual predictions - targets of an ensemble's
    predictions (its members first; a lone critic is one member): its mean
    over the members and the batch, and each member's variance over the
    batch, averaged over the members. Pooling the variance over the members
    would count their disagreement as each one's noise."""
    residual = predictions - targets
    batch_axes = tuple(range(1, residual.ndim))
    return residual.mean(), residual.var(axis=batch_axes).mean()


def explained_variance(predictions: jax.Array, targets: jax.Array) -> jax.Array:
    """1 - Var[targets - predictions] / Var[targets], as CleanRL and SB3
    log it: 1 for a perfect critic, 0 for one no better than the targets'
    mean; NaN when the targets do not vary."""
    target_variance = jnp.var(targets)
    return jnp.where(
        target_variance == 0,
        jnp.nan,
        1 - jnp.var(targets - predictions) / target_variance,
    )


def mean_policy_std(pi: Any) -> jax.Array:
    """The mean standard deviation of a continuous policy's Gaussian, before
    any squashing; NaN for a discrete policy, which has none."""
    if isinstance(pi, distrax.Categorical):
        return jnp.asarray(jnp.nan)
    return latent(pi).stddev().mean()

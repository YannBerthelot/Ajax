"""Contracts of the losses and the ensemble reduction TD-JEPA adds (their
docstrings), with expected values worked by hand:

* ``latent_td_loss``: ``mean(sum_last((p - sg(t + discount * b))^2))``;
* ``orthonormality_loss``: off-diagonal ``sum C_ij^2 / (2B(B-1))`` plus the
  diagonal's ``-mean C_ii``, ``C = F F^T``;
* ``pessimistic_mean``: the members' mean less ``penalty`` times their mean
  pairwise distance.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ajax.latent.losses import latent_td_loss, orthonormality_loss
from ajax.networks.ensembles import pessimistic_mean


def test_latent_td_loss_adds_the_discounted_bootstrap_to_the_target():
    """Catches the bootstrap left out, or discounted twice."""
    prediction = jnp.array([[1.0, 1.0]])
    target_latent = jnp.array([[0.5, 0.0]])
    bootstrap = jnp.array([[1.0, 2.0]])
    discount = jnp.array([[0.5]])

    loss = latent_td_loss(prediction, target_latent, bootstrap, discount)

    # target = [0.5 + 0.5, 0 + 1] = [1, 1]: zero error.
    np.testing.assert_allclose(loss, 0.0)


def test_latent_td_loss_sums_the_latent_and_averages_members_and_batch():
    """Catches a mean over the latent axis (the reference sums it) or a sum
    over the members and the batch."""
    prediction = jnp.zeros((2, 2, 3))  # 2 members, batch 2, latent 3
    target_latent = jnp.ones((2, 3))

    loss = latent_td_loss(
        prediction, target_latent, jnp.zeros((2, 3)), jnp.ones((2, 1))
    )

    # each row: sum over 3 latents of 1^2 = 3; the mean of 3s is 3.
    np.testing.assert_allclose(loss, 3.0)


def test_latent_td_loss_sends_no_gradient_into_the_target():
    """Catches a target that is trained towards the prediction (collapse)."""
    target = jnp.array([[1.0, 2.0]])

    grad = jax.grad(
        lambda t: latent_td_loss(
            jnp.zeros((1, 2)), t, jnp.zeros((1, 2)), jnp.ones((1, 1))
        )
    )(target)

    np.testing.assert_array_equal(grad, 0.0)


@pytest.mark.parametrize("dim", [2, 4])
def test_orthonormality_is_minus_d_on_orthogonal_sphere_rows(dim):
    """Catches a sign error or a missing diagonal term: rows sqrt(d) e_i have
    C = d I, no off-diagonal term and a diagonal term of -d."""
    features = math.sqrt(dim) * jnp.eye(2, dim)

    loss, diagonal, off_diagonal = orthonormality_loss(features)

    np.testing.assert_allclose(off_diagonal, 0.0)
    np.testing.assert_allclose(diagonal, -dim, rtol=1e-6)
    np.testing.assert_allclose(loss, -dim, rtol=1e-6)


def test_orthonormality_penalises_identical_rows():
    """Catches the off-diagonal term averaged over all B^2 entries instead of
    the B(B-1) off-diagonal ones."""
    features = jnp.ones((3, 2))  # every row (1, 1): C_ij = 2

    loss, diagonal, off_diagonal = orthonormality_loss(features)

    # off: 0.5 * 6 * 2^2 / 6 = 2; diagonal: -2.
    np.testing.assert_allclose(off_diagonal, 2.0, rtol=1e-6)
    np.testing.assert_allclose(loss, 0.0, atol=1e-6)


def test_pessimistic_mean_subtracts_the_mean_pairwise_distance():
    """Catches the spread taken over the batch instead of the members."""
    values = jnp.array([[1.0, 5.0], [3.0, 5.0]])  # 2 members, 2 entries

    out = pessimistic_mean(values, penalty=0.5)

    # entry 0: mean 2, spread (2 + 2) / 2 = 2, 2 - 1 = 1; entry 1: 5.
    np.testing.assert_allclose(out, [1.0, 5.0])
    np.testing.assert_allclose(pessimistic_mean(values), [2.0, 5.0])

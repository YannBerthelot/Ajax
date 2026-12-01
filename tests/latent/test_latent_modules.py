"""The latent components' contracts (ajax.latent).

Contract, from the modules' docstrings:
* ``concat_inputs(x, condition, action)`` is ``[x, condition, action]`` with
  absent parts left out, the condition broadcast over x's leading axes;
* ``LatentEncoder`` is ``head(trunk([obs, condition]))`` and
  ``LatentPredictor`` ``head(trunk([z, condition, action]))``, their
  parameters under ``trunk`` and ``head``, the trunk's output without a head;
* ``unit_l2`` scales each last-axis vector to unit length, a zero vector
  staying zero.
"""

from __future__ import annotations

import warnings

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ajax.latent import LatentEncoder, LatentPredictor, concat_inputs, unit_l2


class Identity(nn.Module):
    """A trunk that hands its input on, so a test reads what the module fed
    it."""

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        return x


def test_concat_inputs_broadcasts_one_condition_over_a_horizon_and_batch():
    """Catches a task embedding concatenated without its broadcast, or in the
    wrong place: TD-MPC2 reads [z, e, a] in that order."""
    z = jnp.zeros((3, 2, 4))  # horizon 3, batch 2
    condition = jnp.array([7.0, 8.0])
    action = jnp.ones((3, 2, 1))

    out = concat_inputs(z, condition, action)

    assert out.shape == (3, 2, 7)
    np.testing.assert_array_equal(out[..., 4:6], np.broadcast_to([7.0, 8.0], (3, 2, 2)))
    np.testing.assert_array_equal(out[..., 6], 1.0)


def test_concat_inputs_leaves_absent_parts_out():
    """Catches a zero-width part or a placeholder added for a missing
    condition, which would change every single-task network's input width."""
    x = jnp.arange(6.0).reshape(2, 3)

    np.testing.assert_array_equal(concat_inputs(x), x)
    assert concat_inputs(x, action=jnp.ones((2, 1))).shape == (2, 4)


def test_encoder_feeds_its_trunk_the_observation_then_the_condition():
    """Catches the condition dropped or read before the observation."""
    encoder = LatentEncoder(trunk=Identity())
    obs, condition = jnp.array([[1.0, 2.0]]), jnp.array([9.0])

    out = encoder.apply({}, obs, condition)

    np.testing.assert_array_equal(out, [[1.0, 2.0, 9.0]])


def test_predictor_feeds_its_trunk_latent_condition_then_action():
    """Catches the action and the condition swapped, which TD-MPC2's
    reference order [z, e, a] forbids."""
    predictor = LatentPredictor(trunk=Identity())
    z, action, condition = jnp.array([[1.0]]), jnp.array([[2.0]]), jnp.array([3.0])

    out = predictor.apply({}, z, action, condition)

    np.testing.assert_array_equal(out, [[1.0, 3.0, 2.0]])


@pytest.mark.parametrize("module_class", [LatentEncoder, LatentPredictor])
def test_parameters_sit_under_trunk_and_head(module_class):
    """Catches a renamed scope: saved checkpoints and the conformance
    mappings read the parameters under these names."""
    module = module_class(trunk=nn.Dense(4), head=nn.Dense(2))

    params = module.init(jax.random.PRNGKey(0), jnp.ones((1, 3)))["params"]

    assert set(params) == {"trunk", "head"}
    assert params["head"]["kernel"].shape == (4, 2)


def test_without_a_head_the_trunk_output_is_returned():
    """Catches a head applied, or an error raised, when none is given."""
    module = LatentEncoder(trunk=nn.Dense(5))
    x = jnp.ones((2, 3))

    variables = module.init(jax.random.PRNGKey(0), x)

    assert module.apply(variables, x).shape == (2, 5)


def test_unit_l2_gives_unit_vectors_over_any_leading_axes():
    """Catches a norm taken over the wrong axis (a batch or time axis)."""
    x = jax.random.normal(jax.random.PRNGKey(1), (3, 4, 6)) * 5.0

    norms = jnp.linalg.norm(unit_l2(x), axis=-1)

    np.testing.assert_allclose(norms, 1.0, rtol=1e-6)


def test_unit_l2_keeps_a_zero_vector_finite():
    """Catches a division by the norm without its epsilon: NaN on an
    all-zero feature vector (a dead ReLU layer)."""
    out = unit_l2(jnp.zeros((2, 3)))

    np.testing.assert_array_equal(out, 0.0)


def test_tdmpc2_old_encoder_name_still_builds_the_same_encoder():
    """Catches a removed public name (refactoring rule 10: the old name works,
    with a warning, until a later release removes it)."""
    from ajax.agents.TDMPC2 import networks

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        old = networks.Encoder(32, 2, 16, 8)
    new = networks.make_encoder(32, 2, 16, 8)
    obs, key = jnp.ones((2, 5)), jax.random.PRNGKey(0)

    old_variables, new_variables = old.init(key, obs), new.init(key, obs)

    assert any(issubclass(w.category, FutureWarning) for w in caught)
    assert jax.tree.structure(old_variables) == jax.tree.structure(new_variables)
    np.testing.assert_array_equal(
        old.apply(old_variables, obs), new.apply(new_variables, obs)
    )

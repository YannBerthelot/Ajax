"""``ajax.networks.ensembles.stacked``'s contract (its docstring): ``size``
copies of a member, each initialised from its own key, its parameters on a
leading axis, the inputs broadcast, the outputs stacked on axis 0, and a
dropout mask per copy only with ``split_dropout``."""

from __future__ import annotations

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ajax.networks.ensembles import stacked


class Member(nn.Module):
    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        return nn.Dense(3)(x)


class DropoutMember(nn.Module):
    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        return nn.Dropout(0.5)(x, deterministic=False)


def test_each_copy_is_initialised_from_its_own_key():
    """Catches copies sharing one initialisation: an ensemble of identical
    critics, whose minimum or mean is then a single critic."""
    ensemble = stacked(Member, 4)()

    params = ensemble.init(jax.random.PRNGKey(0), jnp.ones((2, 5)))["params"]

    kernels = params["Dense_0"]["kernel"]
    assert kernels.shape == (4, 5, 3)
    assert not np.allclose(kernels[0], kernels[1])


def test_one_input_reaches_every_copy_and_outputs_stack_on_axis_zero():
    """Catches the input split over the copies instead of broadcast."""
    ensemble = stacked(Member, 4)()
    x = jnp.ones((2, 5))
    variables = ensemble.init(jax.random.PRNGKey(0), x)

    out = ensemble.apply(variables, x)

    assert out.shape == (4, 2, 3)
    kernel = variables["params"]["Dense_0"]["kernel"][1]
    bias = variables["params"]["Dense_0"]["bias"][1]
    np.testing.assert_allclose(out[1], x @ kernel + bias, rtol=1e-6)


@pytest.mark.parametrize("split_dropout, masks_differ", [(True, True), (False, False)])
def test_dropout_masks_are_per_copy_only_when_split(split_dropout, masks_differ):
    """Catches TD-MPC2's Q members sharing one dropout mask (its reference
    draws one per member), or the critics' members drawing separate ones
    where they share."""
    ensemble = stacked(DropoutMember, 2, split_dropout=split_dropout)()
    x = jnp.ones((1, 64))

    out = ensemble.apply({}, x, rngs={"dropout": jax.random.PRNGKey(3)})

    assert (not np.array_equal(out[0], out[1])) == masks_differ

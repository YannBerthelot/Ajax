"""``ajax.latent.BranchedPredictor``'s contract (its docstring):
``head(trunk([action_embedding([z, action]), condition_embedding([z,
condition])]))``, the action branch reading ``z`` alone without an action;
and stacked as an ensemble, each member its own weights."""

from __future__ import annotations

import math

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from flax.linen.initializers import orthogonal

from ajax.latent import BranchedPredictor
from ajax.networks.ensembles import stacked
from ajax.networks.networks import Encoder

EMBEDDING = ("8", "layernorm(1e-5, two_pass=True)", "tanh", "4", "relu")


class Identity(nn.Module):
    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        return x


def test_reads_z_with_the_action_then_z_with_the_condition():
    """Catches the two embeddings swapped or fed the wrong inputs: the
    reference concatenates [embed(z, a), embed(z, condition)]."""
    predictor = BranchedPredictor(
        condition_embedding=Identity(), action_embedding=Identity(), trunk=Identity()
    )
    z, action, condition = jnp.array([[1.0]]), jnp.array([[2.0]]), jnp.array([[3.0]])

    out = predictor.apply({}, z, action, condition)

    np.testing.assert_array_equal(out, [[1.0, 2.0, 1.0, 3.0]])


def test_without_an_action_the_first_branch_reads_z_alone():
    """Catches a policy's state embedding fed a zero action placeholder."""
    predictor = BranchedPredictor(
        condition_embedding=Identity(), action_embedding=Identity(), trunk=Identity()
    )

    out = predictor.apply({}, jnp.array([[1.0]]), condition=jnp.array([[3.0]]))

    np.testing.assert_array_equal(out, [[1.0, 1.0, 3.0]])


def test_an_ensemble_of_predictors_has_independent_members():
    """Catches stacked members sharing one set of weights (twin predictors
    that are one), when the predictor's layers are passed in as modules."""

    class Member(nn.Module):
        def setup(self) -> None:
            init = orthogonal(math.sqrt(2.0))
            self.net = BranchedPredictor(
                condition_embedding=Encoder(EMBEDDING, kernel_init=init),
                action_embedding=Encoder(EMBEDDING, kernel_init=init),
                trunk=Encoder(("8", "relu"), kernel_init=init),
                head=nn.Dense(3),
            )

        def __call__(self, z, action, condition):
            return self.net(z, action, condition)

    ensemble = stacked(Member, 2)()
    z, action, condition = jnp.ones((5, 2)), jnp.ones((5, 1)), jnp.ones((5, 3))
    variables = ensemble.init(jax.random.PRNGKey(0), z, action, condition)

    out = ensemble.apply(variables, z, action, condition)

    assert out.shape == (2, 5, 3)
    kernels = variables["params"]["net"]["trunk"]["network"]["layers_0"]["kernel"]
    assert not np.allclose(kernels[0], kernels[1])

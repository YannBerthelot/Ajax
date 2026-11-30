"""The layers after a CNN's convolutions (CNNSpec.dense_architecture).

Contract (CNNSpec's docstring; owner, 2026-11-30):

- None keeps the projection, feature_dim units and a ReLU (a LayerNorm
  before it with layer_norm), so tokens spelling that out build the same
  layers from the same key: widths start at the spec's kernel_init, None
  being flax's lecun_normal, and layer_norm then covers the convolutions
  only;
- () passes the flattened convolutions on as they are.
"""

import chex
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ajax.networks.networks import CNNEncoder, CNNSpec

IMAGE = (6, 6, 2)


def _encode(spec: CNNSpec) -> tuple:
    encoder = CNNEncoder(IMAGE, spec=spec)
    image = jax.random.uniform(jax.random.PRNGKey(1), (3, 6 * 6 * 2))
    params = encoder.init(jax.random.PRNGKey(0), image)
    return params, encoder.apply(params, image)


@pytest.mark.parametrize(
    "projection, spelled_out",
    [
        (CNNSpec(), CNNSpec(dense_architecture=("128", "relu"))),
        (
            CNNSpec(layer_norm=True),
            CNNSpec(layer_norm=True, dense_architecture=("128", "layernorm", "relu")),
        ),
    ],
    ids=["plain", "layer_norm"],
)
def test_tokens_spelling_out_the_projection_build_it(projection, spelled_out):
    """Catches widths started at the MLPs' orthogonal init instead of the
    CNN's, and layer_norm still adding one after the dense layers."""
    expected_params, expected = _encode(projection)

    params, features = _encode(spelled_out)

    chex.assert_trees_all_equal(params, expected_params)
    np.testing.assert_array_equal(features, expected)


def test_no_dense_layers_pass_the_flattened_convolutions_on():
    """Catches a projection kept with dense_architecture=(): one 3 x 3
    convolution of 2 channels, no padding, on a 6 x 6 x 2 image leaves
    4 x 4 x 2 = 32 features from 3 * 3 * 2 * 2 + 2 = 38 parameters."""
    spec = CNNSpec((2,), (3,), (1,), padding="VALID", dense_architecture=())

    params, features = _encode(spec)

    assert features.shape == (3, 32)
    assert sum(leaf.size for leaf in jax.tree.leaves(params)) == 38
    assert bool(jnp.all(features >= 0))  # each convolution's ReLU

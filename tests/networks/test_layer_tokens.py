"""The architecture grammar's LayerNorm arguments and ``"sphere"`` token
(``ajax.networks.utils.parse_layer``, ``layer_norm_from_token``).

Contract, from their docstrings: ``"layernorm"`` is flax's LayerNorm
(epsilon 1e-6, one-pass variance), ``"layernorm(eps)"`` changes the epsilon
alone, ``"layernorm(eps, two_pass=True)"`` also takes the variance in two
passes (torch's at eps 1e-5); any other argument raises ValueError.
``"sphere"`` scales each feature vector to length ``sqrt(width)``. Expected
values are computed in float64 numpy from those definitions.
"""

from __future__ import annotations

from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ajax.networks.utils import layer_norm_from_token, parse_architecture


def normalised(x: np.ndarray, epsilon: float) -> np.ndarray:
    """LayerNorm with unit scale and zero bias, the variance in two passes,
    in float64."""
    x = x.astype(np.float64)
    centred = x - x.mean(-1, keepdims=True)
    return centred / np.sqrt(centred.var(-1, keepdims=True) + epsilon)


def apply_token(token: str, x: jax.Array) -> Any:
    norm = layer_norm_from_token(token)
    return norm.apply(norm.init(jax.random.PRNGKey(0), x), x)


def test_plain_layernorm_is_still_flax_default():
    """Catches the plain token changing meaning, which would shift every
    agent already using it (RLPD-style critics)."""
    norm = layer_norm_from_token("layernorm")

    assert norm == nn.LayerNorm()


def test_two_pass_layernorm_is_exact_on_a_large_mean():
    """Catches the one-pass variance E[x^2] - E[x]^2 in torch's LayerNorm:
    at a mean of 1000 and unit spread, float32 loses most of the variance."""
    x = jnp.array([[1000.0, 1001.0, 999.0, 1002.5]], jnp.float32)

    out = apply_token("layernorm(1e-5, two_pass=True)", x)

    np.testing.assert_allclose(out, normalised(np.asarray(x), 1e-5), atol=2e-4)


def test_the_epsilon_argument_reaches_the_layer_norm():
    """Catches the epsilon dropped: at a spread of 3e-3 (variance 1e-5) the
    output differs between epsilon 1e-5 and flax's 1e-6 by about 25%."""
    x = 3e-3 * jnp.array([[1.0, -1.0, 2.0, 0.5]], jnp.float32)

    out = apply_token("layernorm(1e-5, two_pass=True)", x)

    np.testing.assert_allclose(out, normalised(np.asarray(x), 1e-5), atol=2e-4)
    assert layer_norm_from_token("layernorm(1e-5)").epsilon == 1e-5
    assert layer_norm_from_token("layernorm(1e-5)").use_fast_variance


@pytest.mark.parametrize(
    "token",
    ["layernorm(1e-5, twopass=True)", "layernorm(1e-5, 2)", "layernorm(two_pass=1)"],
)
def test_unknown_layernorm_arguments_are_refused(token):
    """Catches a misspelt argument silently ignored, which would leave the
    reference's LayerNorm one-pass."""
    with pytest.raises(ValueError, match="layernorm|LayerNorm"):
        layer_norm_from_token(token)


def test_sphere_token_gives_length_root_width_features():
    """Catches the sphere token missing from the grammar or projecting on the
    unit sphere: TD-JEPA's encoders end on the sqrt(d) sphere."""
    layers = parse_architecture(("9", "sphere"))
    net = nn.Sequential(layers)
    x = jax.random.normal(jax.random.PRNGKey(1), (4, 3))

    out = net.apply(net.init(jax.random.PRNGKey(0), x), x)

    np.testing.assert_allclose(jnp.linalg.norm(out, axis=-1), 3.0, rtol=1e-5)

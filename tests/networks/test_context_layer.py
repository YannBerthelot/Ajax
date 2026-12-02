"""Context layers (ajax.networks.context) and the actor reading its appended
columns through one (NetworkConfig.context_layer), against Srivastava et al.
(2019, App. C) and the authors' notebook (FastWeightLayer, init_hyper):

- gated: y = f(V o + q) * sigmoid(U c + p);
- bilinear: y = f(W o + b), W = U c + p reshaped to (o's width, units)
  (the notebook's reshape to (x_size, size)), b = V c + q;
- every Dense in them starts orthogonal with gain 1 and zero biases;
- an MLP reads the context at its first layer, a CNN at its output layer.

The expected numbers are worked out by hand in each test.
"""

import distrax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ajax.networks.context import ContextLayer
from ajax.networks.networks import Actor, CNNSpec, check_context_layer
from ajax.state import NetworkConfig


def dense(kernel, bias):
    return {"kernel": jnp.asarray(kernel, jnp.float32), "bias": jnp.asarray(bias)}


def test_bilinear_reads_its_context_as_the_weights_of_its_features():
    """Catches the weights reshaped (units, width) instead of (width, units),
    or the context's bias term dropped: U c + p = [1, 2, 3, 4] at c = 1 is
    W = [[1, 2], [3, 4]], so o = (1, 10) gives (1 + 30, 2 + 40) + b, with
    b = V c + q = (0.5, -0.5)."""
    layer = ContextLayer("bilinear", units=2)
    params = {
        "weights": dense([[1.0, 2.0, 3.0, 4.0]], [0.0] * 4),
        "bias": dense([[0.0, 0.0]], [0.5, -0.5]),
    }
    out = layer.apply({"params": params}, jnp.array([1.0, 10.0]), jnp.array([1.0]))
    np.testing.assert_allclose(out, [31.5, 41.5])


def test_gated_multiplies_its_features_by_a_gate_of_the_context():
    """Catches the gate without its sigmoid, or the activation after the
    gate: f(V o + q) = relu(2 o + 1), gate = sigmoid(c); o = 1 at c = 0
    gives 3 * 0.5, at c = ln 3 gives 3 * 0.75; o = -1 gives 0."""
    layer = ContextLayer("gated", units=1, activation=jax.nn.relu)
    params = {"features": dense([[2.0]], [1.0]), "gate": dense([[1.0]], [0.0])}
    for o, c, expected in [(1.0, 0.0, 1.5), (1.0, np.log(3.0), 2.25), (-1.0, 0.0, 0.0)]:
        out = layer.apply({"params": params}, jnp.array([o]), jnp.array([c]))
        np.testing.assert_allclose(out, [expected], rtol=1e-6)


@pytest.mark.parametrize("kind", ["bilinear", "gated"])
def test_context_layers_start_orthogonal_with_zero_biases(kind):
    """Catches another initialiser: each kernel's shorter side is
    orthonormal (gain 1) and every bias is 0, as the notebook's init_hyper."""
    layer = ContextLayer(kind, units=3, activation=jax.nn.relu)
    params = layer.init(jax.random.PRNGKey(0), jnp.ones((5,)), jnp.ones((2,)))
    for dense_params in params["params"].values():
        kernel = np.asarray(dense_params["kernel"])
        short = kernel if kernel.shape[0] <= kernel.shape[1] else kernel.T
        np.testing.assert_allclose(short @ short.T, np.eye(short.shape[0]), atol=1e-5)
        np.testing.assert_array_equal(dense_params["bias"], 0.0)


def logits(actor, params, obs):
    return np.asarray(actor.apply(params, obs).logits)


def test_an_mlp_reads_the_context_at_its_first_layer():
    """Catches the context joined to the observation instead: a bilinear
    first layer starts with W = p = 0 and b = q = 0 at a zero context, so
    every state then gets the same policy, and different policies once the
    context is not zero."""
    actor = Actor(
        ("8", "relu", "8", "relu"),
        action_dim=3,
        logits_kernel_init="normal(1.0)",
        context_layer="bilinear",
        context_width=2,
    )
    states = jax.random.normal(jax.random.PRNGKey(1), (4, 5))
    params = actor.init(jax.random.PRNGKey(2), jnp.zeros((1, 7)))
    zero = logits(actor, params, jnp.concatenate([states, jnp.zeros((4, 2))], -1))
    np.testing.assert_allclose(zero, np.broadcast_to(zero[0], zero.shape), atol=1e-6)
    nonzero = logits(actor, params, jnp.concatenate([states, jnp.ones((4, 2))], -1))
    assert np.abs(nonzero - nonzero[0]).max() > 1e-3


def test_after_a_cnn_the_context_moves_each_states_action_scores_its_own_way():
    """Catches the context joined at a plain output layer, which shifts every
    state's scores alike: two contexts' score differences differ by state."""
    actor = Actor(
        ("8", "relu"),
        action_dim=3,
        cnn_image_shape=(3, 3, 1),
        cnn_extra_obs_dim=2,
        cnn_spec=CNNSpec(channels=(4,), kernel_sizes=(2,), strides=(1,), feature_dim=8),
        context_layer="bilinear",
        context_width=2,
    )
    images = jax.random.normal(jax.random.PRNGKey(3), (2, 9))
    params = actor.init(jax.random.PRNGKey(4), jnp.zeros((1, 11)))

    def scores(context):
        obs = jnp.concatenate([images, jnp.tile(jnp.array(context), (2, 1))], -1)
        return logits(actor, params, obs)

    moved = scores([1.0, 0.5]) - scores([-1.0, 2.0])
    assert np.abs(moved[0] - moved[1]).max() > 1e-3
    assert isinstance(actor.apply(params, jnp.zeros((1, 11))), distrax.Categorical)


@pytest.mark.parametrize(
    ("settings", "extra_obs_dim", "match"),
    [
        ({"context_layer": "film"}, 2, "one of"),
        ({"context_layer": "gated"}, 0, "appends none"),
        ({"context_layer": "gated", "share_encoder": True}, 2, "shared encoder"),
    ],
)
def test_a_context_layer_the_actor_cannot_build_is_refused(
    settings, extra_obs_dim, match
):
    """Catches a context layer silently left out: an unknown kind, an agent
    appending no context columns, a shared encoder."""
    config = NetworkConfig(actor_architecture=("8", "relu"), critic_architecture=())
    with pytest.raises(ValueError, match=match):
        check_context_layer(config.replace(**settings), extra_obs_dim, None, None)

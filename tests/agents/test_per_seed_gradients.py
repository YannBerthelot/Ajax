"""compute_gradients over seeds batched with jax.vmap: each seed gets the
gradients and aux of its own loss on its own data, the same as jax.grad
batched, whether the seeds are computed one at a time or together. They
are computed one at a time when a convolution in the gradient is large
enough to run per seed (ajax.networks.convolution's threshold); smaller
gradients keep the batched program.

Expected values come from jax.grad batched with jax.vmap, the specification
compute_gradients promises to match. Float32 tolerance: the two may run
different convolution algorithms, so 1e-5 relative. The small shapes below
take the one-at-a-time path through min_multiply_adds=0.
"""

import jax
import jax.numpy as jnp
import numpy as np

from ajax.agents.update_steps import compute_gradients

DIMS = ("NHWC", "HWIO", "NHWC")
TOLERANCE = {"rtol": 1e-5, "atol": 1e-6}


def conv(x, w, strides=(1, 1), padding="SAME"):
    return jax.lax.conv_general_dilated(x, w, strides, padding, dimension_numbers=DIMS)


def loss_on(x):
    """Two convolutions and a value, with aux: what an agent's loss is."""

    def loss(params):
        first, second = params
        y = conv(jax.nn.relu(conv(x, first)), second)
        value = jnp.mean(jnp.tanh(y))
        return value, {"value": value, "peak": jnp.max(y)}

    return loss


def seeds(n):
    """Every seed's frames and kernels different, so mixing seeds shows."""
    keys = jax.random.split(jax.random.PRNGKey(0), 3)
    x = jax.random.normal(keys[0], (n, 2, 6, 5, 4))
    params = (
        jax.random.normal(keys[1], (n, 3, 3, 4, 3)),
        jax.random.normal(keys[2], (n, 3, 3, 3, 2)),
    )
    return params, x


def reference(params, x):
    return jax.grad(loss_on(x), has_aux=True)(params)


def one_at_a_time(params, x):
    return compute_gradients(loss_on(x), params, min_multiply_adds=0)


def assert_close(got, want):
    jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, **TOLERANCE), got, want)


def test_seeds_computed_one_at_a_time_get_their_own_gradients_and_aux():
    """Catches a batching rule that hands a seed another seed's parameters
    or data, or puts the results back in the wrong order."""
    params, x = seeds(3)
    assert_close(jax.vmap(one_at_a_time)(params, x), jax.vmap(reference)(params, x))


def test_data_shared_by_every_seed_reaches_each_whole():
    params, x = seeds(3)
    shared = (0, None)
    assert_close(
        jax.vmap(one_at_a_time, in_axes=shared)(params, x[0]),
        jax.vmap(reference, in_axes=shared)(params, x[0]),
    )


def test_a_large_convolutions_gradient_runs_one_seed_at_a_time():
    """The reason it exists: batched, each convolution's outputs are stacked
    and split again for the next layer (and with per-seed kernels JAX makes
    them grouped), which held PPO on octax at 79k env steps/s at 50 seeds
    against 97k one seed at a time (L40S, 2026-12-02). octax's first layer
    on 512 frames, two seeds (lowered, not run): no grouped convolution."""
    x = jax.ShapeDtypeStruct((2, 512, 32, 64, 4), jnp.float32)
    w = jax.ShapeDtypeStruct((2, 8, 4, 4, 32), jnp.float32)

    def gradients(w, x):
        def loss(w):
            y = conv(x, w, (4, 2), ((2, 2), (1, 1)))
            return jnp.mean(y**2), ()

        return compute_gradients(loss, w)

    program = jax.jit(jax.vmap(gradients)).lower(w, x).as_text()
    assert "feature_group_count = 2" not in program


def test_a_small_convolutions_gradient_keeps_the_batched_program():
    """MinAtar's layer on PPO's minibatch of 256 frames, where one seed at
    a time ran 29% slower at 50 seeds (2026-12-02): the program is jax.grad
    batched, unchanged."""
    x = jnp.zeros((2, 256, 10, 10, 4))
    w = jnp.zeros((2, 3, 3, 4, 16))

    def loss_of(x):
        return lambda w: (jnp.mean(conv(x, w, padding="VALID") ** 2), ())

    def ours(w, x):
        return compute_gradients(loss_of(x), w)

    def batched(w, x):
        return jax.grad(loss_of(x), has_aux=True)(w)

    assert str(jax.make_jaxpr(jax.vmap(ours))(w, x)) == str(
        jax.make_jaxpr(jax.vmap(batched))(w, x)
    )

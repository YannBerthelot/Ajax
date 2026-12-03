"""``per_seed_convolution`` is ``jax.lax.conv_general_dilated``: the same
values and gradients alone, batched over seeds that each have their own
kernel, and batched over images that share one. Batched over seeds, a
convolution doing enough work per seed compiles to dense convolutions, not
the grouped one ``jax.vmap`` makes; a smaller one is the lax convolution.
``one_seed_at_a_time`` gives each seed its own outputs of a forward pass,
and keeps a small one's batched program.

Expected values come from ``jax.lax.conv_general_dilated`` itself, the
specification this function promises to match. Float32 tolerance: each
output sums at most 4 x 3 x 3 = 36 products, and the two may run different
convolution algorithms, so 1e-5 relative. The small shapes below take the
per-seed path through ``min_multiply_adds=0``.
"""

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

from ajax.networks.convolution import one_seed_at_a_time, per_seed_convolution

DIMS = ("NHWC", "HWIO", "NHWC")
# octax's first layer's stride and padding: not square, not symmetric.
STRIDES, PADDING = (2, 1), ((1, 1), (0, 1))
TOLERANCE = {"rtol": 1e-5, "atol": 1e-5}


def reference(x, w):
    return jax.lax.conv_general_dilated(x, w, STRIDES, PADDING, dimension_numbers=DIMS)


def ours(x, w):
    return per_seed_convolution(
        x, w, STRIDES, PADDING, dimension_numbers=DIMS, min_multiply_adds=0
    )


def frames_and_kernels(seeds):
    """Every seed's frames and kernel different, so mixing seeds shows."""
    x = jax.random.normal(jax.random.PRNGKey(0), (seeds, 2, 6, 5, 4))
    w = jax.random.normal(jax.random.PRNGKey(1), (seeds, 3, 3, 4, 3))
    return x, w


def programs(convolution, x, w):
    """The forward pass (a rollout) and the gradients (an update) over
    seeds, compiled apart: a gradient alone drops the forward convolution."""
    forward = jax.vmap(convolution)
    gradient = jax.grad(lambda x, w: jnp.sum(forward(x, w)), argnums=(0, 1))
    return [jax.jit(f).lower(x, w).as_text() for f in (forward, gradient)]


def test_one_seed_matches_the_lax_convolution():
    x, w = frames_and_kernels(1)
    np.testing.assert_allclose(ours(x[0], w[0]), reference(x[0], w[0]), **TOLERANCE)


def test_seeds_with_their_own_kernels_get_their_own_values_and_gradients():
    """Catches a batching rule that pairs a seed's frames with another
    seed's kernel, or loses the kernel's gradient."""
    x, w = frames_and_kernels(3)

    def loss(convolution):
        return lambda x, w: jnp.sum(jnp.tanh(jax.vmap(convolution)(x, w)))

    np.testing.assert_allclose(
        jax.vmap(ours)(x, w), jax.vmap(reference)(x, w), **TOLERANCE
    )
    for got, want in zip(
        jax.grad(loss(ours), argnums=(0, 1))(x, w),
        jax.grad(loss(reference), argnums=(0, 1))(x, w),
        strict=True,
    ):
        np.testing.assert_allclose(got, want, **TOLERANCE)


def test_images_sharing_one_kernel_match_the_lax_convolution():
    x, w = frames_and_kernels(3)
    got = jax.grad(lambda w: jnp.sum(jax.vmap(ours, in_axes=(0, None))(x, w) ** 2))(
        w[0]
    )
    want = jax.grad(
        lambda w: jnp.sum(jax.vmap(reference, in_axes=(0, None))(x, w) ** 2)
    )(w[0])
    np.testing.assert_allclose(got, want, **TOLERANCE)


def test_flax_conv_gives_the_same_layer_with_it():
    """flax calls the function with its own keywords (and once under
    eval_shape); a mismatch would fail here, not in training."""
    x = jax.random.normal(jax.random.PRNGKey(2), (2, 6, 5, 4))
    plain = nn.Conv(3, (3, 3), strides=STRIDES, padding=PADDING)
    seeded = nn.Conv(
        3,
        (3, 3),
        strides=STRIDES,
        padding=PADDING,
        conv_general_dilated=per_seed_convolution,
    )
    params = plain.init(jax.random.PRNGKey(3), x)
    np.testing.assert_allclose(
        seeded.apply(params, x), plain.apply(params, x), **TOLERANCE
    )


def test_seeds_with_their_own_kernels_compile_to_dense_convolutions():
    """The reason it exists: jax.vmap over seeds makes one grouped
    convolution (feature_group_count = seeds), which ran 4.4 times as slow
    per frame on an L40S (2026-12-02). Catches a JAX change that skips the
    batching rule, in the forward pass or in the gradients."""
    x, w = frames_and_kernels(2)
    for grouped, dense in zip(
        programs(reference, x, w), programs(ours, x, w), strict=True
    ):
        assert "feature_group_count = 2" in grouped
        assert "feature_group_count = 2" not in dense


def test_octax_sized_convolutions_run_per_seed_by_default():
    """octax's first layer on a minibatch of 512 frames, two seeds: above
    the threshold, so no grouped convolution (compiled, not run)."""
    x = jax.ShapeDtypeStruct((2, 512, 32, 64, 4), jnp.float32)
    w = jax.ShapeDtypeStruct((2, 8, 4, 4, 32), jnp.float32)

    def convolution(x, w):
        return per_seed_convolution(
            x, w, (4, 2), ((2, 2), (1, 1)), dimension_numbers=DIMS
        )

    for program in programs(convolution, x, w):
        assert "feature_group_count = 2" not in program


def two_layers(x, w):
    """A forward pass with two outputs, as a policy's or a critic's."""
    hidden = jax.nn.relu(reference(x, w))
    return {"mean": jnp.mean(hidden, axis=(1, 2, 3)), "peak": jnp.max(hidden)}


def test_a_forward_pass_one_seed_at_a_time_gives_each_seed_its_outputs():
    """Catches a batching rule that hands a seed another seed's frames or
    kernel, or stacks the outputs in the wrong order (acting, PPO's values)."""
    x, w = frames_and_kernels(3)
    got = jax.vmap(
        lambda x, w: one_seed_at_a_time(two_layers, x, w, min_multiply_adds=0)
    )(x, w)
    jax.tree.map(
        lambda a, b: np.testing.assert_allclose(a, b, **TOLERANCE),
        got,
        jax.vmap(two_layers)(x, w),
    )


def test_a_small_forward_pass_keeps_the_batched_program():
    x, w = frames_and_kernels(2)

    def jaxpr(function):
        return str(jax.make_jaxpr(jax.vmap(function))(x, w))

    assert jaxpr(lambda x, w: one_seed_at_a_time(two_layers, x, w)) == jaxpr(two_layers)


def test_minatar_sized_convolutions_stay_the_lax_convolution_by_default():
    """MinAtar's layer on PPO's minibatch of 256 frames: below the
    threshold, where grouped convolutions were faster (2026-12-02), so the
    program is the lax convolution's, unchanged."""
    x = jnp.zeros((2, 256, 10, 10, 4))
    w = jnp.zeros((2, 3, 3, 4, 16))

    def default(x, w):
        return per_seed_convolution(x, w, (1, 1), "SAME", dimension_numbers=DIMS)

    def lax(x, w):
        return jax.lax.conv_general_dilated(
            x, w, (1, 1), "SAME", dimension_numbers=DIMS
        )

    def jaxprs(convolution):
        forward = jax.vmap(convolution)
        gradient = jax.grad(lambda x, w: jnp.sum(forward(x, w)), argnums=(0, 1))
        return [str(jax.make_jaxpr(f)(x, w)) for f in (forward, gradient)]

    assert jaxprs(default) == jaxprs(lax)

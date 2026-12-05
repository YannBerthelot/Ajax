"""A convolution that stays dense when seeds train together.

Ajax trains seeds together with ``jax.vmap``, each seed with its own
parameters, even a single seed. Batched over a kernel as well as over images,
JAX makes a convolution grouped: one call with the seeds' channels side by
side (``feature_group_count`` = seeds). cuDNN runs those slowly: octax's
network, forward and backward, took 4.4 times as long per frame with 2 to 50
seeds grouped as with one dense convolution per seed (one L40S, 2026-12-02).

From ``MIN_MULTIPLY_ADDS`` per seed and call, a convolution batched over its
kernel here runs one dense convolution per seed, unrolled (a loop would wait
on the host at every seed), with the same values and gradients. Below it,
where one grouped call costs less than many small ones (MinAtar's network),
it is ``jax.lax.conv_general_dilated`` itself.

Per-seed convolutions still hand their outputs back stacked, and the next
layer splits them again: a copy of every activation, forward and backward,
that one seed alone never makes. A computation holding such a convolution is
therefore run one seed at a time as a whole (one_seed_at_a_time): the
gradients (ajax.agents.update_steps.compute_gradients), the actor while it
acts and PPO's values of a rollout.
"""

import functools
import math
from typing import Any, Callable, Optional, Sequence, Union, cast

import jax
import jax.extend.core
import jax.numpy as jnp
from jax.custom_batching import custom_vmap

#: Multiply-adds of one seed's convolution call from which it runs per seed.
#: Measured on an L40S, forward and backward, 10 and 50 seeds (2026-12-02):
#: per seed ran octax's three layers on 512 frames (0.5 to 1.2 G each) 1.0
#: to 5.6 times as fast as grouped, and MinAtar's layer (at most 29 M) 1.6
#: to 7 times as slow. Between them it depends on the layer, the channels
#: above all; the threshold leaves the uncertain middle grouped.
MIN_MULTIPLY_ADDS = 2**27


def per_seed_convolution(
    lhs: jax.Array,
    rhs: jax.Array,
    window_strides: Sequence[int],
    padding: Union[str, Sequence[tuple[int, int]]],
    lhs_dilation: Optional[Sequence[int]] = None,
    rhs_dilation: Optional[Sequence[int]] = None,
    dimension_numbers: Any = None,
    feature_group_count: int = 1,
    precision: Any = None,
    min_multiply_adds: int = MIN_MULTIPLY_ADDS,
) -> jax.Array:
    """``jax.lax.conv_general_dilated``, taking flax's ``nn.Conv`` arguments."""
    if not isinstance(padding, str):
        padding = tuple((low, high) for low, high in padding)
    plain, convolution = _convolution(
        tuple(window_strides),
        padding,
        None if lhs_dilation is None else tuple(lhs_dilation),
        None if rhs_dilation is None else tuple(rhs_dilation),
        dimension_numbers,
        feature_group_count,
        precision,
    )
    if _multiply_adds(lhs, rhs, plain, dimension_numbers) < min_multiply_adds:
        return plain(lhs, rhs)
    return convolution(lhs, rhs)


def one_seed_at_a_time(
    function: Callable, *args: Any, min_multiply_adds: int = MIN_MULTIPLY_ADDS
) -> Any:
    """function(*args). Seeds batched with jax.vmap run it one after another,
    each on its own part of every batched input, when it holds a convolution
    of min_multiply_adds or more (splits_by_seed); otherwise it is batched as
    usual. Unbatched inputs go to every seed whole.

    The one-at-a-time path cannot be differentiated (JAX has no reverse-mode
    rule for a custom batching rule), so it serves a gradient itself or a
    forward pass nothing differentiates.
    """
    traced, shapes = jax.make_jaxpr(function, return_shape=True)(*args)

    def run(consts: list, *leaves: Any) -> list:
        return jax.core.eval_jaxpr(traced.jaxpr, consts, *leaves)

    if splits_by_seed(traced.jaxpr, min_multiply_adds):
        run = _one_member_at_a_time(run)
    leaves = run(traced.consts, *jax.tree.leaves(args))
    return jax.tree.unflatten(jax.tree.structure(shapes), leaves)


def _one_member_at_a_time(function: Callable) -> Callable:
    """function, batched over members (seeds) by running it on each one's
    part of the batched arguments in turn and stacking the results, not by
    batching its operations."""

    @custom_vmap
    def run(*args: Any) -> Any:
        return function(*args)

    @run.def_vmap
    def _(axis_size: int, in_batched: list, *args: Any) -> tuple[Any, Any]:
        def member(index: int) -> tuple:
            return jax.tree.map(
                lambda x, batched: x[index] if batched else x, args, tuple(in_batched)
            )

        outs = [run(*member(index)) for index in range(axis_size)]
        stacked = jax.tree.map(lambda *parts: jnp.stack(parts), *outs)
        return stacked, jax.tree.map(lambda _: True, stacked)

    return run


def splits_by_seed(
    jaxpr: jax.extend.core.Jaxpr, min_multiply_adds: int = MIN_MULTIPLY_ADDS
) -> bool:
    """Whether a computation (one seed's, traced) holds a convolution that
    per_seed_convolution runs one seed at a time when seeds are batched."""
    for equation in jaxpr.eqns:
        if equation.primitive.name == "conv_general_dilated":
            rhs = cast(jax.core.ShapedArray, equation.invars[1].aval).shape
            out_features = rhs[equation.params["dimension_numbers"].rhs_spec[0]]
            out = cast(jax.core.ShapedArray, equation.outvars[0].aval).shape
            if _count(out, rhs, out_features) >= min_multiply_adds:
                return True
        for inner in jax.extend.core.jaxprs_in_params(equation.params):
            if splits_by_seed(inner, min_multiply_adds):
                return True
    return False


def holds_convolution(jaxpr: jax.extend.core.Jaxpr) -> bool:
    """Whether a traced computation runs a convolution of any size."""
    return splits_by_seed(jaxpr, min_multiply_adds=0)


def _multiply_adds(lhs, rhs, plain, dimension_numbers) -> int:
    out = jax.eval_shape(plain, lhs, rhs)
    numbers = jax.lax.conv_dimension_numbers(lhs.shape, rhs.shape, dimension_numbers)
    return _count(out.shape, rhs.shape, rhs.shape[numbers.rhs_spec[0]])


def _count(out: Sequence[int], rhs: Sequence[int], out_features: int) -> int:
    """One call's multiply-adds: each output element reads a kernel's worth
    of inputs (the kernel's size over its output features)."""
    return math.prod(out) * (math.prod(rhs) // out_features)


@functools.lru_cache(maxsize=None)
def _convolution(
    strides, padding, lhs_dilation, rhs_dilation, dimensions, groups, precision
):
    def plain(x, w):
        return jax.lax.conv_general_dilated(
            x,
            w,
            strides,
            padding,
            lhs_dilation,
            rhs_dilation,
            dimensions,
            groups,
            precision=precision,
        )

    def vjp(x, w, g):
        return jax.vjp(plain, x, w)[1](g)

    @custom_vmap
    def forward(x, w):
        return plain(x, w)

    @forward.def_vmap
    def _(axis_size, in_batched, x, w):
        if all(in_batched):  # each seed's own kernel: one dense convolution a seed
            return jnp.stack([forward(x[i], w[i]) for i in range(axis_size)]), True
        axes = tuple(0 if batched else None for batched in in_batched)
        return jax.vmap(plain, in_axes=axes)(x, w), True

    @custom_vmap
    def backward(x, w, g):
        return vjp(x, w, g)

    @backward.def_vmap
    def _(axis_size, in_batched, x, w, g):
        if all(in_batched):
            grads = [backward(x[i], w[i], g[i]) for i in range(axis_size)]
            stacked = tuple(jnp.stack(parts) for parts in zip(*grads, strict=True))
            return stacked, (True, True)
        axes = tuple(0 if batched else None for batched in in_batched)
        return jax.vmap(vjp, in_axes=axes)(x, w, g), (True, True)

    @jax.custom_vjp
    def convolution(x, w):
        return forward(x, w)

    convolution.defvjp(
        lambda x, w: (forward(x, w), (x, w)), lambda saved, g: backward(*saved, g)
    )
    return plain, convolution

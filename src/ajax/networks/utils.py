import ast
import math
import re
from collections.abc import Sequence
from dataclasses import fields as dc_fields
from typing import Any, Callable, Optional, Union, cast

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.linen import initializers as flax_initializers
from flax.linen.initializers import (
    constant,
    orthogonal,
)
from optax import GradientTransformationExtraArgs

from ajax.latent.normalisation import sphere
from ajax.types import ActivationFunction, InitializationFunction

#: The modules of an encoder the actor shares with the critic
#: (NetworkConfig.share_encoder): their parameters are the critic's, outside
#: the members of its ensemble.
SHARED_ENCODER_MODULES = ("encoder", "memory_cell")
#: The critic's value-layer bias (Critic.model), (num, 1) in a MultiCritic:
#: a path suffix for OptimizerConfig.rate_scales.
CRITIC_OUTPUT_BIAS = "model/bias"
#: An ensemble array of s elements keeps its own optimiser moments, outside
#: the one vector, when s times the members a program trains at once
#: reaches this (moments_by_size).
OWN_MOMENTS_FROM = 1 << 18


def shared_by_members(path: Any) -> bool:
    """Whether the parameter at path is one the members of a
    ajax.networks.networks.MultiCritic share
    (MultiCritic.share_encoder): outside their vmapped ensemble, in
    its encoder, memory block or shortcut. Every other parameter is a
    member's."""
    names = [getattr(key, "key", None) for key in path]
    if "ensemble" in names:
        return False
    return any(name in (*SHARED_ENCODER_MODULES, "shortcut") for name in names)


def clip_by_member_norm(max_norm: float) -> optax.GradientTransformation:
    """optax.clip_by_global_norm applied to each member of an ensemble on
    its own: every member leaf's leading axis indexes a member, as a
    ajax.networks.networks.MultiCritic's vmapped parameters do.
    Each member is its own network in the references, clipped alone (ASAC:
    BobMak/asac, darer/Models.py:299-301). An encoder the members
    share is no member's: it is clipped on its own, as one more network."""

    def update_fn(updates: optax.Updates, state: optax.EmptyState, params=None):
        del params
        flat = jax.tree_util.tree_flatten_with_path(updates)[0]
        leaves = [leaf for path, leaf in flat if not shared_by_members(path)]
        if len({leaf.shape[0] for leaf in leaves}) != 1:
            raise ValueError("every leaf's leading axis must index the members")
        norm = jnp.sqrt(
            sum(jnp.sum(jnp.square(g).reshape(g.shape[0], -1), axis=1) for g in leaves)
        )
        shared = [leaf for path, leaf in flat if shared_by_members(path)]
        shared_norm = optax.global_norm(shared)

        def clip(path: Any, g: jax.Array) -> jax.Array:
            if shared_by_members(path):
                n = shared_norm.astype(g.dtype)
            else:
                n = norm.reshape((-1,) + (1,) * (g.ndim - 1)).astype(g.dtype)
            return jnp.where(n < max_norm, g, (g / n) * max_norm)

        return jax.tree_util.tree_map_with_path(clip, updates), state

    return optax.GradientTransformation(lambda _: optax.EmptyState(), update_fn)


def scale_by_tf1_adam(b1: float, b2: float, eps: float) -> optax.GradientTransformation:
    """TensorFlow 1's Adam (tf.compat.v1.train.AdamOptimizer, "epsilon hat"
    in its docstring): eps joins sqrt(v) before the bias correction, which
    scales the step instead, lr * sqrt(1 - b2^t) / (1 - b1^t) * m / (sqrt(v)
    + eps). optax's (and torch's) adds eps to the corrected sqrt(v_hat); in
    those terms TF 1's eps is eps / sqrt(1 - b2^t), 32 times larger at the
    first step, about eps after a few thousand. The moments and the state
    are optax's Adam's."""
    adam = optax.scale_by_adam(b1=b1, b2=b2, eps=eps)

    def update(
        updates: optax.Updates, state: optax.OptState, params: Any = None
    ) -> tuple[optax.Updates, optax.OptState]:
        # optax's moments and count; its own step, unused, is left to XLA.
        _, state = adam.update(updates, state, params)
        adam_state = cast(optax.ScaleByAdamState, state)
        t = adam_state.count.astype(jnp.result_type(float))
        step = jnp.sqrt(1 - b2**t) / (1 - b1**t)
        return jax.tree.map(
            lambda m, v: step * m / (jnp.sqrt(v) + eps), adam_state.mu, adam_state.nu
        ), state

    return optax.GradientTransformation(adam.init, update)


def learning_rate_scale(
    learning_rate: Union[float, jax.Array, Callable[[int], float]],
) -> optax.GradientTransformation:
    """optax.scale_by_learning_rate, but a rate given as an array is kept in
    the optimiser's state, as data (optax.inject_hyperparams).

    A sweep member's rates are arrays, traced (ActorCritic.member). optax
    closes over a rate, and the train state keeps its optimiser as static
    data, so the state a sweep returns would hold a value of the finished
    trace and could not step again (a resumed sweep). A number or a schedule
    is scaled as before, its state unchanged."""
    if isinstance(learning_rate, jax.Array):
        return optax.inject_hyperparams(optax.scale_by_learning_rate)(
            learning_rate=learning_rate
        )
    return optax.scale_by_learning_rate(learning_rate)


def get_adam_tx(
    learning_rate: Union[float, Callable[[int], float]] = 1e-3,
    max_grad_norm: Optional[float] = None,
    eps: float = 1e-5,
    beta_1: float = 0.9,
    beta_2: float = 0.999,
    weight_decay: float = 0.0,
    per_member: bool = False,
    optimizer: str = "adam",
    vector_learning_rate: Optional[float] = None,
    rate_scales: Sequence[tuple[str, float]] = (),
    members: int = 1,
    ensemble: bool = False,
) -> GradientTransformationExtraArgs:
    """Return the optimizer that the optimizer argument names, Adam by default, clipping
    the gradients' global norm to max_grad_norm when one is given; with
    per_member, each ensemble member's norm on its own
    (clip_by_member_norm).

    Unclipped unless max_grad_norm is given; each agent's default is in
    its page under docs/algorithms/, named after the agent.

    Args:
        weight_decay: Decoupled weight decay, multiplied by the learning
            rate (OptimizerConfig.weight_decay), between the update rule
            and the learning rate as optax.adamw places it; 0 leaves
            it out, so "adam" is optax.adam.
        optimizer: The update rule (OptimizerConfig.optimizer):
            "adam", "tf1_adam" (scale_by_tf1_adam),
            "radam" or "centered_rmsprop".
        vector_learning_rate: A fixed rate for the parameters of fewer than
            two dimensions (OptimizerConfig.vector_learning_rate); None steps
            them at learning_rate.
        rate_scales: (path suffix, scale) pairs multiplying the rate of the
            parameters at those paths (scale_by_path).
        members: The members (seeds times sweep configurations) the
            program trains at once, on one device; with two or more, an
            ensemble's large arrays keep their own moments
            (moments_by_size).
        ensemble: The parameters are an ensemble's, as per_member's are:
            each array's leading axis indexes the members, but a shared
            encoder's (shared_by_members). The ensemble's gradients are
            clipped together, as one network's.

    The state holds each of the rule's moments as one vector over every
    parameter (optax.flatten), but for moments_by_size's arrays; a
    checkpoint saved in another of these layouts restores into it
    (ajax.checkpoint.restore_into).
    """
    if weight_decay < 0:
        raise ValueError(f"weight_decay must be non-negative, got {weight_decay}")
    rules = {
        "adam": lambda: kept(optax.scale_by_adam, b1=beta_1, b2=beta_2, eps=eps),
        "tf1_adam": lambda: kept(scale_by_tf1_adam, b1=beta_1, b2=beta_2, eps=eps),
        "radam": lambda: kept(optax.scale_by_radam, b1=beta_1, b2=beta_2, eps=eps),
        "centered_rmsprop": lambda: kept(optax.scale_by_stddev, decay=beta_2, eps=eps),
    }
    if optimizer not in rules:
        raise ValueError(f"optimizer must be one of {sorted(rules)}, got {optimizer!r}")
    decay = [optax.add_decayed_weights(weight_decay)] if weight_decay > 0 else []
    if vector_learning_rate is None:
        scale = learning_rate_scale(learning_rate)
    else:
        scale = scale_by_learning_rate_per_rank(learning_rate, vector_learning_rate)
    # The rule acts on each coordinate alone, so it runs on the gradients
    # raveled into one vector: the same numbers in a few GPU kernels instead
    # of a few per array. The decay and the rate stay on the arrays, where
    # they join each array's update of its parameters; a rate may depend on
    # the array's rank.
    # Only when given: the state keeps its layout, as checkpoints saved it.
    by_path = [scale_by_path(rate_scales)] if rate_scales else []
    if (per_member or ensemble) and members >= 2:
        moments = moments_by_size(rules[optimizer], members)
    else:
        moments = optax.flatten(rules[optimizer]())
    tx = optax.chain(moments, *decay, scale, *by_path)
    if max_grad_norm is not None:
        # On the arrays: the member clip needs them, and the global norm
        # keeps its order of summation.
        clip = clip_by_member_norm if per_member else optax.clip_by_global_norm
        return optax.chain(kept(clip, max_norm=max_grad_norm), tx)
    return tx


def moments_by_size(
    rule: Callable[[], optax.GradientTransformation], members: int
) -> optax.GradientTransformation:
    """rule on an ensemble's parameters raveled into one vector
    (optax.flatten), but for each member array (its leading axis the
    ensemble's, of two or more) whose elements times members reach
    OWN_MOMENTS_FROM: rule on that array alone. Without such an array, the
    one vector's state; with only such arrays, rule's own.

    On a GPU the one vector costs a concatenate whose output the update
    reads again; an array alone is stepped in place. With one member, or a
    member axis of size one, XLA lays the weight gradients out transposed and
    an array alone costs copies instead (L40S, 2026-12-28: per-array moments
    +18% to +60% slower at one member; the rule, measured on five ensembles
    it was not found on, -7.2% median from two members, worst +4.0%;
    ajax-scratch 2026-12-28-pallas-profile, test T10)."""

    def labels(params: optax.Params) -> Any:
        def label(path: Any, leaf: Any) -> str:
            ensemble = np.ndim(leaf) >= 1 and np.shape(leaf)[0] >= 2
            large = np.size(leaf) * members >= OWN_MOMENTS_FROM
            own = ensemble and large and not shared_by_members(path)
            return "per_array" if own else "joined"

        return jax.tree_util.tree_map_with_path(label, params)

    def layout(params: optax.Params) -> optax.GradientTransformation:
        kinds = set(jax.tree.leaves(labels(params)))
        if kinds == {"joined"}:
            return optax.flatten(rule())
        if kinds == {"per_array"}:  # optax.flatten of no array fails
            return rule()
        return optax.multi_transform(
            {"joined": optax.flatten(rule()), "per_array": rule()}, labels
        )

    def init_fn(params: optax.Params) -> optax.OptState:
        return layout(params).init(params)

    def update_fn(updates: optax.Updates, state: optax.OptState, params=None):
        return layout(updates).update(updates, state, params)

    return optax.GradientTransformation(init_fn, update_fn)


def tx_from_config(config: Any, **extra: Any) -> GradientTransformationExtraArgs:
    """get_adam_tx with an OptimizerConfig's fields as they are, and extra
    (to_state_dict would drop rate_scales, a static field)."""
    fields = {field.name: getattr(config, field.name) for field in dc_fields(config)}
    return get_adam_tx(**fields, **extra)


def scale_by_path(
    rate_scales: Sequence[tuple[str, float]],
) -> optax.GradientTransformation:
    """Each parameter's update times the scales whose suffix ends its path,
    whole names joined by "/" ("model/bias" is not "submodel/bias"); 0
    freezes it, decay included. A suffix no parameter has is refused when
    the state is made: a misspelt one would change nothing."""
    pairs = [(tuple(suffix.split("/")), float(scale)) for suffix, scale in rate_scales]
    if any(scale < 0 for _, scale in pairs):
        raise ValueError(f"rate scales must be non-negative, got {rate_scales}")

    def matches(path: Any, suffix: tuple[str, ...]) -> bool:
        names = tuple(str(getattr(key, "key", key)) for key in path)
        return names[-len(suffix) :] == suffix

    def init_fn(params: optax.Params) -> optax.EmptyState:
        paths = [path for path, _ in jax.tree_util.tree_leaves_with_path(params)]
        for suffix, _ in pairs:
            if not any(matches(path, suffix) for path in paths):
                raise ValueError(f"no parameter's path ends with {'/'.join(suffix)!r}")
        return optax.EmptyState()

    def scale(path: Any, update: jax.Array) -> jax.Array:
        factor = math.prod(scale for suffix, scale in pairs if matches(path, suffix))
        return update if factor == 1 else jnp.asarray(factor, update.dtype) * update

    def update_fn(updates: optax.Updates, state: optax.EmptyState, params=None):
        del params
        return jax.tree_util.tree_map_with_path(scale, updates), state

    return optax.GradientTransformation(init_fn, update_fn)


def kept(transform: Callable, **hyperparameters: Any) -> optax.GradientTransformation:
    """transform called with the hyperparameters keyword arguments, a sweep
    member's numbers among them (arrays) kept in its state, as data
    (optax.inject_hyperparams): optax closes over a number, and a state
    closing over the trace that built it could not step again
    (learning_rate_scale's reason). The others stay constants of the
    program, as a separate run's are."""
    constants = tuple(
        name
        for name, value in hyperparameters.items()
        if not isinstance(value, jax.Array)
    )
    if len(constants) == len(hyperparameters):
        return transform(**hyperparameters)
    return optax.inject_hyperparams(transform, static_args=constants)(**hyperparameters)


def map_optimizer_moments(
    opt_state: optax.OptState, params: optax.Params, edit: Callable[[Any], Any]
) -> optax.OptState:
    """The optimiser state with edit applied to each of its moments (Adam's
    mu and nu, RMSProp's averages), edit taking and returning a tree shaped
    as params: a per-unit change, such as resetting a recycled neuron's
    moments, then needs no knowledge of how the state lays them out.

    get_adam_tx holds each moment as one vector over every parameter, in
    the order optax.flatten ravels them (jax's leaf order, each array in C
    order), or in moments_by_size's two groups (one vector over some
    arrays, the others alone); another optimiser may hold a tree shaped as
    params. All are found. The state and params are one seed's (vmap over
    several).
    """
    leaves = jax.tree.leaves(params)
    structure: Any = jax.tree.structure(params)
    sizes = [np.size(leaf) for leaf in leaves]

    def is_masked(node: Any) -> bool:
        return isinstance(node, optax.MaskedNode)

    def is_joined(node: Any) -> bool:
        return isinstance(node, jax.Array) and node.shape == (sum(sizes),)

    def is_shaped_as_params(node: Any) -> bool:
        return bool(structure == jax.tree.structure(node))

    def is_grouped(node: Any) -> bool:  # moments_by_size's groups
        groups = getattr(node, "inner_states", None)
        return isinstance(groups, dict) and groups.keys() == {"joined", "per_array"}

    def is_own_moment(node: Any) -> bool:  # params-shaped, the joined arrays masked
        return not isinstance(node, jax.Array) and bool(
            structure == jax.tree.structure(node, is_leaf=is_masked)
        )

    def edited_moment(arrays: list, vector: Any) -> tuple[list, Any]:
        # The arrays, those masked taken from vector, edited as one tree.
        joined = [i for i, array in enumerate(arrays) if is_masked(array)]
        pieces = jnp.split(vector, np.cumsum([sizes[i] for i in joined])[:-1])
        full = list(arrays)
        for i, piece in zip(joined, pieces, strict=True):
            full[i] = piece.reshape(np.shape(leaves[i]))
        moment = jax.tree.leaves(edit(jax.tree.unflatten(structure, full)))
        own = [optax.MaskedNode() if i in joined else m for i, m in enumerate(moment)]
        return own, jnp.concatenate([jnp.ravel(moment[i]) for i in joined])

    def edited_groups(node: Any) -> Any:
        own_group, joined_group = (
            node.inner_states[k] for k in ("per_array", "joined")
        )
        own, treedef = jax.tree.flatten(own_group.inner_state, is_leaf=is_own_moment)
        own_def: Any = treedef  # PyTreeDef's flatten_up_to, untyped in jax
        joined = own_def.flatten_up_to(joined_group.inner_state)
        for position, part in enumerate(own):
            if is_own_moment(part):
                arrays, moment_def = jax.tree.flatten(part, is_leaf=is_masked)
                arrays, joined[position] = edited_moment(arrays, joined[position])
                own[position] = jax.tree.unflatten(moment_def, arrays)
        return node._replace(
            inner_states={
                "per_array": own_group._replace(inner_state=own_def.unflatten(own)),
                "joined": joined_group._replace(inner_state=own_def.unflatten(joined)),
            }
        )

    def edited(node: Any) -> Any:
        if is_grouped(node):
            return edited_groups(node)
        if is_shaped_as_params(node):
            return edit(node)
        if not is_joined(node):
            return node
        masked = [optax.MaskedNode()] * len(leaves)
        return edited_moment(masked, node)[1]

    def is_moment(node: Any) -> bool:
        return is_grouped(node) or is_joined(node) or is_shaped_as_params(node)

    return jax.tree.map(edited, opt_state, is_leaf=is_moment)


def scale_by_learning_rate_per_rank(
    learning_rate: Union[float, Callable[[int], float]], vector_learning_rate: float
) -> optax.GradientTransformation:
    """optax.scale_by_learning_rate for the parameters of two or more
    dimensions; those of fewer (biases, norm scales, scalar gains) take
    vector_learning_rate, never scheduled. Its state is scale_by_schedule's
    step count, so the optimiser's state keeps the layout of a scheduled
    rate's, as a checkpoint saved it."""

    def update_fn(
        updates: optax.Updates, state: optax.ScaleByScheduleState, params=None
    ):
        del params
        rate = learning_rate(state.count) if callable(learning_rate) else learning_rate

        def scale(update: jax.Array) -> jax.Array:
            step = rate if update.ndim >= 2 else vector_learning_rate
            return jnp.asarray(-step, update.dtype) * update

        count = optax.safe_increment(state.count)
        return jax.tree.map(scale, updates), optax.ScaleByScheduleState(count=count)

    def init_fn(params: optax.Params) -> optax.ScaleByScheduleState:
        del params
        return optax.ScaleByScheduleState(count=jnp.zeros([], jnp.int32))

    return optax.GradientTransformation(init_fn, update_fn)


_ACTIVATIONS: dict[str, ActivationFunction] = {
    "relu": nn.relu,
    "tanh": nn.tanh,
    "leaky_relu": nn.leaky_relu,
    "swish": nn.swish,
    "silu": nn.silu,
    "mish": jax.nn.mish,
}


def parse_activation(activation: Union[str, ActivationFunction]) -> ActivationFunction:
    """Parse an activation name, or pass an activation callable through.

    "silu" is x * sigmoid(x) (DreamerV3's activation, Table 4 of
    arXiv:2301.04104v2). "mish" is x * tanh(softplus(x)) (TD-MPC2's
    activation, Sec. 3.1 of arXiv:2310.16828v2; torch nn.Mish).
    """
    if callable(activation):
        return activation
    if isinstance(activation, str) and activation in _ACTIVATIONS:
        return _ACTIVATIONS[activation]
    raise ValueError(
        f"Unrecognized activation {activation!r}; the names are {sorted(_ACTIVATIONS)}"
    )


def parse_function_string(s, context=None):
    """Split "name" / "name(expr)" into (name, value of expr).

    A string that does not start with an identifier (a letter or an underscore),
    such as "0.5" or "-1.0", is evaluated as a whole and returned
    as (None, value). One that does but is neither form, such as
    "orthogonal(2.0" or "np.sqrt(2)", raises ValueError
    rather than being read as a bare name.
    """
    if context is None:
        context = {"np": np, "math": math, "jnp": jnp}

    s = s.strip()
    match = re.fullmatch(r"([A-Za-z_]\w*)(?:\((.*)\))?", s)
    if match is None and re.match(r"[A-Za-z_]", s):
        raise ValueError(f"Malformed initializer: {s!r}")
    if match:
        name, expr = match.groups()
        if expr:
            try:
                value = eval(expr, {"__builtins__": {}}, context)
            except Exception as e:
                raise ValueError(f"Error evaluating expression '{expr}': {e}") from e
            return name, value
        else:
            return name, None
    else:
        try:
            value = eval(s, {"__builtins__": {}}, context)
            return None, value
        except Exception as e:
            raise ValueError(f"Invalid input: {s}") from e


def trunc_normal_fan_in(scale: float = 1.0) -> InitializationFunction:
    """Fan-in truncated normal: DreamerV3's weight initializer.

    DreamerV3 (arXiv:2301.04104v2; danijar/dreamerv3,
    dreamerv3/nets.py:842-848, :870, fans :873-884; dreamerv3_spec
    1.5) initialises every Linear, BlockLinear and Conv kernel as::

        W = scale * 1.1368 * sqrt(1 / fan_in) * TruncatedNormal(-2, 2)

    with a unit-sigma normal truncated at +-2 and scale the layer's
    outscale. This is variance_scaling(scale^2, "fan_in",
    "truncated_normal"): flax divides by the exact standard deviation of
    the truncated unit normal, 0.87962566, where DreamerV3 multiplies by the
    rounded 1.1368. Drawn with the same key the two kernels differ by the
    constant factor 1.13684723 / 1.1368, a residual relative difference of
    4.16e-5 (tested; deviation D23 in docs/world_models/deviations.md).
    Both give Std[W] = scale / sqrt(fan_in), and flax's
    fan-in matches the reference for every kernel rank >= 2:
    shape[-2] * prod(shape[:-2]), so a BlockLinear kernel
    (g, I/g, U/g) gets the full input width I.

    scale = 0 gives an all-zero kernel (DreamerV3's reward and value
    heads).
    """
    if scale < 0:
        raise ValueError(f"trunc_normal_fan_in scale must be >= 0, got {scale}")
    return flax_initializers.variance_scaling(scale**2, "fan_in", "truncated_normal")


def uniform_init(bound: float) -> InitializationFunction:
    """Uniform in +-bound (flax's uniform(scale) draws in [0,
    scale)), named "symmetric_uniform" below: rlkit's last layers,
    uniform_(-init_w, init_w) on the weight and the bias
    (pomdp-baselines, torchkit/networks.py:66-68)."""

    def _init(key: jax.Array, shape: tuple, dtype: jnp.dtype) -> jax.Array:
        return jax.random.uniform(
            key,
            shape=shape,
            minval=-bound,
            maxval=bound,
            dtype=dtype,
        )

    return _init


# Initializers selectable by name besides the factories of
# flax.linen.initializers. Each value is a factory: called with no
# argument for "name", with the parsed number for "name(number)".
_AJAX_INITIALIZERS: dict[str, Callable[..., InitializationFunction]] = {
    # flax's zeros is an initializer, not a factory (zeros_init is).
    "zeros": lambda: flax_initializers.zeros,
    "trunc_normal_fan_in": trunc_normal_fan_in,
    "symmetric_uniform": uniform_init,
}


def get_initializer(name: str) -> Callable[..., InitializationFunction]:
    """Factory for the initializer that the name argument names.

    Looks in Ajax's own registry first, then in flax.linen.initializers.
    """
    if name in _AJAX_INITIALIZERS:
        return _AJAX_INITIALIZERS[name]
    try:
        return getattr(flax_initializers, name)
    except AttributeError as e:
        raise ValueError(
            f"Initializer '{name}' not found in Ajax's registry"
            f" ({sorted(_AJAX_INITIALIZERS)}) or in flax.linen.initializers"
        ) from e


def parse_initialization(
    initialization: Optional[Union[str, InitializationFunction]],
    default: Optional[InitializationFunction] = None,
) -> InitializationFunction:
    """Parse an initializer string such as "orthogonal(1.0)", or pass a
    callable initializer through; None gives the default argument.

    "name" calls the factory of that name (see get_initializer)
    with no argument and "name(expr)" with the value of expr. A
    string that does not start with a name, such as "0.5" or
    "-1.0", gives a constant initializer.
    """
    if initialization is None:
        if default is None:
            raise ValueError("No initializer given, and no default for it.")
        return default
    if callable(initialization):
        return initialization
    initialization_name, number = parse_function_string(initialization)
    if number is not None and initialization_name is None:
        return constant(float(number))
    init_fn = get_initializer(initialization_name)
    return init_fn() if number is None else init_fn(number)


class Activation(nn.Module):
    """An activation function as a layer with no parameters. A plain function
    in an nn.Sequential is invisible to flax's capture_intermediates,
    which would then see each layer before its nonlinearity only."""

    function: ActivationFunction

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.function(x)


def parse_layer(
    layer: Union[str, ActivationFunction],
    kernel_init: Optional[Union[str, InitializationFunction]] = None,
    bias_init: Optional[Union[str, InitializationFunction]] = None,
    dtype: Optional[Any] = None,
    default_kernel_init: Optional[InitializationFunction] = None,
) -> Union[nn.Module, ActivationFunction]:
    """Parse one architecture token: a width such as "256" gives a Dense
    layer (dense, kernel default_kernel_init for None, itself
    orthogonal(1.0) for None),
    "layernorm" a new LayerNorm with its own scale and bias
    (layer_norm_from_token: "layernorm(1e-5, two_pass=True)" is
    torch's), "sphere" the projection of each feature vector on the
    sphere of radius sqrt(width) (ajax.latent.normalisation.sphere),
    any other name or a callable an Activation
    (parse_activation).

    ("256", "layernorm", "relu") per hidden layer is RLPD's critic MLP
    (Ball et al., ICML 2023; ikostrikov/rlpd, rlpd/networks/mlp.py).
    "batchrenorm" gives a BatchRenorm, whose running statistics
    only an agent training them in its losses may have (CrossQ).
    """
    if str(layer).isnumeric():
        return dense(
            int(cast("str", layer)),
            kernel_init,
            bias_init,
            default_kernel_init or orthogonal(1.0),
            dtype=dtype,
        )
    if isinstance(layer, str) and layer.split("(")[0].strip() == "layernorm":
        return layer_norm_from_token(layer, dtype)
    if layer == "sphere":
        return Activation(sphere)
    if layer == "batchrenorm":
        return BatchRenorm()
    try:
        return Activation(parse_activation(activation=layer))
    except ValueError as e:
        raise ValueError(
            f"Unrecognized layer {layer!r}: a width such as '256', 'layernorm',"
            f" 'sphere', 'batchrenorm' or an activation, {sorted(_ACTIVATIONS)}"
        ) from e


def layer_norm_from_token(token: str, dtype: Optional[Any] = None) -> nn.LayerNorm:
    """The LayerNorm an architecture token names, with its own scale and bias.

    "layernorm" is flax's (epsilon 1e-6, the one-pass variance E[x^2] -
    E[x]^2). "layernorm(eps)" changes the epsilon alone and
    "layernorm(eps, two_pass=True)" also computes the variance in two
    passes, E[(x - E[x])^2], as torch's LayerNorm does, which keeps it
    exact on inputs whose mean is large next to their spread;
    "layernorm(1e-5, two_pass=True)" is torch's default LayerNorm.
    Raises ValueError on any other argument.
    """
    if token.strip() == "layernorm":
        return nn.LayerNorm(dtype=dtype)
    try:
        call = ast.parse(token.strip(), mode="eval").body
        if not isinstance(call, ast.Call) or len(call.args) > 1:
            raise ValueError
        arguments = {k.arg: ast.literal_eval(k.value) for k in call.keywords}
        if call.args:
            arguments["epsilon"] = ast.literal_eval(call.args[0])
    except (SyntaxError, ValueError) as e:
        raise ValueError(
            f"Malformed layer {token!r}: write 'layernorm', 'layernorm(eps)' or"
            " 'layernorm(eps, two_pass=True)'"
        ) from e
    unknown = set(arguments).difference({"epsilon", "two_pass"})
    if unknown or not isinstance(arguments.get("two_pass", False), bool):
        raise ValueError(
            f"Malformed layer {token!r}: a LayerNorm takes an epsilon and"
            " two_pass=True or False"
        )
    return nn.LayerNorm(
        epsilon=float(arguments.get("epsilon", 1e-6)),
        use_fast_variance=not arguments.get("two_pass", False),
        dtype=dtype,
    )


class BatchRenorm(nn.Module):
    """Batch Renormalization (Ioffe, NeurIPS 2017) as CrossQ's authors run it
    (adityab/CrossQ, sbx/sac/policies.py:37-186): batch norm
    for its first warmup_steps training passes, then the batch's
    statistics corrected towards the running ones by r and d,
    clipped to r_max and d_max and held constant.

    It trains, normalising by the batch and updating its running statistics,
    exactly when its batch_stats collection is mutable (apply(...,
    mutable=["batch_stats"]), as the authors pass train=True exactly
    then); otherwise it normalises by the running statistics. An init traces
    the training branch without updating them.
    """

    momentum: float = 0.99
    epsilon: float = 1e-3
    warmup_steps: int = 100_000
    r_max: float = 3.0
    d_max: float = 5.0

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        features = x.shape[-1:]
        ra_mean = self.variable("batch_stats", "mean", jnp.zeros, features)
        ra_var = self.variable("batch_stats", "var", jnp.ones, features)
        steps = self.variable("batch_stats", "steps", jnp.zeros, (), jnp.int32)
        scale = self.param("scale", nn.initializers.ones, features)
        bias = self.param("bias", nn.initializers.zeros, features)
        if not self.is_mutable_collection("batch_stats"):
            mean, var = ra_mean.value, ra_var.value
        else:
            # flax's _compute_stats with its fast variance, as the authors'.
            axes = tuple(range(x.ndim - 1))
            mean = x.mean(axes)
            var = jnp.maximum(0.0, (x * x).mean(axes) - mean * mean)
            if not self.is_initializing():
                ra_std = jnp.sqrt(ra_var.value + self.epsilon)
                r = jax.lax.stop_gradient(jnp.sqrt(var + self.epsilon) / ra_std)
                r = jnp.clip(r, 1 / self.r_max, self.r_max)
                d = jax.lax.stop_gradient((mean - ra_mean.value) / ra_std)
                d = jnp.clip(d, -self.d_max, self.d_max)
                m = self.momentum
                ra_mean.value = m * ra_mean.value + (1 - m) * mean
                ra_var.value = m * ra_var.value + (1 - m) * var
                warm = steps.value >= self.warmup_steps
                steps.value += 1
                mean, var = (
                    jnp.where(warm, mean - d * jnp.sqrt(var) / r, mean),
                    jnp.where(warm, var / r**2, var),
                )
        # flax's _normalize: (x - mean) * (rsqrt(var + eps) * scale) + bias.
        return (x - mean) * (jax.lax.rsqrt(var + self.epsilon) * scale) + bias


def dense(
    features: int,
    kernel_init: Optional[Union[str, InitializationFunction]],
    bias_init: Optional[Union[str, InitializationFunction]],
    default_kernel_init: InitializationFunction,
    name: Optional[str] = None,
    dtype: Optional[Any] = None,
) -> nn.Module:
    """A Dense layer with kernel_init (default_kernel_init for None)
    and bias_init (zeros for None), as parse_initialization
    reads them; kernel_init="torch_linear" builds a
    TorchLinear, which draws its bias too, and
    kernel_init="rlkit_fanin" rlkit's hidden layer (RLKIT_FANIN),
    which sets its bias too. dtype: the compute dtype (None: float32);
    the parameters stay float32 (ajax.precision)."""
    if kernel_init in (TORCH_LINEAR, RLKIT_FANIN):
        if bias_init is not None:
            sets = "draws" if kernel_init == TORCH_LINEAR else "sets"
            raise ValueError(
                f"{kernel_init!r} {sets} the biases too; got bias_init={bias_init!r}"
            )
        if kernel_init == RLKIT_FANIN:
            return nn.Dense(
                features,
                kernel_init=uniform_init(1.0 / math.sqrt(features)),
                bias_init=constant(0.1),
                name=name,
                dtype=dtype,
            )
        return TorchLinear(features, name=name, dtype=dtype)
    return nn.Dense(
        features,
        kernel_init=parse_initialization(kernel_init, default=default_kernel_init),
        bias_init=parse_initialization(bias_init, default=constant(0)),
        name=name,
        dtype=dtype,
    )


#: torch's LayerNorm (epsilon 1e-5, two-pass variance) as an architecture
#: layer: the forward-backward agents' and TD-JEPA's reference networks'.
TORCH_LAYER_NORM = "layernorm(1e-5, two_pass=True)"


def output_width(architecture: tuple[str, ...]) -> int:
    """The width of an architecture's last Dense layer."""
    return int(
        next(str(layer) for layer in reversed(architecture) if str(layer).isnumeric())
    )


def parse_architecture(
    architecture: Sequence[Union[str, ActivationFunction]],
    kernel_init: Optional[Union[str, InitializationFunction]] = None,
    bias_init: Optional[Union[str, InitializationFunction]] = None,
    dtype: Optional[Any] = None,
    default_kernel_init: Optional[InitializationFunction] = None,
) -> Sequence[Union[nn.Module, ActivationFunction]]:
    """Parse a list of string/module architecture into a list of jax modules,
    computing in dtype (None: float32; parse_layer)."""
    return [
        parse_layer(layer, kernel_init, bias_init, dtype, default_kernel_init)
        for layer in architecture
    ]


#: The kernel-initializer name that builds TorchLinear layers.
TORCH_LINEAR = "torch_linear"
#: The kernel-initializer name for rlkit's hidden layers, which Ni et al.'s
#: recurrent agents keep (pomdp-baselines, torchkit/networks.py:53-
#: 57): fanin_init reads size[0] of torch's (out, in) weight, so the
#: kernel is uniform in +-1 / sqrt(fan_out), and every bias is 0.1
#: (torchkit/pytorch_utils.py:39-48, b_init_value=0.1).
RLKIT_FANIN = "rlkit_fanin"


class TorchLinear(nn.Module):
    """A dense layer that starts as torch's nn.Linear does: its kernel
    and its bias each uniform in ±1 / sqrt(fan_in).

    torch 1.5.1 (torch/nn/modules/linear.py:79-84, at its v1.5.1
    tag) draws the weight with kaiming_uniform_(a=sqrt(5)), whose bound
    sqrt(3) * sqrt(2 / (1 + a^2)) / sqrt(fan_in) is 1 / sqrt(fan_in)
    (torch/nn/init.py:61-69, :322-327), and the bias with the same
    bound. A layer, not an initializer: a flax bias initializer never sees
    the fan-in. Its parameters are a Dense layer's, at the same path.
    """

    features: int
    dtype: Optional[Any] = None

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        bound = 1.0 / math.sqrt(x.shape[-1])
        init = uniform_init(bound)
        dense = nn.Dense(
            self.features, kernel_init=init, bias_init=init, dtype=self.dtype
        )
        nn.share_scope(self, dense)
        return dense(x)

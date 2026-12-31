from functools import partial
from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax.linen.initializers import orthogonal, variance_scaling
from flax.serialization import to_state_dict
from jax.flatten_util import ravel_pytree

from ajax.networks.networks import MultiCritic
from ajax.networks.utils import (
    CRITIC_OUTPUT_BIAS,
    clip_by_member_norm,
    dense,
    get_adam_tx,
    get_initializer,
    map_optimizer_moments,
    parse_activation,
    parse_function_string,
    parse_initialization,
    parse_layer,
    scale_by_learning_rate_per_rank,
    trunc_normal_fan_in,
    tx_from_config,
)
from ajax.state import OptimizerConfig


def _one_step(tx, params, grads):
    state = tx.init(params)
    updates, _ = tx.update(grads, state, params)
    return jax.tree.map(lambda p, u: p + u, params, updates)


def test_zero_weight_decay_is_plain_adam():
    params = {"w": jnp.ones(3)}
    grads = {"w": jnp.zeros(3)}
    new = _one_step(get_adam_tx(1e-2), params, grads)
    assert jnp.allclose(new["w"], 1.0)  # zero grad, no decay -> unchanged


def test_positive_weight_decay_shrinks_params_with_zero_grad():
    params = {"w": jnp.ones(3)}
    grads = {"w": jnp.zeros(3)}
    new = _one_step(get_adam_tx(1e-2, weight_decay=0.1), params, grads)
    assert jnp.allclose(new["w"], 1.0 - 1e-2 * 0.1)


def test_weight_decay_composes_with_clipping_and_rejects_negative():
    tx = get_adam_tx(1e-2, max_grad_norm=0.5, weight_decay=0.1)
    params = {"w": jnp.ones(3)}
    new = _one_step(tx, params, {"w": jnp.full(3, 100.0)})
    assert jnp.all(new["w"] < 1.0) and jnp.all(jnp.isfinite(new["w"]))
    with pytest.raises(ValueError, match="non-negative"):
        get_adam_tx(1e-2, weight_decay=-1.0)


def test_optimizer_config_round_trips_into_get_adam_tx():
    cfg = OptimizerConfig(learning_rate=1e-3, weight_decay=0.05)
    tx = get_adam_tx(**to_state_dict(cfg))
    new = _one_step(tx, {"w": jnp.ones(2)}, {"w": jnp.zeros(2)})
    assert jnp.allclose(new["w"], 1.0 - 1e-3 * 0.05)


def test_get_adam_tx_clips_iff_given_a_norm():
    """Adam's first step is ``lr * g / (|g| + eps)``: clipping a 1e-4 gradient
    to norm 1e-6 shrinks it from 1e-4 / (1e-4 + eps) to 1e-6 / (1e-6 + eps)
    (eps 1e-5)."""
    params, grads = {"w": jnp.zeros(1)}, {"w": jnp.full(1, 1e-4)}
    plain = _one_step(get_adam_tx(1.0), params, grads)["w"]
    clipped = _one_step(get_adam_tx(1.0, max_grad_norm=1e-6), params, grads)["w"]
    np.testing.assert_allclose(plain, -1e-4 / (1e-4 + 1e-5), rtol=1e-4)
    np.testing.assert_allclose(clipped, -1e-6 / (1e-6 + 1e-5), rtol=1e-4)


def test_a_vector_rate_steps_the_vectors_and_keeps_a_scheduled_state_layout():
    """A checkpoint of a scheduled optimiser restores into one with a vector
    rate: the same state tree."""
    params = {"w": jnp.zeros((2, 2)), "b": jnp.zeros(2)}
    grads = jax.tree.map(jnp.ones_like, params)
    new = _one_step(get_adam_tx(1.0, eps=1e-8, vector_learning_rate=0.5), params, grads)
    np.testing.assert_allclose(new["w"], -1.0, rtol=1e-4)
    np.testing.assert_allclose(new["b"], -0.5, rtol=1e-4)
    schedule = optax.linear_schedule(1.0, 0.0, 4)
    split = get_adam_tx(schedule, vector_learning_rate=0.5).init(params)
    plain = get_adam_tx(schedule).init(params)
    assert jax.tree.structure(split) == jax.tree.structure(plain)


def test_a_rank_scales_each_update_by_minus_its_rate():
    """Matrices step at the learning rate, vectors at the vector rate: an
    update u becomes -rate * u, so u = 2 at rate 1 gives -2 and u = 4 at rate
    0.5 gives -2 (a division would give -0.5 and -0.125)."""
    updates = {"w": jnp.full((2, 2), 2.0), "b": jnp.full(2, 4.0)}
    tx = scale_by_learning_rate_per_rank(1.0, vector_learning_rate=0.5)
    scaled, _ = tx.update(updates, tx.init(updates))
    np.testing.assert_allclose(scaled["w"], -2.0)
    np.testing.assert_allclose(scaled["b"], -2.0)


def test_a_zero_rate_scale_freezes_the_ensembles_output_bias_alone():
    """Bugs: a suffix matched on "bias" alone (every hidden bias frozen too)
    or by rank (vector_learning_rate's rule misses the (num, 1) output
    bias), or the config's rate_scales lost before the optimiser. Adam's
    first step is -lr * g / (|g| + eps): -1 at lr 1, g 1, eps 1e-8."""
    critic = MultiCritic(input_architecture=("4", "relu"), num=2)
    params = critic.init(jax.random.PRNGKey(0), jnp.zeros((1, 3)))
    frozen = ((CRITIC_OUTPUT_BIAS, 0.0),)
    config = OptimizerConfig(learning_rate=1.0, eps=1e-8, rate_scales=frozen)
    grads = jax.tree.map(jnp.ones_like, params)
    new = _one_step(tx_from_config(config, per_member=True), params, grads)
    flat = jax.tree_util.tree_leaves_with_path(new)
    steps = {
        jax.tree_util.keystr(path): leaf - old
        for (path, leaf), old in zip(flat, jax.tree.leaves(params), strict=True)
    }
    bias_step = steps.pop("['params']['ensemble']['model']['bias']")
    assert bias_step.shape == (2, 1)
    np.testing.assert_array_equal(bias_step, 0.0)
    for name, step in steps.items():
        np.testing.assert_allclose(step, -1.0, rtol=1e-5, err_msg=name)


def test_a_rate_scale_multiplies_its_paths_step_whole_names_only():
    """Bugs: the scale divided by, or applied to every array, or a suffix
    matched as text ("model/bias" slowing "submodel/bias" too). One Adam
    step at lr 1 is -1; at scale 0.5, -0.5."""
    params = {
        "model": {"bias": jnp.zeros(2), "kernel": jnp.zeros((2, 2))},
        "submodel": {"bias": jnp.zeros(2)},
    }
    tx = get_adam_tx(1.0, eps=1e-8, rate_scales=(("model/bias", 0.5),))
    new = _one_step(tx, params, jax.tree.map(jnp.ones_like, params))
    np.testing.assert_allclose(new["model"]["bias"], -0.5, rtol=1e-5)
    np.testing.assert_allclose(new["model"]["kernel"], -1.0, rtol=1e-5)
    np.testing.assert_allclose(new["submodel"]["bias"], -1.0, rtol=1e-5)


@pytest.mark.parametrize(
    "rate_scales, match",
    [((("odel/bias", 0.0),), "no parameter"), ((("model/bias", -1.0),), "negative")],
)
def test_a_misspelt_suffix_or_a_negative_rate_scale_is_refused(rate_scales, match):
    """Bugs: a misspelt suffix silently freezing nothing; a negative scale
    stepping its parameters uphill."""
    with pytest.raises(ValueError, match=match):
        get_adam_tx(1.0, rate_scales=rate_scales).init(
            {"model": {"bias": jnp.zeros(2)}}
        )


def _members(key: jax.Array) -> dict:
    """Two members, the first's norm 30x the second's."""
    k1, k2 = jax.random.split(key)
    tree = {"w": jax.random.normal(k1, (2, 3, 4)), "b": jax.random.normal(k2, (2, 4))}
    return jax.tree.map(
        lambda x: x * jnp.array([30.0, 1.0]).reshape(2, *[1] * (x.ndim - 1)), tree
    )


def test_clip_by_member_norm_clips_each_member_as_optax_clips_it_alone():
    """Each member is clipped by its own norm, exactly as optax clips that
    member's tree alone: the large one shrinks, the small one is untouched."""
    grads, cap = _members(jax.random.PRNGKey(0)), 5.0
    got, _ = clip_by_member_norm(cap).update(grads, optax.EmptyState())
    for m in range(2):
        alone = jax.tree.map(lambda x, m=m: x[m], grads)
        want, _ = optax.clip_by_global_norm(cap).update(alone, optax.EmptyState())
        for k in grads:
            np.testing.assert_array_equal(got[k][m], want[k])
    np.testing.assert_array_equal(got["b"][1], grads["b"][1])
    with pytest.raises(ValueError, match="leading axis"):
        clip_by_member_norm(cap).update({"a": jnp.ones((2, 1)), "b": jnp.ones(3)}, None)


def test_one_member_is_optax_s_global_clip():
    """PPO's and APO's critics are one-member ensembles: per-member clipping
    is their default clip (0.5), up to rounding (CI's reduction order)."""
    grads = jax.tree.map(lambda x: x[:1], _members(jax.random.PRNGKey(1)))
    got, _ = clip_by_member_norm(0.5).update(grads, optax.EmptyState())
    want, _ = optax.clip_by_global_norm(0.5).update(grads, optax.EmptyState())
    for k in grads:
        np.testing.assert_allclose(got[k], want[k], rtol=1e-6)


def test_the_critic_optimizer_clips_each_critic_on_its_own():
    """A quiet critic keeps its own step while its twin's huge gradient is
    clipped: Adam's first step ``g / (|g| + eps)`` reads the clip's scale
    on gradients of 1e-4 (SAC's eps 1e-8), so a joint clip, which scales
    them near eps, would shrink it."""
    from ajax.agents.SAC.SAC import SAC
    from ajax.networks.networks import get_initialized_actor_critic

    agent = SAC("Pendulum-v1", critic_architecture=("8", "relu"), max_grad_norm=1.0)
    _, critic = get_initialized_actor_critic(
        jax.random.PRNGKey(0),
        agent.env_args,
        agent.actor_optimizer_args,
        agent.critic_optimizer_args,
        agent.network_args,
        num_critics=2,
    )
    scale = lambda x: jnp.array([1e3, 1e-4]).reshape(2, *[1] * (x.ndim - 1))  # noqa: E731
    grads = jax.tree.map(lambda x: jnp.ones_like(x) * scale(x), critic.params)
    step, _ = critic.tx.update(grads, critic.opt_state, critic.params)
    lr, eps = agent.critic_optimizer_args.learning_rate, agent.critic_optimizer_args.eps
    for leaf in jax.tree.leaves(step):
        np.testing.assert_allclose(leaf[1], -lr * 1e-4 / (1e-4 + eps), rtol=1e-4)


def _steps(tx, n=3):
    """Every update of ``n`` steps on fixed random gradients, and the state."""
    params = {"w": jnp.linspace(-1.0, 1.0, 5), "b": jnp.ones(2)}
    state, updates = tx.init(params), []
    for key in jax.random.split(jax.random.PRNGKey(0), n):
        grads = {k: jax.random.normal(key, p.shape) for k, p in params.items()}
        step, state = tx.update(grads, state, params)
        params = optax.apply_updates(params, step)
        updates.append(step)
    return updates, state


@pytest.mark.parametrize(
    "ours,reference",
    [
        ({"eps": 1e-5}, optax.adam(1e-2, eps=1e-5)),
        (
            {"eps": 1e-5, "weight_decay": 0.1},
            optax.adamw(1e-2, eps=1e-5, weight_decay=0.1),
        ),
        ({"eps": 1e-8, "optimizer": "radam"}, optax.radam(1e-2)),
        (
            {"eps": 0.01, "beta_2": 0.95, "optimizer": "centered_rmsprop"},
            optax.rmsprop(1e-2, decay=0.95, eps=0.01, centered=True),
        ),
    ],
)
def test_each_update_rule_is_optaxs(ours, reference):
    """Built from optax's parts, each rule steps as optax's alias does. Adam
    and AdamW hold the alias's state with each moment raveled into one
    vector, as optax.flatten joins the parameters (jax's order); a state
    saved with a moment per array restores into it (test_checkpoint).

    The rule runs on the gradients raveled into one vector: XLA computes
    that vector with other instructions than the small arrays (vector lanes,
    fused multiply-adds), which can move a float32 result by an ulp or two.
    rtol 1e-6 is about eight float32 ulps."""
    (got, got_state), (want, want_state) = (
        _steps(get_adam_tx(1e-2, **ours)),
        _steps(reference),
    )
    close = partial(np.testing.assert_allclose, rtol=1e-6)
    jax.tree.map(close, got, want)
    if ours.get("optimizer", "adam") == "adam":
        adam = want_state[0]
        raveled = adam._replace(
            mu=ravel_pytree(adam.mu)[0], nu=ravel_pytree(adam.nu)[0]
        )
        want_flat = (raveled, *want_state[1:])
        assert jax.tree.structure(got_state) == jax.tree.structure(want_flat)
        jax.tree.map(close, got_state, want_flat)


def test_centered_rmsprop_is_mnih_et_als_update():
    """DQN's reference step (google-deepmind/dqn @9d9b1d1,
    NeuralQLearner.lua:265-277): g = .95 g + .05 dw, g2 = .95 g2 + .05 dw^2,
    w -= lr dw / sqrt(g2 - g^2 + 0.01), both averages from zero."""
    lr = 2.5e-4
    tx = get_adam_tx(lr, eps=0.01, beta_2=0.95, optimizer="centered_rmsprop")
    params, state = {"w": jnp.zeros(3)}, tx.init({"w": jnp.zeros(3)})
    g = g2 = w = np.zeros(3)
    for dw in (np.array([1.0, -2.0, 0.5]), np.array([0.3, 0.1, -4.0])):
        step, state = tx.update({"w": jnp.asarray(dw)}, state, params)
        params = optax.apply_updates(params, step)
        g, g2 = 0.95 * g + 0.05 * dw, 0.95 * g2 + 0.05 * dw**2
        w = w - lr * dw / np.sqrt(g2 - g**2 + 0.01)
    np.testing.assert_allclose(params["w"], w, rtol=1e-5)


def test_tf1_adam_is_tensorflow_1s_update():
    """tf.compat.v1.train.AdamOptimizer's update, from its docstring:
    lr_t = lr sqrt(1 - b2^t) / (1 - b1^t), m = b1 m + (1 - b1) g,
    v = b2 v + (1 - b2) g^2, w -= lr_t m / (sqrt(v) + eps), from zero moments.
    eps 1e-2 against gradients of order 1e-2 makes it differ from optax's
    Adam, whose eps joins the bias-corrected sqrt(v), by tens of percent."""
    lr, b1, b2, eps = 1e-2, 0.9, 0.999, 1e-2
    tx = get_adam_tx(lr, eps=eps, optimizer="tf1_adam")
    params, state = {"w": jnp.zeros(3)}, tx.init({"w": jnp.zeros(3)})
    m = v = w = np.zeros(3)
    grads = (np.array([1e-2, -2e-2, 5e-3]), np.array([3e-3, 1e-2, -4e-2]))
    for t, g in enumerate(grads, start=1):
        step, state = tx.update({"w": jnp.asarray(g)}, state, params)
        params = optax.apply_updates(params, step)
        m, v = b1 * m + (1 - b1) * g, b2 * v + (1 - b2) * g**2
        w = w - lr * np.sqrt(1 - b2**t) / (1 - b1**t) * m / (np.sqrt(v) + eps)
    # float32's 1 - 0.999^t cancels: relative error up to 2^-24 / 0.001 ~ 6e-5 at
    # t = 1 (TF 1 and optax round it so too), about half that through the root.
    np.testing.assert_allclose(params["w"], w, rtol=1e-4)
    optax_w = _steps_of(optax.adam(lr, eps=eps), grads)
    assert np.max(np.abs(optax_w - w) / np.abs(w)) > 0.1


def _steps_of(tx: Any, grads: tuple) -> np.ndarray:
    params, state = {"w": jnp.zeros(3)}, tx.init({"w": jnp.zeros(3)})
    for g in grads:
        step, state = tx.update({"w": jnp.asarray(g)}, state, params)
        params = optax.apply_updates(params, step)
    return np.asarray(params["w"])


def test_an_unknown_update_rule_is_refused():
    with pytest.raises(ValueError, match="optimizer must be one of"):
        get_adam_tx(1e-3, optimizer="sgd")


def test_a_moment_edit_reaches_the_same_entries_in_either_layout():
    """A per-unit edit of the moments (ReDo resets a recycled neuron's) lands
    on that unit's entries and nowhere else, whether the optimiser holds each
    moment as one vector (get_adam_tx) or per array (optax.adam). Catches an
    edit that skips the joined vector (the reset silently lost) or cuts it at
    the wrong offsets (another unit's moments reset). rtol: as
    test_each_update_rule_is_optaxs, the two layouts step an ulp or two apart."""
    params = {
        "hidden": {"kernel": jnp.ones((3, 2)), "bias": jnp.ones(2)},
        "out": {"kernel": jnp.ones((2, 1))},
    }
    grads = jax.tree.map(
        lambda leaf: jnp.arange(1.0, leaf.size + 1.0).reshape(leaf.shape), params
    )

    def reset_unit_one(moment):
        hidden = moment["hidden"]
        return {
            "hidden": {
                "kernel": hidden["kernel"].at[:, 1].set(0.0),
                "bias": hidden["bias"].at[1].set(0.0),
            },
            "out": moment["out"],
        }

    def edited_adam_state(tx):
        _, state = tx.update(grads, tx.init(params), params)
        return map_optimizer_moments(state, params, reset_unit_one)[0]

    _, per_array = optax.adam(1e-2).update(grads, optax.adam(1e-2).init(params))
    joined, apart = (
        edited_adam_state(get_adam_tx(1e-2)),
        edited_adam_state(optax.adam(1e-2)),
    )
    for name in ("mu", "nu"):
        want = reset_unit_one(getattr(per_array[0], name))
        np.testing.assert_allclose(
            getattr(joined, name), ravel_pytree(want)[0], rtol=1e-6
        )
        jax.tree.map(np.testing.assert_array_equal, getattr(apart, name), want)
    assert joined.count == apart.count == 1


# ------------------------
# Tests for parse_function_string
# ------------------------


@pytest.mark.parametrize(
    "input_str,expected_name,expected_value",
    [
        ("constant(3)", "constant", 3),
        ("uniform(3.5)", "uniform", 3.5),
        ("foo(math.sqrt(4))", "foo", 2.0),
        ("bar(np.log(1))", "bar", 0.0),
        ("baz(jnp.sqrt(9))", "baz", 3.0),
        ("no_arg()", "no_arg", None),
        ("onlyname", "onlyname", None),
        ("0.5", None, 0.5),
        ("1", None, 1),
        ("-1.0", None, -1.0),
    ],
)
def test_parse_function_string_valid(input_str, expected_name, expected_value):
    name, value = parse_function_string(input_str)
    assert name == expected_name
    if expected_value is None:
        assert value is None
    else:
        assert pytest.approx(value) == expected_value


@pytest.mark.parametrize(
    "input_str",
    [
        "func(unknown_var)",
        # Malformed specs must not silently fall back to the default scale.
        "orthogonal(2.0",
        "orthogonal(2.0)junk",
        "lecun_uniform extra",
        "np.sqrt(2)",
    ],
)
def test_parse_function_string_invalid(input_str):
    with pytest.raises(ValueError):
        parse_function_string(input_str)


# ------------------------
# Tests for parse_initialization
# ------------------------


def test_parse_initialization_constant_with_value():
    out = parse_initialization("constant(2.5)")(
        jax.random.PRNGKey(0), (3, 4), jnp.float32
    )
    np.testing.assert_array_equal(out, 2.5)


def test_parse_initialization_orthogonal():
    """Orthonormal columns: ``W^T W = I``, as flax's ``orthogonal()``."""
    key, shape = jax.random.PRNGKey(0), (8, 4)
    w = parse_initialization("orthogonal")(key, shape, jnp.float32)
    np.testing.assert_allclose(w.T @ w, np.eye(4), atol=1e-5)
    np.testing.assert_array_equal(w, orthogonal()(key, shape, jnp.float32))


def test_parse_initialization_constant_without_value():
    # Parse the string and get back the init function
    with pytest.raises(TypeError):
        parse_initialization("constant")


def test_parse_initialization_invalid_name():
    with pytest.raises(ValueError):
        parse_initialization("unknown_init(1.0)")


def test_parse_initialization_zeros():
    # flax exposes ``zeros`` as an initializer, not a factory: Ajax's registry wraps it.
    init_fn = parse_initialization("zeros")
    out = init_fn(jax.random.PRNGKey(0), (3, 4), jnp.float32)
    np.testing.assert_array_equal(out, 0.0)


@pytest.mark.parametrize("spec, value", [("0.5", 0.5), ("1", 1.0), ("-1.0", -1.0)])
def test_parse_initialization_number_is_a_constant(spec, value):
    out = parse_initialization(spec)(jax.random.PRNGKey(0), (2, 3), jnp.float32)
    np.testing.assert_array_equal(out, value)


def test_parse_initialization_passes_callables_through():
    init_fn = orthogonal(1.0)
    assert parse_initialization(init_fn) is init_fn


def test_parse_initialization_of_none_is_the_default():
    default = orthogonal(1.0)
    assert parse_initialization(None, default=default) is default
    assert parse_initialization("zeros", default=default) is not default
    with pytest.raises(ValueError, match="no default"):
        parse_initialization(None)


def test_parse_initialization_trunc_normal_fan_in():
    key, shape = jax.random.PRNGKey(0), (64, 32)
    expected = variance_scaling(1.0, "fan_in", "truncated_normal")(key, shape)
    np.testing.assert_array_equal(
        parse_initialization("trunc_normal_fan_in")(key, shape), expected
    )
    scaled = variance_scaling(0.25, "fan_in", "truncated_normal")(key, shape)
    np.testing.assert_array_equal(
        parse_initialization("trunc_normal_fan_in(0.5)")(key, shape), scaled
    )
    np.testing.assert_array_equal(
        parse_initialization("trunc_normal_fan_in(0)")(key, shape), 0.0
    )
    with pytest.raises(ValueError, match=">= 0"):
        trunc_normal_fan_in(-1.0)


def test_get_initializer_lists_the_registry_on_unknown_names():
    with pytest.raises(ValueError, match="trunc_normal_fan_in"):
        get_initializer("no_such_initializer")


@pytest.mark.parametrize("fan_in", [3, 400])
def test_torch_linear_layers_start_as_torch_nn_linear(fan_in):
    """kernel_init="torch_linear" builds a layer whose kernel and bias are
    each uniform in +-1/sqrt(fan_in), the input's width, as torch's
    nn.Linear starts; its parameters are a Dense layer's, and it applies
    x @ kernel + bias."""
    x = jax.random.normal(jax.random.PRNGKey(1), (2, fan_in))
    layer = parse_layer("300", kernel_init="torch_linear")
    params = layer.init(jax.random.PRNGKey(0), x)
    dense = nn.Dense(300).init(jax.random.PRNGKey(0), x)
    assert jax.tree.map(jnp.shape, params) == jax.tree.map(jnp.shape, dense)
    bound = 1 / np.sqrt(fan_in)
    for name in ("kernel", "bias"):
        w = np.asarray(params["params"][name])
        assert 0.95 * bound < np.abs(w).max() <= bound, name
        np.testing.assert_allclose(w.var(), bound**2 / 3, rtol=0.2, err_msg=name)
    kernel, bias = params["params"]["kernel"], params["params"]["bias"]
    np.testing.assert_allclose(layer.apply(params, x), x @ kernel + bias, rtol=1e-6)


def test_torch_linear_refuses_a_bias_init():
    with pytest.raises(ValueError, match="draws the biases too"):
        parse_layer("8", kernel_init="torch_linear", bias_init="zeros")


# ------------------------
# Tests for parse_activation
# ------------------------


@pytest.mark.parametrize(
    "name, at_one, at_minus_one",
    [("silu", 0.7310586, -0.2689414), ("mish", 0.8650984, -0.3034015)],
)
def test_parse_activation_world_model_activations(name, at_one, at_minus_one):
    act = parse_activation(name)
    np.testing.assert_allclose(
        act(jnp.array([1.0, -1.0])), [at_one, at_minus_one], rtol=1e-6
    )


def test_parse_activation_passes_callables_through():
    assert parse_activation(jax.nn.relu) is jax.nn.relu


@pytest.mark.parametrize("activation", ["no_such_activation", 3])
def test_parse_activation_rejects_unknown(activation):
    with pytest.raises(ValueError, match="'mish', 'relu'"):  # it lists the names
        parse_activation(activation)


def test_parse_layer_lists_the_layernorm_token_on_unknown_names():
    with pytest.raises(ValueError, match="'batchrenorm' or an activation"):
        parse_layer("layer_norm")


def test_dense_takes_the_default_kernel_and_a_zero_bias():
    """dense() falls back to its default kernel initializer and zero
    biases, and keeps the name it is given."""
    x = jnp.ones((2, 4))
    layer = dense(3, None, None, nn.initializers.ones, name="head")
    params = layer.init(jax.random.PRNGKey(0), x)["params"]
    np.testing.assert_array_equal(params["kernel"], 1.0)
    np.testing.assert_array_equal(params["bias"], 0.0)
    assert layer.name == "head"


# moments_by_size's contract (T10, ajax-scratch 2026-12-28-pallas-profile): in
# a program training n >= 2 members at once, each member array of an ensemble
# (leading axis of two or more, outside a shared encoder) of s elements keeps
# its own moments when s x n >= 2^18; the rest stay in one vector. Members
# 2**15 put that threshold at 8 elements, so tiny arrays show it.
SPLIT_AT_8 = 2**15


def _ensemble_params():
    """A two-member critic's arrays (one seed's) beside a shared encoder:
    the hidden kernel (12 elements) is the only member array of 8 or more."""
    return {
        "encoder": {"kernel": jnp.ones((3, 3))},
        "ensemble": {
            "hidden": {"kernel": jnp.ones((2, 3, 2)), "bias": jnp.ones((2, 2))},
            "out": {"kernel": jnp.ones((2, 2, 1))},
        },
    }


def _large_member_array():
    """A two-member array of 2^18 elements (2 x 512 x 256), and its bias."""
    return {"ensemble": {"w": jnp.ones((2, 512, 256)), "b": jnp.ones((2, 256))}}


def _held_alone(state, params):
    """The parameters whose moments state holds as arrays of their own shape."""
    shapes = {np.shape(leaf) for leaf in jax.tree.leaves(state)}
    return {
        "/".join(str(key.key) for key in path)
        for path, leaf in jax.tree_util.tree_flatten_with_path(params)[0]
        if np.ndim(leaf) >= 2 and np.shape(leaf) in shapes
    }


@pytest.mark.parametrize(
    "params, options, alone",
    [
        (
            _ensemble_params(),
            {"per_member": True, "members": SPLIT_AT_8},
            {"ensemble/hidden/kernel"},
        ),
        (_large_member_array(), {"per_member": True, "members": 2}, {"ensemble/w"}),
        (_large_member_array(), {"per_member": True, "members": 1}, set()),
        (_ensemble_params(), {"per_member": True, "members": SPLIT_AT_8 // 2}, set()),
        (_ensemble_params(), {"per_member": False, "members": SPLIT_AT_8}, set()),
        (
            {"ensemble": {"w": jnp.ones((1, 8, 8))}},
            {"per_member": True, "members": SPLIT_AT_8},
            set(),
        ),
        (
            _ensemble_params(),
            {"ensemble": True, "members": SPLIT_AT_8},
            {"ensemble/hidden/kernel"},
        ),
    ],
    ids=[
        "large-member-array",
        "two-members",
        "one-member",
        "below-threshold",
        "one-network",
        "member-axis-of-one",
        "ensemble-clipped-together",
    ],
)
def test_only_an_ensembles_large_arrays_keep_their_own_moments(params, options, alone):
    """An array alone is faster only for an ensemble trained two or more
    members at a time (T10: -7.2% median); at one member, for one network or
    a member axis of one it is slower (T8: up to +60%, +13% to +47%). Catches
    the rule applied there, a shared encoder or a small array kept alone,
    and any change of the one-vector state where no array qualifies (the
    layout every earlier checkpoint holds)."""
    state = get_adam_tx(1e-2, **options).init(params)
    assert _held_alone(state, params) == alone
    if not alone:
        flat = get_adam_tx(1e-2, per_member=options["per_member"]).init(params)
        assert jax.tree.structure(state) == jax.tree.structure(flat)


@pytest.mark.parametrize("kind", ["per_member", "ensemble"])
@pytest.mark.parametrize(
    "options",
    [{}, {"max_grad_norm": 0.5}, {"weight_decay": 0.1}, {"eps": jnp.asarray(1e-5)}],
    ids=["adam", "clip", "decay", "swept-eps"],
)
def test_moments_by_size_steps_as_the_one_vector_does(options, kind):
    """The layout changes no update: each coordinate's arithmetic is the
    rule's, the clip (each member's norm with per_member, the global norm
    with ensemble, as FB's and TD-JEPA's optimisers clipped before) and the
    decay stay on the arrays, and a sweep member's traced number reaches
    both groups. Catches a group stepped by another rule, a lost clip or
    decay, ensemble clipping each member alone (another algorithm), or a
    traced hyperparameter frozen in one group. rtol: as
    test_each_update_rule_is_optaxs, an ulp or two."""
    params = _ensemble_params()

    def steps(tx):
        p, state, updates = params, tx.init(params), []
        for key in jax.random.split(jax.random.PRNGKey(0), 3):
            leaves, structure = jax.tree.flatten(p)
            keys = jax.random.split(key, len(leaves))
            grads = jax.tree.unflatten(
                structure,
                [
                    jax.random.normal(k, x.shape)
                    for k, x in zip(keys, leaves, strict=False)
                ],
            )
            step, state = tx.update(grads, state, p)
            p = optax.apply_updates(p, step)
            updates.append(step)
        return updates

    split = steps(get_adam_tx(1e-2, members=SPLIT_AT_8, **{kind: True}, **options))
    joined = steps(get_adam_tx(1e-2, per_member=kind == "per_member", **options))
    jax.tree.map(partial(np.testing.assert_allclose, rtol=1e-6), split, joined)


def test_a_moment_edit_reaches_both_groups_of_moments_by_size():
    """A per-unit edit (ReDo's reset) lands on that unit in the arrays kept
    alone and in the joined vector, and nowhere else. Catches an edit that
    skips a group, or splits the joined vector at another layout's offsets.
    rtol: per-array and joined steps differ by an ulp or two."""
    params = _ensemble_params()
    grads = jax.tree.map(
        lambda leaf: jnp.arange(1.0, leaf.size + 1.0).reshape(leaf.shape), params
    )

    def reset_unit_one(moment):
        hidden = moment["ensemble"]["hidden"]
        edited = {
            "kernel": hidden["kernel"].at[..., 1].set(0.0),
            "bias": hidden["bias"].at[..., 1].set(0.0),
        }
        return {**moment, "ensemble": {**moment["ensemble"], "hidden": edited}}

    def read(state):
        seen = []
        map_optimizer_moments(state, params, lambda m: seen.append(m) or m)
        return seen

    tx = get_adam_tx(1e-2, per_member=True, members=SPLIT_AT_8)
    _, state = tx.update(grads, tx.init(params), params)
    edited = map_optimizer_moments(state, params, reset_unit_one)
    _, reference = optax.adam(1e-2).update(grads, optax.adam(1e-2).init(params))
    want = [reset_unit_one(reference[0].mu), reset_unit_one(reference[0].nu)]
    got = read(edited)
    assert len(got) == 2  # mu and nu, each read once as one tree
    jax.tree.map(partial(np.testing.assert_allclose, rtol=1e-6), got, want)

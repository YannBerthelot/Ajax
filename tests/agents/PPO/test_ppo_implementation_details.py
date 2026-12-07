"""PPO's implementation details at the level a sweep calls "off" (train's
sweep; PPOWiring.sweepable).

Contract (PPO's docstring; the owner's design of 2026-12-07): a bound's
"none" is +inf and an on/off setting's "off" is 0, and each is today's off
exactly, as a separate run builds it with None or False:

- a gradient clip at +inf scales every gradient by 1, a zero norm included;
- a value loss whose clip is off is the plain squared error;
- observations read with normalisation off are the env's own, the
  statistics still updating; a clip at +inf leaves them unclipped;
- without bootstrap_truncations a time limit ends the return as a
  termination does;
- torch_linear_init draws every dense layer's kernel and bias uniform in
  +-1/sqrt(fan_in), torch nn.Linear's default.

Each expected value is worked out by hand or is today's code path.
"""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ajax import PPO
from ajax.agents.PPO.PPO import compute_value_loss
from ajax.agents.update_steps import clip_global_norm
from ajax.environments.obs_norm import init_agent_obs_norm, update_obs_norm
from ajax.types import SweptObservationNormalization

INF = float("inf")


@pytest.mark.parametrize("scale", [1.0, 1e-30, 0.0], ids=["norm-1", "tiny", "zero"])
def test_a_gradient_clip_at_infinity_leaves_every_gradient_as_it_is(scale) -> None:
    """Catches a clip that is NaN at an infinite bound, such as
    max_norm / max(norm, max_norm) (inf / inf), and one off by a rounding
    there; a zero norm gives inf / 0 = inf, which must still scale by 1."""
    grads = ({"a": jnp.array([0.6, 0.0]) * scale}, {"b": jnp.array([-0.8]) * scale})
    clipped = jax.jit(clip_global_norm)(grads, jnp.float32(INF))
    for kept, given in zip(
        jax.tree.leaves(clipped), jax.tree.leaves(grads), strict=True
    ):
        np.testing.assert_array_equal(kept, given)


def _value_loss(values, clips, clip_range=0.2):
    minibatch = {"collected_values": COLLECTED}
    return compute_value_loss(
        values, minibatch, TARGETS, clip_range=clip_range, clips=clips
    )[0]


def _separate_run(clips, clip_range=0.2):
    """The loss and its gradient as a separate run compiles them, its
    setting a Python value: both sides jitted, as XLA may fuse a program
    otherwise than op-by-op execution rounds it."""
    loss = jax.value_and_grad(lambda v: _value_loss(v, clips, clip_range))
    return jax.jit(loss)(VALUES)


# float32 draws on which collected + (V - collected) rounds away from V,
# where a clip range of +inf would keep a larger clipped error.
COLLECTED, VALUES, TARGETS = (
    jax.random.normal(key, (256, 1))
    for key in jax.random.split(jax.random.PRNGKey(3), 3)
)


def test_a_value_clip_switched_off_is_the_plain_squared_error_exactly() -> None:
    assert jnp.any(COLLECTED + (VALUES - COLLECTED) != VALUES)
    plain = _separate_run(False, clip_range=None)
    switched_off = jax.jit(jax.value_and_grad(_value_loss))(VALUES, jnp.float32(0))
    np.testing.assert_array_equal(switched_off[0], plain[0])
    np.testing.assert_array_equal(switched_off[1], plain[1])
    # By hand: vf_coef 1, half the mean squared error.
    expected = 0.5 * np.mean((np.asarray(VALUES) - np.asarray(TARGETS)) ** 2)
    np.testing.assert_allclose(plain[0], expected, rtol=1e-6)


def test_a_value_clip_switched_on_is_the_clipped_loss_exactly() -> None:
    clipped = _separate_run(True)
    switched_on = jax.jit(jax.value_and_grad(_value_loss))(VALUES, jnp.float32(1))
    np.testing.assert_array_equal(switched_on[0], clipped[0])
    np.testing.assert_array_equal(switched_on[1], clipped[1])


OBS = jnp.array([[1.0, -40.0, 3.0], [2.0, 50.0, -1.0]])


def _read(applied: float, clip: float, static_clip=None):
    swept = SweptObservationNormalization(
        applied=jnp.float32(applied), clip=jnp.float32(clip)
    )
    return update_obs_norm(OBS, init_agent_obs_norm(3, static_clip, swept))


def test_observations_read_with_normalisation_off_are_the_envs_own() -> None:
    raw, stats = _read(0.0, 10.0)
    normalised, normalised_stats = _read(1.0, 10.0)
    np.testing.assert_array_equal(raw, OBS)
    # The statistics update either way, for a member switching it on.
    for name in ("count", "mean", "mean_2", "var"):
        kept, updated = getattr(stats, name), getattr(normalised_stats, name)
        np.testing.assert_array_equal(kept, updated, err_msg=name)
    assert not np.array_equal(normalised, OBS)


def test_observations_clipped_at_infinity_are_as_without_a_clip() -> None:
    unclipped, _ = update_obs_norm(OBS, init_agent_obs_norm(3))
    at_infinity, _ = _read(1.0, INF)
    clipped, _ = _read(1.0, 0.5)
    np.testing.assert_array_equal(at_infinity, unclipped)
    assert np.abs(unclipped).max() > 0.5 and np.abs(clipped).max() == 0.5


# One env, three steps, the second cut by a time limit; gamma 0.5, lambda 1.
STEPS = {
    "rewards": jnp.ones((3, 1)),
    "terminated": jnp.zeros((3, 1)),
    "truncated": jnp.array([[0.0], [1.0], [0.0]]),
}
VALUE, NEXT_VALUE = jnp.full((3, 1), 0.5), jnp.array([[0.5], [2.0], [0.5]])
# delta_t = r_t + gamma V(s_t+1) - V(s_t) = 0.75, then 1.5 at the time limit
# (bootstrapped on V(s_T) = 2) or 0.5 (ended); A_2 = 0.75, A_1 = delta_1
# (the trace cut either way), A_0 = 0.75 + 0.5 A_1.
BOOTSTRAPPED, ENDED = [[1.5], [1.5], [0.75]], [[1.0], [0.5], [0.75]]


@pytest.mark.parametrize(
    "bootstrap, expected",
    [(True, BOOTSTRAPPED), (False, ENDED), (1.0, BOOTSTRAPPED), (0.0, ENDED)],
    ids=["bootstrap", "end", "member-bootstrap", "member-end"],
)
def test_without_bootstrap_truncations_a_time_limit_ends_the_return(
    bootstrap, expected
) -> None:
    agent = PPO("CartPole-v1", gamma=0.5, gae_lambda=1.0)
    context, state = SimpleNamespace(extensions=()), SimpleNamespace(ext_state=())

    def advantages(flag):
        member = agent.member({"bootstrap_truncations": flag})
        key = jax.random.PRNGKey(0)
        return member.compute_advantages(state, STEPS, VALUE, NEXT_VALUE, key, context)[
            0
        ]

    if isinstance(bootstrap, bool):
        found = advantages(bootstrap)
    else:  # a sweep member's, read in the program
        found = jax.jit(advantages)(jnp.float32(bootstrap))
    np.testing.assert_allclose(found, expected, rtol=1e-6)


@pytest.mark.parametrize("env_id", ["Pendulum-v1", "CartPole-v1"])
def test_torch_linear_init_draws_every_layer_within_torchs_bounds(env_id) -> None:
    """Every kernel and bias, the output layers' too (the mean or logits
    and the value), uniform in +-1/sqrt(fan_in); PPO's own (orthogonal,
    zero biases) leaves that range on the 64-unit layer and its biases at 0."""
    networks = {}
    for torch_init in (True, False):
        agent = PPO(env_id, torch_linear_init=torch_init)
        _, context = agent.make_context(1_000)
        state = agent.init(jax.random.PRNGKey(0), context)
        params = (state.actor_state.params, state.critic_state.params)
        networks[torch_init] = {
            jax.tree_util.keystr(path): np.asarray(leaf)
            for path, leaf in jax.tree_util.tree_leaves_with_path(params)
            if "log_std" not in jax.tree_util.keystr(path)
        }
    torch, own = networks[True], networks[False]
    assert set(torch) == set(own) and len(torch) >= 12
    for path, leaf in torch.items():
        fan_in = torch[path.replace("'bias'", "'kernel'")].shape[-2]
        bound = 1 / np.sqrt(fan_in)
        assert np.abs(leaf).max() <= bound, path
        if leaf.size >= 64:  # drawn uniform: reaches near its bound
            assert np.abs(leaf).max() > 0.8 * bound, path
    wide = [path for path, leaf in own.items() if leaf.shape[-2:] == (64, 64)]
    assert wide and all(np.abs(own[path]).max() > 1 / 8 for path in wide)
    biases = [path for path in own if "bias" in path]
    assert all(not own[path].any() for path in biases)

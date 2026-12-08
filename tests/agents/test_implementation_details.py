"""The implementation details a sweep varies, at the level it calls "off"
(train's sweep; ActorCritic.sweepable): PPO's, and those every agent on the
shared training loop takes.

Contract (the agents' docstrings; the owner's design of 2026-12-07): a bound's
"none" is +inf and an on/off setting's "off" is 0, and each is today's off
exactly, as a separate run builds it with None or False:

- a gradient clip at +inf scales every gradient by 1, a zero norm included;
- a value loss whose clip is off is the plain squared error;
- observations read with normalisation off are the env's own, the
  statistics still updating, as a replay agent's networks read them too; a
  clip at +inf leaves them unclipped;
- replayed rewards are divided by the statistics only while normalisation
  is on;
- without bootstrap_truncations a time limit is stored as a termination;
- torch_linear_init draws every dense layer's kernel and bias uniform in
  +-1/sqrt(fan_in), torch nn.Linear's default.

Each expected value is worked out by hand or is today's code path.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gymnax.environments.classic_control.pendulum import EnvParams as PendulumParams

from ajax import DQN, PPO, SAC
from ajax.agents.PPO.PPO import compute_value_loss
from ajax.agents.update_steps import clip_global_norm
from ajax.buffers.utils import normalized_rewards
from ajax.environments.obs_norm import (
    apply_obs_norm,
    init_agent_obs_norm,
    update_obs_norm,
)
from ajax.extensions.exploration import GSDE
from ajax.types import NormalizationInfo, SweptNormalization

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
    swept = SweptNormalization(applied=jnp.float32(applied), clip=jnp.float32(clip))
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


def test_a_replay_agents_networks_read_the_envs_observations_with_it_off() -> None:
    """A replay agent normalises inside its networks (apply_obs_norm), with
    the statistics the collector keeps: off, they read the env's own."""
    _, stats = _read(0.0, INF)
    np.testing.assert_array_equal(apply_obs_norm(OBS, stats), OBS)
    on = dataclasses.replace(stats, swept=SweptNormalization(applied=jnp.float32(1.0)))
    np.testing.assert_array_equal(
        apply_obs_norm(OBS, on),
        apply_obs_norm(OBS, dataclasses.replace(stats, swept=None)),
    )
    assert not np.array_equal(apply_obs_norm(OBS, on), OBS)


# A reward normaliser's statistics: 10 returns of variance 4, so each reward
# is divided by 2 (sqrt(40 / 10 + 1e-8)).
REWARD_STATS = NormalizationInfo(
    var=jnp.array([[4.0]]),
    count=jnp.array([[10.0]]),
    mean=jnp.zeros((1, 1)),
    mean_2=jnp.array([[40.0]]),
)


@pytest.mark.parametrize("applied, expected", [(1.0, [1.5, -1.0]), (0.0, [3.0, -2.0])])
def test_replayed_rewards_are_divided_only_while_normalisation_is_on(
    applied, expected
) -> None:
    switch = SweptNormalization(applied=jnp.float32(applied))
    stats = dataclasses.replace(REWARD_STATS, swept=switch)
    np.testing.assert_allclose(
        normalized_rewards(jnp.array([3.0, -2.0]), stats), expected, rtol=1e-6
    )


def _replay_flags(state, member: int) -> tuple[list[int], list[int]]:
    """The replay's first 16 rows (one env) where the stored transition is
    terminated, then truncated, for one member of the state."""
    experience = state.collector_state.buffer_state.experience
    return tuple(  # type: ignore[return-value]
        np.flatnonzero(np.asarray(experience[name])[member].reshape(-1)[:16]).tolist()
        for name in ("terminated", "truncated")
    )


def _sac(**fields):
    return SAC(
        "Pendulum-v1",
        env_params=PendulumParams(max_steps_in_episode=4),
        n_envs=1,
        buffer_size=32,
        batch_size=8,
        learning_starts=16,
        actor_architecture=("8", "relu"),
        critic_architecture=("8", "relu"),
        **fields,
    )


def test_without_bootstrap_truncations_a_time_limit_is_stored_as_a_termination():
    """Pendulum never terminates, so with episodes of 4 steps every fourth
    transition ends by a time limit alone: truncated, or terminated (ending
    the return there) for an agent that does not bootstrap through it,
    whether a separate run or a sweep member set it."""
    time_limits = [3, 7, 11, 15]
    options = {"seed": 0, "n_timesteps": 16, "logging_config": None}
    swept, _ = _sac().train(sweep={"bootstrap_truncations": [1, 0]}, **options)
    separate, _ = _sac(bootstrap_truncations=False).train(**options)
    assert _replay_flags(swept, 0) == ([], time_limits)
    assert _replay_flags(swept, 1) == (time_limits, [])
    assert _replay_flags(separate, 0) == (time_limits, [])


def _initial_layers(agent) -> dict[str, np.ndarray]:
    """Every dense layer's kernel and bias as the agent starts them."""
    _, context = agent.make_context(1_000)
    state = agent.init(jax.random.PRNGKey(0), context)
    params = (state.actor_state.params, state.critic_state.params)
    leaves = {
        jax.tree_util.keystr(path): np.asarray(leaf)
        for path, leaf in jax.tree_util.tree_leaves_with_path(params)
    }
    kernels = {path for path in leaves if path.endswith("['kernel']")}
    dense = {path.replace("['kernel']", "['bias']") for path in kernels} | kernels
    return {path: leaves[path] for path in dense if path in leaves}


@pytest.mark.parametrize(
    "agent_class, env_id",
    [
        (PPO, "Pendulum-v1"),
        (PPO, "CartPole-v1"),
        (SAC, "Pendulum-v1"),
        (DQN, "CartPole-v1"),
    ],
)
def test_torch_linear_init_draws_every_layer_within_torchs_bounds(
    agent_class, env_id
) -> None:
    """Every dense kernel and bias, the output layers' too (the mean or
    logits, the value, the Q-values), uniform in +-1/sqrt(fan_in), through
    either builder (actor-critic, Q-network)."""
    layers = _initial_layers(agent_class(env_id, torch_linear_init=True))
    assert len(layers) >= 6
    for path, leaf in layers.items():
        kernel = layers[path.replace("['bias']", "['kernel']")]
        bound = 1 / np.sqrt(kernel.shape[-2])
        assert np.abs(leaf).max() <= bound, path
        if leaf.size >= 64:  # drawn uniform: reaches near its bound
            assert np.abs(leaf).max() > 0.8 * bound, path


def test_torch_linear_init_leaves_gsdes_matrix_at_log_std_init() -> None:
    """gSDE's log-std matrix replaces the log-std head and is a learned
    parameter, not a dense layer: SB3 starts it at log_std_init with
    ortho_init=False too (proba_distribution_net). Catches a switch that
    draws it as a layer, or one that makes gSDE refuse the agent."""
    agent = PPO(
        "Pendulum-v1",
        log_std_state_independent=False,
        log_std_init=-0.5,
        torch_linear_init=True,
        extensions=(GSDE(),),
    )
    _, context = agent.make_context(1_000)
    params = agent.init(jax.random.PRNGKey(0), context).actor_state.params
    matrices = [
        leaf
        for path, leaf in jax.tree_util.tree_leaves_with_path(params)
        if "noise_std" in jax.tree_util.keystr(path)
    ]
    assert len(matrices) == 1
    np.testing.assert_array_equal(matrices[0], np.full(matrices[0].shape, -0.5))


def test_ppos_own_initialisation_leaves_torchs_bounds() -> None:
    """The check above tells the two apart: PPO's orthogonal layers exceed
    1/sqrt(64) on its 64-unit layers, and its biases start at 0."""
    own = _initial_layers(PPO("Pendulum-v1"))
    wide = [path for path, leaf in own.items() if leaf.shape[-2:] == (64, 64)]
    assert wide and all(np.abs(own[path]).max() > 1 / 8 for path in wide)
    assert all(not leaf.any() for path, leaf in own.items() if "bias" in path)

"""Smoke + key-set tests for ``ajax.extensions.instrumentation``.

End-to-end checks that each of the three EVarEst measurement /
instrumentation extensions:

* :class:`CriticDiagnostics`
* :class:`BiasVoreDecomposition`
* :class:`BiasVorePenalty`      — additive critic-loss penalty

wires into the Extension surface on PPO (on-policy, through
``agent_state.last_rollout``). BiasVorePenalty's coefficient and penalty
also have unit checks, and every logged metric of the two others meets
its closed form on a known rollout, critic and residual. Every agent's
critic lookup is checked in tests/agents/test_agent_contract.py.
"""

from __future__ import annotations

from types import SimpleNamespace

import gymnax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ajax.agents.APG.APG import APG
from ajax.agents.PPO.PPO import PPO
from ajax.agents.SAC.SAC import SAC
from ajax.extensions.capabilities import MissingCapability
from ajax.extensions.instrumentation import (
    COND_METRIC_KEYS,
    EVAREST_DECOMP_KEYS,
    BiasVoreDecomposition,
    BiasVorePenalty,
    CriticDiagnostics,
    critic_takes_action,
    dormant_fraction,
    evarest_coeff,
    sample_measurement_batch,
    srank,
)
from ajax.logging.wandb_logging import LoggingConfig
from ajax.networks.networks import get_initialized_actor_critic
from ajax.state import EnvironmentConfig, NetworkConfig, OptimizerConfig, Transition
from tests.agents.test_agent_contract import CASES

# Evaluate (and return the evaluations) without a logging backend.
EVALUATE = LoggingConfig(log_frequency=64, backends=())
EVALUATE_OFTEN = LoggingConfig(log_frequency=32, backends=())

# --------------------------------------------------------------------------
# BiasVorePenalty: standalone unit checks (no agent in the loop)
# --------------------------------------------------------------------------


def _q_network_batch() -> dict:
    """A DQN/PQN critic-loss batch whose taken Q-values are (1, 5, 1)
    against zero targets: the residual's variance is 32/9."""
    q_values = jnp.array([[1.0, 2.0], [3.0, 5.0], [1.0, 0.0]])
    q_state = SimpleNamespace(
        params=None, apply_fn=lambda _, obs: SimpleNamespace(q_values=q_values)
    )
    return {
        "q_state": q_state,
        "observations": jnp.zeros((3, 1)),
        "actions": jnp.array([0, 1, 0]),
        "targets": jnp.zeros((3, 1)),
    }


def test_bias_vore_penalty_alpha_half_is_zero():
    """alpha=0.5 ⇒ coeff = 0 ⇒ no penalty, on a batch whose residual
    variance is not zero."""
    ext = BiasVorePenalty(alpha=0.5)
    assert ext._coeff() == 0.0
    assert float(ext.critic_loss(None, None, _q_network_batch(), None)) == 0.0


def test_bias_vore_penalty_scales_the_residual_variance():
    """The penalty is ``loss_scale * coeff * Var(q_taken - target)``."""
    ext = BiasVorePenalty(alpha=0.3, loss_scale=0.5)
    penalty, metrics = ext.critic_loss(None, None, _q_network_batch(), None)
    assert float(penalty) == pytest.approx(0.5 * evarest_coeff(0.3) * 32 / 9)
    assert metrics["bias_vore/penalty"] is penalty
    assert float(metrics["bias_vore/residual_var"]) == pytest.approx(32 / 9)


@pytest.mark.parametrize(
    "alpha, coeff",
    [(0.1, 8.0), (0.25, 2.0), (0.75, -2.0 / 3.0)],
)
def test_the_penalty_coefficient_is_the_papers_equation_6(alpha, coeff):
    """Eq. (6), (1 - 2 alpha) / alpha, worked by hand: the wrong form would
    weight the variance penalty wrongly on every update."""
    assert evarest_coeff(alpha) == pytest.approx(coeff)


def test_bias_vore_penalty_coeff_override_wins():
    """An explicit ``coeff_override`` takes precedence over alpha."""
    ext = BiasVorePenalty(alpha=0.1, coeff_override=0.0)
    assert ext._coeff() == 0.0
    ext = BiasVorePenalty(alpha=0.5, coeff_override=3.7)
    assert ext._coeff() == pytest.approx(3.7)


# --------------------------------------------------------------------------
# The measurement batch
# --------------------------------------------------------------------------


def test_a_rollout_batch_is_one_row_per_step():
    """A ``(T, n_envs, ...)`` rollout gives ``(T * n_envs, ...)`` rows, cut
    at ``on_policy_take``: srank and the dormant fraction read a 2-D
    feature matrix, not one matrix per time step. Either end of an episode
    stops a rollout's bootstrap."""
    obs = jnp.arange(4 * 2 * 3.0).reshape(4, 2, 3)
    flags = jnp.zeros((4, 2), dtype=bool)
    rollout = Transition(
        obs=obs,
        action=jnp.ones((4, 2, 1)),
        reward=jnp.ones((4, 2)),
        terminated=flags.at[2, 1].set(True),
        truncated=flags.at[1, 0].set(True),
        next_obs=obs + 1.0,
    )
    state = SimpleNamespace(collector_state=None, last_rollout=rollout)
    rows, actions, rewards, next_rows, done = sample_measurement_batch(
        state, jax.random.PRNGKey(0), None, 6
    )
    assert jnp.array_equal(rows, obs.reshape(8, 3)[:6])
    assert jnp.array_equal(next_rows, rows + 1.0)
    assert actions.shape == rewards.shape == (6, 1)
    assert done[:, 0].tolist() == [False, False, True, False, False, True]


def test_the_effective_rank_leaves_out_one_percent_of_the_spectrum():
    """Kumar et al. (2021) take delta = 0.01: the first of the singular values
    98.5 and 1.5 holds 98.5% of the mass, short of 99%, so the rank is 2."""
    assert float(srank(jnp.diag(jnp.array([98.5, 1.5])))) == 2.0


def test_a_unit_is_dormant_under_a_fortieth_of_the_mean_activation():
    """Catches the dormancy threshold's default moving: of units at 0.02 and
    0.1 of a layer's mean activation (the mean of these four is 1), only the
    first is under tau = 0.025, the threshold the module takes from EVAREST."""
    feats = jnp.array([[0.02, 0.1, 1.94, 1.94]])
    assert float(dormant_fraction(feats)) == 0.25


def test_the_bias_decomposition_hands_its_target_function_the_batch():
    """Catches the target function reading the wrong columns: it gets the
    measurement batch's observations and actions, one row per step."""
    obs, flags = 2.0 * jnp.ones((2, 2, 3)), jnp.zeros((2, 2), dtype=bool)
    rollout = Transition(
        obs=obs,
        action=jnp.ones((2, 2, 1)),
        reward=jnp.ones((2, 2)),
        terminated=flags,
        truncated=flags,
        next_obs=obs,
    )
    seen = {}

    def target_and_predictions(state, batch, key):
        seen.update(batch)
        return jnp.zeros(4), jnp.zeros(4)

    state = SimpleNamespace(collector_state=None, last_rollout=rollout)
    BiasVoreDecomposition(value_target_fn=target_and_predictions).eval_metrics(
        state, None, jax.random.PRNGKey(0), None
    )
    np.testing.assert_array_equal(seen["observations"], obs.reshape(4, 3))
    np.testing.assert_array_equal(seen["actions"], jnp.ones((4, 1)))


# --------------------------------------------------------------------------
# On PPO, through the exposed rollout
# --------------------------------------------------------------------------


def _train_ppo_with_extensions(extensions, n_steps=32):
    agent = PPO(
        env_id="CartPole-v1",
        n_envs=2,
        actor_architecture=("16", "relu"),
        critic_architecture=("16", "relu"),
        n_steps=n_steps,
        batch_size=n_steps,
        n_epochs=1,
        expose_recent_rollout=True,
        extensions=extensions,
    )
    return agent.train(seed=42, n_timesteps=128, logging_config=EVALUATE)


def test_critic_diagnostics_and_decomposition_compose_on_ppo():
    """Both fold into PPO's eval_metrics phase together: the Cond/* and
    EVarEst/* keys are among the evaluations ``train`` returns."""
    out = _train_ppo_with_extensions(
        [
            CriticDiagnostics(on_policy_batch=16),
            BiasVoreDecomposition(on_policy_batch=16),
        ]
    )
    # ``train`` returns ``(state, metrics)``.
    assert isinstance(out, tuple) and len(out) == 2
    _, metrics = out
    for key in COND_METRIC_KEYS + EVAREST_DECOMP_KEYS:
        assert key in metrics, f"missing {key!r}; got {list(metrics)}"


def test_bias_vore_penalty_alpha_nonhalf_runs():
    """alpha=0.3 ⇒ non-zero penalty; PPO still trains end-to-end."""
    _, metrics = _train_ppo_with_extensions(
        [BiasVorePenalty(alpha=0.3, loss_scale=0.5)]
    )
    assert metrics is not None


@pytest.mark.parametrize("name", ["PPO", "AVG"])  # on-policy, incremental
def test_an_agent_keeps_its_rollout_for_the_measurements_unasked(name):
    """Contract: an on-policy or incremental agent keeps its last rollout
    when an extension reads it, without expose_recent_rollout: every
    evaluation carries every Cond/ and EVarEst/ key, finite."""
    case = CASES[name]
    agent = case.cls(
        env_id=case.envs[-1],
        n_envs=2,
        **case.kwargs,
        extensions=(CriticDiagnostics(), BiasVoreDecomposition()),
    )
    _, metrics = agent.train(
        seed=0, n_timesteps=case.n_timesteps, logging_config=EVALUATE_OFTEN
    )
    evaluated = np.asarray(metrics["timestep"]) >= 0
    assert evaluated.any()
    for key in COND_METRIC_KEYS + EVAREST_DECOMP_KEYS:
        assert np.isfinite(np.asarray(metrics[key])[evaluated]).all(), key


def test_critic_diagnostics_alone_keep_the_rollout_they_read():
    """Contract: CriticDiagnostics asks an on-policy agent to keep its last
    rollout without BiasVoreDecomposition beside it (which asks for it too),
    and without expose_recent_rollout: its Cond/ keys are finite."""
    case = CASES["PPO"]
    agent = case.cls(
        env_id=case.envs[-1],
        n_envs=2,
        **case.kwargs,
        extensions=(CriticDiagnostics(),),
    )
    _, metrics = agent.train(
        seed=0, n_timesteps=case.n_timesteps, logging_config=EVALUATE_OFTEN
    )
    evaluated = np.asarray(metrics["timestep"]) >= 0
    assert evaluated.any()
    for key in COND_METRIC_KEYS:
        assert key in metrics, key
        assert np.isfinite(np.asarray(metrics[key])[evaluated]).all(), key


@pytest.mark.parametrize("extension", [CriticDiagnostics, BiasVoreDecomposition])
def test_a_replay_agents_measurements_read_its_own_replay(extension):
    """Contract (docs/guide/extensions.md, "Measuring a replay agent's
    critic"): without buffer=, a replay agent's measurements sample its
    replay. Given nothing to read, they logged nothing."""
    agent = SAC("Pendulum-v1", learning_starts=64, extensions=(extension(),))
    logging = LoggingConfig(log_frequency=128, backends=())
    _, evaluations = agent.train(seed=0, n_timesteps=128, logging_config=logging)
    key = "Cond/critic_srank" if extension is CriticDiagnostics else "EVarEst/mse"
    assert np.all(np.isfinite(np.asarray(evaluations[key])))


def test_an_agent_with_neither_replay_nor_rollout_refuses_the_measurements():
    """Contract: without a replay or a kept rollout (APG), the measurements
    have no steps to read: the agent refuses them, naming stored_steps."""
    for extension in (CriticDiagnostics(), BiasVoreDecomposition()):
        with pytest.raises(MissingCapability) as refusal:
            APG("Pendulum-v1", extensions=(extension,))
        assert "stored_steps" in refusal.value.missing[type(extension).__name__]


# --------------------------------------------------------------------------
# Every metric against its closed form
# --------------------------------------------------------------------------
#: Live units' activation: under the dormancy threshold unless normalised
#: by the layer's mean.
LIVE = 0.1
#: The critic's features are the observations of a (T=4, n_envs=2) rollout,
#: rows LIVE (e_0, e_1, e_2, e_0) then zeros: rank 3 (each step's rows,
#: read apart, give four equal singular values), one dead unit of 4; its
#: parameters have norm 5; the residual (0.5, -3.5, ...) has mean -1.5 and
#: variance 4.
CLOSED_FORM = {
    "Cond/critic_srank": 3.0,
    "Cond/critic_dormant_frac": 0.25,
    "Cond/critic_feat_norm": 4 * LIVE / 8,
    "Cond/critic_weight_norm": 5.0,
    "EVarEst/bias_sq": 2.25,
    "EVarEst/var_resid": 4.0,
    "EVarEst/mse": 6.25,
    "EVarEst/abs_bias": 1.5,
}


def test_every_metric_has_a_closed_form():
    assert set(CLOSED_FORM) == set(COND_METRIC_KEYS + EVAREST_DECOMP_KEYS)


@pytest.mark.parametrize("key", COND_METRIC_KEYS + EVAREST_DECOMP_KEYS)
def test_a_metric_takes_its_closed_form(key):
    rows = jnp.zeros((8, 4)).at[jnp.arange(4), jnp.array([0, 1, 2, 0])].set(LIVE)
    obs, flags = rows.reshape(4, 2, 4), jnp.zeros((4, 2), dtype=bool)
    rollout = Transition(
        obs=obs,
        action=jnp.zeros((4, 2, 1)),
        reward=jnp.zeros((4, 2)),
        terminated=flags,
        truncated=flags,
        next_obs=obs,
    )
    critic = SimpleNamespace(
        params={"w": jnp.array([3.0, 4.0])}, apply_fn=lambda _, x, method: x[None]
    )
    state = SimpleNamespace(
        collector_state=None, last_rollout=rollout, critic_state=critic
    )
    residual = jnp.tile(jnp.array([0.5, -3.5]), 4)
    extensions = (
        CriticDiagnostics(critic_loc="critic", concat_action=False),
        BiasVoreDecomposition(value_target_fn=lambda *_: (jnp.zeros(8), residual)),
    )
    key0 = jax.random.PRNGKey(0)
    metrics = {
        k: v
        for e in extensions
        for k, v in e.eval_metrics(state, None, key0, None).items()
    }
    assert float(metrics[key]) == pytest.approx(CLOSED_FORM[key], rel=1e-6)


def test_a_cnn_critic_reads_the_observation_alone():
    """A CNN state-value critic refuses an input one column wide too (the
    action appended), where an MLP builds other shapes: the instrumentation
    reads it as a state-value critic all the same."""
    env, params = gymnax.make("CartPole-v1")
    env_config = EnvironmentConfig(env, params, n_envs=1, continuous=False)
    network = NetworkConfig(("8", "relu"), ("8", "relu"), cnn_image_shape=(2, 2, 1))
    adam = OptimizerConfig(learning_rate=1e-3)
    key = jax.random.PRNGKey(0)
    _, critic = get_initialized_actor_critic(
        key, env_config, adam, adam, network, continuous=False, num_critics=1
    )
    assert not critic_takes_action(critic, jnp.zeros((2, 4)), jnp.zeros((2, 1)), key)


def test_the_q_residual_bootstraps_on_sacs_next_action_sample():
    """BiasVoreDecomposition's Q-critic residual: prediction minus scale r +
    gamma (1 - d)(min_i Q_i(s', a') - alpha log pi(a' | s')), its a' and
    log-probability SAC's sample_next_actions on the residual's key, with
    a two-dimensional action (Reacher)."""
    env, params = gymnax.make("Reacher-misc")
    env_config = EnvironmentConfig(env, params, n_envs=1, continuous=True)
    network = NetworkConfig(("8", "relu"), ("8", "relu"), squash=True)
    adam = OptimizerConfig(learning_rate=1e-3)
    init_key, data_key, key = jax.random.split(jax.random.PRNGKey(0), 3)
    actor, critic = get_initialized_actor_critic(
        init_key, env_config, adam, adam, network, True, True, True, num_critics=2
    )
    alpha = SimpleNamespace(params={"log_alpha": jnp.log(0.3)})
    agent_state = SimpleNamespace(actor_state=actor, critic_state=critic, alpha=alpha)
    keys = jax.random.split(data_key, 5)
    obs, next_obs = (jax.random.normal(k, (6, 8)) for k in keys[:2])
    act = jax.random.uniform(keys[2], (6, 2), minval=-1.0, maxval=1.0)
    reward = jax.random.normal(keys[3], (6, 1))
    done = (jax.random.uniform(keys[4], (6, 1)) < 0.5).astype(jnp.float32)
    ext = BiasVoreDecomposition(gamma=0.9, reward_scale=2.0)
    residual = ext._td_residual(agent_state, (obs, act, reward, next_obs, done), key)

    from ajax.agents.SAC.SAC import sample_next_actions

    next_act, log_prob = sample_next_actions(actor, next_obs, key)

    def value(x: jax.Array) -> jax.Array:
        return critic.apply_fn(critic.params, x)

    next_q = value(jnp.concatenate([next_obs, next_act], -1)).min(0)
    target = 2.0 * reward + 0.9 * (1.0 - done) * (next_q - 0.3 * log_prob)
    expected = value(jnp.concatenate([obs, act], -1)) - target
    assert jnp.allclose(residual, expected, atol=1e-6)


def test_the_decomposition_measures_the_target_the_agent_fits():
    """Bug caught: the decomposition kept gamma 0.99 and reward scale 1 on
    SAC(gamma=0.95, reward_scale=2), logging bias for a target SAC never
    fits. Contract (class docstring): it reads the agent's gamma and
    reward_scale, a value given to the extension wins, and an agent that
    passes neither (PPO) keeps 0.99 and 1."""
    sac = SAC("Pendulum-v1", gamma=0.95, reward_scale=2.0)
    given = BiasVoreDecomposition(gamma=0.5)
    loop, _ = sac.make_context(8, extensions=(BiasVoreDecomposition(), given))
    bound, kept = loop.extensions.extensions
    assert (bound.gamma, bound.reward_scale) == (0.95, 2.0)
    assert (kept.gamma, kept.reward_scale) == (0.5, 2.0)
    ppo_loop, _ = PPO("Pendulum-v1", gamma=0.9).make_context(
        8, extensions=(BiasVoreDecomposition(),)
    )
    (on_policy,) = ppo_loop.extensions.extensions
    assert (on_policy.gamma, on_policy.reward_scale) == (0.99, 1.0)


# --------------------------------------------------------------------------
# The old name
# --------------------------------------------------------------------------


def test_the_old_name_warns_and_gives_the_same_class():
    """Contract (CHANGELOG, Unreleased): ConditioningMetrics, the extension's
    name before CriticDiagnostics, still imports until a later release. The
    import warns (FutureWarning) naming CriticDiagnostics and gives that
    class."""
    with pytest.warns(FutureWarning, match="CriticDiagnostics"):
        from ajax.extensions.instrumentation import ConditioningMetrics
    assert ConditioningMetrics is CriticDiagnostics

"""ResearchDiagnostics (ajax.extensions.diagnostics), the window means it
turns on (LoggingConfig.training_metrics), CriticDiagnostics' interval and
the run's cost record (agent.run_stats), each against its documented
meaning (docs/guide/logging.md, "The research set").
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax.training.train_state import TrainState

from ajax import DQN, PPO, SAC, TD3
from ajax.extensions.base import ExtensionContext
from ajax.extensions.diagnostics import ResearchDiagnostics, second_moment_roots
from ajax.extensions.instrumentation import COND_METRIC_KEYS, CriticDiagnostics
from ajax.logging.wandb_logging import LoggingConfig
from tests.agents.test_logging_is_neutral import training_leaves

NET = ("16", "relu")


def tiny_sac(*extensions: Any) -> SAC:
    return SAC(
        "Pendulum-v1",
        n_envs=1,
        actor_architecture=NET,
        critic_architecture=NET,
        learning_starts=11,
        batch_size=8,
        buffer_size=64,
        policy_update_start=0,
        extensions=extensions,
    )


def logged(agent: Any, n_timesteps: int, every: int, **logging: Any) -> dict:
    """The run's evaluations, one row per log, of seed 0."""
    config = LoggingConfig(log_frequency=every, backends=(), **logging)
    _, rows = agent.train(
        seed=0, n_timesteps=n_timesteps, num_episode_test=2, logging_config=config
    )
    return {name: np.asarray(values)[0] for name, values in rows.items()}


# --------------------------------------------------------------------------
# Window means
# --------------------------------------------------------------------------

#: SAC's first update comes at step 11 (learning_starts): the window of
#: steps 1-8 holds no update, that of steps 9-16 six, the two others eight.
WINDOW_STEPS, WINDOW = 32, 8


@pytest.fixture(scope="module")
def every_update() -> dict:
    """Each step's training metrics: a log at every step, so that each
    row's value is one update's whichever convention logs it."""
    return logged(tiny_sac(), WINDOW_STEPS, 1)


@pytest.mark.parametrize("metric", ["value/critic_loss", "temperature/alpha"])
def test_a_window_mean_is_the_mean_of_the_updates_since_the_last_log(
    every_update: dict, metric: str
) -> None:
    """Catches a window that keeps the last value, counts the steps without
    an update as zeros, or is not emptied at a log."""
    rows = logged(tiny_sac(), WINDOW_STEPS, WINDOW, training_metrics="mean")

    per_window = every_update[metric].reshape(4, WINDOW)
    assert np.isnan(per_window[1, :2]).all()  # steps 9 and 10: no update yet
    assert np.isfinite(per_window[1, 2:]).all()
    assert np.isnan(rows[metric][0])
    np.testing.assert_allclose(
        rows[metric][1:], np.nanmean(per_window[1:], axis=1), rtol=1e-4
    )


def test_training_metrics_are_the_last_updates_unless_asked_otherwise(
    every_update: dict,
) -> None:
    """Catches the default convention moving under the downstream readers."""
    rows = logged(tiny_sac(), WINDOW_STEPS, WINDOW)

    last_of_window = every_update["value/critic_loss"].reshape(4, WINDOW)[:, -1]
    np.testing.assert_allclose(rows["value/critic_loss"], last_of_window, rtol=1e-4)


def test_the_research_set_logs_window_means_and_each_episodes_return(
    every_update: dict,
) -> None:
    """Catches the extension ceasing to be the one switch: a study that adds
    it alone would log last values, or no per-episode returns."""
    rows = logged(tiny_sac(ResearchDiagnostics()), WINDOW_STEPS, WINDOW)

    per_window = every_update["value/critic_loss"].reshape(4, WINDOW)
    np.testing.assert_allclose(
        rows["value/critic_loss"][1:], np.nanmean(per_window[1:], axis=1), rtol=1e-4
    )
    assert rows["Eval/episode returns"].shape == (4, 2)


def test_an_unknown_training_metrics_convention_is_refused() -> None:
    with pytest.raises(ValueError, match="training_metrics"):
        LoggingConfig(backends=(), training_metrics="median")


# --------------------------------------------------------------------------
# The update's diagnostics
# --------------------------------------------------------------------------


def q_network_state(weight: float) -> SimpleNamespace:
    """An agent state whose only network is a Q-network (DQN's layout)."""
    return SimpleNamespace(
        actor_state=SimpleNamespace(params={"w": jnp.full(3, weight)})
    )


CONTEXT = ExtensionContext(step=jnp.asarray(0), rng=jax.random.PRNGKey(0))


def test_the_target_statistics_and_terminal_rate_are_the_batchs() -> None:
    """Catches a variance logged as the std, and truncations or the whole
    done flag counted as terminations."""
    target = jnp.array([[1.0], [3.0], [5.0], [7.0]])
    batch = {"terminated": jnp.array([[1.0], [0.0], [0.0], [0.0]])}

    same_target, metrics, _ = ResearchDiagnostics().on_target(
        q_network_state(0.0), (), batch, target, CONTEXT
    )

    np.testing.assert_array_equal(same_target, target)
    assert float(metrics["diagnostics/target_mean"]) == pytest.approx(4.0)
    assert float(metrics["diagnostics/target_std"]) == pytest.approx(5.0**0.5)
    assert float(metrics["diagnostics/terminal_rate"]) == pytest.approx(0.25)


def test_an_agent_without_an_actor_of_its_own_logs_no_actor_or_bias_metric() -> None:
    """Catches DQN logging its Q-network's step as an actor's."""
    rows = logged(
        DQN(
            "CartPole-v1",
            architecture=NET,
            learning_starts=8,
            batch_size=8,
            buffer_size=64,
            extensions=(ResearchDiagnostics(),),
        ),
        32,
        16,
    )

    assert "diagnostics/target_mean" in rows
    assert "diagnostics/actor_update_norm" not in rows
    assert "diagnostics/critic_output_bias" not in rows
    assert any(
        name.startswith("diagnostics/sqrt_second_moment/critic/") for name in rows
    )
    assert not any("sqrt_second_moment/actor/" in name for name in rows)


def test_beside_a_critic_head_no_output_bias_is_logged() -> None:
    """Catches the mean bias of HL-Gauss's logits logged as the constant
    every value carries: under a critic head the value layer outputs logits."""
    from ajax.extensions.classification import HLGaussCritic

    head = HLGaussCritic(v_min=-100.0, v_max=100.0, num_bins=21)
    rows = logged(tiny_sac(ResearchDiagnostics(), head), 32, 16)

    assert "diagnostics/target_mean" in rows
    assert "diagnostics/critic_output_bias" not in rows


ITERATION = 2 * 16  # PPO's env steps per iteration below


def tiny_ppo() -> PPO:
    return PPO(
        "Pendulum-v1",
        n_envs=2,
        n_steps=16,
        batch_size=16,
        n_epochs=1,
        actor_architecture=NET,
        critic_architecture=NET,
        extensions=(ResearchDiagnostics(),),
    )


def test_the_actor_update_norm_and_output_bias_are_the_trained_networks() -> None:
    """Catches a norm taken against the wrong reference (the initial
    parameters, the critic's) and a bias read from another layer: PPO's
    third iteration logs the distance its second moved the actor, and the
    value layer's bias as its second left it."""
    config = LoggingConfig(log_frequency=ITERATION, backends=())

    def trained(iterations: int) -> Any:
        return tiny_ppo().train(
            seed=0,
            n_timesteps=iterations * ITERATION,
            total_timesteps=3 * ITERATION,
            num_episode_test=1,
            logging_config=config,
        )

    (first, _), (second, _), (_, rows) = trained(1), trained(2), trained(3)

    moved = jax.tree.map(
        lambda new, old: np.sum(np.square(new - old)),
        second.actor_state.params,
        first.actor_state.params,
    )
    np.testing.assert_allclose(
        np.asarray(rows["diagnostics/actor_update_norm"])[0, -1],
        np.sqrt(sum(jax.tree.leaves(moved))),
        rtol=1e-4,
    )
    bias = second.critic_state.params["params"]["ensemble"]["model"]["bias"]
    np.testing.assert_allclose(
        np.asarray(rows["diagnostics/critic_output_bias"])[0, -1],
        np.mean(bias),
        rtol=1e-4,
        atol=1e-7,
    )


def test_the_second_moment_root_is_adams_after_one_known_gradient() -> None:
    """Catches the first moment read for the second, and a missing root:
    after one step on gradient g from zero moments, Adam's second moment is
    (1 - b2) g^2, so its root is sqrt(1 - b2) |g|."""
    params = {"dense": {"kernel": jnp.ones((2, 2)), "bias": jnp.zeros(2)}}
    gradient = {
        "dense": {"kernel": jnp.full((2, 2), 3.0), "bias": jnp.array([-1.0, 5.0])}
    }
    state = TrainState.create(
        apply_fn=None, params=params, tx=optax.adam(1e-3, b2=0.99)
    ).apply_gradients(grads=gradient)

    roots = second_moment_roots(state)

    assert roots.keys() == {"dense/kernel", "dense/bias"}
    assert float(roots["dense/kernel"]) == pytest.approx(0.1 * 3.0, rel=1e-5)
    assert float(roots["dense/bias"]) == pytest.approx(0.1 * 3.0, rel=1e-5)  # mean |g|


def test_an_optimiser_without_moments_has_no_second_moment_root() -> None:
    state = TrainState.create(
        apply_fn=None, params={"w": jnp.ones(2)}, tx=optax.sgd(1e-3)
    )

    assert second_moment_roots(state) == {}


# --------------------------------------------------------------------------
# Neutrality
# --------------------------------------------------------------------------

BUILDS = {
    "SAC": lambda *extensions: tiny_sac(*extensions),
    # A delayed actor: its kept metrics are a slot on the state too.
    "TD3": lambda *extensions: TD3(
        "Pendulum-v1",
        n_envs=1,
        actor_architecture=NET,
        critic_architecture=NET,
        learning_starts=11,
        batch_size=8,
        buffer_size=64,
        extensions=extensions,
    ),
    "PPO": lambda *extensions: PPO(
        "Pendulum-v1",
        n_envs=2,
        n_steps=16,
        batch_size=16,
        n_epochs=1,
        actor_architecture=NET,
        critic_architecture=NET,
        extensions=extensions,
    ),
}


@pytest.mark.parametrize("name", sorted(BUILDS))
def test_a_run_logging_the_research_set_trains_as_the_plain_run_unlogged(
    name: str,
) -> None:
    """Catches a diagnostic that writes into what training reads (a target
    changed on its way through, a key drawn from the training stream), and a
    window that changes which updates run. TD3: a window built before the
    slot a delayed actor keeps its metrics in, which fails to compile."""
    plain, _ = BUILDS[name]().train(seed=0, n_timesteps=64, logging_config=None)
    logging = LoggingConfig(log_frequency=32, backends=())
    research, rows = BUILDS[name](ResearchDiagnostics(), CriticDiagnostics()).train(
        seed=0, n_timesteps=64, num_episode_test=1, logging_config=logging
    )

    assert np.isfinite(np.asarray(rows["diagnostics/target_mean"])[0, -1])
    expected = training_leaves(plain)
    actual = training_leaves(research)
    for path, value in expected.items():
        if "extension_states" in path:
            continue
        np.testing.assert_allclose(actual[path], value, rtol=1e-5, err_msg=path)


# --------------------------------------------------------------------------
# CriticDiagnostics' interval
# --------------------------------------------------------------------------


def test_critic_diagnostics_measures_at_one_evaluation_in_every() -> None:
    """Catches an interval that skips the first evaluation, measures at the
    others, or changes what the measured evaluations log."""
    each = logged(tiny_sac(CriticDiagnostics()), 32, 8)
    sparse = logged(tiny_sac(CriticDiagnostics(every=3)), 32, 8)

    for metric in COND_METRIC_KEYS:
        np.testing.assert_allclose(
            sparse[metric][[0, 3]], each[metric][[0, 3]], rtol=1e-5
        )
        assert np.isnan(sparse[metric][[1, 2]]).all()


def test_critic_diagnostics_refuses_an_interval_below_one() -> None:
    with pytest.raises(ValueError, match="every"):
        CriticDiagnostics(every=0)


# --------------------------------------------------------------------------
# The run's cost record
# --------------------------------------------------------------------------


def test_train_records_what_the_call_cost() -> None:
    """Catches steps counted for one seed of several, and the host peak read
    in the wrong unit (bytes on macOS, kilobytes on Linux): a Python process
    that imported JAX holds between 0.1 and 100 GB."""
    agent = tiny_sac()

    agent.train(seed=[0, 1], n_timesteps=16, logging_config=None)

    stats = agent.run_stats
    assert stats["steps"] == 32
    assert stats["seconds"] > 0
    assert stats["seconds_per_step"] == pytest.approx(stats["seconds"] / 32)
    assert 0.1 < stats["peak_host_gb"] < 100

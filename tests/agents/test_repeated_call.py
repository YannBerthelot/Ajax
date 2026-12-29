"""A train call repeated with the same arguments on the same agent reuses the
program the first call built.

Contract (ActorCritic.train): the training program depends on the agent's
settings and the call's arguments only, so a second call identical to the
first has nothing to trace, lower or compile. The bug this guards: a train
that builds a new jitted function each call (or vmaps one outside a jit)
retraces, lowers and loads its program again every call, which JAX's
in-memory cache cannot see: on bob's L40S about 2.7 s of a 3.6 s repeated
SAC call (ajax-scratch/2026-12-28-pallas-profile/FINDINGS.md). The
persistent compile cache hides it from a count of compile misses, so this
counts JAX's own trace, lowering and compile events.
"""

from __future__ import annotations

from typing import Any, Callable

import jax
import jax.numpy as jnp
import pytest

from ajax import PPO, SAC
from ajax.agents import loop as loop_module
from ajax.checkpoint import load_checkpoint, save_checkpoint
from ajax.logging.wandb_logging import LoggingConfig

#: Every program JAX traces, lowers or compiles reports one of these
#: (jax._src.dispatch), a persistent-cache hit included.
BUILD_EVENTS = (
    "/jax/core/compile/jaxpr_trace_duration",
    "/jax/core/compile/jaxpr_to_mlir_module_duration",
    "/jax/core/compile/backend_compile_duration",
)
builds: list[str] = []


def record_build(event: str, duration_secs: float, **_: str | int) -> None:
    if event in BUILD_EVENTS:
        builds.append(event)


jax.monitoring.register_event_duration_secs_listener(record_build)


def tiny_sac(**fields: Any) -> SAC:
    settings: dict[str, Any] = {
        "n_envs": 1,
        "buffer_size": 64,
        "batch_size": 8,
        "learning_starts": 8,
        "policy_update_start": 8,
        "alpha_update_start": 8,
        "actor_architecture": ("8", "relu"),
        "critic_architecture": ("8", "relu"),
    }
    return SAC("Pendulum-v1", **{**settings, **fields})


def tiny_ppo() -> PPO:
    return PPO(
        "CartPole-v1",
        n_envs=2,
        n_steps=8,
        batch_size=8,
        n_epochs=1,
        actor_architecture=("8", "tanh"),
        critic_architecture=("8", "tanh"),
    )


def quiet_logging() -> LoggingConfig:
    """Evaluations and their logs, no backend and nothing printed."""
    return LoggingConfig(log_frequency=16, backends=())


def builds_of(call: Callable[[], Any]) -> list[str]:
    before = len(builds)
    jax.block_until_ready(call())
    return builds[before:]


CALLS: dict[str, tuple[Callable[[], Any], dict[str, Any]]] = {
    "SAC": (tiny_sac, {"logging_config": None}),
    "SAC logged": (tiny_sac, {"logging_config": quiet_logging}),
    "SAC swept": (tiny_sac, {"logging_config": None, "sweep": {"tau": [0.005, 0.01]}}),
    "PPO": (tiny_ppo, {"logging_config": None}),
}


#: Not reused yet: a sweep builds each member's train function inside the
#: vmap's trace.
NOT_YET: set[str] = set()


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(name, marks=pytest.mark.xfail(strict=True, reason="rebuilt"))
        if name in NOT_YET
        else name
        for name in sorted(CALLS)
    ],
)
def test_a_repeated_call_builds_no_program(name: str) -> None:
    make_agent, options = CALLS[name]
    agent = make_agent()

    def call() -> Any:
        given = {k: v() if callable(v) else v for k, v in options.items()}
        return agent.train(seed=[0, 1], n_timesteps=32, num_episode_test=1, **given)

    builds_of(call)
    assert builds_of(call) == []


def test_a_repeated_resumed_call_builds_no_program() -> None:
    """Resuming twice from copies of one state is the same call twice. (The
    next segment of a run is not: its start timestep is a constant of its
    program, the warm-up ticks left before learning_starts and the planned
    ticks' timesteps among them, so it builds a program of its own.)"""
    agent = tiny_sac()
    state, _ = agent.train(
        seed=[0, 1], n_timesteps=16, total_timesteps=64, logging_config=None
    )

    def resume() -> Any:
        return agent.train(
            seed=[0, 1],
            n_timesteps=16,
            total_timesteps=64,
            logging_config=None,
            initial_state=jax.tree.map(jnp.copy, state),
        )

    builds_of(resume)
    assert builds_of(resume) == []


def test_a_reused_logged_program_reports_to_its_own_call(monkeypatch) -> None:
    """The bug: a kept program whose callbacks closed over the first call's
    progress, printer and run ids would report the second call to them.
    on_progress reaches 1.0 for each member at a call's end, on_evaluation
    gets each member's evaluations (LoggingConfig), and the backends get
    them under the call's run ids (agent.run_ids)."""
    sent: list[str] = []
    monkeypatch.setattr(
        loop_module,
        "vmap_log",
        lambda metrics, index, run_ids: sent.append(run_ids[index]),
    )
    agent = tiny_sac()

    def call() -> tuple[list, list, list[str]]:
        progress: list = []
        evaluated: list = []
        config = LoggingConfig(
            log_frequency=16,
            backends=(),
            on_progress=lambda done, index: progress.append((float(done), int(index))),
            on_evaluation=lambda metrics, index: evaluated.append(int(index)),
        )
        jax.block_until_ready(
            agent.train(
                seed=[0, 1], n_timesteps=32, num_episode_test=1, logging_config=config
            )
        )
        return progress, evaluated, list(agent.run_ids)

    first_progress, first_evaluated, first_ids = call()
    reported = (len(first_progress), len(first_evaluated), len(sent))
    before = len(builds)
    progress, evaluated, run_ids = call()

    assert builds[before:] == []
    assert (len(first_progress), len(first_evaluated)) == reported[:2]
    assert {(1.0, 0), (1.0, 1)} <= set(progress)
    assert set(evaluated) == {0, 1}
    assert set(sent[reported[2] :]) == set(run_ids)
    assert not set(run_ids) & set(first_ids)


def test_a_setting_changed_between_calls_trains_the_new_one() -> None:
    """The bug: a program kept after a setting changed would train the old
    one. A different actor learning rate, same seed, steps the actor to
    other parameters."""
    agent = tiny_sac()

    def actor_params() -> Any:
        state, _ = agent.train(seed=[0], n_timesteps=32, logging_config=None)
        return jax.tree.leaves(state.actor_state.params)

    before = actor_params()
    agent.actor_optimizer_args = agent.actor_optimizer_args.replace(learning_rate=0.1)
    after = actor_params()

    assert any(not jnp.array_equal(a, b) for a, b in zip(before, after, strict=True))


def first_action(agent: SAC) -> Callable[[Any], Any]:
    """A jitted function of the agent's state, as an evaluation is: seed 0's
    action at a zero observation."""

    @jax.jit
    def act(state: Any) -> Any:
        policy = agent.policy(state, 0)
        action, _ = policy.act(jnp.zeros((1, 3)), policy.reset(1))
        return action

    return act


def test_a_call_resumed_from_a_loaded_checkpoint_builds_no_program(
    tmp_path: Any,
) -> None:
    """Resuming from the state a run saved and from its file, loaded, is the
    same call. The bug: load_checkpoint's 0-step train builds the
    optimisers' update rules and the networks' functions anew, static fields
    of the state that compare by identity, so the loaded state's treedef
    differed from the saved one's and the call traced its program again
    (ajax.agents.structure)."""
    agent = tiny_sac(replay_on_host=True)
    options: dict[str, Any] = {"total_timesteps": 64, "logging_config": None}
    state, _ = agent.train(seed=[0, 1], n_timesteps=16, **options)
    path = str(tmp_path / "run.pkl")
    save_checkpoint(state, path)

    def resume(start: Any) -> Callable[[], Any]:
        return lambda: agent.train(
            seed=[0, 1], n_timesteps=16, initial_state=start, **options
        )

    builds_of(resume(jax.tree.map(jnp.copy, state)))
    loaded = load_checkpoint(agent, path, total_timesteps=64)

    assert builds_of(resume(loaded)) == []


def test_a_jitted_function_of_the_state_compiles_once_across_a_load(
    tmp_path: Any,
) -> None:
    """A jit taking the state (an evaluation of agent.policy) finds its
    program for the state a run saved and for that state loaded. The bugs:
    the loaded state's update rules and network functions were other
    objects than the saved state's (its treedef differed), and its arrays
    were committed to their device where a fresh run's are not, so every
    evaluation compiled again after a load; on bob's L40S, the five
    per-seed evaluations of an adroithand-mjx chunk took about 30 s."""
    agent = tiny_sac()
    options: dict[str, Any] = {"total_timesteps": 64, "logging_config": None}
    state, _ = agent.train(seed=[0, 1], n_timesteps=16, **options)
    path = str(tmp_path / "run.pkl")
    save_checkpoint(state, path)
    act = first_action(agent)
    builds_of(lambda: act(state))
    loaded = load_checkpoint(agent, path, total_timesteps=64)

    assert builds_of(lambda: act(loaded)) == []


def test_a_jitted_function_of_the_state_compiles_once_across_a_resume() -> None:
    """The state of a fresh call and of the call resuming it take the same
    jitted program. The bug: a fresh call returned its counters (the
    networks' steps, the timestep) weakly typed, a resumed call strong, so
    a jitted evaluation compiled again after the first resume."""
    agent = tiny_sac()
    options: dict[str, Any] = {"total_timesteps": 64, "logging_config": None}
    state, _ = agent.train(seed=[0, 1], n_timesteps=16, **options)
    act = first_action(agent)
    builds_of(lambda: act(state))
    resumed, _ = agent.train(
        seed=[0, 1],
        n_timesteps=16,
        initial_state=jax.tree.map(jnp.copy, state),
        **options,
    )

    assert builds_of(lambda: act(resumed)) == []

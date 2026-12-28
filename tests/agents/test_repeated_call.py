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


#: Not reused yet: a logged call's callbacks close over that call's own
#: progress, printer and run ids, and a sweep builds each member's train
#: function inside the vmap's trace.
NOT_YET = {"SAC logged", "SAC swept"}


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

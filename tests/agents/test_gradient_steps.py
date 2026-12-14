"""A replay agent's gradient steps (ReplayAgent.gradient_steps and
gradient_steps_repeat).

Contract, from ReplayAgent's docstring and the papers it cites (SB3's
gradient_steps; the replay ratio of D'Oro et al., 2023; REDQ, Chen et al.,
2021, Algorithm 1):

- each tick that trains runs G = gradient_steps updates: the critics step G
  times; under "update" the actor and the temperature step G times too,
  under "critic" once, on the tick's last update;
- the tick's G updates read G batches, each sampled for its own update;
- each update is a whole update for the extensions: their on_target and
  critic_objective run on every one, and the state on_target returns
  carries over to the next (an objective or a KPI with memory, the EVarEst
  study's T14);
- an evaluation logs the tick's last update;
- the extensions' post_update runs once a tick, after its last update;
- a run checkpointed mid-run and resumed trains as the uninterrupted run;
- gradient_steps below 1, and "critic" on an agent with no actor step to
  leave out (DQN), are refused as the agent is built.

G = 1, the default, runs the update it ran before the option: the exact-output
pins (tests/exact_pins.py) hold that. The step counts are compared with the
same run at G = 1 (a metamorphic relation), so that no test reads the warm-up's
arithmetic off the loop.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import ajax
from ajax.checkpoint import restore_into, save_checkpoint
from ajax.extensions.base import Extension
from ajax.logging.wandb_logging import LoggingConfig
from tests.probing.readouts import differing_leaves

G = 3
SAC: dict[str, Any] = {
    "env_id": "Pendulum-v1",
    "actor_architecture": ("8", "relu"),
    "critic_architecture": ("8", "relu"),
    "buffer_size": 64,
    "batch_size": 4,
    "learning_starts": 4,
    # SAC's actor and temperature wait 2,000 steps by default.
    "policy_update_start": 0,
    "alpha_update_start": 0,
}


def step_counts(**kwargs: Any) -> tuple[int, int, int]:
    """The optimiser steps of the critics, the actor and the temperature
    after 8 env steps (5 ticks that train at G = 1)."""
    state: Any
    state, _ = ajax.SAC(**SAC, **kwargs).train(
        seed=[0], n_timesteps=8, logging_config=None
    )
    trained = (state.critic_state, state.actor_state, state.alpha)
    critic, actor, alpha = (int(np.asarray(s.step)[0]) for s in trained)
    return critic, actor, alpha


@pytest.fixture(scope="module")
def one_update_a_tick() -> tuple[int, int, int]:
    return step_counts()


@pytest.mark.parametrize("repeat, actor_steps", [("update", G), ("critic", 1)])
def test_the_critics_step_g_times_a_tick_and_the_actor_as_its_form_says(
    repeat: str, actor_steps: int, one_update_a_tick: tuple[int, int, int]
) -> None:
    """Catches the gradient steps run once (the option dropped), the actor
    stepped on every update under "critic", or not even on the last."""
    critic, actor, alpha = one_update_a_tick
    assert critic == actor == alpha > 0
    counts = step_counts(gradient_steps=G, gradient_steps_repeat=repeat)
    assert counts == (G * critic, actor_steps * actor, actor_steps * alpha)


@dataclass(frozen=True)
class RecordBatches(Extension):
    """Records the observations of every batch the critics' loss reads, and
    every post_update, adding nothing to the loss or the state."""

    name: str = "record_batches"

    def init_state(self, agent_state: Any, rng: jax.Array) -> Any:
        return jnp.zeros(())

    def critic_loss(self, agent_state, ext_state, batch, context):  # type: ignore[no-untyped-def]
        jax.debug.callback(BATCHES.append, batch["observations"], ordered=True)
        return jnp.zeros(())

    def post_update(self, agent_state, ext_state, context):  # type: ignore[no-untyped-def]
        jax.debug.callback(POST_UPDATES.append, context.step, ordered=True)
        return agent_state, ext_state


BATCHES: list[Any] = []
POST_UPDATES: list[Any] = []


@pytest.fixture(scope="module")
def one_tick_recorded() -> tuple[list[np.ndarray], list[int]]:
    """A run of 16 env steps whose last tick alone trains (learning_starts
    16), with G updates there: the batches and post_updates it records."""
    BATCHES.clear()
    POST_UPDATES.clear()
    kwargs = {**SAC, "learning_starts": 16, "extensions": (RecordBatches(),)}
    ajax.SAC(**kwargs, gradient_steps=G, gradient_steps_repeat="critic").train(
        seed=[0], n_timesteps=16, logging_config=None
    )
    jax.effects_barrier()
    batches = [np.asarray(b) for b in BATCHES]
    return batches, [int(np.asarray(s).ravel()[0]) for s in POST_UPDATES]


def test_each_gradient_step_reads_a_batch_of_its_own(
    one_tick_recorded: tuple[list[np.ndarray], list[int]],
) -> None:
    """Catches the steps sharing one batch, or one key (SAC's
    num_critic_updates are the same-batch steps)."""
    batches, _ = one_tick_recorded
    assert len(batches) == G
    for i in range(G):
        for j in range(i):
            assert not np.array_equal(batches[i], batches[j]), (i, j)


def test_the_extensions_post_update_runs_once_a_tick_after_its_last_update(
    one_tick_recorded: tuple[list[np.ndarray], list[int]],
) -> None:
    """Catches post_update folded after every gradient step: JSRL would then
    evaluate, MEW anneal and PhiRefresh refit G times on one env step."""
    _, post_updates = one_tick_recorded
    assert post_updates == [16]


@dataclass(frozen=True)
class Tally(Extension):
    """Counts its on_target calls in its own state, which it logs, and
    records each critic_objective call; the targets and the loss stay the
    agent's."""

    name: str = "tally"

    def init_state(self, agent_state: Any, rng: jax.Array) -> Any:
        return jnp.zeros(())

    def on_target(self, agent_state, ext_state, batch, target, context):  # type: ignore[no-untyped-def]
        return target, {"tally/on_target": ext_state + 1}, ext_state + 1

    def critic_objective(self, predictions, targets, ext_state, context):  # type: ignore[no-untyped-def]
        jax.debug.callback(lambda: OBJECTIVES.append(1), ordered=True)
        return jnp.mean((predictions - targets) ** 2)


OBJECTIVES: list[int] = []


def tallied(gradient_steps: int) -> tuple[float, int, np.ndarray]:
    """After 12 env steps, evaluated every 4: Tally's count, its objective's
    calls and the counts the evaluations logged."""
    OBJECTIVES.clear()
    agent = ajax.SAC(
        **SAC,
        extensions=(Tally(),),
        gradient_steps=gradient_steps,
        gradient_steps_repeat="critic",
    )
    logging = LoggingConfig(log_frequency=4, backends=())
    state, out = agent.train(seed=[0], n_timesteps=12, logging_config=logging)
    jax.effects_barrier()
    count = float(np.asarray(state.ext_state[0]).ravel()[0])
    return count, len(OBJECTIVES), np.asarray(out["tally/on_target"]).ravel()


@pytest.fixture(scope="module")
def tallies() -> dict[int, tuple[float, int, np.ndarray]]:
    return {1: tallied(1), G: tallied(G)}


def test_every_gradient_step_runs_the_extensions_with_their_state_carried(
    tallies: dict[int, tuple[float, int, np.ndarray]],
) -> None:
    """Catches an extension seeing one update a tick (its target or loss left
    out of the earlier steps), or its state reset between the steps."""
    count, objectives, _ = tallies[1]
    assert count == objectives > 0  # one of each per update at G = 1
    assert tallies[G][:2] == (G * count, G * objectives)


def test_an_evaluation_logs_the_ticks_last_update(
    tallies: dict[int, tuple[float, int, np.ndarray]],
) -> None:
    """Catches the logs keeping a tick's first update (or an earlier step's
    metrics): the count logged would then be G (n - 1) + 1, not G n."""
    logged_once, logged = tallies[1][2], tallies[G][2]
    np.testing.assert_array_equal(logged, G * logged_once)


def test_a_run_checkpointed_mid_run_resumes_as_the_uninterrupted_run(
    tmp_path: Any,
) -> None:
    """Catches a tick's gradient steps drawing on a stream the call restarts,
    or extension state a checkpoint drops (a resumed run then samples other
    batches or counts from zero)."""
    agent = ajax.SAC(
        **SAC, extensions=(Tally(),), gradient_steps=2, gradient_steps_repeat="critic"
    )
    options: dict[str, Any] = {"logging_config": None, "total_timesteps": 12}
    full, _ = agent.train(seed=[0], n_timesteps=12, **options)
    first, _ = agent.train(seed=[0], n_timesteps=6, **options)
    path = str(tmp_path / "checkpoint.pkl")
    save_checkpoint(first, path)
    skeleton, _ = agent.train(seed=[0], n_timesteps=0, **options)
    restored = restore_into(skeleton, path)
    split, _ = agent.train(seed=[0], n_timesteps=6, initial_state=restored, **options)
    assert not differing_leaves(full, split)


@pytest.mark.parametrize(
    "build, refused",
    [
        (lambda: ajax.SAC(**SAC, gradient_steps=0), "gradient_steps"),
        (
            lambda: ajax.DQN("CartPole-v1", gradient_steps_repeat="critic"),
            "no actor step",
        ),
    ],
    ids=["no-steps", "DQN-critic"],
)
def test_impossible_gradient_steps_are_refused_as_the_agent_is_built(
    build: Any, refused: str
) -> None:
    """Catches a run with no update a tick, or a DQN told to step its critic
    alone silently repeating its whole update."""
    with pytest.raises(ValueError, match=refused):
        build()

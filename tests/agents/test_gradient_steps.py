"""A replay agent's gradient steps (ReplayAgent.gradient_steps and
gradient_steps_repeat).

Contract, from ReplayAgent's docstring and the papers it cites (SB3's
gradient_steps; the replay ratio of D'Oro et al., 2023; REDQ, Chen et al.,
2021, Algorithm 1):

- each tick that trains runs G = gradient_steps updates: the critics step G
  times; under "update" the actor and the temperature step G times too,
  under "critic" once, on the tick's last update;
- the tick's G updates read G batches, each sampled for its own update;
- the extensions' post_update runs once a tick, after its last update;
- a run split in two calls trains as the uninterrupted run;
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
from ajax.extensions.base import Extension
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


def test_a_run_split_in_two_calls_trains_as_the_uninterrupted_run() -> None:
    """Catches a tick's gradient steps drawing on a stream the call restarts
    (a resumed run then samples other batches)."""
    agent = ajax.SAC(**SAC, gradient_steps=2, gradient_steps_repeat="critic")
    options: dict[str, Any] = {"logging_config": None, "total_timesteps": 12}
    full, _ = agent.train(seed=[0], n_timesteps=12, **options)
    first, _ = agent.train(seed=[0], n_timesteps=6, **options)
    split, _ = agent.train(seed=[0], n_timesteps=6, initial_state=first, **options)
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

"""The critic_objective phase reads its extension's state and context.

Contract (the phase's docstring, ajax.extensions.base): an agent binds the
objective once per update, before the critic's step
(ExtensionStack.bind_critic_objective), so it reads its own extension's
state as the previous update left it, and a context at the collector's step
with the run's horizon; this update's on_target may then update the state.
A stack without an objective binds none, and the agent keeps its own loss.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import ajax
from ajax.extensions.base import Extension, ExtensionStack

# One critic's residuals (1, 3): mean squared error (1 + 9) / 2 = 5.
PREDICTIONS, TARGETS = jnp.array([[[1.0], [3.0]]]), jnp.zeros((2, 1))


def _mse(predictions: jax.Array, targets: jax.Array) -> jax.Array:
    return jnp.mean((predictions - targets) ** 2)


@dataclass(frozen=True)
class ScaledByState(Extension):
    """Its state times the mean squared error; the state starts at 0 and
    on_target sets it to switch_to."""

    switch_to: float = 1.0
    name: str = "scaled-by-state"

    def init_state(self, agent_state: Any, rng: jax.Array) -> Any:
        return jnp.zeros(())

    def on_target(self, agent_state, ext_state, batch, target, context):
        return target, {}, jnp.full((), self.switch_to)

    def critic_objective(self, predictions, targets, ext_state, context):
        return ext_state * _mse(predictions, targets)


@dataclass(frozen=True)
class GatedByStep(Extension):
    """The mean squared error from step `start` on, nothing before."""

    start: int = 9
    name: str = "gated-by-step"

    def critic_objective(self, predictions, targets, ext_state, context):
        return (context.step >= self.start) * _mse(predictions, targets)


@dataclass(frozen=True)
class Neighbour(Extension):
    name: str = "neighbour"


def _bound(stack: tuple, ext_state: tuple, step: int = 0, total: int = 0) -> Any:
    state = SimpleNamespace(ext_state=ext_state)
    key = jax.random.PRNGKey(0)
    return ExtensionStack(stack).bind_critic_objective(state, step, key, total)


def test_the_objective_reads_its_own_extensions_state() -> None:
    """Catches binding the default () state or a neighbour's
    (ext_state[0]): its own 2 gives 2 * 5, the neighbour's 7 would give 35."""
    objective = _bound((Neighbour(), ScaledByState()), (7.0, 2.0))
    np.testing.assert_allclose(objective(PREDICTIONS, TARGETS), 10.0)


def test_the_objective_reads_the_step_and_horizon_it_is_bound_at() -> None:
    """Catches a context at step 0 or without the run's horizon: step 3 of
    12 weighs the error 5 by a quarter."""

    @dataclass(frozen=True)
    class Progress(Extension):
        def critic_objective(self, predictions, targets, ext_state, context):
            fraction = context.step / context.total_steps
            return fraction * _mse(predictions, targets)

    objective = _bound((Progress(),), ((),), step=3, total=12)
    np.testing.assert_allclose(objective(PREDICTIONS, TARGETS), 1.25)


def test_a_stack_without_an_objective_binds_none() -> None:
    """Catches the base's mean squared error bound in place of the agent's
    own loss, which PPO's clipped value loss would then refuse."""
    assert _bound((Neighbour(),), ((),)) is None


OFF_POLICY: dict[str, Any] = {"n_envs": 2, "buffer_size": 64, "batch_size": 8}
OFF_POLICY.update({"learning_starts": 8})
ON_POLICY: dict[str, Any] = {"n_envs": 2, "n_steps": 8, "batch_size": 8}
ON_POLICY.update({"n_epochs": 1, "clip_value_loss": False})
#: REDQ at one critic step per update, so that an update holds one critic
#: step and one on_target, as the other agents' do.
REDQ_SETTINGS = {**OFF_POLICY, "num_critic_updates": 1}
#: The env steps ending on the first update: learning_starts' 8, or PPO's
#: rollout of 2 envs x 8 steps; twice as many hold a second update.
FIRST_UPDATE = {"SAC": 8, "TD3": 8, "CrossQ": 8, "REDQ": 8, "PPO": 16}


@functools.lru_cache(maxsize=None)
def _critic_params(name: str, extension: Extension, n_timesteps: int) -> list:
    settings = {"PPO": ON_POLICY, "REDQ": REDQ_SETTINGS}.get(name, OFF_POLICY)
    agent = getattr(ajax, name)("Pendulum-v1", **settings, extensions=(extension,))
    state, _ = agent.train(seed=0, n_timesteps=n_timesteps, logging_config=None)
    return jax.tree_util.tree_leaves(state.critic_state.params)


def _same(a: list, b: list) -> bool:
    return all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))


@pytest.mark.parametrize("name", list(FIRST_UPDATE))
def test_an_agent_binds_the_state_the_previous_update_left(name: str) -> None:
    """Catches an agent binding after on_target (CrossQ's loss-side state,
    PPO's after its rollout's targets) or the initial state: the first
    update reads 0, so the critics stay where they started (an Adam step on
    a zero gradient is zero), and the next reads on_target's 1 and moves them."""
    steps = FIRST_UPDATE[name]
    start = _critic_params(name, ScaledByState(switch_to=0.0), steps)
    assert _same(_critic_params(name, ScaledByState(), steps), start)
    assert not _same(_critic_params(name, ScaledByState(), 2 * steps), start)


def test_an_agent_binds_the_collectors_step() -> None:
    """Catches the step at 0 or the update count (1, 2, ...): gated from
    step 9, the critics stay put through the first update, at step 8, and
    move by step 16."""
    start = _critic_params("SAC", ScaledByState(switch_to=0.0), 8)
    assert _same(_critic_params("SAC", GatedByStep(), 8), start)
    assert not _same(_critic_params("SAC", GatedByStep(), 16), start)

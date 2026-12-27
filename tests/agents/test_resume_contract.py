"""The resume contract: a run split in two, its second leg on a new agent
instance from the first leg's state, ends in the state one call reaches,
every leaf alike (floats to rtol 1e-5 and the row's atol, ATOL: programs
compiled apart may round apart). Every call is told the run's horizon (``total_timesteps``), so the
schedules (DQN's and PQN's epsilon decay among them) run as in one call.
One row per agent of the contract table with the normalisation it takes,
one more with memory where it takes one, and APG with memory, its optimizer
kept and a warmup-cosine learning rate (its plain resume:
tests/probing/test_p4_split_run.py). The second leg resumes from the first
leg's checkpoint, restored, every leaf alike, into the new instance's
skeleton (a 0-step call with the same options), as a new process would:
what the skeleton builds (the optimizers' update rules among it, APG's
learning-rate schedule there) drives that leg. The world models' own tests
hold theirs (test_p4_split_run.ELSEWHERE)."""

import inspect
from pathlib import Path
from typing import Any
from unittest import mock

import jax
import numpy as np
import pytest

import ajax
from ajax.agents.APG.APG import APG
from ajax.agents.base import TrainCall
from ajax.agents.DQN import DQN as dqn_file
from ajax.checkpoint import restore_into, save_checkpoint
from ajax.networks.memory import MemoryConfig
from tests.agents.test_agent_contract import CASES
from tests.environments import paid_action
from tests.probing import readouts, runs

SEEDS = (0, 1)
#: Every normalisation an agent takes, on (AVG normalises observations always).
NORMALISATION = {
    "normalize_observations": True,
    "normalize_rewards": True,
    "reward_normalization_gamma": 0.9,
}
MEMORY: dict[str, Any] = {"memory": MemoryConfig(kind="gru", hidden_size=8)}
# Sequence replay: windows of 2 + 4 + 1 steps, one per env before the first update.
MEMORY.update({"burn_in": 2, "sequence_length": 4, "learning_starts": 16})
#: A row's float atol where its rounding passes differing_leaves' 1e-6, set
#: between that rounding and the gaps its float-only planted faults leave
#: (as test_p4_split_run.EQUIVALENT sets its cells'). CrossQ's two programs
#: first part by a few ulps in the critic's update, its moments, batch-norm
#: statistics, counters and keys still alike; over the run that grew to
#: 1.43e-6 on a CI runner (9e-7 on macOS ARM). Faults planted at the resume
#: that change only floats (Adam moments zeroed, the batch-norm statistics
#: or the temperature reset) move it 9e-2 or more.
ATOL = {"CrossQ": 1e-4}


def _row(name: str, memory: bool) -> tuple[Any, int, dict]:
    """The agent's builder, the uninterrupted run's budget, train's options
    (the run's horizon among them)."""
    if name == "APG":  # it restarts its optimizer on resume unless told not to
        env, params = paid_action.make()
        kw: dict[str, Any] = {"n_envs": 4, "horizon": 1, "memory": MEMORY["memory"]}
        kw.update({"lr_schedule": "warmup_cosine", "warmup_steps": 2})
        keep = {"reset_optimizer_on_resume": False, "total_timesteps": 64}
        return lambda: APG(env, env_params=params, pid=None, **kw), 64, keep
    case, taken = CASES[name], inspect.signature(CASES[name].cls).parameters
    options = dict(NORMALISATION)
    if memory:
        options.update(MEMORY)
    kw = dict(case.kwargs)
    kw.update({k: v for k, v in options.items() if k in taken})
    budget = case.n_timesteps
    return (
        lambda: case.cls(env_id=case.envs[-1], n_envs=2, **kw),
        budget,
        {"total_timesteps": budget},
    )


ROWS = [pytest.param(n, False, id=n) for n in sorted(CASES)]
ROWS += [
    pytest.param(n, True, id=f"{n}-memory")
    for n in sorted(CASES)
    if CASES[n].cls.supports_memory
]
ROWS += [pytest.param("APG", True, id="APG-memory")]


@pytest.mark.slow
@pytest.mark.parametrize("name, memory", ROWS)
def test_a_resumed_run_equals_the_uninterrupted_run(
    name: str, memory: bool, tmp_path: Path
) -> None:
    build, budget, kw = _row(name, memory)
    full = runs.train(build(), SEEDS, budget, **kw).state
    first = runs.train(build(), SEEDS, budget // 2, **kw).state
    # The second leg trains the rest of the budget (both legs whole iterations).
    ended = int(np.asarray(first.collector_state.timestep)[0])
    second = budget - budget // 2
    agent, path = build(), str(tmp_path / "checkpoint.pkl")
    save_checkpoint(first, path)
    restored = restore_into(runs.train(agent, SEEDS, 0, **kw).state, path)
    assert not readouts.differing_leaves(first, restored), "the checkpoint"
    split = runs.train(agent, SEEDS, second, initial_state=restored, **kw).state
    differing = readouts.differing_leaves(full, split, atol=ATOL.get(name, 1e-6))
    assert not differing, (f"first leg ended at {ended}", differing[:20])


def test_every_agent_taking_normalisation_or_memory_has_its_row() -> None:
    """A new agent taking either joins test_agent_contract.CASES: its rows follow."""
    ids = {p.id for p in ROWS}
    for name in ajax.__all__:
        cls = getattr(ajax, name)
        parameters = inspect.signature(cls).parameters
        normalises = set(NORMALISATION).intersection(parameters)
        assert not normalises or name in ids, name
        assert not getattr(cls, "supports_memory", None) or f"{name}-memory" in ids


def _dqn() -> Any:
    case = CASES["DQN"]
    return case.cls(env_id=case.envs[0], n_envs=2, **case.kwargs)


def _epsilon_trace(legs: tuple[int, ...], horizon: int) -> list[tuple[int, float]]:
    """(timestep, epsilon) at every collected step of a DQN run trained in
    ``legs`` calls, each told the run's horizon."""
    trace: list[tuple[int, float]] = []
    behaviour = dqn_file.epsilon_greedy

    def recorded(epsilon: Any, n_actions: int) -> Any:
        # The schedule the behaviour policy acts with, recorded at each read
        # (the logged epsilon, read after each update, is not).
        def acted(timestep: Any) -> Any:
            value = epsilon(timestep)
            jax.debug.callback(
                lambda t, e: trace.append((int(t), float(e))), timestep, value
            )
            return value

        return behaviour(acted, n_actions)

    agent, state = _dqn(), None
    with mock.patch.object(dqn_file, "epsilon_greedy", recorded):
        for steps in legs:
            state, _ = agent.train(
                seed=0,
                n_timesteps=steps,
                initial_state=state,
                total_timesteps=horizon,
                logging_config=None,
            )
            jax.effects_barrier()
    return sorted(trace)


def test_a_run_split_in_two_follows_the_one_call_epsilon_schedule() -> None:
    """The two legs of a run told its horizon see, step for step, the epsilon
    one call sees: from 1.0 down to its floor 0.05 at half the run."""
    budget = CASES["DQN"].n_timesteps
    one = _epsilon_trace((budget,), budget)
    assert [t for t, _ in one] == list(range(0, budget, 2))
    assert one[0][1] == 1.0 and one[-1][1] == pytest.approx(0.05)
    assert _epsilon_trace((budget // 2, budget // 2), budget) == one


#: What a call records on the agent: the world models' replay, which they
#: size for the call.
RECORDED = ("replay_rows_per_env", "replay_capacity", "replay_bytes_per_seed")
REFUSING = {
    "DQN": _dqn,
    "DreamerV3": lambda: ajax.DreamerV3("CartPole-v1", n_envs=2),
    "TDMPC2": lambda: ajax.TDMPC2("Pendulum-v1", n_envs=2),
}


@pytest.mark.parametrize("name", sorted(REFUSING))
def test_a_horizon_before_the_calls_end_is_refused(name: str) -> None:
    """Before the call records anything on the agent."""
    agent = REFUSING[name]()

    def records() -> list:
        return [(getattr(agent, k, None), agent.config.get(k)) for k in RECORDED]

    before = records()
    with pytest.raises(ValueError, match="total_timesteps=32 ends before"):
        agent.train(seed=0, n_timesteps=64, total_timesteps=32, logging_config=None)
    assert records() == before


class _Built(Exception):
    """Raised by the ``make_train`` spy once it has seen the horizon."""


@pytest.mark.parametrize("name", ["DreamerV3", "TDMPC2"])
def test_the_world_models_build_their_train_on_the_runs_horizon(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Their ``train`` takes ``total_timesteps`` by name, so it reaches
    :meth:`ActorCritic.train` only if they pass it on: the train function is
    built for the run's horizon, the call ending before it."""
    agent = REFUSING[name]()
    seen: dict[str, Any] = {}

    def make_train(call: TrainCall, /, **kwargs: Any) -> Any:
        seen.update(total_timesteps=call.total_timesteps, end=call.end_timestep)
        raise _Built

    monkeypatch.setattr(agent, "make_train", make_train)
    with pytest.raises(_Built):
        agent.train(seed=0, n_timesteps=64, total_timesteps=96, logging_config=None)
    assert (seen["total_timesteps"], seen["end"]) == (96, 64)

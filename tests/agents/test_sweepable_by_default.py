"""Every number an agent or an extension takes sweeps unless its class says
why not (ajax.agents.sweep, ActorCritic.sweepable, Extension.sweepable), and
train checks a sweep by tracing its members before compiling them.

Contract (the design note "Sweepable by
default"):

- a setting typed as a number (float, or a number or a schedule of the
  timestep) is sweepable unless its class refuses it with a reason; an agent
  whose train takes no sweep says why once (refuses_sweeps), and every
  library agent sweeps with a row in the contract table or says why;
- tracing accepts every sweepable field of every agent of the contract
  table and of every extension of the option-smoke table, on its row: each
  traces as a number, reaches what the members train, and leaves nothing of
  the value the agent was built with in their program;
- tracing refuses, before training, a field a member cannot take as a
  number, one that reaches nothing it trains (construction kept the agent's
  own value), and one whose program still holds the built value beside the
  member's;
- each sweepable field of an extension trains as its separate runs do (slow
  tier; the agents' fields are tests/agents/test_sweep_every_agent.py's).
"""

from __future__ import annotations

import dataclasses
import sys
from functools import partial
from typing import Any

import numpy as np
import pytest

from ajax import PPO, SAC
from ajax.agents.DreamerV3.state import LearningRate
from ajax.extensions.base import Extension
from ajax.schedule import Schedule
from ajax.types import FloatOrCallable
from tests.agents import test_option_smoke as smoke
from tests.agents.test_agent_contract import CASES
from tests.agents.test_sweep import RELU, TANH
from tests.agents.test_sweep_every_agent import (
    RELATIVE_ROUNDING,
    ROUNDING,
    build,
    floating_leaves,
    one_field_changes,
)
from tests.test_exports import library_agents

#: The types of the settings that sweep unless refused, resolved from the
#: annotations (the library reads the annotations' names).
NUMBER_TYPES = (float, FloatOrCallable, Schedule, LearningRate)


def resolved(cls: type, name: str, annotation: Any) -> Any:
    """A field's annotation as the type it names, in the module of the class
    that declares it; None for a name only type checkers import."""
    if not isinstance(annotation, str):
        return annotation
    owner = next(b for b in cls.__mro__ if name in vars(b).get("__annotations__", {}))
    try:
        return eval(annotation, vars(sys.modules[owner.__module__]))
    except NameError:
        return None


def number_settings(cls: type) -> set[str]:
    return {
        f.name
        for f in dataclasses.fields(cls)
        if f.init and any(resolved(cls, f.name, f.type) == t for t in NUMBER_TYPES)
    }


def src_extensions() -> list[type]:
    found: list[type] = []
    todo: list[type] = [Extension]
    while todo:
        for sub in todo.pop().__subclasses__():
            todo.append(sub)
            if sub.__module__.startswith("ajax.") and dataclasses.is_dataclass(sub):
                found.append(sub)
    return sorted(found, key=lambda c: c.__name__)


@pytest.mark.parametrize(
    "cls",
    sorted(library_agents(), key=lambda c: c.__name__) + src_extensions(),
    ids=lambda c: c.__name__,
)
def test_every_number_setting_sweeps_or_says_why(cls: Any) -> None:
    """Catches a number a new agent or extension takes that neither sweeps
    nor gives the reason: a sweep would refuse it without saying why."""
    if getattr(cls, "refuses_sweeps", None) is not None:
        assert not cls.sweepable
        return
    missing = number_settings(cls).difference(cls.sweepable, cls.unsweepable)
    assert not missing, f"{cls.__name__}: {sorted(missing)} neither sweep nor say why"


def test_every_library_agent_sweeps_with_a_row_or_says_why() -> None:
    agents: set[Any] = library_agents()
    for agent in agents:
        assert agent.__name__ in CASES or agent.refuses_sweeps, agent.__name__


class Planned(Exception):
    """Raised once train has planned a call, before anything compiles."""


def stop(run_ids: Any) -> None:
    raise Planned


def plan(agent: Any, sweep: list[dict[str, float]], n_timesteps: int) -> None:
    """train's checks of a sweep, the traced ones included, stopping where
    the members would compile (on_ids_ready comes after the checks)."""
    with pytest.raises(Planned):
        agent.train(
            seed=0,
            n_timesteps=n_timesteps,
            sweep=sweep,
            logging_config=None,
            on_ids_ready=stop,
        )


@pytest.mark.parametrize("name", sorted(CASES))
def test_tracing_accepts_every_sweepable_field_of_every_agent(name: str) -> None:
    """Catches a field declared sweepable, or a number swept by default,
    whose value construction keeps (a member would train with the agent's
    own), or that sets a shape: the checks train runs refuse it."""
    agent = build(CASES[name])
    _, configurations = one_field_changes(agent)
    plan(agent, configurations, CASES[name].n_timesteps)


def extension_row(extension: str) -> tuple[str, frozenset[str]]:
    """The extension's first agent and row: the extension alone on the env
    its smoke rows give it, with what it needs (another extension of a smoke
    row would be swept beside it)."""
    agent_name = smoke.EXTENSIONS[extension][1].split()[0]
    smoke_row = next(r for r in smoke.ROWS[agent_name] if extension in r)
    row = {extension, *smoke_row.intersection(smoke.ENVS)}
    while need := set().union(*(smoke.REQUIRES.get(o, set()) for o in row)) - row:
        row |= need
    return agent_name, frozenset(row)


SWEEPING_EXTENSIONS = [
    name
    for name, (builder, _) in sorted(smoke.EXTENSIONS.items())
    if type(builder()).sweepable
]


def extension_changes(extension: str) -> list[dict[str, float]]:
    """The extension's own values, then each field halved (0.5 for 0)."""
    built = smoke.EXTENSIONS[extension][0]()
    fields = sorted(type(built).sweepable)
    base = {f"{extension}.{f}": float(getattr(built, f)) for f in fields}
    configurations = [base]
    for name, own in base.items():
        configurations.append({**base, name: own / 2 if own else 0.5})
    return configurations


@pytest.mark.parametrize("extension", SWEEPING_EXTENSIONS)
def test_tracing_accepts_every_sweepable_field_of_every_extension(
    extension: str,
) -> None:
    agent_name, row = extension_row(extension)
    plan(
        smoke._build(agent_name, row),
        extension_changes(extension),
        smoke.TABLE[agent_name].n_timesteps,
    )


class Forgetful:
    """An agent as written by an author who forgot what its configuration
    keeps when built (SAC's n-step replay keeps gamma, PPO's reward
    normaliser too): it lists every sweepable field in every configuration."""

    def sweepable_fields(self) -> frozenset[str]:
        return self.sweepable  # type: ignore[attr-defined]


class ForgetfulSAC(Forgetful, SAC):
    pass


class ForgetfulPPO(Forgetful, PPO):
    pass


class SACSweepingItsCriticSteps(SAC):
    """SAC declaring a count sweepable: its loop's length."""

    sweepable = frozenset({"num_critic_updates"})


def tiny(cls: Any, **fields: Any) -> Any:
    """tests/agents/test_sweep.py's tiny SAC and PPO, of any subclass."""
    if issubclass(cls, SAC):
        replay = {"n_envs": 1, "buffer_size": 128, "batch_size": 8}
        starts = dict.fromkeys(
            ("learning_starts", "policy_update_start", "alpha_update_start"), 16
        )
        nets = {"actor_architecture": RELU, "critic_architecture": RELU}
        return cls("Pendulum-v1", **replay, **starts, **nets, **fields)
    rollout = {"n_envs": 2, "n_steps": 16, "batch_size": 8, "n_epochs": 2}
    nets = {"actor_architecture": TANH, "critic_architecture": TANH}
    off = {"normalize_observations": False, "normalize_rewards": False}
    return cls("CartPole-v1", **rollout, **nets, **{**off, **fields})


@pytest.mark.parametrize(
    "make, sweep, refused",
    [
        (
            lambda: tiny(SACSweepingItsCriticSteps),
            {"num_critic_updates": [1, 2]},
            "num_critic_updates: a member does not trace with it",
        ),
        (
            lambda: tiny(ForgetfulSAC, n_step=2),
            {"gamma": [0.9, 0.99]},
            "gamma: it reaches nothing the members train",
        ),
        (
            lambda: tiny(ForgetfulPPO, normalize_rewards=True),
            {"gamma": [0.9, 0.99]},
            "gamma: the members' program still holds the value",
        ),
    ],
    ids=["count", "kept-by-the-replay", "kept-beside-the-member"],
)
def test_tracing_refuses_what_a_member_cannot_vary(
    make: Any, sweep: Any, refused: str
) -> None:
    """Catches a sweep that would compile one program per value, train every
    member at the value the replay was built with (an n-step window), or
    train each member partly with the agent's own value (the reward
    normaliser's discount) - in configurations no declaration foresaw."""
    with pytest.raises(ValueError, match=refused):
        make().train(seed=0, n_timesteps=32, sweep=sweep, logging_config=None)


@pytest.mark.parametrize("n_timesteps", [0, 8], ids=["a-resumes-skeleton", "a-piece"])
def test_a_sweep_may_stop_before_its_first_update_however_its_ticks_run(
    n_timesteps: int,
) -> None:
    """A call that ends in the warm-up (16 steps here) sweeps a setting only
    the updates read, its ticks planned before the run as on a GPU: 0 steps
    make the state a checkpoint is restored into. Catches a sweep that
    trains on a GPU and is refused when it resumes, its setting said to
    reach nothing (EVarEst's runs after a GPU fault)."""
    agent = tiny(SAC)
    agent.plans_ticks = True
    state, _ = agent.train(
        seed=[0, 1],
        n_timesteps=n_timesteps,
        total_timesteps=32,
        sweep={"tau": [0.005, 0.05]},
        logging_config=None,
    )
    assert np.all(np.asarray(state.collector_state.timestep) == n_timesteps)


#: Proven by tests/agents/test_sweep.py's
#: test_an_extensions_field_trains_as_its_separate_runs, on rows where they
#: act (MEW anneals only past its history; HeldMembers's share of the
#: agent's episodes changes who acts only where it moves a draw, sure at 0
#: and 1, not at the halved share of one env's few episodes).
PROVEN_ELSEWHERE = {"EVarEst", "HeldMembers", "KernelRepulsion", "MEW"}


@pytest.mark.slow
@pytest.mark.parametrize(
    "extension", sorted(set(SWEEPING_EXTENSIONS).difference(PROVEN_ELSEWHERE))
)
def test_each_extension_member_trains_as_its_separate_run(
    extension: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Catches an extension's number swept by default that a member does not
    receive (it trains as the member at the extension's own value), or
    receives otherwise than a separate run built with it does."""
    agent_name, row = extension_row(extension)
    n_timesteps = smoke.TABLE[agent_name].n_timesteps
    configurations = extension_changes(extension)
    state, _ = smoke._build(agent_name, row).train(
        seed=0, n_timesteps=n_timesteps, sweep=configurations, logging_config=None
    )
    swept = floating_leaves(state)
    builder: Any
    builder, at = smoke.EXTENSIONS[extension]
    for member, configuration in enumerate(configurations[1:], start=1):
        name = next(k for k, v in configuration.items() if v != configurations[0][k])
        # equal_nan: NaN fills a metrics slot no update wrote yet, in every row.
        assert any(
            not np.allclose(leaf[member], leaf[0], atol=ROUNDING, equal_nan=True)
            for leaf in swept.values()
        ), f"{name} changed nothing"
        field, value = name.split(".")[1], configuration[name]
        changed = partial(dataclasses.replace, builder(), **{field: value})
        monkeypatch.setitem(smoke.EXTENSIONS, extension, (changed, at))
        separate, _ = smoke._build(agent_name, row).train(
            seed=0, n_timesteps=n_timesteps, logging_config=None
        )
        for path, leaf in floating_leaves(separate).items():
            np.testing.assert_allclose(
                swept[path][member],
                leaf[0],
                atol=ROUNDING,
                rtol=RELATIVE_ROUNDING,
                err_msg=f"{name} {path}",
            )

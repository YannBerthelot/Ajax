"""train checks a sweep by tracing its members before compiling them
(ajax.agents.sweep.traced_refusals, ActorCritic.train).

Contract (owner's decision of 2026-12-13 on the design note "Sweepable by
default"):

- tracing accepts every sweepable field of every agent of the contract
  table: each traces as a number, reaches what the members train, and
  leaves nothing of the value the agent was built with in their program;
- tracing refuses, before training, a field a member cannot take as a
  number, one that reaches nothing it trains (construction kept the agent's
  own value), and one whose program still holds the built value beside the
  member's.
"""

from __future__ import annotations

from typing import Any

import pytest

from ajax import PPO, SAC
from tests.agents.test_agent_contract import CASES
from tests.agents.test_sweep import RELU, TANH
from tests.agents.test_sweep_every_agent import build, one_field_changes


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

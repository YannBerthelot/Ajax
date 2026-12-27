"""One train call's options reach every family through one TrainCall.

Contract (the owner's request for TrainCall, ajax.agents.base): train builds
one TrainCall of the options every family's train function takes, and each
family's make_train hands that call, whole, to make_call_context, which
builds the loop and the context on it. A new option is then one field of
TrainCall. The bug these tests catch: a family that copies the options one
by one, and so drops an option added after it was written.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable

import pytest

from ajax import AVG, PPO, SAC, UDRL
from ajax.agents.base import TrainCall
from ajax.agents.DreamerV3.DreamerV3 import DreamerV3
from ajax.agents.families import (
    IncrementalAgent,
    OnPolicyAgent,
    OwnIterationAgent,
    OwnReplayAgent,
    ReplayAgent,
)


@dataclasses.dataclass(frozen=True, kw_only=True)
class WiderCall(TrainCall):
    """TrainCall with one option more, as a new train option would add."""

    new_option: object = None


class _Reached(Exception):
    """Raised once make_call_context has been called."""


#: One agent per family, and the options its make_train requires beyond the
#: call (an own-replay agent's replay, which train otherwise prepares).
FAMILIES: dict[type, tuple[Callable[[], Any], dict[str, Any]]] = {
    ReplayAgent: (lambda: SAC("Pendulum-v1"), {}),
    IncrementalAgent: (lambda: AVG("Pendulum-v1"), {}),
    OnPolicyAgent: (lambda: PPO("CartPole-v1"), {}),
    OwnIterationAgent: (lambda: UDRL("CartPole-v1"), {}),
    OwnReplayAgent: (lambda: DreamerV3("CartPole-v1", n_envs=2), {"replay": None}),
}


@pytest.mark.parametrize("family", list(FAMILIES), ids=lambda f: f.__name__)
def test_an_option_added_to_the_train_call_reaches_every_familys_context(
    family: type, monkeypatch: pytest.MonkeyPatch
) -> None:
    build, options = FAMILIES[family]
    agent: Any = build()
    assert family in type(agent).__mro__
    seen: list[Any] = []

    def record(call: TrainCall, *args: Any, **kwargs: Any) -> Any:
        seen.append(call)
        raise _Reached

    monkeypatch.setattr(agent, "make_call_context", record)
    marker = object()
    call = WiderCall(total_timesteps=8, num_episode_test=3, new_option=marker)

    with pytest.raises(_Reached):
        agent.get_make_train()(call, **options)

    assert seen == [call]
    assert seen[0].new_option is marker


def test_make_context_builds_the_call_from_its_keywords() -> None:
    """The shorthand tests and downstream projects call (make_context(n,
    extensions=...)) builds the same context as the call it stands for: a
    keyword it forwards wrongly would give another horizon or extensions."""
    agent = SAC("Pendulum-v1")

    _, by_keywords = agent.make_context(16, 2, start_timestep=4)
    _, by_call = agent.make_call_context(
        TrainCall(total_timesteps=16, num_episode_test=2, start_timestep=4)
    )

    assert by_keywords.total_timesteps == by_call.total_timesteps == 16
    assert by_keywords.env_args == by_call.env_args == agent.env_args


def test_a_misspelt_option_is_refused() -> None:
    """A frozen dataclass of named fields: a misspelt option fails at once
    instead of being dropped, as a mapping of options would drop it."""
    with pytest.raises(TypeError):
        TrainCall(total_timesteps=8, num_episodes_test=3)  # type: ignore[call-arg]


def test_a_family_option_given_twice_is_refused_instead_of_losing_a_value() -> None:
    """A keyword passed to train and also added by the call's preparation
    (_prepare_call) reaches the train function once: merged silently, one
    of the two values would be lost without a word."""

    @dataclasses.dataclass(kw_only=True, eq=False, repr=False)
    class Preparing(SAC):
        def _prepare_call(self, state: Any, *args: Any) -> tuple[Any, dict]:
            return state, {"offline_data": "prepared"}

    agent = Preparing("Pendulum-v1")

    with pytest.raises(TypeError, match="offline_data"):
        agent.train(seed=0, n_timesteps=8, logging_config=None, offline_data="given")

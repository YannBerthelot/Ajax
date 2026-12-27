"""A sweep over settings that change shapes (train's sweep, grouped by
ajax.agents.sweep.shape_groups): one call trains a program per value of
those settings, one after another, and joins their evaluations.

Contract (the owner's request, train's docstring and the sweeps guide):

- each member trains and evaluates as a separate run built with its whole
  configuration does, trained with its seeds (the oracle is that separate
  run, not the grouped call), up to float32 rounding;
- the evaluations and agent.members list the members in the caller's order,
  each labelled with its whole configuration and seed;
- the state is a list, one per group of shape values in the order they first
  appear in the sweep, and that list resumes the call;
- a field neither sweepable nor a setting of the agent, an in-program value
  that is not a number, and options a grouped call cannot keep apart
  (checkpoint_path, on_ids_ready, a single state to resume) are refused
  before training.
"""

from __future__ import annotations

import re
from typing import Any, cast

import numpy as np
import pytest

from ajax.logging.wandb_logging import LoggingConfig
from tests.agents.test_sweep import (
    LOGGED_ROUNDING,
    RELU,
    ROUNDING,
    assert_rows_match,
    tiny_sac,
)

NARROW = ("8", "relu", "8", "relu")
#: A member and its separate run round apart (tests/agents/test_sweep.py's
#: LOGGED_ROUNDING): Pendulum's returns here reach 1.5e3, summed in float32
#: over 200 steps, so the allowance is relative too, 1e-5 (measured 1.5e-6).
#: A group's evaluations equal its ordinary sweep's bitwise.
RETURNS_ROUNDING = 1e-5
SEEDS = [0, 1]
#: The learning rate first: the grid's last field varies fastest, so the two
#: widths alternate and the groups are not contiguous in the caller's order.
GRID: dict[str, list[Any]] = {
    "actor_learning_rate": [1e-3, 3e-4],
    "actor_architecture": [RELU, NARROW],
}
CONFIGURATIONS = [
    {"actor_learning_rate": 1e-3, "actor_architecture": RELU},
    {"actor_learning_rate": 1e-3, "actor_architecture": NARROW},
    {"actor_learning_rate": 3e-4, "actor_architecture": RELU},
    {"actor_learning_rate": 3e-4, "actor_architecture": NARROW},
]


def test_each_member_of_a_width_sweep_evaluates_as_its_separate_run() -> None:
    """Catches a group trained with the base agent's width, a member's
    evaluations joined under another member's row (groups concatenated
    without restoring the caller's order), or labels taken from the group's
    own sweep, which lacks the width."""
    agent = tiny_sac()
    logging = LoggingConfig(log_frequency=32, backends=())
    trained, out = agent.train(
        seed=SEEDS, n_timesteps=64, sweep=GRID, logging_config=logging
    )
    rows = []
    for configuration in CONFIGURATIONS:
        for seed in SEEDS:
            row: dict[str, Any] = {"seed": seed}
            row.update(configuration)
            rows.append(row)
    assert agent.members == rows
    assert out.members == rows
    assert [configuration for configuration, _ in out.by_configuration()] == (
        CONFIGURATIONS
    )
    # One state per width, in the order the widths first appear, each over
    # its two learning rates and two seeds.
    assert isinstance(trained, list) and len(trained) == 2
    states = cast(list, trained)
    for k, configuration in enumerate(CONFIGURATIONS):
        separate, separate_out = tiny_sac(**configuration).train(
            seed=SEEDS, n_timesteps=64, logging_config=logging
        )
        members = slice(2 * k, 2 * k + 2)
        for name, logged in separate_out.items():
            np.testing.assert_allclose(
                np.asarray(out[name])[members],
                logged,
                atol=LOGGED_ROUNDING,
                rtol=RETURNS_ROUNDING,
                err_msg=f"{configuration} {name}",
            )
        group, place = k % 2, k // 2
        # Rewards of order 10 in the replay round apart by an ulp or two:
        # the same allowance relative to them.
        assert_rows_match(
            states[group], slice(2 * place, 2 * place + 2), separate, rtol=ROUNDING
        )


def test_a_width_sweep_resumes_from_the_list_of_states_it_returned() -> None:
    """Catches a resume that gives every group the first group's state, or
    refuses the list the call itself returned."""
    sweep = {"actor_architecture": [RELU, NARROW]}
    whole, _ = tiny_sac().train(
        seed=0, n_timesteps=64, sweep=sweep, logging_config=None
    )
    agent = tiny_sac()
    half, _ = agent.train(
        seed=0, n_timesteps=32, sweep=sweep, total_timesteps=64, logging_config=None
    )
    resumed, _ = agent.train(
        seed=0,
        n_timesteps=32,
        sweep=sweep,
        total_timesteps=64,
        initial_state=half,
        logging_config=None,
    )
    for group in range(2):
        assert_rows_match(
            cast(list, resumed)[group], slice(None), cast(list, whole)[group]
        )


@pytest.mark.parametrize(
    "sweep, options, refused",
    [
        ({"actor_architecture": [RELU], "learning_rate": [1e-3]}, {}, "learning_rate"),
        ({"actor_architecture": [RELU], "tau": ["0.01"]}, {}, "numbers"),
        (
            {"batch_size": [8, 16]},
            {"checkpoint_path": "unused.pkl"},
            "checkpoint_path",
        ),
        ({"batch_size": [8, 16]}, {"on_ids_ready": print}, "on_ids_ready"),
        ({"batch_size": [8, 16]}, {"initial_state": "a state"}, "list of states"),
        ({"batch_size": [8, 8]}, {}, "repeats"),
    ],
    ids=[
        "unknown-field",
        "text-in-program",
        "checkpoint",
        "ids",
        "one-state",
        "repeated",
    ],
)
def test_a_shape_sweep_that_cannot_be_grouped_is_refused_before_training(
    sweep: Any, options: dict, refused: str
) -> None:
    """Catches a grouped call that trains a field no agent setting names, a
    text value inside a program, groups saving over one checkpoint file or
    reporting their ids apart, a resume handing one state to every group, or
    a configuration trained twice under one label."""
    with pytest.raises(ValueError, match=refused):
        tiny_sac().train(
            seed=0, n_timesteps=16, sweep=sweep, logging_config=None, **options
        )


# -- Settings that reach no training ---------------------------------------------

#: The settings whose refusal reason says they change nothing whatever the
#: configuration (their unsweepable reasons): torch_linear_init where the
#: agent's layers start as torch's already, bootstrap_truncations on DAgger,
#: which never bootstraps; ASAC's target entropy under its default fixed
#: temperature. Each is inert on an agent built with its defaults.
EXPECTED_INERT = {
    "TD3": {"torch_linear_init"},
    "TQC": {"torch_linear_init"},
    "DQN": {"torch_linear_init"},
    "REINFORCE": {"torch_linear_init"},
    "ASAC": {"torch_linear_init", "target_entropy_per_dim"},
    "DAgger": {"bootstrap_truncations"},
}


def _pendulum_push(obs: Any) -> Any:
    return obs[..., :1] * 0.0


def _built_with_defaults(name: str) -> Any:
    from ajax import ASAC, DQN, REINFORCE, TD3, TQC, DAgger

    if name == "DQN":
        return DQN("CartPole-v1", n_envs=1)
    if name == "REINFORCE":
        return REINFORCE("CartPole-v1", n_envs=1)
    if name == "DAgger":
        return DAgger("Pendulum-v1", expert_policy=_pendulum_push, n_envs=1)
    classes = {"TD3": TD3, "TQC": TQC, "ASAC": ASAC}
    return classes[name]("Pendulum-v1", n_envs=1)


@pytest.mark.parametrize("name", sorted(EXPECTED_INERT))
def test_each_setting_its_reason_calls_inert_is_declared_inert(name: str) -> None:
    """Catches a setting whose refusal says it changes nothing, left out of
    inert_settings: a sweep of it would build and train a program per value,
    each the same, instead of being refused with its reason."""
    assert EXPECTED_INERT[name] <= _built_with_defaults(name).inert_settings()


@pytest.mark.parametrize(
    "name, setting",
    sorted((name, s) for name, settings in EXPECTED_INERT.items() for s in settings),
)
def test_a_sweep_of_an_inert_setting_is_refused_with_its_reason(
    name: str, setting: str
) -> None:
    """Catches an inert setting grouped as one that changes shapes, which
    trains a program per value to the same result: refused before training,
    naming the reason the agent gives for it."""
    agent = _built_with_defaults(name)
    value = getattr(agent, setting)
    other = (not value) if isinstance(value, bool) else value - 0.5
    sweep = {setting: [value, other]}
    reason = type(agent).unsweepable[setting]
    with pytest.raises(ValueError, match=re.escape(reason)):
        agent.train(seed=0, n_timesteps=16, sweep=sweep, logging_config=None)

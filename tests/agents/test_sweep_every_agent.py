"""Every agent's sweep (ActorCritic.train's sweep, ajax.agents.sweep): each
field an agent declares sweepable, on each agent of the contract table.

Contract (train's docstring; docs/guide/training.md, "Hyperparameter
sweeps"; ActorCritic.sweepable):

- an agent's sweepable fields are those its classes declare, a mixin's
  included, less those it refuses, whose reason the refusal gives;
- a member changing one sweepable field trains otherwise than the member at
  the agent's own value: the field reaches the training;
- that member trains as a separate run built with the value does, up to
  float32 rounding, and as the same member of a sweep of the agent built
  with the value does: what the sweep sets is what construction would set;
- every library agent has a row here or a stated reason for none, and
  every agent with a row declares sweepable fields ("Every agent on the
  shared training loop declares some").

The values are half the agent's own: a learning rate, a discount, a
coefficient and a noise scale all stay valid halved.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from gymnax.environments.classic_control.cartpole import EnvParams as CartPoleParams
from gymnax.environments.classic_control.pendulum import EnvParams as PendulumParams

from ajax import CrossQ
from tests.agents.test_agent_contract import CASES, Case
from tests.agents.test_sweep import floating_leaves as sweep_leaves
from tests.test_exports import library_agents

#: A separate run folds its Python numbers in double precision before XLA
#: sees them; a member's are float32 throughout (tests/agents/test_sweep.py,
#: which measured 6e-8 after about 100 updates of networks this size), and a
#: sweep's wider batch reorders float32 sums. Leaves of order 1 stay within
#: 1e-6. Larger ones (an optimiser's moments, ASAC's termination penalty near
#: 40) differ by one float32 step, which is 1.2e-7 of the value: hence the
#: relative part, eight such steps. A field the member did not receive
#: leaves 1e-3 or more.
ROUNDING = 1e-6
RELATIVE_ROUNDING = 1e-6
INF = float("inf")

#: The agents whose sweep and separate run are too far apart by rounding
#: to compare, each with the measurement: a sweep of two equal
#: configurations against the separate run, no field changed.
ROUNDS_APART = {
    "AVG": (
        "1.4e-6 on the pendulum's theta_dot (6.8e-7 relative) within 64 steps"
        " on an AMD EPYC 9454, against CI's 1e-6 allowance once alpha_init"
        " changes (3.5e-6); other x86 runners stayed inside it (2026-11-26)"
    ),
    "CrossQ": (
        "8e-6 on moments of order 10 within 24 steps, and 0.5 by 96 steps at"
        " gamma 0.495, where the member and a sweep of the agent built at"
        " 0.495 stay equal"
    ),
}

#: The values that replace halving where half changes nothing
#: (tests/agents/test_sweep.py uses the same). PPO's ent_coef is 0 by
#: default and its clip_range (BUILT_WITH) clips in so short a run.
#: PQN's epsilon_end: half its 0.05 can leave every action of so short a run
#: unchanged (CartPole's random action is the greedy one half the time).
#: APO's clip range: a ratio that moves past 0.1 in four short updates.
VALUES = {
    ("PPO", "ent_coef"): 0.1,
    ("PPO", "clip_range"): 0.1,
    ("PQN", "epsilon_end"): 0.5,
    ("APO", "clip_range"): 0.001,
}
#: The same for every agent declaring the field: a bound small enough to
#: bind in so short a run, an eps far from the reference's 1e-8, and an
#: on/off setting's other level, its only change.
FIELD_VALUES = {
    "adam_eps": 1e-3,
    "max_grad_norm": 0.01,
    "observation_clip": 0.5,
    "clip_value_loss": 0,
    "normalize_advantage": 0,
    "normalize_observations": 0,
    "normalize_rewards": 0,
    "bootstrap_truncations": 0,
    "torch_linear_init": 1,
}
#: An agent's own value where its field holds None for it: a bound's
#: "none" is +inf; PPO clips its value loss without unroll_length
#: (PPO.clips_value_loss).
OWN = {("PPO", "clip_value_loss"): 1.0}
#: The fields a sweep varies only on an agent built with them on, which
#: keeps statistics for every member: built with the changed value (off),
#: it refuses them.
BUILT_ON = {"normalize_observations", "normalize_rewards"}

#: The library agents without a row, and why.
NO_ROW = {
    "APG": "differentiates through the simulator: no row in the contract table",
    "DreamerV3": "refuses every sweep (refuses_sweeps)",
    "TDMPC2": "refuses every sweep (refuses_sweeps)",
    "TDMPC2MultiTask": "trains from a dataset, with its own train",
    "TDJEPA": "trains offline only (train refuses it), its fields static: no sweepable field",
    "FB": "trains offline only (train refuses it), its fields static: no sweepable field",
}

#: What a row is built with beyond the contract table's arguments. PPO: a
#: second epoch, since the first has nothing to clip (the policy has not
#: moved from the one that collected), and a clip range small enough to
#: clip the ratio and the values there, else clip_range and clip_value_loss
#: would reach nothing.
BUILT_WITH: dict[str, dict[str, Any]] = {
    "PPO": {"n_epochs": 2, "clip_range": 0.001},
    # Two envs, not 128: rollouts short enough for RAdam to pass the first
    # steps it takes without eps (optax.scale_by_radam's threshold of 5).
    "PQN": {"n_envs": 2},
    # Two envs, not ten: four updates, where alpha, the reward rate's moving
    # average rate, acts from the second (the first sets the rollout's mean).
    "APO": {"n_envs": 2},
}
#: Every row's env cut at 12 steps, so bootstrap_truncations has time limits.
SHORT_EPISODES = {
    "CartPole-v1": CartPoleParams(max_steps_in_episode=12),
    "Pendulum-v1": PendulumParams(max_steps_in_episode=12),
}

SWEEPING = sorted(set(CASES).difference(NO_ROW))


def build(case: Case, **fields: Any) -> Any:
    kwargs = dict(case.kwargs)
    if case.envs[-1] in SHORT_EPISODES:
        kwargs.setdefault("env_params", SHORT_EPISODES[case.envs[-1]])
    kwargs.update(BUILT_WITH.get(case.cls.__name__, {}))
    kwargs.update(fields)
    return case.cls(case.envs[-1], **kwargs)


def floating_leaves(state: Any) -> dict[str, np.ndarray]:
    """Everything training writes, by its role in the state (test_sweep's)."""
    return {role: np.asarray(leaf) for role, leaf in sweep_leaves(state).items()}


def one_field_changes(agent: Any) -> tuple[list[str], list[dict[str, float]]]:
    """The agent's own values, then one configuration per sweepable field
    with that field halved (or at its VALUES entry)."""
    names = sorted(agent.sweepable_fields())
    agent_name = type(agent).__name__
    base = {}
    for name in names:
        own = getattr(agent, name)
        base[name] = float(OWN.get((agent_name, name), INF) if own is None else own)
    configurations = [base]
    for name in names:
        changed = dict(base)
        half = FIELD_VALUES.get(name, base[name] / 2)
        changed[name] = VALUES.get((agent_name, name), half)
        configurations.append(changed)
    return names, configurations


def test_every_library_agent_has_a_row_or_a_reason() -> None:
    known = set(CASES).union(NO_ROW)
    assert {agent.__name__ for agent in library_agents()} <= known


@pytest.mark.parametrize("name", SWEEPING)
def test_every_agent_with_a_row_declares_sweepable_fields(name: str) -> None:
    """Catches a declaration that never reaches its class (DQN's once sat
    inside its docstring), which leaves the agent refusing every sweep."""
    assert CASES[name].cls.sweepable, f"{name} declares no sweepable field"


def test_a_mixins_fields_join_the_agents_own_less_those_it_refuses() -> None:
    """SAC takes the temperature's three from EntropyTemperature beside its
    own; CrossQ, with the same mixin, refuses its learning rate (None there:
    the actor's) and says why, and takes the other two. A sweep of it
    trains a program per value (tests/agents/test_shape_sweeps.py)."""
    temperature = {"alpha_learning_rate", "alpha_init", "target_entropy_per_dim"}
    sac = CASES["SAC"].cls
    assert temperature < sac.sweepable and "tau" in sac.sweepable
    assert temperature.intersection(CrossQ.sweepable) == {
        "alpha_init",
        "target_entropy_per_dim",
    }
    assert "actor's rate" in CrossQ.unsweepable["alpha_learning_rate"]
    assert "alpha_learning_rate" not in build(CASES["CrossQ"]).sweepable_fields()


@pytest.mark.parametrize("name", SWEEPING)
def test_every_sweepable_field_reaches_the_agents_training(name: str) -> None:
    """Catches a field captured when the agent is built, which every member
    would train with at the agent's own value."""
    case = CASES[name]
    agent = build(case)
    names, configurations = one_field_changes(agent)
    state, _ = agent.train(
        seed=0, n_timesteps=case.n_timesteps, sweep=configurations, logging_config=None
    )
    leaves = list(floating_leaves(state).values())
    for row, field in enumerate(names, start=1):
        # equal_nan: NaN fills a metrics slot no update wrote yet, in every row.
        moved = [
            not np.allclose(leaf[row], leaf[0], atol=ROUNDING, equal_nan=True)
            for leaf in leaves
        ]
        assert any(moved), f"{name}'s {field} changed nothing"


def swept_from(case: Case, built_with: dict[str, float], sweep: list) -> dict:
    agent = build(case, **built_with)
    state, _ = agent.train(
        seed=0, n_timesteps=case.n_timesteps, sweep=sweep, logging_config=None
    )
    return floating_leaves(state)


@pytest.mark.slow
@pytest.mark.parametrize("name", SWEEPING)
def test_a_member_trains_as_a_sweep_of_the_agent_built_with_its_value(
    name: str,
) -> None:
    """Catches a value construction keeps, whatever the rounding between a
    sweep and a separate run: the second member of a sweep from the agent's
    own value to the changed one, against the second member of a sweep of
    the agent built with the changed value, both members at it. The two
    programs differ by the numbers they read alone."""
    case = CASES[name]
    names, configurations = one_field_changes(build(case))
    for row, field in enumerate(names, start=1):
        if field in BUILT_ON:
            continue
        own, changed = configurations[0][field], configurations[row][field]
        swept = swept_from(case, {}, [{field: own}, {field: changed}])
        built = swept_from(case, {field: changed}, [{field: changed}] * 2)
        for path, leaf in built.items():
            np.testing.assert_allclose(
                swept[path][1],
                leaf[1],
                atol=ROUNDING,
                rtol=RELATIVE_ROUNDING,
                err_msg=f"{name} {field} {path}",
            )


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(set(SWEEPING).difference(ROUNDS_APART)))
def test_each_member_trains_as_its_separate_run(name: str) -> None:
    case = CASES[name]
    agent = build(case)
    names, configurations = one_field_changes(agent)
    state, _ = agent.train(
        seed=0, n_timesteps=case.n_timesteps, sweep=configurations, logging_config=None
    )
    swept = floating_leaves(state)
    for row, field in enumerate(names, start=1):
        separate, _ = build(case, **{field: configurations[row][field]}).train(
            seed=0, n_timesteps=case.n_timesteps, logging_config=None
        )
        for path, leaf in floating_leaves(separate).items():
            np.testing.assert_allclose(
                swept[path][row],
                leaf[0],
                atol=ROUNDING,
                rtol=RELATIVE_ROUNDING,
                err_msg=f"{name} {field} {path}",
            )

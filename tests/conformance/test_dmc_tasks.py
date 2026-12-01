"""ajax.environments.dmc against the code it copies.

- dm_control 1.0.48 on MuJoCo 3.15.0, stepped by
  benchmarks/reference/dmc_tasks_dm_control.py (records in
  google_deepmind_dm_control):
  - a reset seeded as dm_control seeds its task starts where dm_control's did;
  - from each state dm_control reached, one step with its action reaches its
    observation and reward.
- TD-JEPA's evaluation tasks (facebookresearch/td_jepa@840a745, recorded on
  bob by benchmarks/reference/dmc_tasks_td_jepa.py; records in td_jepa): at
  each recorded physics state, each task's reward and observation are
  td_jepa's.

Tolerance: the same MuJoCo calls in the same order on the same state give the
same numbers up to the platform's float rounding. On Linux x86 with MuJoCo
3.15.0 every reset, observation and reward equals dm_control's exactly, and
every reward and observation equals td_jepa's (MuJoCo 3.3.7) exactly; a step
started without the solver's warm start already moves the observations by
2e-13. TOLERANCE allows 1e-8 for other platforms and MuJoCo versions, while a
wrong constant, sensor or step order moves them by 1e-3 or more.
"""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np
import pytest

from ajax.environments.dmc import TASKS, Simulation, rewards_at
from tests.conformance.originals import committed

TOLERANCE: dict[str, Any] = {"rtol": 1e-8, "atol": 1e-8}
STEPPED = ("walker-stand", "walker-walk", "walker-run", "cheetah-run")
SEEDS = (0, 1)


def _dm_control(name: str) -> dict:
    with np.load(committed("google_deepmind_dm_control") / f"{name}.npz") as record:
        return dict(record)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("name", STEPPED)
def test_a_seeded_reset_starts_where_dm_controls_does(name: str, seed: int) -> None:
    """Catches another start: a joint drawn out of order or range, or the
    cheetah's settling steps changed."""
    record, domain = _dm_control(name), name.split("-")[0]
    simulation = Simulation(domain)

    simulation.reset(np.random.RandomState(seed))

    np.testing.assert_allclose(
        simulation.data.qpos, record[f"reset_qpos.{seed}"], **TOLERANCE
    )
    np.testing.assert_allclose(
        simulation.data.qvel, record[f"reset_qvel.{seed}"], **TOLERANCE
    )
    np.testing.assert_allclose(
        simulation.observation(), record[f"reset_obs.{seed}"], **TOLERANCE
    )


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("name", STEPPED)
def test_each_step_from_dm_controls_state_reaches_its_observation_and_reward(
    name: str, seed: int
) -> None:
    """Catches another step: the physics sub-steps, their order (the sensors
    the reward reads left a step behind), the observation's parts or order,
    or a reward's constants."""
    record = _dm_control(name)
    domain, task = name.split("-")
    simulation = Simulation(domain)
    observations, rewards = [], []

    for qpos, qvel, warmstart, action in zip(
        *(record[f"{key}.{seed}"] for key in ("qpos", "qvel", "warmstart", "action")),
        strict=True,
    ):
        data = simulation.data
        data.qpos[:], data.qvel[:], data.qacc_warmstart[:] = qpos, qvel, warmstart
        # The state's positions and velocities, as dm_control's last step left them.
        mujoco.mj_step1(simulation.model, data)
        simulation.step(action)
        observations.append(simulation.observation())
        rewards.append(simulation.reward(task))

    np.testing.assert_allclose(observations, record[f"obs.{seed}"], **TOLERANCE)
    np.testing.assert_allclose(rewards, record[f"reward.{seed}"], **TOLERANCE)


@pytest.mark.parametrize(
    "domain, task",
    [(domain, task) for domain, tasks in TASKS.items() for task in tasks],
)
def test_rewards_and_observations_at_recorded_states_are_td_jepas(
    domain: str, task: str
) -> None:
    """Catches a task's reward differing from the one TD-JEPA evaluates (spin,
    written from its definition, among them) or an observation laid out
    otherwise than its evaluation's."""
    with np.load(committed("td_jepa") / f"dmc_{domain}.npz") as record:
        states, rewards, observations = (
            record["physics"],
            record[f"reward.{task}"],
            record[f"obs.{task}"],
        )
    simulation = Simulation(domain)
    ours = []
    for state in states:
        simulation.set_state(state)
        ours.append(simulation.observation())

    np.testing.assert_allclose(rewards_at(domain, task, states), rewards, **TOLERANCE)
    # td_jepa's evaluation casts its observations to float32.
    np.testing.assert_allclose(
        np.asarray(ours, np.float32), observations, rtol=1e-6, atol=1e-6
    )

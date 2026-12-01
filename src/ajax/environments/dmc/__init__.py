"""DeepMind Control's walker and cheetah tasks on MuJoCo, as TD-JEPA evaluates
on them: to evaluate a policy and to relabel ExORL's data with a task's reward.

The tasks (TASKS):
- walker stand, walk and run, and cheetah run: dm_control's
  (``google-deepmind/dm_control`` 1.0.48, Apache 2.0);
- walker flip, and cheetah walk, walk_backward and run_backward: Touati et
  al.'s (``facebookresearch/controllable_agent`` 5a9950b, MIT);
- walker spin: the task TD-JEPA's code evaluates in flip's place (see
  ``walker.spin``).

Their models, observations and rewards are copied from those sources, which
the files cite with their licences. dm_control needs labmaze, which has no
wheels past Python 3.12, so the tasks run on MuJoCo's own bindings.
:class:`Simulation` steps them as dm_control's ``control.Environment`` does
(``rl/control.py``, ``mujoco/engine.py``):
- a reset resets MuJoCo's data, runs a forward pass with actuation disabled,
  starts the domain's episode (random joint angles), and runs another such
  pass (``Physics.reset_context``);
- a step writes the action to the controls, then runs the domain's physics
  steps in dm_control's legacy order (``mj_step2``, ``mj_step`` for the rest,
  ``mj_step1``). The positions, velocities and sensors that the reward and
  the observation read are then the new state's;
- an episode lasts EPISODE_STEPS steps and never terminates.

The Gymnasium ids ``"dmc/<domain>-<task>-v0"`` (``"gymnasium:dmc/walker-run-v0"``,
see :mod:`ajax.environments.gymnasium`) run them. :func:`rewards_at` gives a
task's rewards at recorded physics states. MuJoCo comes with
``ajax-rl[gymnasium]``.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import numpy as np

TASKS = {
    "walker": ("stand", "walk", "run", "flip", "spin"),
    "cheetah": ("run", "run_backward", "walk", "walk_backward"),
}
# dm_control's step limit for both domains: 25 s of 25 ms control steps for
# the walker, 10 s of 10 ms ones for the cheetah.
EPISODE_STEPS = 1000
_ASSETS = Path(__file__).parent / "assets"


def _mujoco() -> Any:
    try:
        return importlib.import_module("mujoco")
    except ModuleNotFoundError as error:
        raise ImportError(
            "DeepMind Control's tasks run on MuJoCo: pip install"
            f" 'ajax-rl[gymnasium]' ({error})"
        ) from error


class Simulation:
    """One domain's MuJoCo model and data, reset and stepped as dm_control's
    ``control.Environment`` resets and steps them."""

    def __init__(self, domain: str):
        if domain not in TASKS:
            raise ValueError(f"unknown domain {domain!r}: one of {sorted(TASKS)}")
        mujoco = _mujoco()
        self._mujoco = mujoco
        self.domain = importlib.import_module(f"ajax.environments.dmc.{domain}")
        self.model = mujoco.MjModel.from_xml_path(str(_ASSETS / f"{domain}.xml"))
        self.data = mujoco.MjData(self.model)
        physics_step = self.model.opt.timestep
        control_step = self.domain.CONTROL_TIMESTEP
        self.n_sub_steps = (
            1 if control_step is None else round(control_step / physics_step)
        )
        steps = self.domain.TIME_LIMIT / (physics_step * self.n_sub_steps)
        assert round(steps) == EPISODE_STEPS, steps

    def _forward_without_actuation(self) -> None:
        mujoco, options = self._mujoco, self.model.opt
        flags = options.disableflags
        options.disableflags = flags | mujoco.mjtDisableBit.mjDSBL_ACTUATION
        mujoco.mj_forward(self.model, self.data)
        options.disableflags = flags

    def physics_steps(self, n: int) -> None:
        """``n`` physics steps, leaving every position- and velocity-dependent
        quantity in sync with the new state (dm_control's legacy step)."""
        mujoco = self._mujoco
        if self.model.opt.integrator != mujoco.mjtIntegrator.mjINT_RK4:
            mujoco.mj_step2(self.model, self.data)
            if n > 1:
                mujoco.mj_step(self.model, self.data, n - 1)
        else:
            mujoco.mj_step(self.model, self.data, n)
        mujoco.mj_step1(self.model, self.data)

    def reset(self, random: np.random.RandomState) -> None:
        """A new episode, its random start drawn from ``random``."""
        self._mujoco.mj_resetData(self.model, self.data)
        self._forward_without_actuation()
        self.domain.initialize(self.model, self.data, random, self.physics_steps)
        self._forward_without_actuation()

    def set_state(self, state: np.ndarray) -> None:
        """A physics state ``[qpos, qvel]``, as dm_control's ``get_state``
        returns it and ExORL records it, set inside a reset."""
        nq, nv = self.model.nq, self.model.nv
        if len(state) != nq + nv:
            raise ValueError(
                f"a {len(state)}-long state, not qpos ({nq}) and qvel ({nv})"
            )
        self._mujoco.mj_resetData(self.model, self.data)
        self._forward_without_actuation()
        self.data.qpos[:], self.data.qvel[:] = state[:nq], state[nq:]
        self._forward_without_actuation()

    def step(self, action: np.ndarray) -> None:
        """One control step: ``action`` on the actuators for its physics steps."""
        self.data.ctrl[:] = action
        self.physics_steps(self.n_sub_steps)

    def observation(self) -> np.ndarray:
        return self.domain.observation(self.data)

    def reward(self, task: str) -> float:
        return float(self.domain.REWARDS[task](self.data))


def rewards_at(domain: str, task: str, states: np.ndarray) -> np.ndarray:
    """``task``'s reward at each physics state of ``states [N, nq + nv]``,
    each set inside a reset (:meth:`Simulation.set_state`), as ExORL relabels
    its data (``denisyarats/exorl``, ``replay_buffer.py``)."""
    if task not in TASKS.get(domain, ()):
        raise ValueError(f"unknown task {domain} {task}: one of {TASKS}")
    simulation = Simulation(domain)
    rewards = np.empty(len(states))
    for row, state in enumerate(np.asarray(states, np.float64)):
        simulation.set_state(state)
        rewards[row] = simulation.reward(task)
    return rewards


__all__ = ["EPISODE_STEPS", "TASKS", "Simulation", "rewards_at"]

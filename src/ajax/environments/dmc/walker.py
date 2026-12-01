# Copyright 2017 The dm_control Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or  implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
#
# Copyright (c) Meta Platforms, Inc. and affiliates (flip).
#
# Adapted into Ajax from google-deepmind/dm_control at 1.0.48
# (c22ec28159c541c8c6b6546cd56d41dcaf7fb33b), dm_control/suite/walker.py and
# dm_control/suite/utils/randomizers.py, licence in LICENSE.dm_control: the
# observation, the stand, walk and run rewards and the episode start, unchanged
# in what they compute, written on MuJoCo's bindings instead of dm_control's
# Physics. flip: from facebookresearch/controllable_agent at 5a9950b
# (5a9950b07f1edcb4bddd04f5819379541793d975),
# url_benchmark/custom_dmc_tasks/walker.py, MIT, licence in
# LICENSE.controllable_agent. spin: written in Ajax (see its docstring).

"""DeepMind Control's planar walker: its observation, rewards and episode start."""

from __future__ import annotations

from typing import Callable

import mujoco
import numpy as np

from ajax.environments.dmc.rewards import tolerance

TIME_LIMIT = 25  # seconds: 1,000 control steps
CONTROL_TIMESTEP = 0.025  # ten physics steps of 2.5 ms
# Minimal height of torso over foot above which stand reward is 1.
_STAND_HEIGHT = 1.2
# Horizontal speeds (meters/second) above which move reward is 1.
_WALK_SPEED = 1
_RUN_SPEED = 8
# Flip's angular momentum above which its move reward is 1.
_SPIN_SPEED = 5


def observation(data: mujoco.MjData) -> np.ndarray:
    """Body orientations (each body's xx and xz), torso height, velocities."""
    orientations = data.xmat[1:][:, [0, 2]].ravel()
    return np.concatenate([orientations, [data.body("torso").xpos[2]], data.qvel])


def _stand_reward(data: mujoco.MjData) -> float:
    standing = tolerance(
        data.body("torso").xpos[2],
        bounds=(_STAND_HEIGHT, float("inf")),
        margin=_STAND_HEIGHT / 2,
    )
    upright = (1 + data.body("torso").xmat[8]) / 2
    return (3 * standing + upright) / 4


def _moving(data: mujoco.MjData, speed: float) -> float:
    return tolerance(
        data.sensor("torso_subtreelinvel").data[0],
        bounds=(speed, float("inf")),
        margin=speed / 2,
        value_at_margin=0.5,
        sigmoid="linear",
    )


def _angular_momentum(data: mujoco.MjData) -> float:
    return data.body("torso").subtree_angmom[1]


def stand(data: mujoco.MjData) -> float:
    return _stand_reward(data)


def walk(data: mujoco.MjData) -> float:
    return _stand_reward(data) * (5 * _moving(data, _WALK_SPEED) + 1) / 6


def run(data: mujoco.MjData) -> float:
    return _stand_reward(data) * (5 * _moving(data, _RUN_SPEED) + 1) / 6


def flip(data: mujoco.MjData) -> float:
    move = tolerance(
        _angular_momentum(data),
        bounds=(_SPIN_SPEED, float("inf")),
        margin=_SPIN_SPEED,
        value_at_margin=0,
        sigmoid="linear",
    )
    return _stand_reward(data) * (5 * move + 1) / 6


def spin(data: mujoco.MjData) -> float:
    """The torso's angular momentum reaching 10, with no standing term:
    tolerance(angular momentum, bounds (10, inf), margin 10, linear, 0 at the
    margin). Written in Ajax from that definition, the walker task TD-JEPA's
    code evaluates (``facebookresearch/td_jepa@840a745``,
    ``envs/dmc_tasks/walker.py``, cited only: that code is CC BY-NC 4.0 and
    none of it is copied)."""
    return tolerance(
        _angular_momentum(data),
        bounds=(10, float("inf")),
        margin=10,
        value_at_margin=0,
        sigmoid="linear",
    )


REWARDS = {"stand": stand, "walk": walk, "run": run, "flip": flip, "spin": spin}


def initialize(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    random: np.random.RandomState,
    _step: Callable[[int], None],
) -> None:
    """dm_control's randomize_limited_and_rotational_joints on the walker's
    joints, in joint order: a limited joint uniform in its range, the free
    hinge uniform in [-pi, pi], the free slides left where they are. No
    physics step (the cheetah's start takes some)."""
    for joint in range(model.njnt):
        kind = mujoco.mjtJoint(model.jnt_type[joint])
        address = model.jnt_qposadr[joint]
        assert kind in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)
        if model.jnt_limited[joint]:
            data.qpos[address] = random.uniform(*model.jnt_range[joint])
        elif kind == mujoco.mjtJoint.mjJNT_HINGE:
            data.qpos[address] = random.uniform(-np.pi, np.pi)

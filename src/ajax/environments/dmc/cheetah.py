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
# Copyright (c) Meta Platforms, Inc. and affiliates (walk, walk_backward,
# run_backward).
#
# Adapted into Ajax from google-deepmind/dm_control at 1.0.48
# (c22ec28159c541c8c6b6546cd56d41dcaf7fb33b), dm_control/suite/cheetah.py,
# licence in LICENSE.dm_control: the observation, the run reward and the
# episode start, unchanged in what they compute, written on MuJoCo's bindings
# instead of dm_control's Physics. walk, walk_backward and run_backward: from
# facebookresearch/controllable_agent at 5a9950b
# (5a9950b07f1edcb4bddd04f5819379541793d975),
# url_benchmark/custom_dmc_tasks/cheetah.py, MIT, licence in
# LICENSE.controllable_agent. Its cheetah.xml differs from dm_control's only in
# the ground plane's drawn size (MuJoCo's planes collide as infinite), so both
# use dm_control's.

"""DeepMind Control's cheetah: its observation, rewards and episode start."""

from __future__ import annotations

from typing import Callable

import mujoco
import numpy as np

from ajax.environments.dmc.rewards import tolerance

TIME_LIMIT = 10  # seconds: 1,000 control steps
CONTROL_TIMESTEP = None  # one physics step of 10 ms
# Running speed above which reward is 1.
_RUN_SPEED = 10
_WALK_SPEED = 2


def observation(data: mujoco.MjData) -> np.ndarray:
    """The state, ignoring horizontal position to keep translational invariance."""
    return np.concatenate([data.qpos[1:], data.qvel])


def _moving(data: mujoco.MjData, speed: float, direction: int) -> float:
    return tolerance(
        direction * data.sensor("torso_subtreelinvel").data[0],
        bounds=(speed, float("inf")),
        margin=speed,
        value_at_margin=0,
        sigmoid="linear",
    )


def run(data: mujoco.MjData) -> float:
    return _moving(data, _RUN_SPEED, 1)


def run_backward(data: mujoco.MjData) -> float:
    return _moving(data, _RUN_SPEED, -1)


def walk(data: mujoco.MjData) -> float:
    return _moving(data, _WALK_SPEED, 1)


def walk_backward(data: mujoco.MjData) -> float:
    return _moving(data, _WALK_SPEED, -1)


REWARDS = {
    "run": run,
    "run_backward": run_backward,
    "walk": walk,
    "walk_backward": walk_backward,
}


def initialize(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    random: np.random.RandomState,
    step: Callable[[int], None],
) -> None:
    """The limited joints uniform in their ranges, then 200 physics steps to
    let the model settle, and the clock set back to 0."""
    # The indexing below assumes that all joints have a single DOF.
    assert model.nq == model.njnt
    is_limited = model.jnt_limited == 1
    lower, upper = model.jnt_range[is_limited].T
    data.qpos[is_limited] = random.uniform(lower, upper)
    step(200)
    data.time = 0

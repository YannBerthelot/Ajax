"""facebookresearch/td_jepa's DeepMind Control task rewards and observations, recorded for the check
that ajax.environments.dmc gives the same (tests/conformance/test_dmc_tasks.py).

td_jepa is CC BY-NC 4.0: it is never vendored into Ajax nor run in CI, and only the numbers this
script writes are committed (tests/conformance/records/td_jepa), with the machine that made them.
By the owner's decisions of 2026-12-01 it runs on bob, or on flanders while bob is busy, in an
environment of its own: td_jepa at its pinned commit, with its uv.lock's versions of every package
the recording imports (the task code imports no torch):

    git clone https://github.com/facebookresearch/td_jepa && cd td_jepa
    git checkout 840a745455a124f04a58ae7ee31d7d5054e381f5
    uv venv --python 3.11 env && uv pip install --python env/bin/python "dm-control==1.0.34" \
        "mujoco==3.3.7" "gymnasium==1.2.1" "numpy==2.3.4" "pydantic==2.12.3" "dm-env==1.6"
    PYTHONPATH=. env/bin/python <Ajax>/benchmarks/reference/dmc_tasks_td_jepa.py OUT_DIR

Imports nothing from Ajax. Per domain of TASKS, the physics states are made by td_jepa's own
environment: EPISODES episodes of uniform random actions from seeded resets, every STRIDE-th state
kept, each also kept with its velocities scaled by a factor drawn in [0, MAX_SCALE] (random actions
seldom reach the run and spin speeds the rewards saturate at). Per task, the rewards are those of
td_jepa's relabelling (DMCEnvConfig.get_relabel_fn: the state reached and the action that reached it),
and the observations those of its evaluation environment (dmc.make, dm_control's flat observation) at
each state. One .npz per domain, dmc_<domain>.npz: ``physics`` [N, P], ``action`` [N, A],
``reward.<task>`` [N], ``obs.<task>`` [N, O], and ``meta`` (JSON: commit, versions, settings).
"""

import json
import pathlib
import platform
import sys
from importlib.metadata import version

import numpy as np
from dm_control.rl.control import flatten_observation
from metamotivo.envs.dmc import DMCEnvConfig
from metamotivo.envs.dmc_tasks import dmc

COMMIT = "840a745455a124f04a58ae7ee31d7d5054e381f5"
# td_jepa's evaluation tasks (envs/dmc_tasks/__init__.py ALL_TASKS), with walker flip, the task the
# paper's cited source (Touati et al., 2023) evaluates in spin's place.
TASKS = {
    "walker": ("stand", "walk", "run", "spin", "flip"),
    "cheetah": ("walk", "walk_backward", "run", "run_backward"),
}
EPISODES, STEPS, STRIDE, MAX_SCALE, SEED = 4, 200, 10, 4.0, 0


def states(domain: str, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Physics states reached by random actions, each also with scaled velocities, and the
    actions that reached them."""
    env = dmc.make(f"{domain}_{TASKS[domain][0]}", seed=SEED)
    physics, nq = env._physics, env._physics.model.nq
    kept, actions = [], []
    for _ in range(EPISODES):
        env.reset()
        for step in range(STEPS):
            action = rng.uniform(-1.0, 1.0, env.action_spec().shape).astype(np.float32)
            env.step(action)
            if step % STRIDE == 0:
                state = physics.get_state().copy()
                faster = state.copy()
                faster[nq:] *= rng.uniform(0.0, MAX_SCALE)
                kept += [state, faster]
                actions += [action, action]
    return np.stack(kept), np.stack(actions)


def observations(domain: str, task: str, physics_states: np.ndarray) -> np.ndarray:
    """td_jepa's evaluation observation at each state: its task's observation, flattened."""
    env = dmc.make(f"{domain}_{task}", seed=SEED)
    out = []
    for state in physics_states:
        with env._physics.reset_context():
            env._physics.set_state(state)
        observed = flatten_observation(env._task.get_observation(env._physics))
        out.append(np.asarray(observed["observations"], np.float32))
    return np.stack(out)


def main(out_dir: str) -> None:
    folder = pathlib.Path(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    for domain, tasks in TASKS.items():
        physics_states, actions = states(domain, rng)
        arrays = {"physics": physics_states, "action": actions}
        for task in tasks:
            relabel = DMCEnvConfig(domain=domain, task=task).get_relabel_fn(task)
            arrays[f"reward.{task}"] = np.asarray(
                relabel(physics_states, actions), np.float64
            )[:, 0]
            arrays[f"obs.{task}"] = observations(domain, task, physics_states)
        meta = {
            "td_jepa": COMMIT,
            "machine": platform.node(),
            "dm_control": version("dm-control"),
            "mujoco": version("mujoco"),
            "episodes": EPISODES,
            "steps": STEPS,
            "stride": STRIDE,
            "max_scale": MAX_SCALE,
            "seed": SEED,
        }
        np.savez_compressed(
            folder / f"dmc_{domain}.npz", meta=json.dumps(meta), **arrays
        )
        print(domain, {k: v.shape for k, v in arrays.items()})


if __name__ == "__main__":
    main(sys.argv[1])

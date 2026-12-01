"""dm_control's walker and cheetah tasks stepped, recorded for the check that
ajax.environments.dmc steps them the same (tests/conformance/test_dmc_tasks.py).

dm_control needs labmaze, which has no wheels past Python 3.12, so this runs once
in a Python 3.12 environment of its own, with the MuJoCo of Ajax's uv.lock:

    uv venv --python 3.12 dmc && uv pip install --python dmc/bin/python \\
        "dm-control==1.0.48" "mujoco==3.15.0"
    dmc/bin/python benchmarks/reference/dmc_tasks_dm_control.py OUT_DIR

Imports nothing from Ajax. Per task of TASKS and seed of SEEDS: the task loaded
with that seed (dm_control's own episode starts) and reset, then STEPS uniform
random actions. Recorded: the reset's state and observation, and per step the
state before it (qpos, qvel and the solver's warm start qacc_warmstart, which
the next step starts from), the action, and the observation and reward after
it. One .npz per task, <domain>-<task>.npz, its arrays keyed by seed.
"""

import json
import pathlib
import sys
from importlib.metadata import version

import numpy as np
from dm_control import suite

TASKS = (("walker", "stand"), ("walker", "walk"), ("walker", "run"), ("cheetah", "run"))
SEEDS, STEPS = (0, 1), 150


def record(domain: str, task: str, seed: int) -> dict[str, np.ndarray]:
    env = suite.load(domain, task, task_kwargs={"random": seed})
    data, rng = env.physics.data, np.random.default_rng(seed)
    first = env.reset()
    out: dict[str, list] = {
        k: [] for k in ("qpos", "qvel", "warmstart", "action", "obs", "reward")
    }
    reset = {"reset_qpos": data.qpos.copy(), "reset_qvel": data.qvel.copy()}
    reset["reset_obs"] = np.concatenate([v.ravel() for v in first.observation.values()])
    spec = env.action_spec()
    for _ in range(STEPS):
        action = rng.uniform(spec.minimum, spec.maximum)
        out["qpos"].append(data.qpos.copy())
        out["qvel"].append(data.qvel.copy())
        out["warmstart"].append(data.qacc_warmstart.copy())
        out["action"].append(action)
        step = env.step(action)
        out["obs"].append(
            np.concatenate([v.ravel() for v in step.observation.values()])
        )
        out["reward"].append(step.reward)
    arrays = {k: np.asarray(v, np.float64) for k, v in out.items()}
    arrays.update(reset)
    return arrays


def main(out_dir: str) -> None:
    folder = pathlib.Path(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    meta = {
        "dm_control": version("dm-control"),
        "mujoco": version("mujoco"),
        "steps": STEPS,
    }
    for domain, task in TASKS:
        arrays = {
            f"{name}.{seed}": value
            for seed in SEEDS
            for name, value in record(domain, task, seed).items()
        }
        np.savez_compressed(
            folder / f"{domain}-{task}.npz", meta=json.dumps(meta), **arrays
        )
        print(domain, task, sorted({k.split(".")[0] for k in arrays}))


if __name__ == "__main__":
    main(sys.argv[1])

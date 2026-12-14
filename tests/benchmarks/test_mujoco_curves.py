"""``benchmarks/mujoco_curves.py train``, checkpointed in chunks.

The contract (the owner's, 2026-12-09, after two reboots of bob lost runs
without checkpoints): a run stopped after a chunk and run again goes on from
that chunk's state and records the evaluations the run never interrupted
records, on Gymnasium's side too (the owner, 2026-12-14: its simulators
resume with the run).
"""

import numpy as np
import pytest
from agent_suite import AjaxTrainer
from mujoco_curves import train_in_chunks

import ajax

SEEDS = [0, 1]
BUDGET, CHUNK, EVERY = 128, 64, 32
# Updates from step 32, inside the first chunk, so both chunks train; one
# every 2 steps keeps the test under the fast tier's 128 updates.
TINY_SAC = {
    "train_frequency": 2,
    "actor_architecture": ("16", "relu"),
    "critic_architecture": ("16", "relu"),
    "learning_starts": 32,
    "batch_size": 16,
    "buffer_size": 1000,
}


def curves(folder, chunk, max_chunks=0, task="Pendulum-v1"):
    """train_in_chunks on a tiny SAC on ``task``, a new agent each call (as
    a new process builds it)."""
    agent = ajax.SAC(task, **TINY_SAC)
    trainer = AjaxTrainer(agent, SEEDS, BUDGET, EVERY, folder / "ckpt")
    return train_in_chunks(trainer, chunk, folder / "chunks.jsonl", max_chunks)


@pytest.mark.filterwarnings(
    "ignore::ajax.environments.gymnasium.PythonEnvironmentWarning"
)
@pytest.mark.parametrize("task", ["Pendulum-v1", "gymnasium:Hopper-v5"])
def test_a_run_stopped_after_a_chunk_resumes_as_the_run_never_stopped(tmp_path, task):
    """Catches a resume that restarts from step 0, loses the trained state
    (networks, optimiser, replay) or records the first chunk twice."""
    (whole,) = curves(tmp_path / "whole", chunk=BUDGET, task=task)

    stopped = curves(tmp_path / "split", CHUNK, max_chunks=1, task=task)
    resumed = curves(tmp_path / "split", CHUNK, task=task)

    assert stopped is None
    assert [(r["start"], r["end"]) for r in resumed] == [(0, 64), (64, 128)]
    steps = [step for r in resumed for step in r["steps"]]
    assert steps == whole["steps"] == [32, 64, 96, 128]
    returns = np.concatenate([r["returns"] for r in resumed], axis=1)
    # The two programs compile apart and may round apart (P4's SAC cell:
    # 3.4e-5 in the state); a lost state moves Pendulum's returns by tens.
    np.testing.assert_allclose(returns, whole["returns"], rtol=1e-3)

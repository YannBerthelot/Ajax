"""IQL against its original, ikostrikov/implicit_q_learning (vendored at 09d7002), one update at a
time.

The original's Learner (configs/mujoco_config.py, its actor's learning rate decayed over 2,000 updates
by its cosine schedule) trains by train_offline.py's loop on rows of uniform random actions on two
tasks with the action box [-1, 1] (MountainCarEnds terminating every 20th step), and its updates 0, 1
and 1000 are recorded (benchmarks/reference/conformance_iql.py, originals.recorded). From the same
state, on the same batch, Ajax's IQL makes the same update (iql_original.py): V's expectile step, the
actor's advantage-weighted step and the critics' step on V after its step, then the targets' Polyak
step. Every leaf of the actor, both critics and their targets, V, the three Adams and the actor's
schedule count must change as the original's do within the float32-rounding tolerance (submaps); the
1000th update checks the decayed rate. A planted fault (expectile 0.72) must fail the check.
"""

import numpy as np
import pytest

from tests.conformance import iql_original, originals

ENVS = ("MountainCarContinuous-v0", "MountainCarEnds")


@pytest.fixture(scope="module")
def records(tmp_path_factory):
    scratch = tmp_path_factory.mktemp("iql")
    return originals.recorded(
        "ikostrikov_iql",
        "conformance_iql.py",
        ENVS,
        scratch,
        project=originals.JAX_OFFLINE_ENV,
    )


@pytest.fixture(scope="module")
def ours(records) -> dict:
    return {p: iql_original.run(records, p) for p in ("f32", "f64")}


@pytest.mark.parametrize("env_id", ENVS)
def test_one_update_matches_the_originals(records, ours, env_id):
    for report in originals.reports(records, ours, env_id, ours["f32"]):
        assert not report.failures, str(report)


def test_the_batches_hold_terminations_and_none(records):
    """MountainCarEnds' batches hold terminated rows, MountainCar's none: the check covers both."""
    for env_id, ends in (
        ("MountainCarEnds", True),
        ("MountainCarContinuous-v0", False),
    ):
        for path in records.glob(f"{env_id}_*.npz"):
            assert bool((np.load(path)["batch.masks"] == 0).any()) == ends, path.stem


def test_a_planted_fault_fails_the_check(records, ours):
    faulty = iql_original.run(records, "f32", "expectile")
    assert all(r.failures for r in originals.reports(records, ours, ENVS[0], faulty))

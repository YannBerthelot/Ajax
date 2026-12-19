"""DQN against its classic-control reference, CleanRL's dqn_jax.py (vendored at fe8d8a0), one update
at a time.

CleanRL's script runs unmodified on two gymnasium tasks, CartPole (rewards 1, terminations) and
MountainCar (three actions, rewards -1), and its 1st, 50th and 51st updates are recorded
(benchmarks/reference/conformance_dqn.py, originals.recorded): the 50th comes at global_step 1500,
where the script refreshes its target after the update, so the record after it holds the refreshed
target. From the same state, on the same batch, Ajax's DQN makes the same update (dqn_cleanrl.py),
and every leaf of the Q-network, its target, Adam's moments and counts must change as CleanRL's do
within the float32-rounding tolerance (submaps). Ajax's update count is read off CleanRL's global_step
by DQN's docstring, so the check also pins the target's refresh phase: a refresh one update early or
late leaves the target of the 50th or 51st record unequal to CleanRL's. A planted fault (gamma 0.991)
must fail the check.
"""

import numpy as np
import pytest

from tests.conformance import dqn_cleanrl, originals

ENVS = ("CartPole-v1", "MountainCar-v0")


@pytest.fixture(scope="module")
def records(tmp_path_factory):
    scratch = tmp_path_factory.mktemp("dqn")
    return originals.recorded(
        "cleanrl_dqn",
        "conformance_dqn.py",
        ENVS,
        scratch,
        project=originals.CLEANRL_ENV,
    )


@pytest.fixture(scope="module")
def ours(records) -> dict:
    return {p: dqn_cleanrl.run(records, p) for p in ("f32", "f64")}


@pytest.mark.parametrize("env_id", ENVS)
def test_one_update_matches_cleanrls(records, ours, env_id):
    for report in originals.reports(records, ours, env_id, ours["f32"]):
        assert not report.failures, str(report)


def test_the_records_hold_a_refresh_and_terminations(records):
    """The 50th update's record ends with the target refreshed to the new parameters, the others
    with the target unchanged, and the batches hold terminated rows: the check covers both."""
    for path in records.glob("*.npz"):
        a = np.load(path)
        refreshed = np.array_equal(
            a["f32.target.Dense_0.kernel"], a["f32.params.Dense_0.kernel"]
        )
        assert refreshed == (int(a["global_step"]) % 500 == 0), path.stem
    dones = [np.load(p)["batch.done"].sum() for p in records.glob("CartPole-v1_*.npz")]
    assert sum(dones) > 0


def test_a_planted_fault_fails_the_check(records, ours):
    faulty = dqn_cleanrl.run(records, "f32", "gamma")
    assert all(r.failures for r in originals.reports(records, ours, ENVS[0], faulty))

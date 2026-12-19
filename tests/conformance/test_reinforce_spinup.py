"""REINFORCE against its reference, Spinning Up's VPG (vendored at 038665d), one update at a time.

vpg() runs unmodified (refcmp_spinup's single-process stand-ins) on two gymnax tasks, CartPole
(discrete, terminations) and Pendulum (Gaussian, time limits), 500 steps an epoch with max_ep_len the
task's time limit, and its first two updates are recorded with their rollouts
(benchmarks/reference/conformance_reinforce.py, originals.recorded): the first from fresh Adams, the
second from stepped ones. From the same state, on the same rollout, Ajax's REINFORCE makes the same
update (reinforce_spinup.py): GAE(0.97) advantages normalised over the rollout, the reward-to-go
bootstrapped where an episode is cut, one policy step and 80 critic steps. Every leaf of both networks,
the log-std and both Adams must change as vpg's do within the float32-rounding tolerance (submaps).
A planted fault (gae_lambda 0.96) must fail the check.
"""

import numpy as np
import pytest

from tests.conformance import originals, reinforce_spinup

ENVS = ("CartPole-v1", "Pendulum-v1")


@pytest.fixture(scope="module")
def records(tmp_path_factory):
    scratch = tmp_path_factory.mktemp("reinforce")
    return originals.recorded(
        "openai_spinningup",
        "conformance_reinforce.py",
        ENVS,
        scratch,
        project=originals.SPINUP_ENV,
    )


@pytest.fixture(scope="module")
def ours(records) -> dict:
    return {p: reinforce_spinup.run(records, p) for p in ("f32", "f64")}


@pytest.mark.parametrize("env_id", ENVS)
def test_one_update_matches_vpgs(records, ours, env_id):
    for report in originals.reports(records, ours, env_id, ours["f32"]):
        assert not report.failures, str(report)


def test_the_rollouts_hold_terminations_time_limits_and_a_cut(records):
    """CartPole's rollouts end episodes by termination, Pendulum's by time limits, and each epoch
    cuts its last episode: the check covers all three ends."""
    for path in records.glob("*.npz"):
        a = np.load(path)
        ends = a["rollout.terminated"] | a["rollout.truncated"]
        assert not ends[-1], path.stem
        kind = "terminated" if path.stem.startswith("CartPole") else "truncated"
        assert a[f"rollout.{kind}"].any(), path.stem


def test_a_planted_fault_fails_the_check(records, ours):
    faulty = reinforce_spinup.run(records, "f32", "gae_lambda")
    for env_id in ENVS:
        assert all(r.failures for r in originals.reports(records, ours, env_id, faulty))

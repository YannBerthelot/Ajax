"""DAgger's fit against its reference code's, imitation's behaviour cloning (HumanCompatibleAI/imitation
at e5ef188), one fit at a time.

DAgger's update in the reference (DAggerTrainer.extend_and_update) trains its behaviour cloner, bc.BC at
its defaults, for 4 epochs on every row aggregated so far; Ajax's IterationFit is that fit. bc.BC runs
unmodified on the rows of two rounds of 500 random-action steps on CartPole (a categorical policy)
and MountainCarContinuous (a Gaussian, the expert's actions in [-1, 1], the units Ajax fits in), labelled
by a fixed expert, and both rounds' fits are recorded with their epoch orders
(benchmarks/reference/conformance_dagger.py, originals.recorded): the first from a fresh Adam, the second
from the first's, as the reference's one optimiser carries over. From the same policy, on the same
rows in the same orders, Ajax's fit (dagger_imitation.py) must move every leaf of the policy, its
log-std and its Adam as the reference's within the float32-rounding tolerance (submaps). A planted fault
(learning rate 1.1e-3) must fail the check.
"""

import pytest

from tests.conformance import dagger_imitation, originals

ENVS = ("CartPole-v1", "MountainCarContinuous-v0")


@pytest.fixture(scope="module")
def records(tmp_path_factory):
    scratch = tmp_path_factory.mktemp("dagger")
    return originals.recorded(
        "imitation_dagger",
        "conformance_dagger.py",
        ENVS,
        scratch,
        project=originals.IMITATION_ENV,
    )


@pytest.fixture(scope="module")
def ours(records) -> dict:
    return {p: dagger_imitation.run(records, p) for p in ("f32", "f64")}


@pytest.mark.parametrize("env_id", ENVS)
def test_one_fit_matches_imitations(records, ours, env_id):
    for report in originals.reports(records, ours, env_id, ours["f32"]):
        assert not report.failures, str(report)


def test_a_planted_fault_fails_the_check(records, ours):
    faulty = dagger_imitation.run(records, "f32", "learning_rate")
    for env_id in ENVS:
        assert all(r.failures for r in originals.reports(records, ours, env_id, faulty))

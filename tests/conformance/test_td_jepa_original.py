"""TD-JEPA against its original, facebookresearch/td_jepa (840a745), one update at a time.

td_jepa is CC BY-NC 4.0: it runs in its own environment, never in CI, and only its records are
committed, made on flanders (benchmarks/reference/conformance_td_jepa.py says how to remake them).
Three cases: the asymmetric agent, the symmetric one, and goals whitened by the task features'
covariance. Ajax makes the same
update from the same state, batch and draws (td_jepa_original.py, in this process), and every leaf's
change must agree within 10 times the two sides' float32 rounding errors (originals.reports): the
encoders, the predictors, their EMA targets, the actor, every Adam moment and psi's covariance. A
planted fault (a discount of 0.97 instead of 0.98) must fail the check.
"""

import pytest

from tests.conformance import originals, td_jepa_original

ENV = "tdjepa"


@pytest.fixture(scope="module")
def records():
    return originals.committed("td_jepa")


@pytest.fixture(scope="module")
def ours(records) -> dict:
    return {p: td_jepa_original.run(records, p) for p in ("f32", "f64")}


def test_one_update_matches_td_jepas(records, ours):
    for report in originals.reports(records, ours, ENV, ours["f32"]):
        assert not report.failures, str(report)


def test_a_planted_fault_fails_the_check(records, ours):
    faulty = td_jepa_original.run(records, "f32", "discount")
    assert any(f.failures for f in originals.reports(records, ours, ENV, faulty))

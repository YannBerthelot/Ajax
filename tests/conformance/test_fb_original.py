"""FB against its original, facebookresearch/controllable_agent (5a9950b, the ICLR 2023 paper's code),
one update and five in a row.

controllable_agent's agent imports its DeepMind Control wrappers, so it runs in its own environment,
never in CI, and only its records are committed, made on flanders (benchmarks/reference/
conformance_fb.py says how to remake them). Ajax makes the same updates from the same state, batches
and draws (fb_original.py, in this process), and every leaf's change must agree within 10 times the
two sides' float32 rounding errors (originals.reports): F and B, their EMA targets, the actor and
every Adam moment. Five updates in a row hold what one cannot: Adam's moments and counts carried
across steps, the targets' EMA as each step leaves it, and each read of an online or a target
network at the version the reference reads. A planted fault (a discount of 0.97 instead of 0.98)
must fail the check.
"""

import pytest

from tests.conformance import fb_original, originals

ENV = "fb"


@pytest.fixture(scope="module")
def records():
    return originals.committed("controllable_agent")


@pytest.fixture(scope="module")
def ours(records) -> dict:
    return {p: fb_original.run(records, p) for p in ("f32", "f64")}


def test_one_update_matches_controllable_agents(records, ours):
    for report in originals.reports(records, ours, ENV, ours["f32"]):
        assert not report.failures, str(report)


def test_a_planted_fault_fails_the_check(records, ours):
    faulty = fb_original.run(records, "f32", "discount")
    assert any(f.failures for f in originals.reports(records, ours, ENV, faulty))

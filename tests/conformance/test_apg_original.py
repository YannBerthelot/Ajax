"""APG against its in-context controller's reference, buswayne/in-context-controller (7eb094ce17), one
update at a time.

The reference's closed-loop training (train_onestep_lin_CL.py, scratch init, a 50-step sequence and a
2-layer, 16-wide GPT with its PID layer) is recorded at its first two updates, the second from stepped
AdamW moments and the first non-zero rate of its warmup (benchmarks/reference/conformance_apg.py; the
repository has no licence, so only its records are committed). Its starting state has zero position
embeddings, which Ajax replaces by relative positions, and a zero integral gain, which keeps its
controls inside the [-1, 1] Ajax clips them to. From the same state, on the same plant, reference
signal and reference model, Ajax's contextual_controller makes the same update (apg_original.py): the
reference's loss (objective="reference_mse"), exact GELU, no derivative term at the first step, as the
owner chose on 2026-12-10. Every weight but the two position encodings, and AdamW's moments and steps,
must change as the reference's within the float32-rounding tolerance (submaps). A planted fault (the
return as the objective, over every output) must fail the check.
"""

import numpy as np
import pytest

from tests.conformance import apg_original, originals

RECORDS = originals.committed("buswayne_in_context_controller")


@pytest.fixture(scope="module")
def ours() -> dict:
    return {p: apg_original.run(RECORDS, p) for p in ("f32", "f64")}


def test_each_recorded_update_matches_the_references(ours):
    reports = originals.reports(RECORDS, ours, "apg", ours["f32"])
    assert len(reports) == 2
    for report in reports:
        assert not report.failures, str(report)
        assert len(report.checks) == 61, (
            report.context
        )  # every leaf but wpe and the biases


def test_the_controls_stay_inside_the_box_ajax_clips_to():
    """Ajax clips an unsquashed action to [-1, 1]; the reference does not. Above 1 the two would
    differ by design, not by a bug."""
    for path in RECORDS.glob("apg_*.npz"):
        assert float(np.load(path)["u_max"]) < 1.0, path.stem


def test_a_planted_fault_fails_the_check(ours):
    faulty = apg_original.run(RECORDS, "f32", "return")
    assert all(r.failures for r in originals.reports(RECORDS, ours, "apg", faulty))

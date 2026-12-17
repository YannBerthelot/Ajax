"""Confirmation on fresh seeds, and the pilot of early ranks.

Contract (confirm's and pilot's docstrings, the owner's explore-then-confirm
rule of 2026-12-16):

- confirmation trains on seeds no search tunes on, the same seeds in both
  arms, n per arm and interim;
- a pick that is the baseline is never declared different: AdaStop's
  "equal", a paired difference of exactly 0, and the smallest gap the test
  could have detected as the bound;
- a pilot reports, per rung of the most aggressive bracket, a rank
  correlation with its interval, and the first rung whose interval clears
  the threshold as the shortest first rung (the full budget if none does).
"""

from __future__ import annotations

from ajax import hpo
from tests.hpo.test_search import EVERY, PLAN, SPACE, tiny_ppo


def test_a_pick_that_is_the_baseline_is_not_declared_different():
    """Catches unpaired seeds (the arms' runs would differ) or a decision
    read off the point estimate."""
    result = hpo.confirm(tiny_ppo, {}, n_timesteps=64, eval_every=EVERY, n=2, K=2)
    assert result.decision == "equal"
    assert result.difference == (0.0, (0.0, 0.0))
    assert result.resolution is not None and result.resolution >= 0
    assert (result.scores["pick"] == result.scores["baseline"]).all()


def test_confirmation_seeds_are_fresh():
    """Catches confirming on the tuning seeds, which chose the pick."""
    result = hpo.confirm(tiny_ppo, {}, n_timesteps=32, eval_every=EVERY, n=2, K=2)
    tuning = set(range(PLAN.seeds))
    assert not tuning.intersection(result.seeds)
    assert len(result.seeds) == len(result.scores["pick"]) == 4


def test_a_pilot_reports_each_early_rung_against_the_end():
    found = hpo.pilot(tiny_ppo, SPACE, PLAN, eval_every=EVERY, candidates=6)
    # The aggressive bracket of PLAN: rungs at 32 and 96; the last is the end.
    assert [t for t, _, _ in found.rungs] == [32]
    _, rho, (low, high) = found.rungs[0]
    assert -1 <= low <= rho <= high <= 1
    assert found.min_timesteps in (32, 96)

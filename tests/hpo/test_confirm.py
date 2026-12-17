"""Confirmation on fresh seeds, and the pilot of early ranks.

Contract (confirm's and pilot's docstrings, the owner's explore-then-confirm
rule of 2026-12-16):

- confirmation trains on seeds no search tunes on, the same seeds in every
  arm, n per arm and interim;
- arms that share a program train together in one sweep, each as its run
  alone would (an arm's unset fields at the agent's defaults);
- a pick that is the baseline is never declared different: AdaStop's
  "equal", a paired difference of exactly 0, and the smallest gap the test
  could have detected as the bound;
- a pilot reports, per rung of the most aggressive bracket, a rank
  correlation with its interval, and the first rung whose interval clears
  the threshold as the shortest first rung (the full budget if none does).
"""

from __future__ import annotations

import numpy as np

from ajax import hpo
from ajax.compare import last_third
from ajax.logging.wandb_logging import LoggingConfig
from tests.hpo.test_search import EVERY, LOGGED_ROUNDING, PLAN, SPACE, tiny_ppo


def test_a_pick_that_is_the_baseline_is_not_declared_different():
    """Catches unpaired seeds (the arms' runs would differ) or a decision
    read off the point estimate."""
    found = hpo.confirm(tiny_ppo, {}, n_timesteps=64, eval_every=EVERY, n=2, K=2)
    result = found["default"]
    assert result.decision == "equal"
    assert result.difference == (0.0, (0.0, 0.0))
    assert result.resolution is not None and result.resolution >= 0
    assert (result.scores["pick"] == result.scores["default"]).all()


def test_confirmation_seeds_are_fresh():
    """Catches confirming on the tuning seeds, which chose the pick."""
    found = hpo.confirm(tiny_ppo, {}, n_timesteps=32, eval_every=EVERY, n=2, K=2)
    result = found["default"]
    tuning = set(range(PLAN.seeds))
    assert not tuning.intersection(result.seeds)
    assert len(result.seeds) == len(result.scores["pick"]) == 4


def test_a_packed_arm_trains_as_its_run_alone():
    """Catches a packed sweep's rows read for the wrong arm, or a default
    arm trained at the pick's values: the defaults' scores must be those of
    a run of the agent's defaults alone, on the same seeds. 96 steps: the
    two rates' returns part after three iterations (at two they still
    match)."""
    pick = {"actor_learning_rate": 3e-3}
    found = hpo.confirm(
        tiny_ppo,
        pick,
        n_timesteps=96,
        eval_every=EVERY,
        n=2,
        K=1,
        baselines={"default": None, "same": pick},
    )
    _, alone = tiny_ppo().train(
        seed=[10_000, 10_001],
        n_timesteps=96,
        logging_config=LoggingConfig(log_frequency=EVERY, backends=()),
    )
    np.testing.assert_allclose(
        found["default"].scores["default"],
        last_third(np.asarray(alone.returns)),
        atol=LOGGED_ROUNDING,
    )
    assert found["same"].difference == (0.0, (0.0, 0.0))


def test_a_pilot_reports_each_early_rung_against_the_end():
    found = hpo.pilot(tiny_ppo, SPACE, PLAN, eval_every=EVERY, candidates=6)
    # The aggressive bracket of PLAN: rungs at 32 and 96; the last is the end.
    assert [t for t, _, _ in found.rungs] == [32]
    _, rho, (low, high) = found.rungs[0]
    assert -1 <= low <= rho <= high <= 1
    assert found.min_timesteps in (32, 96)

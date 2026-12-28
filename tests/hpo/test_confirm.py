"""Confirmation on fresh seeds, and the pilot of early ranks.

Contract (confirm's and pilot's docstrings, the explore-then-confirm
rule):

- confirmation trains on seeds no search tunes on, the same seeds in every
  arm, n per arm and interim;
- arms that share a program train together in one sweep, each as its run
  alone would (an arm's unset fields at the agent's defaults);
- a pick that is the baseline is never declared different: AdaStop's
  "equal", a paired difference of exactly 0, and the smallest gap the test
  could have detected as the bound;
- a pilot reports, per rung of the most aggressive bracket, a rank
  correlation with its interval, and the first rung whose interval clears
  the threshold as the shortest first rung (the full budget if none does);
- with out_dir, a confirmation stopped and called again trains none of its
  written interims again and ends as the uninterrupted one would; another
  confirmation in the same folder is refused;
- labd's progress file holds the confirmation's share: it only rises and
  ends at 1.
"""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np
import pytest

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


def stopped_at_interim(stop: int, trained: list):
    """tiny_ppo whose train records its seeds and, at its call number stop
    (from 0), raises as a stopped job would."""

    def make(**fields: Any):
        agent = tiny_ppo(**fields)
        train = agent.train

        def recorded(**options):
            # A call with checkpoint_path trains through train again, without
            # it: count each confirmation's call once.
            if "checkpoint_path" in options:
                if len(trained) == stop:
                    raise KeyboardInterrupt
                trained.append(list(options["seed"]))
            return train(**options)

        object.__setattr__(agent, "train", recorded)
        return agent

    return make


def test_a_restarted_confirmation_trains_no_written_interim_again(tmp_path):
    """Catches a restart that retrains the interims it wrote (hours each on
    MuJoCo), or that replays them into the test in the wrong order."""
    pick = {"actor_learning_rate": 3e-3}
    options = {"n_timesteps": 32, "eval_every": EVERY, "n": 2, "K": 2}
    whole = hpo.confirm(tiny_ppo, pick, **options)["default"]
    out = str(tmp_path)
    with pytest.raises(KeyboardInterrupt):
        hpo.confirm(stopped_at_interim(1, []), pick, out_dir=out, **options)
    trained: list = []
    again = hpo.confirm(stopped_at_interim(-1, trained), pick, out_dir=out, **options)
    # Interim 0 is seeds 10000-10001, interim 1 is 10002-10003.
    assert trained == [[10_002, 10_003]]
    assert again["default"].decision == whole.decision
    assert again["default"].seeds == whole.seeds
    for arm in ("pick", "default"):
        np.testing.assert_allclose(
            again["default"].scores[arm], whole.scores[arm], atol=LOGGED_ROUNDING
        )


def test_another_confirmation_in_the_same_folder_is_refused(tmp_path):
    """Catches a folder's interims read as another pick's."""
    out = str(tmp_path)
    hpo.confirm(tiny_ppo, {}, n_timesteps=32, eval_every=EVERY, n=2, K=1, out_dir=out)
    with pytest.raises(ValueError, match="another confirmation"):
        hpo.confirm(
            tiny_ppo,
            {"actor_learning_rate": 3e-3},
            n_timesteps=32,
            eval_every=EVERY,
            n=2,
            K=1,
            out_dir=out,
        )


def test_the_progress_file_holds_the_confirmations_share(tmp_path, monkeypatch):
    """Catches each interim's train call writing its own run's share, which
    labd showed at 1 for hours while the confirmation went on."""
    progress = tmp_path / "progress.json"
    monkeypatch.setenv("LAB_PROGRESS", str(progress))
    written, replace = [], os.replace

    def recording(source, destination):
        if str(destination) == str(progress):
            with open(source) as file:
                written.append(json.load(file)["done"])
        replace(source, destination)

    monkeypatch.setattr(os, "replace", recording)
    hpo.confirm(tiny_ppo, {}, n_timesteps=32, eval_every=EVERY, n=2, K=2)
    assert written == sorted(written)
    assert written[-1] == 1.0
    assert written[0] < 1.0


def test_a_pilot_reports_each_early_rung_against_the_end():
    found = hpo.pilot(tiny_ppo, SPACE, PLAN, eval_every=EVERY, candidates=6)
    # The aggressive bracket of PLAN: rungs at 32 and 96; the last is the end.
    assert [t for t, _, _ in found.rungs] == [32]
    _, rho, (low, high) = found.rungs[0]
    assert -1 <= low <= rho <= high <= 1
    assert found.min_timesteps in (32, 96)

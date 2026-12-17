"""The search's brackets, on a tiny PPO on CartPole.

Contract (docs/guide/hyperparameter-search.md and search's docstring):

- each rung scores a candidate by the IQM of its seeds' scores, a seed's
  score the mean of the last third of its evaluations so far, and keeps the
  next rung's count of candidates with the highest IQM;
- a survivor resumes where it stopped: cut out of the sweep it trained in,
  it trains on as a run of its configuration alone, from start to end,
  would; the bracket trains each step once;
- the pick is the best candidate at the full budget, with its tuning seeds'
  scores;
- a search started again on its out_dir after a crash goes on from the last
  rung written and ends as the uninterrupted search;
- labd's progress file holds the search's share, not a train call's.

The plan: one bracket of Hyperband with max 96 and min 32 steps, eta 3: three
candidates to 32 steps, one to 96. An iteration is 2 envs x 16 steps.
"""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np
import pytest

from ajax import DQN, PPO, hpo
from ajax.logging.wandb_logging import LoggingConfig

TANH = ("16", "tanh", "16", "tanh")
SPACE = {"actor_learning_rate": hpo.LogUniform(1e-4, 1e-2)}
PLAN = hpo.Hyperband(max_timesteps=96, min_timesteps=32, eta=3, seeds=2, brackets=(1,))
EVERY = 32
#: Evaluation returns of runs trained as members of different programs: the
#: parameters differ in the last float32 bits (sweep tests: under 1e-6), and
#: a CartPole episode's return counts steps, so an action flipped by them
#: would move it by whole steps; none is, at this size.
LOGGED_ROUNDING = 1e-3


def tiny_ppo(**fields: Any) -> PPO:
    return PPO(
        "CartPole-v1",
        n_envs=2,
        n_steps=16,
        batch_size=8,
        n_epochs=2,
        actor_architecture=TANH,
        critic_architecture=TANH,
        normalize_observations=False,
        normalize_rewards=False,
        **fields,
    )


@pytest.fixture(scope="module")
def searched(tmp_path_factory) -> tuple[hpo.Result, dict]:
    out = str(tmp_path_factory.mktemp("search"))
    result = hpo.search(tiny_ppo, SPACE, PLAN, out, eval_every=EVERY)
    with open(result.record) as file:
        return result, json.load(file)


def bracket(record: dict) -> dict:
    return record["brackets"]["0-1"]


def test_each_rung_keeps_the_candidates_with_the_highest_iqm(searched):
    """Catches a cut keeping the worst, or ranking by one seed."""
    _, record = searched
    first = bracket(record)["rungs"][0]
    iqms = {c: np.mean(s) for c, s in first["scores"].items()}  # IQM of 2: the mean
    assert len(iqms) == 3
    assert first["kept"] == [int(max(iqms, key=iqms.get))]


def test_a_seed_scores_the_last_third_of_its_evaluations_so_far(searched):
    """Catches a score read from another member's rows, or from this call's
    evaluations alone."""
    _, record = searched
    own = bracket(record)
    survivor = str(own["rungs"][0]["kept"][0])
    curves = np.asarray(own["curves"][survivor])
    assert curves.shape == (2, 3)  # 2 seeds, an evaluation every 32 of 96 steps
    # At 32 steps, one evaluation: its value; at 96, three: the last one.
    np.testing.assert_allclose(own["rungs"][0]["scores"][survivor], curves[:, 0])
    np.testing.assert_allclose(own["rungs"][1]["scores"][survivor], curves[:, 2])


def test_a_survivor_trains_on_as_its_run_alone_would(searched):
    """Catches a cut that keeps the wrong rows, so a survivor resumes from
    another candidate's networks."""
    result, record = searched
    own = bracket(record)
    survivor = str(own["rungs"][0]["kept"][0])
    _, evaluations = tiny_ppo().train(
        seed=[0, 1],
        n_timesteps=96,
        sweep=[result.pick],
        logging_config=LoggingConfig(log_frequency=EVERY, backends=()),
    )
    np.testing.assert_allclose(
        own["curves"][survivor], evaluations.returns, atol=LOGGED_ROUNDING
    )


def tiny_dqn(**fields: Any) -> DQN:
    """DQN, whose exploration decays over half of the run's horizon."""
    return DQN(
        "CartPole-v1",
        n_envs=2,
        buffer_size=128,
        batch_size=8,
        learning_starts=16,
        train_frequency=2,
        architecture=TANH,
        **fields,
    )


def test_every_rung_trains_under_the_full_runs_schedules(tmp_path):
    """Catches a rung trained under its own end as the horizon: DQN's
    exploration would then decay over a third of the run at the first rung,
    so a survivor's data, and its returns, would differ from its run's."""
    space = {"tau": hpo.LogUniform(0.05, 1.0)}  # DQN's learning rate does not sweep
    result = hpo.search(tiny_dqn, space, PLAN, str(tmp_path), eval_every=EVERY)
    with open(result.record) as file:
        own = bracket(json.load(file))
    survivor = str(own["rungs"][0]["kept"][0])
    _, evaluations = tiny_dqn().train(
        seed=[0, 1],
        n_timesteps=96,
        sweep=[result.pick],
        logging_config=LoggingConfig(log_frequency=EVERY, backends=()),
    )
    np.testing.assert_allclose(
        own["curves"][survivor], evaluations.returns, atol=LOGGED_ROUNDING
    )


def test_the_pick_is_the_best_at_the_full_budget(searched):
    result, record = searched
    own = bracket(record)
    survivor = own["rungs"][0]["kept"][0]
    assert result.pick == own["candidates"][survivor]["floats"]
    assert result.tuning_seeds == [0, 1]
    np.testing.assert_allclose(result.scores, own["rungs"][1]["scores"][str(survivor)])
    low, high = result.interval
    assert low <= result.iqm <= high


def test_the_bracket_trains_each_step_once(searched):
    """Catches survivors retrained from the start."""
    result, _ = searched
    # 3 candidates x 2 seeds x 32 steps, then 1 x 2 x (96 - 32).
    assert result.timesteps == 3 * 2 * 32 + 1 * 2 * 64


def test_a_restarted_search_ends_as_the_uninterrupted_one(searched, tmp_path):
    """Catches a restart that redraws candidates, retrains a written rung or
    resumes from the wrong rows."""
    result, record = searched
    calls = []

    def crashing(**fields: Any) -> PPO:
        calls.append(fields)
        if len(calls) == 3:  # 1: sweepable fields, 2: rung 0, 3: rung 1
            raise KeyboardInterrupt
        return tiny_ppo(**fields)

    with pytest.raises(KeyboardInterrupt):
        hpo.search(crashing, SPACE, PLAN, str(tmp_path), eval_every=EVERY)
    again = hpo.search(tiny_ppo, SPACE, PLAN, str(tmp_path), eval_every=EVERY)
    assert again.pick == result.pick
    np.testing.assert_allclose(again.scores, result.scores, atol=LOGGED_ROUNDING)
    with open(again.record) as file:
        restarted = bracket(json.load(file))
    assert restarted["candidates"] == bracket(record)["candidates"]
    assert restarted["curves"].keys() == bracket(record)["curves"].keys()
    for c, curves in bracket(record)["curves"].items():
        np.testing.assert_allclose(restarted["curves"][c], curves, atol=LOGGED_ROUNDING)


def test_the_progress_file_holds_the_searchs_share(tmp_path, monkeypatch):
    """Catches each train call writing its own run's share, which labd would
    show going back to 0 at every rung."""
    progress = tmp_path / "progress.json"
    monkeypatch.setenv("LAB_PROGRESS", str(progress))
    written = []
    replace = os.replace

    def recording(source, destination):
        if str(destination) == str(progress):
            with open(source) as file:
                written.append(json.load(file)["done"])
        replace(source, destination)

    monkeypatch.setattr(os, "replace", recording)
    plan = hpo.Hyperband(
        max_timesteps=64, min_timesteps=32, eta=2, seeds=1, brackets=(1,)
    )
    hpo.search(tiny_ppo, SPACE, plan, str(tmp_path / "out"), eval_every=EVERY)
    # Two candidates x 32 steps, then one x 32: the first rung is 2/3 of it.
    assert written[-1] == 1.0
    assert 2 / 3 in written
    assert written == sorted(written)
    assert os.environ["LAB_PROGRESS"] == str(progress)


def test_without_early_rungs_each_iteration_trains_one_new_full_run(tmp_path):
    """Catches iterations that redraw the same candidate, or train fewer
    than asked: with min = max (no early rung foretells the end, s_max = 0)
    a search of three iterations is three full runs of three draws."""
    plan = hpo.Hyperband(max_timesteps=64, min_timesteps=64, seeds=1, iterations=3)
    result = hpo.search(tiny_ppo, SPACE, plan, str(tmp_path), eval_every=EVERY)
    with open(result.record) as file:
        brackets = json.load(file)["brackets"]
    assert list(brackets) == ["0-0", "1-0", "2-0"]
    rates = {
        b["candidates"][0]["floats"]["actor_learning_rate"] for b in brackets.values()
    }
    assert len(rates) == 3
    assert result.timesteps == 3 * 64


def test_a_space_of_too_many_programs_is_refused(tmp_path):
    space = {"n_epochs": hpo.Choice(1, 2, 3), "batch_size": hpo.Choice(4, 8, 16)}
    with pytest.raises(ValueError, match="9 programs"):
        hpo.search(tiny_ppo, space, PLAN, str(tmp_path), eval_every=EVERY)

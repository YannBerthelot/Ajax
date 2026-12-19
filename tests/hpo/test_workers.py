"""The funnel's workers, on a tiny PPO on CartPole.

Contract (search_funnel's docstring and the module's):

- a configuration's scores are those of its runs alone;
- workers sharing a folder train each block once, and the last to finish
  returns the pick, the last stage's highest IQM;
- a block a dead worker left is trained by the next one, a live worker's is
  left alone;
- a block records the blocks whose results it was drawn from;
- a finished search called with more candidates goes on; another search in
  the same folder is refused;
- labd's progress file only rises and ends at 1.

PLAN: 4 configurations x 2 seeds x 32 steps in blocks of 2, the best 2 to
3 seeds x 64 steps. An iteration is 2 envs x 16 steps.
"""

from __future__ import annotations

import concurrent.futures
import glob
import json
import os
import threading

import numpy as np
import pytest

from ajax import hpo
from ajax.compare import last_third
from ajax.hpo import workers
from ajax.logging.wandb_logging import LoggingConfig
from tests.hpo.test_search import EVERY, LOGGED_ROUNDING, SPACE, tiny_dqn, tiny_ppo

STAGES = (hpo.Stage(2, 32, keep=2), hpo.Stage(3, 64))
PLAN = hpo.Funnel(STAGES, candidates=4, runs_per_block=4)


def blocks_in(folder) -> list[dict]:
    paths = sorted(glob.glob(os.path.join(str(folder), "blocks", "*.json")))
    return [json.load(open(path)) for path in paths]


@pytest.fixture(scope="module")
def searched(tmp_path_factory) -> tuple[hpo.Result, list[dict], str]:
    out = str(tmp_path_factory.mktemp("funnel"))
    result = hpo.search_funnel(tiny_ppo, SPACE, PLAN, out, eval_every=EVERY)
    assert result is not None  # the only worker is the last to finish
    return result, blocks_in(out), out


def test_a_configurations_scores_are_those_of_its_runs_alone(searched):
    """Catches rows read for another configuration or seed, and a stage
    trained under its own end as the horizon."""
    _, blocks, _ = searched
    last = blocks[-1]
    name = list(last["configurations"])[-1]
    _, alone = tiny_ppo().train(
        seed=list(range(*last["seeds"])),
        n_timesteps=64,
        sweep=[last["configurations"][name]],
        logging_config=LoggingConfig(log_frequency=EVERY, backends=()),
    )
    np.testing.assert_allclose(
        last["scores"][name],
        last_third(np.asarray(alone.returns)),
        atol=LOGGED_ROUNDING,
    )


def test_a_short_stage_trains_under_the_full_runs_schedules(tmp_path):
    """Catches a first stage that takes its own end as the horizon: DQN's
    exploration would decay over half the steps it has in the full run."""
    stages = (hpo.Stage(2, 32), hpo.Stage(2, 96))
    plan = hpo.Funnel(stages, candidates=1, runs_per_block=2)
    space = {"tau": hpo.LogUniform(0.05, 1.0)}
    hpo.search_funnel(tiny_dqn, space, plan, str(tmp_path), eval_every=EVERY)
    first = blocks_in(tmp_path)[0]
    _, alone = tiny_dqn().train(
        seed=[0, 1],
        n_timesteps=32,
        total_timesteps=96,
        sweep=[first["configurations"]["0"]],
        logging_config=LoggingConfig(log_frequency=EVERY, backends=()),
    )
    np.testing.assert_allclose(
        first["curves"]["0"], alone.returns, atol=LOGGED_ROUNDING
    )


def test_the_pick_is_the_last_stages_best(searched):
    result, blocks, _ = searched
    last = {n: s for b in blocks if b["stage"] == 1 for n, s in b["scores"].items()}
    assert all(len(s) == 3 for s in last.values())
    best = max(last, key=lambda n: np.mean(last[n]))  # the IQM of 3: the mean
    drawn = {n: c for b in blocks for n, c in b["configurations"].items()}
    assert result.pick == drawn[best]
    assert result.scores == last[best]
    assert result.tuning_seeds == [0, 1, 2]
    assert len({n for b in blocks if b["stage"] == 0 for n in b["scores"]}) == 4


def test_a_block_records_the_results_it_was_drawn_from(searched):
    _, blocks, _ = searched
    assert [b["known"] for b in blocks] == [list(range(i)) for i in range(len(blocks))]


def test_a_finished_search_goes_on_with_more_candidates(searched):
    result, before, out = searched
    again = hpo.search_funnel(tiny_ppo, SPACE, PLAN, out, eval_every=EVERY)
    assert again == result
    assert blocks_in(out) == before


def test_another_search_in_the_same_folder_is_refused(searched):
    _, _, out = searched
    other = hpo.Funnel((hpo.Stage(2, 32), hpo.Stage(4, 64)), candidates=4)
    with pytest.raises(ValueError, match="another search"):
        hpo.search_funnel(tiny_ppo, SPACE, other, out, eval_every=EVERY)


def test_two_workers_train_each_block_once(tmp_path):
    """Catches a claim made without the lock, and a worker ending the search
    while the other still trains: the barrier holds both first trainings
    until both blocks are claimed."""
    both = threading.Barrier(2, timeout=60)
    trained = []

    def meeting(**fields):
        agent = tiny_ppo(**fields)
        train = agent.train

        def recorded(**options):
            # train with a checkpoint_path trains through train itself.
            if "checkpoint_path" in options:
                trained.append(sorted(str(c) for c in options["sweep"]))
                if len(trained) <= 2:
                    both.wait()
            return train(**options)

        object.__setattr__(agent, "train", recorded)
        return agent

    def work(_):
        return hpo.search_funnel(meeting, SPACE, PLAN, str(tmp_path), eval_every=EVERY)

    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        results = list(pool.map(work, range(2)))
    blocks = blocks_in(tmp_path)
    assert len(trained) == len(blocks)
    first, second = trained[:2]
    assert not set(first) & set(second)
    assert blocks[0]["worker"] != blocks[1]["worker"]
    assert [b["known"] for b in blocks[:2]] == [[], []]
    assert any(r is not None for r in results)


def test_a_block_left_by_a_dead_worker_is_trained_again(tmp_path):
    """Catches a crash's block never trained, so the search never ends."""

    def crashing(**fields):
        agent = tiny_ppo(**fields)

        def train(**options):
            raise RuntimeError("the machine went down")

        object.__setattr__(agent, "train", train)
        return agent

    with pytest.raises(RuntimeError, match="went down"):
        hpo.search_funnel(crashing, SPACE, PLAN, str(tmp_path), eval_every=EVERY)
    (left,) = blocks_in(tmp_path)
    assert "scores" not in left
    result = hpo.search_funnel(tiny_ppo, SPACE, PLAN, str(tmp_path), eval_every=EVERY)
    first = blocks_in(tmp_path)[0]
    assert result is not None
    assert first["configurations"] == left["configurations"]
    assert first["worker"] != left["worker"]


def test_a_live_workers_block_is_left_alone(tmp_path):
    """Catches a second worker taking over a block still being trained."""
    plan = hpo.Funnel(STAGES, candidates=2, runs_per_block=4)
    out = str(tmp_path)
    with workers._worker(out) as alive:
        claimed = workers._claim(out, alive, plan, SPACE, 0)
        found = hpo.search_funnel(tiny_ppo, SPACE, plan, out, eval_every=EVERY)
        assert found is None
        assert blocks_in(out) == [claimed]


def test_the_progress_file_only_rises_and_ends_at_one(tmp_path, monkeypatch):
    progress = tmp_path / "progress.json"
    monkeypatch.setenv("LAB_PROGRESS", str(progress))
    written, replace = [], os.replace

    def recording(source, destination):
        if str(destination) == str(progress):
            with open(source) as file:
                written.append(json.load(file)["done"])
        replace(source, destination)

    monkeypatch.setattr(os, "replace", recording)
    plan = hpo.Funnel(STAGES, candidates=2, runs_per_block=4)
    out = str(tmp_path / "out")
    hpo.search_funnel(tiny_ppo, SPACE, plan, out, eval_every=EVERY)
    assert written == sorted(written)
    assert written[-1] == 1.0


def test_stages_off_the_evaluations_are_refused(tmp_path):
    with pytest.raises(ValueError, match="multiple"):
        hpo.search_funnel(tiny_ppo, SPACE, PLAN, str(tmp_path), eval_every=48)

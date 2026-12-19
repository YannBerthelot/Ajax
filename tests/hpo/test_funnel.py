"""The funnel's decisions, on blocks written by hand.

Contract (ajax.hpo.funnel's docstrings; successive halving, ICML 2013, with
ASHA's asynchronous promotion, MLSys 2020):

- a free worker refines the latest stage with a full block of
  configurations in the top 1/keep of those finished, else draws new ones;
- a configuration is refined once a stage, and a part-full block of
  refinements waits until no more configurations are drawn;
- once nothing else can join a stage, at least its best goes on;
- scores carry over to a stage of equally long runs, which then trains its
  new seeds only; a stage of longer runs starts every seed again;
- no more than ``candidates`` are drawn, and ``patience`` ends the drawing
  early.

PLAN: 2 seeds x 10 steps, the best half to 4 seeds x 20, the best half of
those to 6 seeds x 20; 4 runs a block, so 2 configurations at the first
stage, 1 at the second (4 new seeds) and 2 at the third (2 new seeds).
"""

import pytest

from ajax.hpo import Funnel, Stage, Uniform
from ajax.hpo.funnel import next_block, ranking, scores

SPACE = {"x": Uniform(0.0, 1.0)}
STAGES = (Stage(2, 10, keep=2), Stage(4, 20, keep=2), Stage(6, 20))
PLAN = Funnel(STAGES, candidates=8, runs_per_block=4)


def block(stage, values, **fields):
    """A block at ``stage``, finished with these scores by configuration."""
    seeds = {0: [0, 2], 1: [0, 4], 2: [4, 6]}[stage]
    width = seeds[1] - seeds[0]
    return {
        "stage": stage,
        "configurations": {name: {"x": 0.5} for name in values},
        "seeds": seeds,
        "scores": {name: [value] * width for name, value in values.items()},
        **fields,
    }


def claimed(stage, names):
    found = block(stage, dict.fromkeys(names, 0.0))
    del found["scores"]
    return found


def chosen(blocks, plan=PLAN):
    found = next_block(plan, blocks, SPACE)
    return None if found is None else (found["stage"], list(found["configurations"]))


def test_an_empty_search_draws_a_block_of_new_configurations():
    found = next_block(PLAN, [], SPACE)
    assert (found["stage"], found["seeds"]) == (0, [0, 2])
    assert list(found["configurations"]) == ["0", "1"]  # 4 runs / 2 seeds


def test_the_best_half_is_refined_before_new_configurations_are_drawn():
    """Catches the worst promoted, or exploring while refinements wait."""
    assert chosen([block(0, {"0": 1.0, "1": 9.0})]) == (1, ["1"])


def test_a_configuration_is_refined_once():
    """Catches two workers training the same refinement."""
    first = block(0, {"0": 1.0, "1": 9.0})
    assert chosen([first, claimed(1, ["1"])]) == (0, ["2", "3"])


def test_unfinished_blocks_promote_nothing_and_hold_no_worker_back():
    assert chosen([claimed(0, ["0", "1"])]) == (0, ["2", "3"])


def test_a_part_full_block_waits_while_configurations_are_still_drawn():
    """The third stage's block holds 2; one is ready."""
    blocks = [
        block(0, {"0": 1.0, "1": 9.0, "2": 2.0, "3": 8.0}),
        block(1, {"1": 9.0}),
        block(1, {"3": 8.0}),
    ]
    assert chosen(blocks) == (0, ["4", "5"])
    drawn = Funnel(STAGES, candidates=4, runs_per_block=4)
    assert chosen(blocks, drawn) == (2, ["1"])


def test_the_last_stage_gets_at_least_the_best():
    """Catches a search of few configurations ending without a pick: half of
    one configuration rounds to none."""
    plan = Funnel(STAGES, candidates=2, runs_per_block=4)
    blocks = [block(0, {"0": 1.0, "1": 9.0}), block(1, {"1": 9.0})]
    assert chosen(blocks, plan) == (2, ["1"])
    assert chosen([*blocks, block(2, {"1": 9.0})], plan) is None


def test_a_worker_with_nothing_to_start_stops_while_another_trains():
    plan = Funnel(STAGES, candidates=2, runs_per_block=4)
    assert chosen([claimed(0, ["0", "1"])], plan) is None


def test_scores_carry_over_only_between_equally_long_runs():
    """Catches ranking a 20-step stage on the 10-step scores, or the last
    stage forgetting its first four seeds."""
    blocks = [block(0, {"1": 1.0}), block(1, {"1": 2.0}), block(2, {"1": 3.0})]
    assert scores(PLAN, blocks, 1) == {"1": [2.0] * 4}
    assert scores(PLAN, blocks, 2) == {"1": [2.0] * 4 + [3.0] * 2}


def test_a_stage_ranks_by_the_iqm():
    """One lucky seed: mean 25.75 against 10, IQM 1 against 10."""
    lucky = block(1, {"0": 0.0, "1": 0.0})
    lucky["scores"] = {"0": [1.0, 1.0, 1.0, 100.0], "1": [10.0] * 4}
    assert ranking(PLAN, [lucky], 1) == ["1", "0"]


def test_patience_ends_the_drawing_once_the_best_stands():
    plan = Funnel(STAGES, candidates=100, runs_per_block=4, patience=2)
    best_first = [
        block(0, {"0": 9.0, "1": 1.0}),
        block(0, {"2": 2.0, "3": 1.0}),
        block(0, {"4": 3.0, "5": 1.0}),
        claimed(1, ["0"]),
        claimed(1, ["4"]),
        claimed(1, ["2"]),
    ]
    assert chosen(best_first, plan) is None
    best_last = [*best_first]
    best_last[2] = block(0, {"4": 10.0, "5": 1.0})
    assert chosen(best_last, plan) == (0, ["6", "7"])


def test_the_planned_steps_count_new_seeds_only():
    # 8 x 2 x 10, then 4 x 4 x 20 (longer runs, every seed), then 2 x 2 x 20.
    assert PLAN.timesteps() == 160 + 320 + 80


def test_a_block_is_drawn_again_the_same():
    """A claim lost to a crash is drawn again as it was."""
    assert next_block(PLAN, [], SPACE, 3) == next_block(PLAN, [], SPACE, 3)
    other = next_block(PLAN, [], SPACE, 4)
    assert next_block(PLAN, [], SPACE, 3)["configurations"] != other["configurations"]


@pytest.mark.parametrize(
    "stages",
    [(), (Stage(5, 10), Stage(5, 10)), (Stage(5, 10), Stage(3, 20)), (Stage(0, 10),)],
)
def test_stages_that_do_not_rise_are_refused(stages):
    with pytest.raises(ValueError, match="stages"):
        Funnel(stages, candidates=10)

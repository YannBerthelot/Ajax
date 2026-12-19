"""Hyperband's brackets in environment steps.

Contract: Li et al., JMLR 2018, Algorithm 1, whose Table 1 lists the
brackets for R = 81, eta = 3 (worked below by hand); a bracket trains each
step of a survivor once (it resumes), so its cost is the sum over rungs of
candidates x seeds x the steps since the previous rung.
"""

import pytest

from ajax.hpo import Hyperband, Rung


def table(rungs):
    return [(r.candidates, r.timesteps) for r in rungs]


def test_brackets_follow_the_papers_table_for_81_and_eta_3():
    """Catches a wrong candidate count (ceil vs floor) or budget per rung."""
    hb = Hyperband(max_timesteps=81, min_timesteps=1, eta=3)
    assert hb.s_max == 4
    assert table(hb.rungs(4)) == [(81, 1), (27, 3), (9, 9), (3, 27), (1, 81)]
    assert table(hb.rungs(3)) == [(34, 3), (11, 9), (3, 27), (1, 81)]
    assert table(hb.rungs(2)) == [(15, 9), (5, 27), (1, 81)]
    assert table(hb.rungs(1)) == [(8, 27), (2, 81)]
    assert table(hb.rungs(0)) == [(5, 81)]


def test_a_bracket_trains_each_step_of_a_survivor_once():
    """Catches retraining survivors from scratch (81 + 27x3 + 9x9 + ...)."""
    hb = Hyperband(max_timesteps=81, min_timesteps=1, eta=3, seeds=2)
    # 81x1 + 27x(3-1) + 9x(9-3) + 3x(27-9) + 1x(81-27) = 297 per seed.
    assert hb.timesteps(4) == 2 * 297


def test_rungs_round_to_whole_iterations_and_end_at_the_full_budget():
    """Catches a rung cut inside an on-policy iteration, which train would
    round itself and desynchronise the record."""
    hb = Hyperband(max_timesteps=1000, min_timesteps=100, eta=3)
    # s_max = floor(log3 10) = 2: 1000/9 = 111 -> 100, 1000/3 = 333 -> 350.
    assert table(hb.rungs(2, granularity=50)) == [(9, 100), (3, 350), (1, 1000)]


def test_rungs_that_round_together_are_refused():
    """Catches a bracket cutting twice at the same step, which would rank
    candidates on no new training."""
    hb = Hyperband(max_timesteps=8192, min_timesteps=8192 / 27, eta=3)
    with pytest.raises(ValueError, match="min_timesteps"):
        hb.rungs(3, granularity=2048)


def test_chosen_brackets_run_most_aggressive_first():
    hb = Hyperband(max_timesteps=81, min_timesteps=1, brackets=(0, 4))
    assert hb.chosen() == [4, 0]
    with pytest.raises(ValueError, match="outside"):
        Hyperband(max_timesteps=81, min_timesteps=1, brackets=(5,)).chosen()


def test_iterations_run_the_brackets_again_in_turn():
    """BOHB's outer loop: every chosen bracket, once per iteration."""
    hb = Hyperband(max_timesteps=81, min_timesteps=27, eta=3, iterations=2)
    assert hb.in_order() == [(0, 1), (0, 0), (1, 1), (1, 0)]


def test_settings_that_make_no_bracket_are_refused():
    with pytest.raises(ValueError):
        Hyperband(max_timesteps=10, min_timesteps=20)
    with pytest.raises(ValueError):
        Hyperband(max_timesteps=10, min_timesteps=1, eta=1)
    with pytest.raises(ValueError):
        Hyperband(max_timesteps=10, min_timesteps=1, iterations=0)


def test_a_rung_is_a_value():
    assert Rung(3, 9) == Rung(3, 9)

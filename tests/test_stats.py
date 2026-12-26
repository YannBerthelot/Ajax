"""ajax.stats: the IQM and bootstrap intervals over seeds.

Contract (rliable, Agarwal et al., NeurIPS 2021, and the module's docs): the
IQM drops a quarter of the scores, rounded down, at each end and averages the
rest; an interval holds its point estimate and has no width when the scores
have no spread; a paired difference resamples whole rows, so a constant
shift between the arms comes back exactly, with no width.
"""

import numpy as np
import pytest

from ajax import stats


def test_iqm_drops_the_lowest_and_highest_quarters():
    """Catches a plain mean, or a cut of the wrong size."""
    # Sorted: -50 1 | 2 3 4 5 | 6 100, two cut at each end: (2 + 3 + 4 + 5) / 4.
    assert stats.iqm([5, 1, 100, 3, 2, 4, -50, 6.0]) == 3.5
    # Five values: 5 // 4 = 1 dropped at each end, (2 + 4 + 8) / 3.
    assert stats.iqm([16, 1, 8, 2, 4.0]) == pytest.approx(14 / 3)
    # Three values drop none: the mean.
    assert stats.iqm([1.0, 2.0, 9.0]) == 4.0


def test_iqm_reads_the_last_axis_row_by_row():
    """Catches sorting or cutting across rows (a bootstrap's draws are rows)."""
    rows = np.array([[5, 1, 100, 3, 2, 4, -50, 6.0], [0, 0, 1, 1, 1, 1, 9, 9.0]])
    np.testing.assert_array_equal(stats.iqm(rows), [3.5, 1.0])


def test_interval_holds_the_iqm_of_the_scores():
    """Catches an interval drawn around another statistic."""
    point, (low, high) = stats.interval([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 0.9])
    assert point == pytest.approx(0.45)  # (0.3 + 0.4 + 0.5 + 0.6) / 4
    assert low < point < high


def test_scores_without_spread_have_a_zero_width_interval():
    # pytest.approx: a mean of three 0.7 rounds in the last bit.
    point, (low, high) = stats.interval([0.7, 0.7, 0.7])
    assert point == low == high == pytest.approx(0.7)


def test_a_paired_constant_shift_comes_back_exactly():
    """Catches resampling the two arms apart: the seeds' spread (here 0 to
    90) would then widen the interval around the shift of 2."""
    a = np.array([0.0, 10, 30, 50, 70, 90])
    difference, (low, high) = stats.paired_difference(a + 2, a)
    assert difference == pytest.approx(2.0)
    assert low == pytest.approx(2.0) and high == pytest.approx(2.0)


def test_a_paired_difference_needs_a_row_per_seed_in_each_arm():
    with pytest.raises(ValueError, match="differ in length"):
        stats.paired_difference([1.0, 2.0], [1.0])


def test_spearman_reads_ranks_not_values():
    """Catches Pearson's correlation: an order-keeping but curved map (x
    cubed) correlates fully by rank, not by value."""
    x = np.array([0.0, 1, 2, 3, 10])
    assert stats.spearman(x, x**3) == pytest.approx(1.0)
    assert stats.spearman(x, -x) == pytest.approx(-1.0)


def test_spearman_gives_ties_their_mean_rank():
    # Ranks [0.5, 0.5, 2] and [0, 1, 2]: deviations [-.5, -.5, 1] and
    # [-1, 0, 1], so 1.5 / (sqrt(1.5) sqrt(2)) = sqrt(3) / 2.
    assert stats.spearman([1, 1, 2], [1, 2, 3]) == pytest.approx(3**0.5 / 2)


def test_spearman_interval_holds_the_estimate():
    rng = np.random.default_rng(0)
    a = rng.normal(size=30)
    rho, (low, high) = stats.spearman_interval(a, a + rng.normal(size=30))
    assert -1 <= low <= rho <= high <= 1


# Probability of improvement and performance profiles (Agarwal et al. 2021,
# sections 4.2 and 4.3). Contract: scores are one row per run, one column per
# task. P(X > Y) on a task counts every pair of runs, a win 1, a tie 1/2; the
# tasks' values are averaged. A profile at threshold t is the fraction of runs
# strictly above t, averaged over tasks. Intervals resample runs within each
# task only (stratified bootstrap).


def test_probability_of_improvement_counts_every_pair_and_halves_ties():
    """Catches ties counted as losses or wins, or tasks pooled before counting."""
    # Task 0: x {3, 1} against y {2, 1, 0}: 3 wins all three; 1 loses to 2,
    # ties 1, beats 0: (3 + 0 + 0.5 + 1) / 6 = 0.75.
    # Task 1: x {0, 0} against y {5, 5, 5}: all lost, 0.
    x = [[3.0, 0.0], [1.0, 0.0]]
    y = [[2.0, 5.0], [1.0, 5.0], [0.0, 5.0]]
    point, _ = stats.probability_of_improvement(x, y)
    assert point == pytest.approx((0.75 + 0.0) / 2)


@pytest.mark.parametrize("seed", range(5))
def test_improvement_of_x_over_y_and_y_over_x_sum_to_one(seed):
    """Catches a tie counted in both directions, or in neither."""
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 3, (4, 3)).astype(float)  # small integers: many ties
    y = rng.integers(0, 3, (5, 3)).astype(float)
    forward, _ = stats.probability_of_improvement(x, y)
    backward, _ = stats.probability_of_improvement(y, x)
    assert forward + backward == pytest.approx(1.0)


def test_improvement_resamples_runs_within_each_task():
    """Catches a bootstrap pooling the tasks' runs: here X wins task 0 and
    loses task 1 whatever runs are drawn, so a stratified interval is 0.5
    exactly, while pooled draws would vary."""
    x = [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]
    y = [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]]
    assert stats.probability_of_improvement(x, y) == (0.5, (0.5, 0.5))


def test_improvement_holds_its_point_in_its_interval():
    rng = np.random.default_rng(0)
    x, y = rng.normal(0.3, 1, (10, 4)), rng.normal(0, 1, (10, 4))
    point, (low, high) = stats.probability_of_improvement(x, y)
    assert low < point < high


def test_improvement_needs_the_same_tasks():
    with pytest.raises(ValueError, match="same tasks"):
        stats.probability_of_improvement([[1.0, 2.0]], [[1.0, 2.0, 3.0]])


def test_profile_is_the_fraction_of_runs_strictly_above_each_threshold():
    """Catches counting runs equal to the threshold, or weighting tasks by runs."""
    scores = [[0.1, 0.2], [0.5, 0.4], [0.9, 0.6]]
    # t = 0: every run; t = 0.3: two of three on each task; t = 0.5: 0.9 on
    # task 0 and 0.6 on task 1 (0.5 is not above 0.5); t = 1: none.
    profile, _ = stats.performance_profile(scores, [0.0, 0.3, 0.5, 1.0])
    np.testing.assert_allclose(profile, [1.0, 2 / 3, 1 / 3, 0.0])


def test_profile_band_resamples_runs_within_each_task():
    """Catches a pooled bootstrap: task 0 is all below 0.5 and task 1 all
    above, so every stratified draw gives exactly 0.5."""
    scores = [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]]
    profile, (low, high) = stats.performance_profile(scores, [0.5])
    np.testing.assert_array_equal([profile, low, high], [[0.5], [0.5], [0.5]])


def test_profile_band_holds_the_profile():
    rng = np.random.default_rng(0)
    profile, (low, high) = stats.performance_profile(rng.normal(size=(10, 3)), [0.0])
    assert low[0] < profile[0] < high[0]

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

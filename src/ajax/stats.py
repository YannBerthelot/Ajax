"""Per-seed scores summarised for comparisons: the interquartile mean (IQM)
and percentile bootstrap intervals over seeds.

The IQM is the mean of the middle half of the scores, robust to a few
collapsed or outlying seeds and less noisy than the median; rliable reports
it with stratified bootstrap intervals (Agarwal, Schwarzer, Castro,
Courville and Bellemare, "Deep reinforcement learning at the edge of the
statistical precipice", NeurIPS 2021).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike

#: A statistic of scores along their last axis.
Statistic = Callable[[np.ndarray], np.ndarray]


def iqm(scores: ArrayLike) -> np.ndarray:
    """The mean of the middle half of scores along the last axis, a quarter
    of them (rounded down) dropped at each end: scipy's trim_mean(0.25),
    which rliable's IQM is. Three scores or fewer drop none."""
    ordered = np.sort(np.asarray(scores, dtype=float), axis=-1)
    count = ordered.shape[-1]
    return ordered[..., count // 4 : count - count // 4].mean(axis=-1)


def interval(
    scores: ArrayLike,
    statistic: Statistic = iqm,
    confidence: float = 0.95,
    resamples: int = 2000,
    seed: int = 0,
) -> tuple[float, tuple[float, float]]:
    """``statistic`` of ``scores`` (one per seed) and its percentile
    bootstrap interval: ``resamples`` draws of the seeds with replacement."""
    x = np.asarray(scores, dtype=float)
    draws = x[np.random.default_rng(seed).integers(0, x.size, (resamples, x.size))]
    return float(statistic(x)), _percentiles(statistic(draws), confidence)


def paired_difference(
    a: ArrayLike,
    b: ArrayLike,
    statistic: Statistic = iqm,
    confidence: float = 0.95,
    resamples: int = 2000,
    seed: int = 0,
) -> tuple[float, tuple[float, float]]:
    """``statistic(a) - statistic(b)`` and its percentile bootstrap interval,
    where row i of a and of b share seed i: each draw takes whole rows, so
    what a seed gives both arms (its initialisation, its environment's
    randomness) stays out of the interval."""
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if x.shape != y.shape:
        raise ValueError(f"paired scores differ in length: {x.size} and {y.size}")
    rows = np.random.default_rng(seed).integers(0, x.size, (resamples, x.size))
    boot = statistic(x[rows]) - statistic(y[rows])
    return float(statistic(x) - statistic(y)), _percentiles(boot, confidence)


def spearman(a: ArrayLike, b: ArrayLike) -> float:
    """Spearman's rank correlation of a and b: the correlation of their
    ranks, tied values given their mean rank (as scipy's spearmanr); 0 when
    either has a single rank."""
    ra, rb = _ranks(np.asarray(a, dtype=float)), _ranks(np.asarray(b, dtype=float))
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def spearman_interval(
    a: ArrayLike,
    b: ArrayLike,
    confidence: float = 0.95,
    resamples: int = 2000,
    seed: int = 0,
) -> tuple[float, tuple[float, float]]:
    """:func:`spearman` and its percentile bootstrap interval, the pairs
    ``(a[i], b[i])`` resampled with replacement."""
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    rows = np.random.default_rng(seed).integers(0, x.size, (resamples, x.size))
    boot = np.array([spearman(x[r], y[r]) for r in rows])
    return spearman(x, y), _percentiles(boot, confidence)


def _ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="stable")
    ranks = np.empty(x.size)
    ranks[order] = np.arange(x.size)
    for value in np.unique(x):
        tied = x == value
        ranks[tied] = ranks[tied].mean()
    return ranks


def _percentiles(estimates: np.ndarray, confidence: float) -> tuple[float, float]:
    low, high = np.quantile(estimates, [(1 - confidence) / 2, (1 + confidence) / 2])
    return float(low), float(high)

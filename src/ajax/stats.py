"""Per-seed scores summarised for comparisons: the interquartile mean (IQM)
and percentile bootstrap intervals over seeds.

The IQM is the mean of the middle half of the scores, robust to a few
collapsed or outlying seeds and less noisy than the median; rliable reports
it with stratified bootstrap intervals (Agarwal, Schwarzer, Castro,
Courville and Bellemare, "Deep reinforcement learning at the edge of the
statistical precipice", NeurIPS 2021).

Across several tasks, the same paper's probability of improvement and
performance profiles take a table of scores, one row per run and one
column per task; their intervals come from a stratified bootstrap, which
resamples the runs of each task apart from the other tasks.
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
    """statistic of scores (one per seed) and its percentile
    bootstrap interval: resamples draws of the seeds with replacement."""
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
    """statistic(a) - statistic(b) and its percentile bootstrap interval,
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
    """spearman and its percentile bootstrap interval, the pairs
    (a[i], b[i]) resampled with replacement."""
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    rows = np.random.default_rng(seed).integers(0, x.size, (resamples, x.size))
    boot = np.array([spearman(x[r], y[r]) for r in rows])
    return spearman(x, y), _percentiles(boot, confidence)


def probability_of_improvement(
    x: ArrayLike,
    y: ArrayLike,
    confidence: float = 0.95,
    resamples: int = 2000,
    seed: int = 0,
) -> tuple[float, tuple[float, float]]:
    """The probability that a run of algorithm X scores higher than a run of
    algorithm Y on a task drawn at random, and its stratified bootstrap
    interval (Agarwal et al. 2021, section 4.3).

    x and y hold one row per run and one column per task (a single column
    may be given as a flat list); the two may have different run counts but
    the same tasks. On each task every run of X meets every run of Y: a win
    counts 1, a tie 1/2, a loss 0, so P(X > Y) + P(Y > X) = 1. The tasks'
    probabilities are then averaged. The runs are not paired: each draw
    resamples the runs of x and of y, task by task, independently."""
    scores_x, scores_y = _by_task(x), _by_task(y)
    if scores_x.shape[1] != scores_y.shape[1]:
        raise ValueError(
            f"x and y must score the same tasks: x has {scores_x.shape[1]} task "
            f"columns and y has {scores_y.shape[1]}"
        )
    rng = np.random.default_rng(seed)
    draws_x = _stratified_draws(scores_x, resamples, rng)
    draws_y = _stratified_draws(scores_y, resamples, rng)
    point = _improvement(scores_x, scores_y)
    return float(point), _percentiles(_improvement(draws_x, draws_y), confidence)


def performance_profile(
    scores: ArrayLike,
    thresholds: ArrayLike,
    confidence: float = 0.95,
    resamples: int = 2000,
    seed: int = 0,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """The fraction of runs scoring above each threshold, averaged over the
    tasks (the run-score distribution of Agarwal et al. 2021, section 4.2),
    and its stratified bootstrap band, one bound per threshold.

    scores holds one row per run and one column per task. Averaging per task
    first gives every task the same weight. Plotting the profile against the
    thresholds shows the whole spread of results, not one summary number."""
    table = _by_task(scores)
    levels = np.asarray(thresholds, dtype=float)
    draws = _stratified_draws(table, resamples, np.random.default_rng(seed))
    bounds = [(1 - confidence) / 2, (1 + confidence) / 2]
    low, high = np.quantile(_profile(draws, levels), bounds, axis=0)
    return _profile(table, levels), (low, high)


def _by_task(scores: ArrayLike) -> np.ndarray:
    table = np.asarray(scores, dtype=float)
    if table.ndim == 1:
        return table[:, None]
    if table.ndim != 2:
        raise ValueError(
            f"scores need one row per run and one column per task, got shape {table.shape}"
        )
    return table


def _stratified_draws(
    table: np.ndarray, resamples: int, rng: np.random.Generator
) -> np.ndarray:
    """resamples copies of table, each column's runs drawn with replacement
    from that column only, so no task lends its runs to another."""
    runs, tasks = table.shape
    rows = rng.integers(0, runs, (resamples, runs, tasks))
    return np.take_along_axis(table[None], rows, axis=1)


def _improvement(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    # Runs are axis -2 and tasks axis -1; leading axes are bootstrap draws.
    pairs_x = x[..., :, None, :]
    pairs_y = y[..., None, :, :]
    wins = (pairs_x > pairs_y) + 0.5 * (pairs_x == pairs_y)
    return wins.mean(axis=(-3, -2)).mean(axis=-1)


def _profile(table: np.ndarray, levels: np.ndarray) -> np.ndarray:
    above = table[..., None] > levels
    return above.mean(axis=-3).mean(axis=-2)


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

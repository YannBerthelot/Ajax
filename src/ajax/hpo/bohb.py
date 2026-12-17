"""BOHB's proposals: where to draw a bracket's candidates from the scores
seen so far (Falkner, Klein and Hutter, "BOHB: robust and efficient
hyperparameter optimization at scale", ICML 2018, Algorithm 2).

A third of the candidates are drawn uniformly. The others come from two
kernel density estimates fitted on the largest budget with enough scores:
``l`` over the best candidates, ``g`` over the rest. ``N_s`` draws from a
widened ``l`` are made, and the one with the highest ``l(x) / g(x)`` kept
(TPE's criterion, Bergstra, Bardenet, Bengio and Kégl, NeurIPS 2011).
Defaults are the paper's: ``q = 0.15``, ``N_s = 64``, ``rho = 1/3``,
``b_w = 3``, ``N_min = d + 1``, bandwidths at least ``1e-3``.

As in the authors' code (hpbandster), each dimension's bandwidth is the
normal reference rule (``1.06 sd n^(-1/(4+d))``), a continuous one has a
Gaussian kernel truncated to the unit interval, and a choice
Aitchison and Aitken's kernel.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from ajax.hpo.space import Choice, Space, draw, from_unit, to_unit

MIN_BANDWIDTH = 1e-3


class BOHB:
    """Proposes candidates for a space from ``(configuration, score)``
    observations per budget, higher scores better."""

    def __init__(
        self,
        space: Space,
        seed: int = 0,
        top_fraction: float = 0.15,
        samples: int = 64,
        random_fraction: float = 1 / 3,
        bandwidth_factor: float = 3.0,
    ):
        self.space = dict(space)
        self.rng = np.random.default_rng(seed)
        self.top_fraction, self.samples = top_fraction, samples
        self.random_fraction, self.bandwidth_factor = random_fraction, bandwidth_factor
        self.levels = [
            len(dim.values) if isinstance(dim, Choice) else 0 for dim in space.values()
        ]
        self.observations: dict[int, list[tuple[dict[str, Any], float]]] = {}

    def observe(self, budget: int, configuration: Mapping[str, Any], score: float):
        self.observations.setdefault(budget, []).append((dict(configuration), score))

    def propose(self, n: int, seed: Any = None) -> list[dict[str, Any]]:
        """``n`` candidates, drawn from ``seed`` when given (a restarted
        search draws a bracket's candidates as the first run did), else
        from the model's own generator."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        return [self._one() for _ in range(n)]

    def _one(self) -> dict[str, Any]:
        n_min = len(self.space) + 1
        budgets = [b for b, seen in self.observations.items() if len(seen) >= n_min + 2]
        if not budgets or self.rng.random() < self.random_fraction:
            return draw(self.space, 1, self.rng)[0]
        seen = self.observations[max(budgets)]
        ranked = sorted(seen, key=lambda pair: -pair[1])
        n_good = max(n_min, int(self.top_fraction * len(ranked)))
        n_bad = max(n_min, len(ranked) - n_good)
        good = to_unit(self.space, [c for c, _ in ranked[:n_good]])
        bad = to_unit(self.space, [c for c, _ in ranked[n_good : n_good + n_bad]])
        good_bw, bad_bw = self._bandwidths(good), self._bandwidths(bad)
        draws = np.array([self._sample(good, good_bw) for _ in range(self.samples)])
        ratio = self._density(draws, good, good_bw) / np.maximum(
            self._density(draws, bad, bad_bw), 1e-32
        )
        return from_unit(self.space, draws[int(np.argmax(ratio))])

    def _bandwidths(self, data: np.ndarray) -> np.ndarray:
        n, d = data.shape
        bw = 1.06 * data.std(axis=0) * n ** (-1 / (4 + d))
        top = np.array([(c - 1) / c if c else np.inf for c in self.levels])
        return np.clip(bw, MIN_BANDWIDTH, top)

    def _sample(self, good: np.ndarray, bw: np.ndarray) -> np.ndarray:
        """A draw near a random good point, each continuous coordinate from
        a Gaussian ``b_w`` times as wide, truncated to [0, 1]; each choice
        kept with probability ``1 - bw``, else drawn uniformly."""
        centre = good[self.rng.integers(len(good))]
        out = np.empty_like(centre)
        for j, (mean, levels) in enumerate(zip(centre, self.levels, strict=False)):
            if levels:
                keep = self.rng.random() < 1 - bw[j]
                out[j] = mean if keep else self.rng.integers(levels)
                continue
            sd = max(self.bandwidth_factor * bw[j], MIN_BANDWIDTH)
            x = self.rng.normal(mean, sd)
            while not 0 <= x <= 1:  # rejection: the truncated Gaussian
                x = self.rng.normal(mean, sd)
            out[j] = x
        return out

    def _density(self, x: np.ndarray, data: np.ndarray, bw: np.ndarray) -> np.ndarray:
        """The product-kernel density of data at each row of x. The Gaussian
        kernels are not renormalised for their truncation, as in the
        statsmodels estimate hpbandster uses."""
        kernels = np.ones((len(x), len(data)))
        for j, levels in enumerate(self.levels):
            if levels:
                same = x[:, None, j] == data[None, :, j]
                kernels *= np.where(same, 1 - bw[j], bw[j] / (levels - 1))
            else:
                z = (x[:, None, j] - data[None, :, j]) / bw[j]
                kernels *= np.exp(-0.5 * z**2) / bw[j]
        return kernels.mean(axis=1)

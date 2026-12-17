"""Hyperband's brackets of successive halving, in environment steps.

Successive halving (Karnin, Koren and Somekh, ICML 2013; Jamieson and
Talwalkar, AISTATS 2016) trains ``n`` candidates for a small budget, keeps
the best ``1/eta`` and trains them further, until one is left at the full
budget. How small the first budget can be depends on how early a run's rank
shows; Hyperband (Li, Jamieson, DeSalvo, Rostamizadeh and Talwalkar, JMLR
2018, Algorithm 1) hedges by running brackets that start at every budget,
from the most aggressive (many candidates, a short first rung) to plain
full-budget runs.

Here a rung is a number of environment steps since the run's start: a
survivor resumes where it stopped, so a bracket trains each step once.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence


@dataclasses.dataclass(frozen=True)
class Rung:
    """``candidates`` trained to ``timesteps`` steps, then cut to the next
    rung's."""

    candidates: int
    timesteps: int


@dataclasses.dataclass(frozen=True)
class Hyperband:
    """Hyperband's brackets between ``min_timesteps`` and ``max_timesteps``.

    Args:
        max_timesteps: the full budget, the last rung of every bracket; also
            the horizon every rung trains under, so that schedules (a
            learning rate's decay, exploration) are the full run's.
        min_timesteps: the shortest first rung.
        eta: each rung keeps ``1/eta`` of the candidates (3 in the paper).
        seeds: the tuning seeds of each candidate, the same for all.
        brackets: which of Hyperband's brackets to run, by ``s``, from
            ``s_max`` (the most aggressive) to 0 (full runs only); all by
            default. ``(s_max,)`` is plain successive halving.
        iterations: how many times the brackets run, in turn. BOHB runs
            Hyperband's iterations one after another, its model learning
            from each (Falkner et al., Section 4); with ``s_max = 0`` (no
            early rung foretells the end) each iteration is one full run.
    """

    max_timesteps: int
    min_timesteps: int
    eta: int = 3
    seeds: int = 3
    brackets: Sequence[int] | None = None
    iterations: int = 1

    def __post_init__(self) -> None:
        if not 0 < self.min_timesteps <= self.max_timesteps:
            raise ValueError("needs 0 < min_timesteps <= max_timesteps")
        if self.eta < 2 or self.seeds < 1 or self.iterations < 1:
            raise ValueError("needs eta >= 2, seeds >= 1 and iterations >= 1")

    @property
    def s_max(self) -> int:
        ratio = self.max_timesteps / self.min_timesteps
        # The rounding guards a ratio that is a power of eta, computed as
        # 3.9999999 by the logarithms.
        return math.floor(round(math.log(ratio, self.eta), 9))

    def rungs(self, s: int, granularity: int = 1) -> list[Rung]:
        """Bracket ``s``'s rungs (Algorithm 1): ``n = ceil((s_max + 1) /
        (s + 1) * eta^s)`` candidates at ``R eta^-s`` steps, ``1/eta`` of
        them kept at each rung. Steps round to whole multiples of
        ``granularity`` (an agent's iteration), at least one."""
        if not 0 <= s <= self.s_max:
            raise ValueError(f"bracket s={s} is outside 0..{self.s_max}")
        eta, R = self.eta, self.max_timesteps
        n = math.ceil((self.s_max + 1) / (s + 1) * eta**s)
        found: list[Rung] = []
        for i in range(s + 1):
            steps = R if i == s else R * eta ** (i - s)
            whole = max(1, round(steps / granularity)) * granularity
            if found and whole <= found[-1].timesteps:
                raise ValueError(
                    f"Rungs of {R * eta ** (i - 1 - s):.0f} and {steps:.0f} steps"
                    f" both round to {whole} at a granularity of {granularity}:"
                    " raise min_timesteps to the granularity or more."
                )
            found.append(Rung(n // eta**i, int(whole)))
        return found

    def chosen(self) -> list[int]:
        """The brackets this search runs, most aggressive first."""
        every = list(range(self.s_max, -1, -1))
        if self.brackets is None:
            return every
        unknown = sorted(set(self.brackets).difference(every))
        if unknown:
            raise ValueError(f"brackets {unknown} are outside 0..{self.s_max}")
        return [s for s in every if s in self.brackets]

    def in_order(self) -> list[tuple[int, int]]:
        """``(iteration, s)`` of every bracket the search runs, in turn."""
        return [(i, s) for i in range(self.iterations) for s in self.chosen()]

    def timesteps(self, s: int, granularity: int = 1) -> int:
        """The environment steps bracket ``s`` trains over all its
        candidates and seeds: each rung's candidates from the last rung's
        steps to their own."""
        total, done = 0, 0
        for rung in self.rungs(s, granularity):
            total += rung.candidates * self.seeds * (rung.timesteps - done)
            done = rung.timesteps
        return total

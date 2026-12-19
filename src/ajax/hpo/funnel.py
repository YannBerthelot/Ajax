"""The funnel's plan: many configurations on few seeds, the best of them on
more, decided block by block from the results so far.

Each stage scores a configuration on more seeds, or longer runs, than the one
before and passes on its best ``1/keep``: successive halving (Karnin, Koren
and Somekh, ICML 2013) with the seeds as the budget. Promotion is
asynchronous, as ASHA's (Li et al., "A system for massively parallel
hyperparameter tuning", MLSys 2020): a free worker refines what already
stands in the top ``1/keep`` of the finished configurations, and draws new
ones otherwise, so no worker waits for a stage to end. The cost is that some
are refined which later results push out of the top.

This module only decides (:func:`next_block`), from blocks given as plain
data; :mod:`ajax.hpo.workers` trains them.
"""

from __future__ import annotations

import dataclasses
import itertools
from collections.abc import Sequence
from typing import Any, Optional

from ajax import stats
from ajax.hpo.bohb import BOHB
from ajax.hpo.space import Space


@dataclasses.dataclass(frozen=True)
class Stage:
    """Configurations scored on ``seeds`` seeds of ``timesteps`` steps; the
    best ``1/keep`` go on to the next stage."""

    seeds: int
    timesteps: int
    keep: int = 10


@dataclasses.dataclass(frozen=True)
class Funnel:
    """The search's stages and its blocks.

    Args:
        stages: from the widest to the last; seeds and timesteps never fall
            from one to the next. Every stage trains under the last one's
            timesteps as its horizon, so its schedules are the full run's.
        candidates: the most configurations drawn.
        runs_per_block: the runs (a configuration with a seed) one block
            trains at once: about where one GPU's total speed levels off.
        patience: stop drawing once this many finished blocks in a row
            leave the best first-stage score where it was; None: draw all.
    """

    stages: Sequence[Stage]
    candidates: int
    runs_per_block: int = 100
    patience: Optional[int] = None

    def __post_init__(self) -> None:
        pairs = [(s.seeds, s.timesteps) for s in self.stages]
        rises = all(
            a != b and a[0] <= b[0] and a[1] <= b[1]
            for a, b in itertools.pairwise(pairs)
        )
        if not pairs or min(min(p) for p in pairs) < 1 or not rises:
            raise ValueError(
                "A funnel needs stages of one seed and step or more, each with"
                f" more seeds or steps than the one before: {pairs}."
            )
        if min(self.candidates, self.runs_per_block) < 1:
            raise ValueError("needs candidates >= 1 and runs_per_block >= 1")
        if min(s.keep for s in self.stages) < 1:
            raise ValueError("needs keep >= 1")

    @property
    def horizon(self) -> int:
        return self.stages[-1].timesteps

    def first_new_seed(self, stage: int) -> int:
        """The first seed stage ``stage`` trains: past the stage before's
        when its runs are as long, whose scores then count here too; else 0,
        for longer runs start again. (Going on from the saved states instead
        would keep every block's replay on disk to save the few steps the
        promoted configurations already trained.)"""
        if stage and self.stages[stage - 1].timesteps == self.stages[stage].timesteps:
            return self.stages[stage - 1].seeds
        return 0

    def timesteps(self) -> int:
        """The steps the search trains if each stage passes on exactly its
        best ``1/keep``."""
        total, left = 0, self.candidates
        for i, stage in enumerate(self.stages):
            total += left * (stage.seeds - self.first_new_seed(i)) * stage.timesteps
            left = max(1, left // stage.keep)
        return total


#: A block: ``id``, ``stage``, ``configurations`` (by their number in the
#: search, as text), ``seeds`` ``[first, last + 1]``, and once it has trained
#: ``scores``, each configuration's per seed.
Block = dict[str, Any]


def scores(funnel: Funnel, blocks: Sequence[Block], stage: int) -> dict[str, list]:
    """Each configuration's scores at ``stage``, one per seed: its finished
    blocks' there, after the stage before's when they count (as long runs)."""
    carried = scores(funnel, blocks, stage - 1) if funnel.first_new_seed(stage) else {}
    found: dict[str, list] = {}
    for block in blocks:
        if block["stage"] == stage and "scores" in block:
            for name, values in block["scores"].items():
                found[name] = [*carried.get(name, []), *values]
    return found


def ranking(funnel: Funnel, blocks: Sequence[Block], stage: int) -> list[str]:
    """The configurations scored at ``stage``, highest IQM first."""
    found = scores(funnel, blocks, stage)
    return sorted(found, key=lambda name: -float(stats.iqm(found[name])))


def _exploring_ends(funnel: Funnel, blocks: Sequence[Block]) -> bool:
    drawn = sum(len(b["configurations"]) for b in blocks if b["stage"] == 0)
    if drawn >= funnel.candidates:
        return True
    if funnel.patience is None:
        return False
    best = [
        max(float(stats.iqm(values)) for values in block["scores"].values())
        for block in blocks
        if block["stage"] == 0 and "scores" in block
    ]
    recent = best[-funnel.patience :]
    return len(best) > funnel.patience and max(recent) <= max(best[: -len(recent)])


def _promotable(
    funnel: Funnel, blocks: Sequence[Block], stage: int, ended: bool
) -> list[str]:
    """The configurations of ``stage``'s best ``1/keep`` that the next stage
    has not taken. Once nothing can join ``stage`` any more, at least one."""
    ranked = ranking(funnel, blocks, stage)
    quota = len(ranked) // funnel.stages[stage].keep
    running = any(b["stage"] <= stage and "scores" not in b for b in blocks)
    if ended and not running:
        quota = max(1, quota)
    taken = {
        name for b in blocks if b["stage"] == stage + 1 for name in b["configurations"]
    }
    return [name for name in ranked[:quota] if name not in taken]


def next_block(
    funnel: Funnel, blocks: Sequence[Block], space: Space, seed: int = 0
) -> Optional[Block]:
    """The block a free worker trains next, given every block claimed so far
    in the order of their claims: the latest stage with a full block of
    configurations to refine, else new configurations; None once there is
    nothing to start.

    New configurations are BOHB's, its model fitted on every block finished
    by now, drawn from ``seed`` and the block's own number. A part-full block
    of refinements starts only once no more configurations are drawn."""
    ended = _exploring_ends(funnel, blocks)
    for stage in range(len(funnel.stages) - 1, 0, -1):
        ready = _promotable(funnel, blocks, stage - 1, ended)
        first = funnel.first_new_seed(stage)
        last = funnel.stages[stage].seeds
        size = max(1, funnel.runs_per_block // (last - first))
        if len(ready) >= size or (ended and ready):
            names = ready[:size]
            known = configurations(blocks)
            return {
                "id": len(blocks),
                "stage": stage,
                "configurations": {name: known[name] for name in names},
                "seeds": [first, last],
            }
    if ended:
        return None
    known = configurations(blocks)
    # A stage of equally long runs holds the stage before's scores too.
    seen = {
        (spec.timesteps, name): values
        for stage, spec in enumerate(funnel.stages)
        for name, values in scores(funnel, blocks, stage).items()
    }
    model = BOHB(space)
    for (timesteps, name), values in seen.items():
        model.observe(timesteps, known[name], float(stats.iqm(values)))
    seeds = funnel.stages[0].seeds
    size = min(max(1, funnel.runs_per_block // seeds), funnel.candidates - len(known))
    drawn = model.propose(size, seed=[seed, len(blocks)])
    return {
        "id": len(blocks),
        "stage": 0,
        "configurations": {str(len(known) + i): c for i, c in enumerate(drawn)},
        "seeds": [0, seeds],
    }


def configurations(blocks: Sequence[Block]) -> dict[str, dict[str, Any]]:
    """Every configuration drawn so far, by its number in the search."""
    return {
        name: configuration
        for block in blocks
        if block["stage"] == 0
        for name, configuration in block["configurations"].items()
    }

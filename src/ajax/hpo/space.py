"""A search space: the settings a search varies, each with its range.

Each dimension maps its values to the unit interval and back, where
:mod:`ajax.hpo.bohb` models them: a continuous range by its (log) position,
a choice by its index. Whether a setting varies inside one program (a field
the agent's sweep takes) or needs a program of its own (a shape, a count, a
switch) is the agent's to say (:meth:`ActorCritic.sweepable_fields`), not the
space's: :func:`split` reads it.
"""

from __future__ import annotations

import dataclasses
import math
import numbers
from collections.abc import Mapping, Sequence
from typing import Any, Union

import numpy as np


@dataclasses.dataclass(frozen=True)
class Uniform:
    """A float in ``[low, high]``, drawn uniformly."""

    low: float
    high: float

    def __post_init__(self) -> None:
        if not self.low < self.high:
            raise ValueError(f"{self}: low must be below high.")

    def value(self, u: float) -> float:
        return float(self.low + u * (self.high - self.low))

    def unit(self, value: float) -> float:
        return (value - self.low) / (self.high - self.low)


@dataclasses.dataclass(frozen=True)
class LogUniform:
    """A positive float in ``[low, high]`` whose logarithm is drawn
    uniformly: as many draws between 1e-5 and 1e-4 as between 1e-4 and
    1e-3, the usual range of a learning rate."""

    low: float
    high: float

    def __post_init__(self) -> None:
        if not 0 < self.low < self.high:
            raise ValueError(f"{self}: needs 0 < low < high.")

    def value(self, u: float) -> float:
        span = math.log(self.high) - math.log(self.low)
        return float(math.exp(math.log(self.low) + u * span))

    def unit(self, value: float) -> float:
        span = math.log(self.high) - math.log(self.low)
        return (math.log(value) - math.log(self.low)) / span


@dataclasses.dataclass(frozen=True)
class Choice:
    """One of ``values``, unordered: a network's width, a batch size, an
    on/off switch."""

    values: tuple

    def __init__(self, *values: Any) -> None:
        if len(values) < 2 or len(set(values)) != len(values):
            raise ValueError(f"A choice needs two distinct values or more: {values}.")
        object.__setattr__(self, "values", tuple(values))

    def value(self, index: float) -> Any:
        return self.values[int(index)]

    def unit(self, value: Any) -> int:
        return self.values.index(value)


Dimension = Union[Uniform, LogUniform, Choice]
#: The settings a search varies, by name: an agent field or an extension's
#: (``"MEW.speed"``, as a sweep names it).
Space = Mapping[str, Dimension]


def draw(space: Space, n: int, rng: np.random.Generator) -> list[dict[str, Any]]:
    """``n`` configurations drawn uniformly over the space."""
    return [
        {
            name: dim.value(int(rng.integers(len(dim.values))))
            if isinstance(dim, Choice)
            else dim.value(rng.random())
            for name, dim in space.items()
        }
        for _ in range(n)
    ]


def to_unit(space: Space, configurations: Sequence[Mapping[str, Any]]) -> np.ndarray:
    """The configurations as rows of unit coordinates: a continuous value's
    position in its range, a choice's index."""
    return np.array(
        [[dim.unit(c[name]) for name, dim in space.items()] for c in configurations],
        dtype=float,
    ).reshape(len(configurations), len(space))


def from_unit(space: Space, row: Sequence[float]) -> dict[str, Any]:
    return {
        name: dim.value(u) for (name, dim), u in zip(space.items(), row, strict=False)
    }


def split(space: Space, sweepable: frozenset[str]) -> tuple[list[str], list[str]]:
    """The space's names in two lists: those one program varies (a float
    range, or a choice of numbers, over a sweepable field), and those that
    need a program per value (every other choice). An on/off field the
    agent sweeps (its two levels the same shapes) varies in one program. A range over a field the
    agent cannot sweep is refused: each of its values would be a program."""
    in_program, per_program = [], []
    for name, dim in space.items():
        numeric = isinstance(dim, (Uniform, LogUniform)) or all(
            isinstance(v, numbers.Real) for v in dim.values
        )
        if name in sweepable and numeric:
            in_program.append(name)
        elif isinstance(dim, Choice):
            per_program.append(name)
        else:
            raise ValueError(
                f"{name} cannot vary inside one program (the agent does not"
                f" sweep it), and a range over it would make a program per"
                f" value: give it as hpo.Choice(...) of a few values."
            )
    return in_program, per_program

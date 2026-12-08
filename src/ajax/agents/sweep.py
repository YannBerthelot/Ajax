"""A sweep: hyperparameter configurations trained with every seed, all in
one compiled program (``ActorCritic.train``'s ``sweep``).

The seeds already train as one program, vmapped over their keys. A sweep
puts its configurations on the same axis: each member, one configuration
with one seed, builds its agent with the configuration's values while the
program is traced (``ActorCritic.member``), so they are numbers the
program reads, one per member, instead of constants compiled into it.
Members run configuration-major: member ``k * n_seeds + s`` is
configuration ``k`` with seed ``s``, and draws the keys a run of that
configuration with seed ``s`` draws.

Only an agent's sweepable fields (``ActorCritic.sweepable``) vary: numbers
its training reads as numbers. A setting that sets a shape, a loop's length
or which code is built needs a program of its own: one train call per value.
An on/off setting can vary too when its two levels compute arrays of the same
shapes: the program computes both and each member reads its own (``switch``).
An extension's sweepable fields (``Extension.sweepable``) vary the same way,
named by the extension's class and the field: ``"MEW.speed"``.
"""

from __future__ import annotations

import copy
import dataclasses
import itertools
import numbers
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any, Optional, Union

import jax
import jax.numpy as jnp
import numpy as np

#: A sweep: a dict of value lists, whose grid is trained, or a list of
#: configurations.
Sweep = Union[Mapping[str, Sequence[float]], Sequence[Mapping[str, float]]]


def configurations(sweep: Optional[Sweep]) -> list[dict[str, float]]:
    """The sweep's configurations in order: a dict's grid (its last field
    varying fastest, as ``itertools.product``) or the list given; none
    without a sweep."""
    if sweep is None:
        return []
    if isinstance(sweep, Mapping):
        names = list(sweep)
        grid = itertools.product(*(sweep[name] for name in names))
        found = [dict(zip(names, values, strict=True)) for values in grid]
    else:
        found = [dict(configuration) for configuration in sweep]
    if not found or not found[0]:
        raise ValueError("A sweep needs a configuration setting a field.")
    for configuration in found:
        if set(configuration) != set(found[0]):
            raise ValueError(
                "Every configuration of a sweep sets the same fields: got"
                f" {sorted(found[0])} and {sorted(configuration)}."
            )
        for name, value in configuration.items():
            # bool is a Real: an on/off field's levels, read as 1 and 0.
            if not isinstance(value, numbers.Real):
                raise ValueError(f"A sweep's values are numbers: {name}={value!r}.")
    return found


def swept(value: Any) -> bool:
    """Whether value is a sweep member's, an array the program reads, rather
    than a Python value a separate run builds its program from."""
    return isinstance(value, jax.Array)


def switch(flag: Any, on: Any, off: Any) -> Any:
    """on where flag is set, else off, both trees of the same structure. A
    separate run's Python flag picks one while the program is built, so the
    program computes only that one; a sweep member's 0 or 1 picks in the
    program, which computes both."""
    if not swept(flag):
        return on if flag else off
    return jax.tree.map(lambda a, b: jnp.where(flag, a, b), on, off)


def extension_fields(extensions: Sequence[Any]) -> dict[str, tuple[int, str]]:
    """The extensions' fields a sweep may vary, by their names in a sweep
    (``"MEW.speed"``), each with its extension's place in the stack. A
    class twice in the stack has none: the name could not say which."""
    classes = Counter(type(extension).__name__ for extension in extensions)
    return {
        f"{type(extension).__name__}.{field}": (place, field)
        for place, extension in enumerate(extensions)
        if classes[type(extension).__name__] == 1
        for field in type(extension).sweepable
    }


def extensions_with(
    extensions: Sequence[Any], values: Mapping[str, Any]
) -> tuple[Any, ...]:
    """The extensions with the fields values names set. A configuration's
    numbers build each extension again, so its own checks read them as a
    separate run's would; a member's traced values are set past those
    checks, which could not read them."""
    changes: dict[int, dict[str, Any]] = {}
    for name, (place, field) in extension_fields(extensions).items():
        if name in values:
            changes.setdefault(place, {})[field] = values[name]
    found = list(extensions)
    for place, fields in changes.items():
        if not any(swept(value) for value in fields.values()):
            found[place] = dataclasses.replace(found[place], **fields)
            continue
        found[place] = copy.copy(found[place])
        for field, value in fields.items():
            object.__setattr__(found[place], field, value)
    return tuple(found)


def check(
    agent_name: str,
    sweepable: frozenset[str],
    names: Sequence[str],
    reasons: Optional[Mapping[str, str]] = None,
) -> None:
    """Refuse the fields outside the agent's sweepable ones, naming them,
    with the agent's own reason (``ActorCritic.unsweepable``) where it
    gives one."""
    refused = sorted(set(names).difference(sweepable))
    if not refused:
        return
    given = reasons or {}
    own = [f" {name}: {given[name]}" for name in refused if name in given]
    allowed = ", ".join(sorted(sweepable)) or "none"
    raise ValueError(
        f"{agent_name} cannot sweep {', '.join(refused)} in one program: a"
        " sweep varies the numbers its training reads as numbers (here"
        f" {allowed}). A setting that changes shapes or the program's"
        f" structure takes one train call per value.{''.join(own)}"
    )


def member_row(configuration: Mapping[str, float], seed: int) -> dict[str, float]:
    """A member's seed and values, as ``ActorCritic.members`` lists them."""
    row: dict[str, float] = {"seed": int(seed)}
    row.update(configuration)
    return row


def configuration_label(configuration: Mapping[str, float]) -> str:
    """A configuration on one line, as the progress lines name it."""
    return ", ".join(f"{name}={value:g}" for name, value in configuration.items())


def by_configuration(
    members: Sequence[Mapping[str, float]], values: Any
) -> list[tuple[dict[str, float], np.ndarray]]:
    """``values``, a row per member, as ``(configuration, rows)`` pairs in
    the sweep's order: each configuration's rows, one per seed. ``members``
    is ``ActorCritic.members``; without a sweep there is one pair, of an
    empty configuration."""
    rows = np.asarray(values)
    if len(rows) != len(members):
        raise ValueError(
            f"{len(rows)} rows for {len(members)} members: pass an array with"
            " a row per member, such as evaluations.returns."
        )
    grouped: list[tuple[dict[str, float], list]] = []
    for member, row in zip(members, rows, strict=True):
        configuration = {
            name: value for name, value in member.items() if name != "seed"
        }
        if not grouped or grouped[-1][0] != configuration:
            grouped.append((configuration, []))
        grouped[-1][1].append(row)
    return [(configuration, np.stack(found)) for configuration, found in grouped]


def member_values(
    configurations_by_member: Sequence[Mapping[str, float]],
) -> dict[str, jax.Array]:
    """Each swept field's values, one per member: float32, the precision of
    the arrays they multiply, as a separate run's Python number takes it."""
    names = list(configurations_by_member[0]) if configurations_by_member else []
    return {
        name: jnp.asarray(
            [configuration[name] for configuration in configurations_by_member],
            dtype=jnp.float32,
        )
        for name in names
    }

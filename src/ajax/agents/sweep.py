"""A sweep: hyperparameter configurations trained with every seed, all in
one compiled program (ActorCritic.train's sweep).

The seeds already train as one program, vmapped over their keys. A sweep
puts its configurations on the same axis: each member, one configuration
with one seed, builds its agent with the configuration's values while the
program is traced (ActorCritic.member), so they are numbers the
program reads, one per member, instead of constants compiled into it.
Members run configuration-major: member k * n_seeds + s is
configuration k with seed s, and draws the keys a run of that
configuration with seed s draws.

Only an agent's sweepable fields (ActorCritic.sweepable) vary: numbers
its training reads as numbers. Every setting annotated as a number
(NUMBERS) is one unless its class refuses it with a reason
(unsweepable). A setting that sets a shape, a loop's length or which code
is built needs a program of its own: train groups the configurations by
the values of such settings (shape_groups) and trains one program per group,
one after another. An on/off
setting can vary too when its two levels compute arrays of the same shapes:
the program computes both and each member reads its own (switch); its
class declares it. An extension's sweepable fields (Extension.sweepable)
vary the same way, named by the extension's class and the field:
"MEW.speed".

Before training, a sweep's members are traced, not compiled
(traced_refusals): a swept field must trace as a number, reach what
the members train, and leave nothing of the agent's own value in their
program. That catches a value construction keeps, in configurations no
declaration foresaw (an n-step replay summing rewards with the built gamma).
"""

from __future__ import annotations

import copy
import dataclasses
import itertools
import numbers
import os
import traceback
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from typing import Any, Optional, Union

import jax
import jax.extend.core
import jax.numpy as jnp
import numpy as np

# JAX's dead-code elimination of a traced program, which jax.extend does not
# export: which inputs reach the outputs (traced_refusals).
from jax._src.interpreters.partial_eval import dce_jaxpr

#: A sweep: a dict of value lists, whose grid is trained, or a list of
#: configurations. Values are numbers, but for the settings that change
#: shapes (shape_groups), which take any value the agent takes.
Sweep = Union[Mapping[str, Sequence[Any]], Sequence[Mapping[str, Any]]]

#: The annotations of the settings a sweep varies unless their class refuses
#: them: a number, or a number or a schedule of the timestep. A bool, an int
#: or an Optional needs code before it can vary (a switch, a number for
#: None), so its class declares it.
NUMBERS = frozenset({"float", "FloatOrCallable", "Schedule", "LearningRate"})


def number_settings(cls: type) -> frozenset[str]:
    """The constructor settings cls and its bases annotate as numbers
    (NUMBERS). Read from the annotations: while cls is created
    (in the class-creation hook), @dataclass has not yet made fields of its own."""
    found: dict[str, bool] = {}
    for base in reversed(cls.__mro__):
        made = vars(base).get("__dataclass_fields__")
        for name, annotation in vars(base).get("__annotations__", {}).items():
            spec = vars(base).get(name) if made is None else made.get(name)
            setting = not isinstance(spec, dataclasses.Field) or spec.init
            written = getattr(annotation, "__name__", annotation)
            found[name] = setting and written in NUMBERS
    return frozenset(name for name, number in found.items() if number)


def configurations(
    sweep: Optional[Sweep], any_value: Collection[str] = ()
) -> list[dict[str, Any]]:
    """The sweep's configurations in order: a dict's grid (its last field
    varying fastest, as itertools.product) or the list given; none
    without a sweep. The fields in any_value take values other than
    numbers (an architecture's tuple), each building a program of its own."""
    if sweep is None:
        return []
    if isinstance(sweep, Mapping):
        names = list(sweep)
        for name in names:
            # One number fails inside itertools, and a string would sweep
            # its characters. A list of tuples has two dimensions.
            if name in any_value:
                listed = isinstance(sweep[name], (list, tuple))
            else:
                listed = np.ndim(sweep[name]) == 1
            if not listed:
                raise ValueError(
                    f"sweep[{name!r}] is {sweep[name]!r}: pass a list of values,"
                    f" such as sweep={{{name!r}: [1e-4, 3e-4]}}."
                )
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
            if name not in any_value and not isinstance(value, numbers.Real):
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
    ("MEW.speed"), each with its extension's place in the stack. A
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
    with the agent's own reason (ActorCritic.unsweepable) where it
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


def shape_groups(
    found: Sequence[Mapping[str, Any]], shaped: Collection[str]
) -> list[tuple[dict[str, Any], list[int]]]:
    """The configurations grouped by their values of the shaped fields, the
    settings that change shapes or the program: each group's values with
    the places of its configurations, in the order the values first appear.
    Each group trains as an ordinary sweep of an agent built with its values."""
    groups: list[tuple[dict[str, Any], list[int]]] = []
    for place, configuration in enumerate(found):
        values = {k: v for k, v in configuration.items() if k in shaped}
        known = [places for group, places in groups if group == values]
        if known:
            known[0].append(place)
        else:
            groups.append((values, [place]))
    return groups


def caller_rows(groups: Sequence[tuple[Any, Sequence[int]]], n_seeds: int) -> list[int]:
    """For each member in the sweep's order (configuration-major), its row
    among the groups' members laid end to end, each group's own
    configuration-major."""
    row_of: dict[int, int] = {}
    start = 0
    for _, places in groups:
        for rank, place in enumerate(places):
            row_of[place] = start + rank * n_seeds
        start += len(places) * n_seeds
    return [row_of[k] + s for k in range(len(row_of)) for s in range(n_seeds)]


def member_row(configuration: Mapping[str, Any], seed: int) -> dict[str, Any]:
    """A member's seed and values, as ActorCritic.members lists them."""
    row: dict[str, Any] = {"seed": int(seed)}
    row.update(configuration)
    return row


def configuration_label(configuration: Mapping[str, float]) -> str:
    """A configuration on one line, as the progress lines name it."""
    return ", ".join(f"{name}={value:g}" for name, value in configuration.items())


def by_configuration(
    members: Sequence[Mapping[str, float]], values: Any
) -> list[tuple[dict[str, float], np.ndarray]]:
    """values, a row per member, as (configuration, rows) pairs in
    the sweep's order: each configuration's rows, one per seed. members
    is ActorCritic.members; without a sweep there is one pair, of an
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


#: A member's program: its jaxpr and how many of its inputs come before the
#: swept values (the key, the member's index and its seed).
Program = tuple[jax.extend.core.ClosedJaxpr, int]


def inputs_reaching_outputs(program: Program) -> list[bool]:
    """Whether each swept input reaches what the program returns."""
    closed, leading = program
    _, used = dce_jaxpr(closed.jaxpr, [True] * len(closed.jaxpr.outvars))
    return used[leading:]


def _plain(value: Any) -> bool:
    if isinstance(value, tuple):
        return all(_plain(item) for item in value)
    return value is None or isinstance(value, (bool, int, float, str, np.dtype))


def _steps(jaxpr: jax.extend.core.Jaxpr, found: list) -> list:
    for equation in jaxpr.eqns:
        # As text and bytes: a NaN equals itself there.
        plain = sorted((k, repr(v)) for k, v in equation.params.items() if _plain(v))
        literals = [
            (str(np.asarray(v.val).dtype), np.asarray(v.val).tobytes())
            for v in equation.invars
            if isinstance(v, jax.extend.core.Literal)
        ]
        avals = [str(v.aval) for v in equation.outvars]
        found.append((equation.primitive.name, plain, literals, avals))
        for inner in jax.extend.core.jaxprs_in_params(equation.params):
            _steps(inner, found)
    return found


def computation(program: Program) -> tuple:
    """What a program computes, apart from its inputs: each step's operation,
    plain parameters, literals and output shapes, and its constants."""
    closed, _ = program
    constants = [np.asarray(c).tobytes() for c in closed.consts]
    return _steps(closed.jaxpr, []), constants


def _where(error: BaseException) -> str:
    """The error's type and the innermost line of Ajax it came from."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    frames = traceback.extract_tb(error.__traceback__)
    ours = [f for f in frames if os.path.abspath(f.filename).startswith(root)]
    place = ""
    if ours:
        place = f" at {os.path.relpath(ours[-1].filename, root)}:{ours[-1].lineno}"
    return f"{type(error).__name__}{place}"


def traced_refusals(
    names: Sequence[str],
    program: Callable[[Sequence[str]], Program],
    built_with: Mapping[str, Any],
    program_built_with: Callable[[Mapping[str, Any], Sequence[str]], Program],
) -> dict[str, str]:
    """The swept fields a sweep cannot vary in one program, each with why,
    found by tracing members, not compiling them.

    program(names) traces a member with those fields as inputs.
    program_built_with(changes, names) traces the same member of the
    agent built with changes, the values in built_with other than the
    agent's own
    (fields whose program differs with the built value by design, a
    normaliser built on, are left out of it). A field is refused when:

    1. the member does not trace with it as an input: Python reads its value
       while the program is built (a shape, a loop's length, a branch or a
       check);
    2. it reaches nothing the member returns: construction keeps the agent's
       own value, or this configuration does not read it;
    3. the member's program depends on the value the agent was built with:
       construction keeps a copy that training reads beside the member's.
    """
    refused: dict[str, str] = {}
    try:
        own = program(names)
    except Exception as error:
        for name in names:
            try:
                program([name])
            except Exception as alone:
                refused[name] = (
                    f"a member does not trace with it as an input ({_where(alone)}):"
                    " Python reads its value while the program is built (a shape, a"
                    " loop's length, a branch or a check)"
                )
        if not refused:
            raise error
        # The others are checked on: one refusal names every field.
        names = [name for name in names if name not in refused]
        if not names:
            return refused
        own = program(names)
    for name, used in zip(sorted(names), inputs_reaching_outputs(own), strict=True):
        if not used:
            refused[name] = (
                "it reaches nothing the members train: construction keeps the"
                " agent's own value, or this configuration does not read it"
            )
    changes = {k: v for k, v in built_with.items() if k not in refused}

    def depends(changed: Mapping[str, Any]) -> Optional[str]:
        try:
            other = program_built_with(changed, names)
        except Exception as error:
            return f"the agent refuses {dict(changed)} ({_where(error)}: {error})"
        if computation(other) == computation(own):
            return None
        return (
            "the members' program still holds the value the agent was built"
            " with: construction keeps a copy that training reads, so each"
            " member would train partly with the agent's own"
        )

    together = depends(changes) if changes else None
    if together is None:
        return refused
    if len(changes) == 1:
        refused.update(dict.fromkeys(changes, together))
        return refused
    # Each field alone names the culprits; none alone: they depend together.
    each = {name: depends({name: value}) for name, value in changes.items()}
    culprits = {name: why for name, why in each.items() if why is not None}
    refused.update(culprits or dict.fromkeys(changes, together))
    return refused

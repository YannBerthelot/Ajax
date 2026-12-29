"""Whether two agent states have the same structure: the same tree, and
static fields that behave alike.

A state's static fields (its optimisers' update rules, its networks'
functions) are part of its treedef, which every jit taking the state keys
its cache on, and JAX compares them with ==. Most are functions: optax's
update rules are closures and a network's function is a bound method of a
module whose initialisers are closures, and a function compares equal only
to itself. Each program that initialises a state builds its own: a fresh
train call, and the 0-step train that load_checkpoint restores into. So a
loaded state and the state that was saved, holding the same rules, missed
each other's compiled programs: the train call after the load traced its
program again, and a jitted evaluation of the state compiled again.

Here a function compares by what it runs: its code over its captured
values, which compare the same way. A value this cannot read (a trace's
value, an object whose == says nothing) is the same only as itself, so two
states are the same structure only when every static field of one would
do what the other's does.
"""

from __future__ import annotations

import dataclasses
import functools
import types
from collections.abc import Mapping
from typing import Any

import jax
import numpy as np


def same_structure(a: Any, b: Any) -> bool:
    """Whether treedefs a and b have the same nodes, the same number of
    leaves under each, and static fields that behave alike (interchangeable)."""
    if a == b:
        return True
    if a.num_leaves != b.num_leaves or a.num_nodes != b.num_nodes:
        return False
    seen: dict[tuple[int, int], tuple[Any, Any]] = {}

    def alike(x: Any, y: Any) -> bool:
        if x == y:
            return True
        data_x, data_y = x.node_data(), y.node_data()
        if (data_x is None) != (data_y is None):
            return False
        if data_x is not None:
            (kind_x, aux_x), (kind_y, aux_y) = data_x, data_y
            if kind_x is not kind_y or not _alike(aux_x, aux_y, seen):
                return False
        children_x, children_y = x.children(), y.children()
        return len(children_x) == len(children_y) and all(
            alike(p, q) for p, q in zip(children_x, children_y, strict=True)
        )

    try:
        return alike(a, b)
    except RecursionError:
        return False


def interchangeable(a: Any, b: Any) -> bool:
    """Whether static values a and b do the same: equal values, or
    functions running the same code over captured values that are
    themselves interchangeable."""
    try:
        return _alike(a, b, {})
    except RecursionError:
        return False


def _alike(a: Any, b: Any, seen: dict[tuple[int, int], tuple[Any, Any]]) -> bool:
    if a is b:
        return True
    if type(a) is not type(b) or isinstance(a, jax.core.Tracer):
        return False
    # A pair met again is being compared further up: a cycle holds no
    # difference the rest of the walk does not find. The pair is kept, so
    # that its ids are not reused by a temporary while the walk runs.
    pair = (id(a), id(b))
    if pair in seen:
        return True
    seen[pair] = (a, b)
    if isinstance(a, types.FunctionType):
        return (
            a.__code__ is b.__code__
            and a.__globals__ is b.__globals__
            and _alike(a.__defaults__, b.__defaults__, seen)
            and _alike(a.__kwdefaults__, b.__kwdefaults__, seen)
            and _alike(_captured(a), _captured(b), seen)
            and _alike(a.__dict__, b.__dict__, seen)
        )
    if isinstance(a, types.MethodType):
        return _alike(a.__func__, b.__func__, seen) and _alike(
            a.__self__, b.__self__, seen
        )
    if isinstance(a, functools.partial):
        return _alike((a.func, a.args, a.keywords), (b.func, b.args, b.keywords), seen)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(
            _alike(x, y, seen) for x, y in zip(a, b, strict=True)
        )
    if isinstance(a, Mapping):
        return a.keys() == b.keys() and all(_alike(a[k], b[k], seen) for k in a)
    if isinstance(a, (np.ndarray, jax.Array)):
        return a.shape == b.shape and a.dtype == b.dtype and bool(np.array_equal(a, b))
    if dataclasses.is_dataclass(a):  # a flax module, a config
        return all(
            _alike(getattr(a, f.name), getattr(b, f.name), seen)
            for f in dataclasses.fields(a)
        )
    try:
        return bool(a == b) is True
    except Exception:  # an == that answers with an array, or not at all
        return False


#: What an empty closure cell holds here: a function whose captured name
#: was never assigned.
_EMPTY = object()


def _captured(function: types.FunctionType) -> tuple:
    """The values function's closure cells hold."""
    values = []
    for cell in function.__closure__ or ():
        try:
            values.append(cell.cell_contents)
        except ValueError:
            values.append(_EMPTY)
    return tuple(values)

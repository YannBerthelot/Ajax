"""A replay's fields side by side in one ring.

A replay kept in host memory (ReplayAgent.replay_on_host) keeps each row's
fields in one ring of 32-bit words, each field in columns of its own: a
step writes its rows with one scatter, and a batch is one gather, its
indices moved to the host once and its rows moved back once. A ring per
field made those moves once per field, and each costs a transfer's latency
whatever its size. Each field keeps its own bits, so the rows read back are
those written: a field narrower than a word (pixels packed 8 cells to a byte,
observations in 16 bits) shares its words, the last one padded with zeros,
and a wider one (float64) takes several. PackedRows reads as the mapping of
its fields, rows["obs"], as a ring per field does.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from ajax.buffers.host import HOST, host_gather, host_scatter, host_zeros

#: The ring's unit.
WORD = np.dtype(np.uint32)


class Field(NamedTuple):
    """A field of a packed row: its values' dtype and shape, kept in the
    row's words start to start + words."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    start: int
    words: int


def _bits(dtype: np.dtype) -> np.dtype:
    """The dtype a field's bits are read as: a bool as a byte."""
    return np.dtype(np.uint8) if dtype == np.bool_ else dtype


def layout_of(fields: Mapping[str, Any], axes: int) -> tuple[Field, ...]:
    """The layout of fields (arrays or shape-dtype structs) whose first axes
    index rows, in the order of their names: a layout depends on the fields
    alone, however they were gathered."""
    layout, start = [], 0
    for name in sorted(fields):
        dtype, shape = np.dtype(fields[name].dtype), tuple(fields[name].shape[axes:])
        words = math.ceil(math.prod(shape) * _bits(dtype).itemsize / WORD.itemsize)
        layout.append(Field(name, dtype.name, shape, start, words))
        start += words
    return tuple(layout)


def _xp(values: Any) -> Any:
    """The array module of values: NumPy for a checkpoint's, read host-side."""
    return np if isinstance(values, np.ndarray) else jnp


def _to_words(values: Any, field: Field) -> Any:
    """values [..., *field.shape] as field's words [..., field.words]."""
    xp, bits = _xp(values), _bits(np.dtype(field.dtype))
    lead = values.shape[: values.ndim - len(field.shape)]
    flat = values.reshape(*lead, -1).astype(bits, copy=False)
    per_word = WORD.itemsize // bits.itemsize  # 0: a value takes several words
    if per_word > 1:
        padding = [(0, 0)] * len(lead) + [(0, field.words * per_word - flat.shape[-1])]
        flat = xp.pad(flat, padding).reshape(*lead, field.words, per_word)
    words: Any
    if xp is np:
        words = np.ascontiguousarray(flat).view(WORD)
    else:
        words = lax.bitcast_convert_type(flat, WORD)
    return words.reshape(*lead, field.words)


def _from_words(words: Any, field: Field) -> Any:
    """field's values [..., *field.shape], read off a row's words [..., W]."""
    dtype = np.dtype(field.dtype)
    bits = _bits(dtype)
    columns = words[..., field.start : field.start + field.words]
    lead = columns.shape[:-1]
    if _xp(words) is np:
        values = columns.view(bits)  # a column range is contiguous along its axis
    else:
        if bits.itemsize > WORD.itemsize:
            columns = columns.reshape(*lead, -1, bits.itemsize // WORD.itemsize)
        values = lax.bitcast_convert_type(columns, bits)
    values = values.reshape(*lead, -1)[..., : math.prod(field.shape)]
    values = values.reshape(*lead, *field.shape)
    return values if bits == dtype else values.astype(dtype)


def pack(fields: Mapping[str, Any], layout: tuple[Field, ...]) -> Any:
    """fields' rows as words [..., W] in layout, which names the same fields,
    each of its dtype; NumPy arrays give NumPy words."""
    if sorted(fields) != [field.name for field in layout]:
        raise ValueError(
            f"Rows of {sorted(fields)} do not fit a ring of"
            f" {[field.name for field in layout]}."
        )
    parts = []
    for field in layout:
        values = fields[field.name]
        if np.dtype(values.dtype) != field.dtype:
            raise TypeError(
                f"The ring keeps {field.name} as {field.dtype}, not {values.dtype}."
            )
        parts.append(_to_words(values, field))
    return _xp(parts[0]).concatenate(parts, axis=-1)


@jax.tree_util.register_pytree_with_keys_class
class PackedRows(Mapping[str, Any]):
    """A ring's fields side by side: words [..., n_envs, C, W] of WORD,
    each field in its own columns (layout). Reads as the mapping of its
    fields, each [..., n_envs, C, *shape]; the rows a gather took
    (gathered) read the same way.

    Attributes:
        words: The ring, or rows taken from it, its last axis a row's words.
        layout: Where each field lies in a row (layout_of).
    """

    def __init__(self, words: Any, layout: tuple[Field, ...]):
        self.words = words
        self.layout = layout

    def __getitem__(self, name: str) -> Any:
        for field in self.layout:
            if field.name == name:
                return _from_words(self.words, field)
        raise KeyError(name)

    def __contains__(self, name: object) -> bool:  # without reading the field
        return any(field.name == name for field in self.layout)

    def __iter__(self) -> Iterator[str]:
        return (field.name for field in self.layout)

    def __len__(self) -> int:
        return len(self.layout)

    def __repr__(self) -> str:
        shape = getattr(self.words, "shape", None)
        return f"PackedRows({list(self)}, words={shape})"

    def schema(self) -> dict[str, jax.ShapeDtypeStruct]:
        """Each field's shape and dtype, read off no row."""
        lead = self.words.shape[:-1]
        return {
            field.name: jax.ShapeDtypeStruct((*lead, *field.shape), field.dtype)
            for field in self.layout
        }

    def gathered(self, rows: jax.Array) -> PackedRows:
        """The rows at flat indices env * C + slot (any shape), on the
        device, in one gather."""
        return PackedRows(host_gather(self.words, rows), self.layout)

    def written(
        self, envs: jax.Array, slots: jax.Array, rows: Mapping[str, Any]
    ) -> PackedRows:
        """This ring with rows [N, ...] of every field at (envs, slots), each
        pair distinct, in one scatter; a slot past the ring writes nothing."""
        return PackedRows(
            host_scatter(self.words, envs, slots, pack(rows, self.layout)), self.layout
        )

    def word_written(
        self, name: str, envs: jax.Array, slots: jax.Array, values: jax.Array
    ) -> PackedRows:
        """This ring with values [N] of one-word field name at (envs,
        slots), as written."""
        (field,) = [field for field in self.layout if field.name == name]
        if field.words != 1:
            raise ValueError(f"{name} takes {field.words} words, not one.")
        dims = lax.ScatterDimensionNumbers(
            update_window_dims=(),
            inserted_window_dims=(0, 1, 2),
            scatter_dims_to_operand_dims=(0, 1, 2),
        )
        column = jnp.full_like(envs, field.start)
        index = jax.device_put(jnp.stack([envs, slots, column], axis=-1), HOST)
        bits = _to_words(values.reshape(-1, *field.shape), field)[:, 0]
        words = lax.scatter(
            self.words,
            index,
            jax.device_put(bits, HOST),
            dims,
            mode="drop",
            unique_indices=True,
        )
        return PackedRows(words, self.layout)

    def tree_flatten_with_keys(self) -> tuple:
        return ((jax.tree_util.GetAttrKey("words"), self.words),), self.layout

    @classmethod
    def tree_unflatten(cls, layout: tuple[Field, ...], children: Any) -> PackedRows:
        return cls(children[0], layout)


def empty_packed_rows(fields: Mapping[str, Any]) -> PackedRows:
    """A host ring of fields [n_envs, C, ...] (arrays or shape-dtype
    structs), every row zero: zero words read as zeros of any field."""
    layout = layout_of(fields, axes=2)
    rows = next(iter(fields.values())).shape[:2]
    return PackedRows(host_zeros((*rows, sum(f.words for f in layout)), WORD), layout)


def host_fields(experience: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """A ring's fields as NumPy arrays, packed or not. Host-side."""
    if isinstance(experience, PackedRows):
        experience = PackedRows(np.asarray(experience.words), experience.layout)
    return {name: np.asarray(values) for name, values in experience.items()}


def packed_like(fields: Mapping[str, Any], axes: int, sharding: Any) -> PackedRows:
    """fields [lead..., ...] (NumPy arrays), their first axes indexing rows,
    packed host-side and placed by sharding (None: in host memory)."""
    layout = layout_of(fields, axes)
    words = pack({k: np.asarray(v) for k, v in fields.items()}, layout)
    return PackedRows(jax.device_put(words, sharding or HOST), layout)


__all__ = [
    "WORD",
    "Field",
    "PackedRows",
    "empty_packed_rows",
    "host_fields",
    "layout_of",
    "pack",
    "packed_like",
]

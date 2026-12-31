"""A replay's fields side by side in one ring of 32-bit words
(ajax.buffers.packed), the layout of a replay kept in host memory.

Contract (the module's docstring: "each field keeps its own bits"):
- a field's values read back bit for bit (NaN payloads and -0.0 included)
  whatever its width: a byte (bool, packed pixels), two (int16, float16),
  four, eight (float64), padded to whole words;
- the training program (XLA) and the host-side conversions (NumPy:
  checkpoints, resumes) lay out the same words, so a ring packed by one
  reads back in the other;
- a field takes its bytes divided by 4, rounded up, in words, and the
  layout depends on the fields alone.
The reference is the values written; the word counts come from the widths.
"""

from __future__ import annotations

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ajax.buffers.packed import PackedRows, layout_of, pack

ROWS = (2, 5)  # [n_envs, C]


def _bits(dtype: str, shape: tuple, seed: int) -> np.ndarray:
    """Random values of every bit pattern for dtype (bool: 0 or 1)."""
    rng = np.random.default_rng(seed)
    if dtype == "bool":
        return rng.integers(0, 2, (*ROWS, *shape)).astype(bool)
    size = np.dtype(dtype).itemsize
    raw = rng.integers(0, 256, (*ROWS, *shape, size), dtype=np.uint8)
    return raw.view(dtype).reshape(*ROWS, *shape)


#: Each width a ring holds, in widths that need padding (13 cells, 3 halves).
FIELDS = {
    "pixels": ("uint8", (13,)),
    "flags": ("bool", (3,)),
    "rounded": ("int16", (3,)),
    "halves": ("float16", (5,)),
    "obs": ("float32", (4,)),
    "slot": ("int32", (1,)),
    "grid": ("float32", (2, 3)),
}


def _fields(seed: int = 0) -> dict:
    fields = {k: _bits(d, s, seed + i) for i, (k, (d, s)) in enumerate(FIELDS.items())}
    special = np.array([0x7FC00001, 0x80000000], np.uint32).view(np.float32)
    fields["obs"][0, 0, :2] = special  # a NaN with a payload, -0.0
    return fields


def _assert_bits_equal(got, want) -> None:
    got, want = np.asarray(got), np.asarray(want)
    assert got.dtype == want.dtype and got.shape == want.shape
    np.testing.assert_array_equal(got.view(np.uint8), want.view(np.uint8))


def test_a_field_takes_its_bytes_in_whole_words_whatever_order_it_comes_in():
    """Catches a field given too few words (its last values cut) or too
    many, and a layout that depends on the order the fields come in, which
    two states holding the same fields would then disagree on."""
    fields = _fields()
    layout = layout_of(fields, axes=2)
    reversed_order = dict(reversed(list(fields.items())))

    words = {field.name: field.words for field in layout}
    # 13 bytes, 3 bools, 3 * 2 bytes, 5 * 2, 4 * 4, 4, 6 * 4: rounded up / 4.
    assert words == {
        "pixels": 4,
        "flags": 1,
        "rounded": 2,
        "halves": 3,
        "obs": 4,
        "slot": 1,
        "grid": 6,
    }
    assert layout_of(reversed_order, axes=2) == layout
    starts = sorted((field.start, field.words) for field in layout)
    assert all(a + n == b for (a, n), (b, _) in itertools.pairwise(starts))


@pytest.mark.parametrize("packer", ["numpy", "xla"])
@pytest.mark.parametrize("reader", ["numpy", "xla"])
def test_each_field_reads_back_its_own_bits(packer, reader):
    """Catches a field read off another's columns, padding read as values,
    bytes or halves of a word taken in the wrong order, and a conversion
    (a checkpoint packed in NumPy, read by the training program, or the
    reverse) that lays them out otherwise than the other."""
    fields = _fields()
    layout = layout_of(fields, axes=2)
    if packer == "numpy":
        words = pack(fields, layout)
    else:
        words = jax.jit(lambda f: pack(f, layout))(fields)
    ring = PackedRows(np.asarray(words) if reader == "numpy" else words, layout)

    read = dict(ring) if reader == "numpy" else jax.jit(dict)(ring)

    assert sorted(read) == sorted(fields)
    for name, values in fields.items():
        _assert_bits_equal(read[name], values)


def test_a_float64_field_reads_back_its_own_bits():
    """Catches the halves of an eight-byte value (a run with jax_enable_x64)
    swapped or interleaved with the next value's, in either library."""
    values = _bits("float64", (3,), 7)
    layout = layout_of({"value": values}, axes=2)
    assert layout[0].words == 6

    with jax.enable_x64(True):
        words = jax.jit(lambda v: pack({"value": v}, layout))(jnp.asarray(values))
        _assert_bits_equal(words, pack({"value": values}, layout))
        read = jax.jit(lambda w: PackedRows(w, layout)["value"])(words)
    _assert_bits_equal(read, values)
    _assert_bits_equal(PackedRows(np.asarray(words), layout)["value"], values)


def test_rows_of_another_field_or_dtype_are_refused():
    """Catches a write whose fields differ from the ring's, or one of them
    in another dtype, cast or packed silently into the wrong columns."""
    fields = _fields()
    layout = layout_of(fields, axes=2)
    with pytest.raises(ValueError, match="do not fit"):
        pack({k: v for k, v in fields.items() if k != "slot"}, layout)
    with pytest.raises(TypeError, match="slot as int32"):
        pack({**fields, "slot": fields["slot"].astype(np.float32)}, layout)

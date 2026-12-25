"""Replay rings in host memory.

A ring kept in pinned host memory sits in the state like any other array,
and the training program reads and writes it in place: on a GPU, the host
ring's row writes, gathers and scatters are GPU kernels that reach the
pinned memory over PCIe, the same operations on the same values, so the
stored rows are bitwise those of a device ring, and the device holds only
the working set. Every op picks
its side from the ring's own memory space, so a state restored onto the
device still runs. The replay agents' replay_on_host rings (ajax.buffers.utils)
and DreamerV3's stored latents use these.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

HOST = jax.memory.Space.Host


def is_on_host(ring: jax.Array) -> bool:
    """Whether ring lives in host memory (its type says so, also when traced)."""
    return jax.typeof(ring).memory_space == HOST


def rows_of(values: jax.Array, part: int | slice) -> jax.Array:
    """values[part], outside a trace, in the memory values is in. On a GPU,
    indexing a host array puts the result on the device while its type still
    says host (JAX 0.11), which is_on_host then believes; the CPU keeps it on
    the host and hides it."""
    if not is_on_host(values):
        return values[part]
    return jax.jit(lambda x: x[part], out_shardings=values.sharding)(values)


def host_zeros(shape: tuple[int, ...], dtype: jnp.dtype) -> jax.Array:
    """Zeros in host memory."""
    # A host scalar broadcast in host memory: zeros made on the device and
    # then moved would hold the whole ring on the device for a moment.
    zero = jax.device_put(jnp.zeros((), dtype), HOST)
    return lax.broadcast_in_dim(zero, shape, ())


def host_gather(ring: jax.Array, rows: jax.Array) -> jax.Array:
    """Rows ``rows`` of a host ring flattened to ``[n_envs * C, ...]``, on the
    device. jnp.take would build its index checks on the device, and a
    gather's operands must share one memory space."""
    flat = ring.reshape(-1, *ring.shape[2:])
    dims = lax.GatherDimensionNumbers(
        offset_dims=tuple(range(1, flat.ndim)),
        collapsed_slice_dims=(0,),
        start_index_map=(0,),
    )
    index = jax.device_put(rows.reshape(-1, 1), HOST)
    out = lax.gather(flat, index, dims, (1, *flat.shape[1:]), mode="promise_in_bounds")
    # A workaround for XLA's GPU host offloading: a reshape after the move
    # that only adds or drops unit axes (a [B, 1] field read as [B], or the
    # reverse) becomes a bitcast of the gather itself, still in host memory,
    # which layout assignment then refuses ("Bitcast cannot have different
    # memory spaces"). The barrier keeps the moved rows a device array of
    # their own; the values are the same.
    out = lax.optimization_barrier(jax.device_put(out, jax.memory.Space.Device))
    return out.reshape(*rows.shape, *flat.shape[1:])


def host_scatter(
    ring: jax.Array, envs: jax.Array, slots: jax.Array, values: jax.Array
) -> jax.Array:
    """ring.at[envs, slots].set(values, mode="drop", unique_indices=True) on a
    host ring, its indices and values moved beside it."""
    dims = lax.ScatterDimensionNumbers(
        update_window_dims=tuple(range(1, ring.ndim - 1)),
        inserted_window_dims=(0, 1),
        scatter_dims_to_operand_dims=(0, 1),
    )
    index = jax.device_put(jnp.stack([envs, slots], axis=-1), HOST)
    return lax.scatter(
        ring,
        index,
        jax.device_put(values, HOST),
        dims,
        mode="drop",
        unique_indices=True,
    )


__all__ = ["HOST", "host_gather", "host_scatter", "host_zeros", "is_on_host", "rows_of"]

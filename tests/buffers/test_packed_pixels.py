"""A replay keeping boolean observations 8 cells to a byte (PackedPixels,
ajax.buffers.successors).

Contract (stored_observation_dtype's docstring: the same values, an eighth
of a bool ring's memory): after the same adds, its batches are those of a
ring keeping the observations as bool, for rows alone, windows and n-step
rows, on a device or a host ring, its rows storing next_obs or each
observation once; an observation whose cells are no multiple of 8
(Freeway's 700) included. The reference is the bool ring every replay of
boolean observations kept before.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ajax import DQN
from ajax.buffers.utils import get_buffer, init_buffer, placed_replay, whole_rows

RING = 8


def _rings(buffer, env_id: str, on_host: bool, share) -> tuple:
    """A packed ring, and the same ring keeping its observations as bool."""
    args = DQN(env_id=env_id, n_envs=2).env_args
    packed = init_buffer(
        buffer, args, rows_per_env=RING, on_host=on_host, final_share=share
    )
    width = packed.pixels.width
    assert packed.experience["obs"].shape[-1] == math.ceil(width / 8)

    def as_bool(name: str, values: jax.Array) -> jax.Array:
        if name not in ("obs", "next_obs"):
            return values
        plain = jnp.zeros((*values.shape[:-1], width), jnp.bool_)
        return jax.device_put(plain, values.sharding)

    experience = {k: as_bool(k, v) for k, v in packed.experience.items()}
    plain = packed.replace(experience=experience, pixels=None)
    if plain.finals is not None:
        zeros = jnp.zeros((*plain.finals.pending.shape[:-1], width), jnp.bool_)
        values = jnp.zeros((*plain.finals.values.shape[:-1], width), jnp.bool_)
        plain = plain.replace(finals=plain.finals.replace(pending=zeros, values=values))
    # In host memory, the bool fields in a ring of words as the packed ones.
    return packed, placed_replay(plain, on_host), width


def _row(key: jax.Array, n_envs: int, width: int, end: bool) -> dict:
    keys = jax.random.split(key, 3)
    obs = jax.random.bernoulli(keys[0], 0.3, (n_envs, width))
    nxt = jax.random.bernoulli(keys[1], 0.3, (n_envs, width))
    return {
        "obs": obs,
        "next_obs": nxt,
        "action": jax.random.randint(keys[2], (n_envs, 1), 0, 3),
        "reward": jnp.ones((n_envs, 1)),
        "terminated": jnp.zeros((n_envs, 1)),
        "truncated": jnp.full((n_envs, 1), float(end)),
    }


@pytest.mark.parametrize("env_id", ["Breakout-MinAtar", "Freeway-MinAtar"])
@pytest.mark.parametrize("on_host", [False, True], ids=["device", "host"])
@pytest.mark.parametrize("share", [None, 0.25], ids=["next-obs", "obs-once"])
@pytest.mark.parametrize(
    "sampled",
    [{}, {"sequence_length": 3}, {"n_step": 3, "gamma": 0.9}],
    ids=["rows", "windows", "n-step"],
)
def test_packed_pixels_sample_the_batches_of_a_bool_ring(
    env_id, on_host, share, sampled
):
    """Catches packing that drops or reorders cells (the last byte's
    padding read as cells, a width rounded to whole bytes), an unpack
    missing a path (windows, n-step, the obs-once rebuild), and a pack the
    two layouts' bitwise successor test disagrees on."""
    n_envs = 2
    buffer = get_buffer(RING * n_envs, 4, n_envs, **sampled)
    packed, plain, width = _rings(buffer, env_id, on_host, share)
    add = jax.jit(buffer.add)
    obs = None
    for step in range(13):  # wraps the ring
        row = _row(jax.random.PRNGKey(step), n_envs, width, end=step % 4 == 3)
        if obs is not None and step % 4 != 0:
            row["obs"] = obs  # rows follow each other within an episode
        obs = row["next_obs"]
        packed, plain = add(packed, row), add(plain, row)

    for got, want in zip(
        jax.tree.leaves(whole_rows(packed)),
        jax.tree.leaves(whole_rows(plain)),
        strict=True,
    ):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    sample = jax.jit(buffer.sample)
    for key in jax.random.split(jax.random.PRNGKey(1), 8):
        for got, want in zip(
            jax.tree.leaves(sample(packed, key)),
            jax.tree.leaves(sample(plain, key)),
            strict=True,
        ):
            np.testing.assert_array_equal(np.asarray(got), np.asarray(want))

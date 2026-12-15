"""Which leaves of a resumed state carry the seed axis.

Contract (MuJoCo Warp's vmap rule, ``mujoco.mjx.warp.ffi``): the Data fields
its table marks unbatched, the contact buffers pooled over every world and
their counters, stay out of each vmap, so a fresh run returns them without
a seed axis; every other leaf has one. A resume hands each back as the fresh
run did, and compares across seeds only leaves that have the axis.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx

from ajax.agents.base import seed_shared_leaves
from ajax.environments.row_collector import seed_batched_leaves

BALL = mujoco.MjModel.from_xml_string(
    '<mujoco><worldbody><body><freejoint/><geom size=".1"/></body></worldbody></mujoco>'
)


def unbatched_fields(state) -> set[str]:
    paths = [
        jax.tree_util.keystr(p) for p, _ in jax.tree_util.tree_leaves_with_path(state)
    ]
    marks = seed_batched_leaves(state)
    return {
        path.rsplit(".", 1)[-1]
        for path, seeded in zip(paths, marks, strict=False)
        if not seeded
    }


def test_warp_contact_buffers_and_counters_have_no_seed_axis():
    """Catches a resume that vmaps MuJoCo Warp's pooled contact buffers over
    the seeds: SAC on Warp Hopper failed at its resume on bob (12-15)."""
    state = {"rng": jnp.zeros((2, 2)), "data": mjx.make_data(BALL, impl="warp")}
    unbatched = unbatched_fields(state)
    assert {"contact__pos", "contact__geom", "nacon", "ncollision"} <= unbatched
    assert not {"qpos", "qvel", "rng"} & unbatched


def test_jax_physics_leaves_all_have_the_seed_axis():
    """Catches pooled-buffer handling leaking to MuJoCo's JAX physics, whose
    Data fields are all batched per world."""
    state = {"rng": jnp.zeros((2, 2)), "data": mjx.make_data(BALL, impl="jax")}
    assert all(seed_batched_leaves(state))


def test_an_empty_leaf_without_the_seed_axis_is_not_compared():
    """Catches the IndexError of seed_shared_leaves on MuJoCo Warp's empty
    pooled buffers (shape (0, 2)): an empty leaf compares equal on every
    seed, and its "first seed" does not exist."""
    state = {
        "count": jnp.array([3, 3]),  # equal on both seeds: shared
        "params": jnp.array([[1.0], [2.0]]),  # differs: per seed
        "contact__elem": jnp.zeros((0, 2), jnp.int32),  # no seed axis
    }
    batched = [False, True, True]  # leaves sorted: contact__elem, count, params
    shared = seed_shared_leaves(state, batched)
    assert list(shared) == [1]
    np.testing.assert_array_equal(shared[1], 3)

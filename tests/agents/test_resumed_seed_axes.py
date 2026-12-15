"""Which leaves of a resumed state go to its members unbatched
(ajax.agents.base.seed_axis_leaves, seed_shared_leaves).

Contract (from train's resume: the members' states come back stacked, and an
env may keep a buffer every world of a batch shares, as MuJoCo Warp keeps its
contact buffer and counters in ``data._impl``):
- a leaf carries the member axis when it has one dimension more than in one
  member's fresh state, whatever its values or leading size;
- a leaf without it goes to the members as it is, empty ones included;
- a leaf with it whose rows are equal goes as one row; one whose rows differ
  stays batched.
The states here are built by hand, two members, as a train call returns them.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from ajax.agents.base import seed_axis_leaves, seed_shared_leaves

#: Two members; a contact buffer as long as the members are many, so that its
#: leading size cannot tell it from a member axis.
MEMBERS = 2


def shapes(tree: dict) -> dict:
    return jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), tree)


def warp_like_state() -> tuple[dict, dict]:
    """A resumed state and one member's fresh shapes: per-member weights and
    a shared step count, plus seed-less buffers as Warp returns them."""
    member = {
        "weights": jnp.zeros((3,)),
        "step": jnp.zeros((), jnp.int32),
        "contacts_empty": jnp.zeros((0, 2), jnp.int32),
        "contacts": jnp.zeros((MEMBERS, 2)),
        "counter": jnp.zeros((1,), jnp.int32),
    }
    state = {
        "weights": jnp.arange(MEMBERS * 3.0).reshape(MEMBERS, 3),
        "step": jnp.full((MEMBERS,), 7, jnp.int32),
        "contacts_empty": jnp.zeros((0, 2), jnp.int32),
        "contacts": jnp.ones((MEMBERS, 2)),  # equal rows, no member axis
        "counter": jnp.array([5], jnp.int32),
    }
    return state, shapes(member)


def shared_by_name(state: dict, member: dict) -> dict:
    names = list(jax.tree_util.tree_flatten_with_path(state)[0])
    shared = seed_shared_leaves(state, seed_axis_leaves(state, member))
    return {jax.tree_util.keystr(names[i][0]): leaf for i, leaf in shared.items()}


def test_a_resume_hands_an_empty_seed_less_buffer_over_as_it_is():
    """Catches the resume of a Warp state indexing the member row of an empty
    contact buffer (IndexError: axis 0 with size 0, SAC on Hopper, 2 seeds)."""
    shared = shared_by_name(*warp_like_state())
    assert shared["['contacts_empty']"].shape == (0, 2)


def test_a_seed_less_buffer_as_long_as_the_members_keeps_its_rows():
    """Catches a buffer of equal rows taken for a member axis by its leading
    size: stripped of a row, Warp would get a contact buffer one dimension
    short."""
    shared = shared_by_name(*warp_like_state())
    np.testing.assert_array_equal(shared["['contacts']"], np.ones((MEMBERS, 2)))
    np.testing.assert_array_equal(shared["['counter']"], [5])


def test_members_get_one_row_of_an_equal_leaf_and_keep_their_own_rows():
    """Catches the step count the members share resumed batched (an ulp apart
    from the fresh run's program) or each member's weights replaced by the
    first member's."""
    shared = shared_by_name(*warp_like_state())
    np.testing.assert_array_equal(shared["['step']"], 7)
    assert "['weights']" not in shared


def test_a_leaf_the_fresh_state_lacks_stays_each_members_own():
    """Catches leaves paired by position with the fresh state's: a field an
    older checkpoint's replay stored ('a_field', sorting first) shifts every
    pairing after it, and the seed-less counter would be taken as seeded."""
    state, member = warp_like_state()
    rows = jnp.arange(MEMBERS * 4.0).reshape(MEMBERS, 4)
    shared = shared_by_name({**state, "a_field": rows}, member)
    assert "['a_field']" not in shared
    np.testing.assert_array_equal(shared["['counter']"], [5])

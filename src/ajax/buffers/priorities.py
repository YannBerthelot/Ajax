"""The sum tree of proportional prioritised replay (Schaul, Quan, Antonoglou
and Silver, "Prioritized Experience Replay", ICLR 2016, sec. 3.3 and
appendix B.2.1).

A replay keeps one leaf per row, at the row's REPLAY_SLOT (slot * n_envs +
env): the rows written before the ring wraps are a prefix of the leaves, and
a longer ring (ajax.buffers.ring.size_ring) appends leaves. A leaf holds its
row's priority to the power alpha, p^alpha, and 0 for a row never written; a
node of the level above holds the sum of BRANCHING nodes below it. A batch's
draw descends from the top and setting B leaves recomputes their ancestors:
O(B * BRANCHING * log N / log BRANCHING) work in a few gathers per level,
where a cumulative sum over the rows costs O(N) per batch. Eight children a
node was the fastest width on two CPUs and within 15% of the fastest (32) on
a GPU, where a binary tree's 20 levels over a million rows cost 4 times as
much; docs/guide/extensions.md gives the measurements. Each ancestor is
recomputed from its children rather than shifted by the change, so no
rounding accumulates over updates (Dopamine's and flashbax's trees add each
change up the tree, which in float32 drifts over millions of updates).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import struct

#: The children of a node. A tree's layout, and so a checkpoint's, depends
#: on it.
BRANCHING = 8


class SumTree(struct.PyTreeNode):
    """A sum tree over n leaves.

    Attributes:
        levels: the leaves, then each level's sums, every one but the top
            padded with empty nodes to a multiple of BRANCHING; node j of a
            level sums nodes j * BRANCHING to (j + 1) * BRANCHING - 1 of the
            level below, and the top, [1], all the leaves. The leading axes
            are the members trained together, where a state holds them.
        max_leaf: the largest leaf set so far, which a new row takes: the
            largest priority to the power alpha (1 at first, the priority
            Schaul et al.'s and Fujimoto et al.'s replays start from).
    """

    levels: tuple[jax.Array, ...]
    max_leaf: jax.Array


def _padded(values: jax.Array) -> jax.Array:
    n = values.shape[-1]
    width = -(-n // BRANCHING) * BRANCHING
    return jnp.pad(values, [(0, 0)] * (values.ndim - 1) + [(0, width - n)])


def tree_of_leaves(leaves: jax.Array, max_leaf: jax.Array) -> SumTree:
    """The tree whose leaves are leaves (last axis)."""
    levels = [_padded(leaves)]
    while levels[-1].shape[-1] > BRANCHING:
        sums = levels[-1].reshape(*leaves.shape[:-1], -1, BRANCHING).sum(-1)
        levels.append(_padded(sums))
    top = levels[-1].sum(-1, keepdims=True)
    return SumTree((*levels, top), max_leaf)


def empty_tree(n_leaves: int) -> SumTree:
    """A tree of n_leaves empty leaves, which no draw reaches."""
    return tree_of_leaves(jnp.zeros(n_leaves, jnp.float32), jnp.ones((), jnp.float32))


def leaves_of(tree: SumTree, n_leaves: int) -> jax.Array:
    """The first n_leaves leaves."""
    return tree.levels[0][..., :n_leaves]


def set_leaves(tree: SumTree, indices: jax.Array, values: jax.Array) -> SumTree:
    """tree with leaves indices set to values (one tree: no member axis),
    their ancestors recomputed from their children level by level. Of
    repeated indices, one value is kept and the sums agree with it."""
    levels = [tree.levels[0].at[indices].set(values)]
    node = indices
    for above in tree.levels[1:-1]:
        node = node // BRANCHING
        children = levels[-1].reshape(-1, BRANCHING)[node]
        levels.append(above.at[node].set(children.sum(-1)))
    levels.append(levels[-1].sum(keepdims=True))
    return SumTree(tuple(levels), jnp.maximum(tree.max_leaf, values.max()))


def leaves_at(tree: SumTree, values: jax.Array) -> jax.Array:
    """The leaf whose span of [0, total) holds each of values, the leaves'
    spans laid end to end in their order: a descent from the top that never
    enters an empty node, whatever the rounding of the sums, so no empty
    leaf is reached."""
    node = jnp.zeros(values.shape, jnp.int32)
    places = jnp.arange(BRANCHING)
    for level in reversed(tree.levels[:-1]):
        children = level.reshape(-1, BRANCHING)[node]  # [..., BRANCHING]
        below = jnp.cumsum(children, -1)
        # The first child whose span holds the value, skipping the empty
        # ones; the last nonempty one where rounding leaves it past them all.
        place = jnp.sum(below <= values[..., None], -1)
        place = jnp.minimum(place, jnp.max(jnp.where(children > 0, places, 0), -1))
        values = (
            values - jnp.take_along_axis(below - children, place[..., None], -1)[..., 0]
        )
        node = node * BRANCHING + place
    return node


def draw_leaves(
    tree: SumTree, key: jax.Array, batch_size: int
) -> tuple[jax.Array, jax.Array]:
    """batch_size leaves, each with probability leaf / total, and that
    probability: Schaul et al.'s stratified draw, one uniform value in each
    of batch_size equal parts of [0, total)."""
    total = tree.levels[-1][0]
    parts = jnp.arange(batch_size) + jax.random.uniform(key, (batch_size,))
    leaves = leaves_at(tree, parts / batch_size * total)
    return leaves, tree.levels[0][leaves] / total


def grown_tree(tree: SumTree, n_leaves: int, held: int) -> SumTree:
    """tree, of held leaves, with n_leaves leaves, the new ones empty: a
    longer ring's (grow_replay). Host-side."""
    leaves = leaves_of(tree, held)
    pad = [(0, 0)] * (leaves.ndim - 1) + [(0, n_leaves - held)]
    return tree_of_leaves(jnp.pad(leaves, pad), tree.max_leaf)


__all__ = [
    "BRANCHING",
    "SumTree",
    "draw_leaves",
    "empty_tree",
    "grown_tree",
    "leaves_at",
    "leaves_of",
    "set_leaves",
    "tree_of_leaves",
]

"""The sum tree of proportional prioritised replay.

Contract, from Schaul et al. 2016 (eq. 1, sec. 3.3, appendix B.2.1): a draw
takes leaf i with probability leaf_i / sum of the leaves and says so; a
batch of B is stratified, one draw in each of B equal parts of the total;
an empty leaf (a row never written) is never drawn; setting leaves changes
the draws at once and the tree's largest leaf only grows; a longer ring
keeps its leaves and appends empty ones. The trees here span several
levels (BRANCHING ** 2 < 1500 leaves), so a descent crosses every level kind.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ajax.buffers.priorities import (
    BRANCHING,
    draw_leaves,
    empty_tree,
    grown_tree,
    leaves_at,
    leaves_of,
    set_leaves,
    tree_of_leaves,
)

N = 1500


def a_tree(leaves: np.ndarray):
    return tree_of_leaves(jnp.asarray(leaves, jnp.float32), jnp.asarray(1.0))


def draws(tree, n_batches: int, batch: int) -> np.ndarray:
    keys = jax.random.split(jax.random.PRNGKey(0), n_batches)
    drawn = jax.vmap(lambda k: draw_leaves(tree, k, batch)[0])(keys)
    return np.asarray(drawn).reshape(-1)


def test_draw_frequencies_follow_the_leaves() -> None:
    """A descent off by one child, or a level's sums misread, shifts the
    draws to a neighbour leaf. Each leaf's count of 400 * 256 draws is
    within 5 binomial standard deviations of n * p (stratified draws vary
    less than independent ones, so the bound is conservative)."""
    rng = np.random.default_rng(0)
    leaves = rng.uniform(0.0, 4.0, N) * (rng.uniform(size=N) < 0.7)
    n = 400 * 256
    counts = np.bincount(draws(a_tree(leaves), 400, 256), minlength=N)
    p = leaves / leaves.sum()
    assert np.all(np.abs(counts - n * p) <= 5 * np.sqrt(n * p * (1 - p)) + 1)
    assert not counts[leaves == 0].any()


def test_the_probability_returned_is_the_leafs_share() -> None:
    """The importance weights read this probability: a wrong total would
    weigh every row wrong by the same factor and pass unnoticed in a loss."""
    leaves = np.arange(N, dtype=np.float64) % 7
    tree = a_tree(leaves)
    drawn, probability = draw_leaves(tree, jax.random.PRNGKey(1), 64)
    np.testing.assert_allclose(
        probability, leaves[np.asarray(drawn)] / leaves.sum(), rtol=1e-6
    )


def test_a_batch_takes_one_draw_in_each_stratum() -> None:
    """Over N equal leaves a batch of N draws each leaf exactly once
    (stratum k is leaf k's span); independent draws would repeat about a
    third of them."""
    drawn = draws(a_tree(np.ones(N)), 1, N)
    np.testing.assert_array_equal(np.sort(drawn), np.arange(N))


def test_an_empty_leaf_is_never_reached_even_at_the_total() -> None:
    """A value rounding up to the total, or a sum short of its children's
    in float32, must not reach a row never written, whose zeros would
    teach the critics a state nothing visited: the descent takes the last
    nonempty leaf."""
    leaves = np.zeros(N)
    leaves[[3, 40, 1100]] = [1e-6, 2.5, 1e-7]
    tree = a_tree(leaves)
    total = tree.levels[-1][0]
    reached = leaves_at(tree, jnp.asarray([0.0, total, total * 1.01]))
    np.testing.assert_array_equal(reached, [3, 1100, 1100])
    assert set(draws(tree, 50, 256)) <= {3, 40, 1100}


def test_set_leaves_moves_the_draws_and_the_sums() -> None:
    """A changed leaf left out of its ancestors would keep drawing the row
    by its old priority. After setting, the top is the leaves' sum and the
    draws reach only the leaves now nonempty."""
    tree = empty_tree(N)
    tree = set_leaves(tree, jnp.asarray([5, 900, 1499]), jnp.asarray([1.0, 2.0, 3.0]))
    tree = set_leaves(tree, jnp.asarray([900]), jnp.asarray([0.0]))
    assert float(tree.levels[-1][0]) == 4.0
    assert set(draws(tree, 20, 64)) == {5, 1499}
    for below, above in zip(tree.levels[:-1], tree.levels[1:], strict=True):
        sums = below.reshape(-1, BRANCHING).sum(-1)
        np.testing.assert_array_equal(above[: sums.shape[0]], sums)


def test_the_largest_leaf_only_grows() -> None:
    """New rows take the largest priority so far (Algorithm 1, line 6):
    lowering a row's priority must not lower it, and the first is 1."""
    tree = empty_tree(N)
    assert float(tree.max_leaf) == 1.0
    tree = set_leaves(tree, jnp.asarray([1, 2]), jnp.asarray([3.0, 0.5]))
    tree = set_leaves(tree, jnp.asarray([1]), jnp.asarray([0.1]))
    assert float(tree.max_leaf) == 3.0


@pytest.mark.parametrize("held", [10, 33])
def test_a_longer_ring_keeps_its_leaves(held: int) -> None:
    """grow_replay appends leaves: the rows held keep their priorities and
    the new slots, unwritten, stay empty."""
    leaves = np.arange(1.0, held + 1)
    grown = grown_tree(a_tree(leaves), N, held)
    np.testing.assert_array_equal(leaves_of(grown, N)[:held], leaves)
    assert not np.asarray(leaves_of(grown, N)[held:]).any()
    assert float(grown.levels[-1][0]) == leaves.sum()

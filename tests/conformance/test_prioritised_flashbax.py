"""Prioritised replay against flashbax's (InstaDeep, 0.1.3 as uv.lock pins it),
a published JAX implementation of Schaul et al. 2016's proportional variant
whose sum tree adapts Dopamine's (Castro et al. 2018).

flashbax's prioritised buffer stores each item's priority to the power alpha
(set_priorities), gives a newly written item the largest value stored so far,
1 at first (max_recorded_priority), and draws an item by descending its binary
tree from a value in [0, 1) of the total (sum_tree.sample). Both replays take
the same rows (one env, so a row's slot is its flashbax item), the same
|delta| + eps at the same rows, then more rows; every row's stored value and
probability must agree to float32 rounding of a sum over 100 rows (1e-5), and
a value at the middle of each row's share of the total must reach that row in
both. The errors are below 1, so the largest stored value stays 1: flashbax
0.1.3 gives a new item that value truncated to an integer (jnp.full_like of
its integer item indices, _calculate_new_item_priorities), where Schaul et
al.'s Algorithm 1 (line 6) and Ajax give the value itself
(tests/extensions/test_prioritised_replay.py checks Ajax's). A planted fault
(alpha 1 on Ajax's side) must fail the check.
"""

from typing import Any

import flashbax as fbx
import jax
import jax.numpy as jnp
import numpy as np
from flashbax.buffers import sum_tree

from ajax.buffers.priorities import leaves_at, leaves_of
from ajax.buffers.utils import empty_ring_like, get_buffer, with_priorities
from ajax.buffers.utils import with_row_priorities as ajax_set
from ajax.extensions.prioritised import PrioritisedReplay

ROWS, FIRST, LATER, ALPHA, EPS = 100, 60, 20, 0.6, 1e-6
SCHEMA = {k: jnp.zeros(1) for k in ("obs", "action", "reward", "next_obs")}
SCHEMA |= {k: jnp.zeros(1) for k in ("terminated", "truncated")}
ERRORS = jnp.asarray(np.random.default_rng(0).uniform(0.0, 0.99, 30), jnp.float32)
UPDATED = jnp.asarray(np.random.default_rng(1).choice(FIRST, 30, replace=False))


def flashbax_values() -> tuple[np.ndarray, np.ndarray, Any]:
    buffer = fbx.make_prioritised_trajectory_buffer(
        add_batch_size=1,
        sample_batch_size=8,
        sample_sequence_length=1,
        period=1,
        min_length_time_axis=1,
        max_length_time_axis=ROWS,
        priority_exponent=ALPHA,
    )
    state = buffer.init({"x": jnp.zeros(())})
    state = buffer.add(state, {"x": jnp.ones((1, FIRST))})
    state = buffer.set_priorities(state, UPDATED, ERRORS + EPS)
    state = buffer.add(state, {"x": jnp.ones((1, LATER))})
    tree = state.sum_tree_state
    items = jnp.arange(ROWS)
    probability = sum_tree.get_probability(tree, items)
    return np.asarray(sum_tree.get_batch(tree, items)), np.asarray(probability), tree


def ajax_values(per: PrioritisedReplay) -> tuple[np.ndarray, Any]:
    buffer = get_buffer(ROWS, 8)
    state = with_priorities(empty_ring_like(buffer.init(SCHEMA), ROWS))
    row = {k: jnp.ones((1, 1)) for k in SCHEMA}
    for _ in range(FIRST):
        state = buffer.add(state, row)
    state = ajax_set(state, UPDATED, per.priority_leaves(ERRORS))
    for _ in range(LATER):
        state = buffer.add(state, row)
    return np.asarray(leaves_of(state.priorities, ROWS)), state.priorities


def disagreements(per: PrioritisedReplay) -> list[str]:
    theirs, their_p, their_tree = flashbax_values()
    ours, tree = ajax_values(per)
    found = []
    if not np.allclose(ours, theirs, rtol=1e-5, atol=0):
        found.append("stored values")
    if not np.allclose(ours / ours.sum(), their_p, rtol=1e-5, atol=0):
        found.append("probabilities")
    # The middle of each nonempty row's share, as a fraction of the total.
    share = np.cumsum(theirs, dtype=np.float64) - theirs / 2
    middles = (share / theirs.sum())[theirs > 0]
    their_rows = jax.vmap(lambda q: sum_tree.sample(their_tree, query_value=q))
    our_rows = leaves_at(tree, jnp.asarray(middles, jnp.float32) * tree.levels[-1][0])
    if not np.array_equal(our_rows, their_rows(jnp.asarray(middles, jnp.float32))):
        found.append("rows drawn")
    return found


def test_the_sampler_matches_flashbaxs() -> None:
    assert disagreements(PrioritisedReplay(alpha=ALPHA, eps=EPS)) == []


def test_a_planted_fault_fails_the_check() -> None:
    assert disagreements(PrioritisedReplay(alpha=1.0, eps=EPS))

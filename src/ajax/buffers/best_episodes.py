"""A replay of whole episodes that keeps the best ones by return.

Upside-Down RL trains on "the best Z trajectories seen so far" (Srivastava
et al., 2019, Sec. 2.2.1). The authors' LunarLander notebook keeps them in a
list sorted by return, adds each finished episode and drops the first, the
worst (HighestReplay, in its replay utilities): an episode tied with the worst
kept one is placed after it, so the older of the two is dropped. Training
draws an episode uniformly, then a step uniformly in it, and labels the step
with what followed to the episode's end (trailing_segments, sample_batch).

Here the episodes live in fixed slots, so arrays keep their shapes under jit:
capacity + n_envs slots of max_length rows. Each env writes its running
episode into a slot of its own. When episodes end, the best capacity of the
kept and the ended ones stay kept (ties: the later ended), the other slots
are freed, and each env whose episode ended takes a free slot for its next
one. Nothing is copied. max_length must cover the environment's time limit.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import struct

from ajax.types import Replaceable


@struct.dataclass
class BestEpisodes(Replaceable):
    observations: jax.Array  # (slots, max_length, observation width)
    actions: jax.Array  # (slots, max_length, action width)
    rewards: jax.Array  # (slots, max_length) the reward each step earned
    # (slots, max_length) the reward the episode had earned before the row's
    # step: the return from the step to the episode's end is the episode's
    # return minus it.
    return_before: jax.Array
    episode_return: jax.Array  # (slots,) the reward earned so far
    length: jax.Array  # (slots,) the rows written
    kept: jax.Array  # (slots,) True where the slot holds a kept episode
    # (slots,) the n-th episode to end (0 first), -1 while it runs: what
    # breaks ties in the return.
    end_order: jax.Array
    writing_slot: jax.Array  # (n_envs,) the slot each env's running episode is in
    n_ended: jax.Array  # the episodes ended so far


def init_best_episodes(
    capacity: int,
    n_envs: int,
    max_length: int,
    observation_width: int,
    action_width: int,
    action_dtype: jnp.dtype = jnp.float32,
) -> BestEpisodes:
    """An empty replay keeping up to capacity episodes of n_envs envs, each
    at most max_length steps long."""
    slots = capacity + n_envs
    return BestEpisodes(
        observations=jnp.zeros((slots, max_length, observation_width), jnp.float32),
        actions=jnp.zeros((slots, max_length, action_width), action_dtype),
        rewards=jnp.zeros((slots, max_length), jnp.float32),
        return_before=jnp.zeros((slots, max_length), jnp.float32),
        episode_return=jnp.zeros((slots,), jnp.float32),
        length=jnp.zeros((slots,), jnp.int32),
        kept=jnp.zeros((slots,), bool),
        end_order=jnp.full((slots,), -1, jnp.int32),
        writing_slot=jnp.arange(capacity, slots, dtype=jnp.int32),
        n_ended=jnp.asarray(0, jnp.int32),
    )


def add_step(
    replay: BestEpisodes,
    observations: jax.Array,
    actions: jax.Array,
    rewards: jax.Array,
    ended: jax.Array,
) -> BestEpisodes:
    """One step of every env: its observation (n_envs, width), the action
    taken there (n_envs, action width), the reward that followed (n_envs,)
    and whether the episode ended with it (n_envs,)."""
    max_length = replay.observations.shape[1]
    slot = replay.writing_slot
    row = jnp.minimum(replay.length[slot], max_length - 1)
    rewards = rewards.astype(jnp.float32)
    replay = replay.replace(
        observations=replay.observations.at[slot, row].set(
            observations.astype(replay.observations.dtype)
        ),
        actions=replay.actions.at[slot, row].set(actions.astype(replay.actions.dtype)),
        rewards=replay.rewards.at[slot, row].set(rewards),
        return_before=replay.return_before.at[slot, row].set(
            replay.episode_return[slot]
        ),
        episode_return=replay.episode_return.at[slot].add(rewards),
        length=replay.length.at[slot].add(1),
    )
    return keep_the_best(replay, ended.astype(bool))


def keep_the_best(replay: BestEpisodes, ended: jax.Array) -> BestEpisodes:
    """The episodes of the envs that ended (n_envs,) join the kept ones, the
    best capacity of them stay kept, and each env that ended starts its next
    episode in a free slot. Within a step, a later env's episode counts as
    the later ended."""
    n_envs, slots = replay.writing_slot.shape[0], replay.kept.shape[0]
    capacity = slots - n_envs
    slot = replay.writing_slot
    order = replay.n_ended + jnp.cumsum(ended) - 1
    end_order = replay.end_order.at[slot].set(
        jnp.where(ended, order, replay.end_order[slot])
    )
    ended_slot = jnp.zeros((slots,), bool).at[slot].set(ended)
    offered = replay.kept | ended_slot
    position = jnp.argsort(rank_worst_first(replay.episode_return, end_order, offered))
    kept = offered & (position >= slots - capacity)
    running = jnp.zeros((slots,), bool).at[slot].set(~ended)
    free_slots = jnp.nonzero(~kept & ~running, size=n_envs, fill_value=0)[0]
    writing_slot = jnp.where(ended, free_slots[jnp.cumsum(ended) - 1], slot)
    # The slots the ended envs move to start empty; out-of-range indices
    # (the envs still running) are dropped.
    fresh = (
        jnp.zeros((slots,), bool)
        .at[jnp.where(ended, writing_slot, slots)]
        .set(True, mode="drop")
    )
    return replay.replace(
        episode_return=jnp.where(fresh, 0.0, replay.episode_return),
        length=jnp.where(fresh, 0, replay.length),
        kept=kept,
        end_order=jnp.where(fresh, -1, end_order),
        writing_slot=writing_slot,
        n_ended=replay.n_ended + ended.sum(dtype=jnp.int32),
    )


def rank_worst_first(
    episode_return: jax.Array, end_order: jax.Array, among: jax.Array
) -> jax.Array:
    """The slots from the worst episode to the best, those not in among
    first: by return, ties by end order (the later ended counts as better)."""
    return jnp.lexsort((end_order, jnp.where(among, episode_return, -jnp.inf)))


def sample_trailing_segments(
    replay: BestEpisodes, key: jax.Array, batch_size: int
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """batch_size steps, each from a kept episode drawn uniformly, then a step
    drawn uniformly in it: the step's observation and action, the reward
    from the step to the episode's end, and the steps left including it.
    The replay must keep at least one episode."""
    episode_key, step_key = jax.random.split(key)
    slots = replay.kept.shape[0]
    kept_slots = jnp.nonzero(replay.kept, size=slots, fill_value=0)[0]
    n_kept = jnp.maximum(replay.kept.sum(), 1)
    slot = kept_slots[jax.random.randint(episode_key, (batch_size,), 0, n_kept)]
    length = replay.length[slot]
    step = jax.random.randint(step_key, (batch_size,), 0, length)
    returns_to_go = replay.episode_return[slot] - replay.return_before[slot, step]
    steps_to_go = (length - step).astype(jnp.float32)
    return (
        replay.observations[slot, step],
        replay.actions[slot, step],
        returns_to_go,
        steps_to_go,
    )


def best_episode_statistics(
    replay: BestEpisodes, k: int
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """The mean and standard deviation (population, numpy's default) of the
    best k kept episodes' returns, and their mean length; all of the kept
    ones when fewer are kept, NaN when none is."""
    worst_first = rank_worst_first(replay.episode_return, replay.end_order, replay.kept)
    best = worst_first[-min(k, replay.kept.shape[0]) :]
    valid = replay.kept[best]
    count = valid.sum()
    returns = replay.episode_return[best]
    mean = jnp.where(valid, returns, 0.0).sum() / count
    variance = jnp.where(valid, (returns - mean) ** 2, 0.0).sum() / count
    mean_length = jnp.where(valid, replay.length[best], 0).sum() / count
    return mean, jnp.sqrt(variance), mean_length

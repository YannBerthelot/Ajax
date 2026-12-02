"""The best-episodes replay's contract, from Srivastava et al. (2019) and the
authors' LunarLander notebook: it keeps the best capacity episodes seen so
far by return (Sec. 2.2.1; HighestReplay, whose sorted list drops the older
of two tied episodes); training draws a kept episode uniformly, then a step
uniformly in it, labelled with the reward from the step to the episode's end
and the steps left including it (Sec. 2.2.3; trailing_segments, sample_batch);
the exploratory commands read the best k episodes' mean and population
standard deviation of returns and their mean length (Sec. 2.2.4; np.std's
default). Every expected value below is worked out by hand.
"""

import jax
import jax.numpy as jnp
import numpy as np

from ajax.buffers.best_episodes import (
    add_step,
    best_episode_statistics,
    init_best_episodes,
    sample_trailing_segments,
)


def empty(capacity, n_envs=1, max_length=4):
    return init_best_episodes(capacity, n_envs, max_length, 1, 1)


def step(replay, tags, rewards, ended, actions=None):
    """One step of every env: observation i is tags[i], action actions[i]."""
    actions = tags if actions is None else actions
    return add_step(
        replay,
        jnp.asarray(tags, jnp.float32)[:, None],
        jnp.asarray(actions, jnp.float32)[:, None],
        jnp.asarray(rewards, jnp.float32),
        jnp.asarray(ended),
    )


def one_step_episodes(replay, tagged_returns):
    """One-env episodes of one step each, tagged by their observation."""
    for tag, reward in tagged_returns:
        replay = step(replay, [tag], [reward], [True])
    return replay


def kept_tags(replay):
    return sorted(np.asarray(replay.observations[replay.kept, 0, 0]).tolist())


def test_keeps_the_best_episodes_whatever_order_they_end_in():
    """Catches a replay keeping the latest episodes, or a worse one over a
    better one: of returns 5, 1, 4, 2, 3 in two orders, 3, 4, 5 stay."""
    for order in ([5, 1, 4, 2, 3], [1, 2, 3, 4, 5]):
        replay = one_step_episodes(empty(capacity=3), [(r, r) for r in order])
        assert kept_tags(replay) == [3, 4, 5]
        assert int(replay.n_ended) == 5


def test_an_episode_tied_with_the_worst_kept_replaces_it():
    """Catches the older of two tied episodes kept: the authors' sorted list
    places a new episode after its equals and drops the first."""
    replay = one_step_episodes(empty(capacity=2), [(10, 1.0), (20, 2.0), (30, 1.0)])
    assert kept_tags(replay) == [20, 30]


def test_episodes_ending_on_the_same_step_are_all_offered_in_env_order():
    """Catches an env's ended episode lost when another ends on the same step,
    or the env order not deciding which of two tied episodes is newer."""
    both = step(empty(capacity=2, n_envs=2), [10, 20], [1.0, 1.0], [True, True])
    assert kept_tags(both) == [10, 20]
    one = step(empty(capacity=1, n_envs=2), [10, 20], [1.0, 1.0], [True, True])
    assert kept_tags(one) == [20]


def test_a_running_episode_is_never_drawn_and_keeps_its_rows():
    """Catches a running episode sampled before it ends, or its slot handed
    to another env when that env's episode ends."""
    replay = empty(capacity=4, n_envs=2)
    for _ in range(3):  # env 0: one-step episodes; env 1: one running episode
        replay = step(replay, [1, 2], [1.0, 1.0], [True, False])
    drawn = sample_trailing_segments(replay, jax.random.PRNGKey(0), 64)[0]
    assert set(np.asarray(drawn[:, 0]).tolist()) == {1.0}
    replay = step(replay, [1, 2], [1.0, 1.0], [False, True])
    long = replay.kept & (replay.length == 4)
    assert int(long.sum()) == 1
    assert np.asarray(replay.observations[long, :, 0]).tolist() == [[2, 2, 2, 2]]


def test_a_draw_is_labelled_with_what_followed_to_the_episodes_end():
    """Catches a horizon off by one (the steps after the drawn one, T-1-t),
    a return missing the drawn step's reward, or a step's action or reward
    mismatched: rewards 1, 2, 3 give returns-to-go 6, 5, 3 and horizons
    3, 2, 1."""
    replay = empty(capacity=1)
    for t, (reward, ended) in enumerate([(1.0, False), (2.0, False), (3.0, True)]):
        replay = step(replay, [t], [reward], [ended], actions=[10 + t])
    obs, actions, returns, horizons = sample_trailing_segments(
        replay, jax.random.PRNGKey(1), 300
    )
    t = np.asarray(obs[:, 0]).astype(int)
    assert set(t.tolist()) == {0, 1, 2}
    np.testing.assert_array_equal(np.asarray(returns), np.array([6.0, 5.0, 3.0])[t])
    np.testing.assert_array_equal(np.asarray(horizons), np.array([3.0, 2.0, 1.0])[t])
    np.testing.assert_array_equal(np.asarray(actions[:, 0]), 10.0 + t)
    slot = int(np.flatnonzero(np.asarray(replay.kept))[0])
    np.testing.assert_array_equal(np.asarray(replay.rewards[slot, :3]), [1, 2, 3])


def test_draws_pick_an_episode_first_then_a_step():
    """Catches steps drawn uniformly over all kept steps, which favours long
    episodes: from episodes of 1 and 9 steps each is drawn about half the
    time (4,000 draws: standard error 0.008; 0.04 is five of them)."""
    replay = step(empty(capacity=2, max_length=9), [0], [1.0], [True])
    for t in range(9):
        replay = step(replay, [1], [0.0], [t == 8])
    obs = sample_trailing_segments(replay, jax.random.PRNGKey(2), 4000)[0]
    share_of_short = float((obs[:, 0] == 0).mean())
    assert abs(share_of_short - 0.5) < 0.04


def test_command_statistics_read_the_best_k_episodes():
    """Catches the statistics read from all kept episodes, a sample standard
    deviation, or lengths not the best episodes': kept returns 1, 3, 10
    (10 over two steps), k=2 gives mean 6.5, std 3.5, mean length 1.5."""
    replay = one_step_episodes(empty(capacity=3), [(0, 1.0), (0, 3.0)])
    replay = step(replay, [0], [4.0], [False])
    replay = step(replay, [0], [6.0], [True])
    mean, std, length = best_episode_statistics(replay, k=2)
    np.testing.assert_allclose([mean, std, length], [6.5, 3.5, 1.5], rtol=1e-6)
    all_three = best_episode_statistics(replay, k=5)
    np.testing.assert_allclose(all_three[0], 14.0 / 3.0, rtol=1e-6)

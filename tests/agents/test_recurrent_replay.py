"""A replayed window of the recurrent off-policy agents (recurrent.py): a
critic's memory reads each row's observation and the action taken before
it; the action a loss asks about is a query at the critic's head, never
fed to its carry; a row's target bootstraps on the observation it stores,
read after the row, through a time limit. The trajectory buffer samples
the windows time-major and contiguous."""

from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from ajax.agents.recurrent import (
    RecurrentCarries,
    actor_dist,
    previous_actions,
    q_values,
    row_positions_with_final_observations,
    sample_and_burnin_sequences,
)
from ajax.buffers.utils import get_buffer, get_sequence_batch_from_buffer
from ajax.environments.interaction import get_pi_sequence
from ajax.networks.memory import MEMORY_KINDS, MemoryConfig, zeros_carry_like
from ajax.networks.networks import (
    Actor,
    MultiCritic,
    Squashed,
    action_value_input,
    init_network_state,
    predict_value_sequence,
)

S, B, OBS, ACT = 4, 3, 2, 1
_KEYS = jax.random.split(jax.random.PRNGKey(0), 5)
OBS_SEQ, AFTER = jax.random.normal(_KEYS[0], (2, S, B, OBS))
TAKEN = jax.random.uniform(_KEYS[2], (S, B, ACT), minval=-1.0, maxval=1.0)
QUERIES = jax.random.uniform(_KEYS[3], (S, B, ACT), minval=-1.0, maxval=1.0)
# Env 0's time limit ends an episode at row 1, env 1's termination one at
# row 2, env 2's time limits episodes at rows 0 and 2; the next rows start
# episodes. A row's next observation is the next row's, except a time
# limit's final one (interaction.bootstrap_obs).
CUT = jnp.zeros((S, B), bool).at[1, 0].set(True).at[0, 2].set(True).at[2, 2].set(True)
NEXT_OBS = jnp.where(CUT[..., None], AFTER, jnp.concatenate([OBS_SEQ[1:], AFTER[-1:]]))
TERMINATED = jnp.zeros((S, B), bool).at[2, 1].set(True)
RESETS = jnp.concatenate([jnp.zeros((1, B), bool), CUT[:-1] | TERMINATED[:-1]])


def _memory(kind: str) -> MemoryConfig:
    return MemoryConfig(kind, hidden_size=8, window=4)


def _critic(kind: str, n_quantiles: int = 1, observed: bool = False) -> Any:
    """observed: the observation carries the previous action in its last
    column (PreviousAction, as every run with memory observes it), else the
    replay appends it; the input is as wide either way."""
    critic = MultiCritic(
        input_architecture=("16", "relu"),
        num=2,
        memory=_memory(kind),
        query_dim=ACT,
        n_quantiles=n_quantiles,
    )
    x = jnp.zeros((1, OBS + 2 * ACT))
    state = init_network_state(
        x, critic, _KEYS[4], optax.sgd(0.1), memory=_memory(kind)
    )
    if not observed:
        return state
    columns = ((OBS, OBS + ACT),)
    return state.replace(
        previous_action_in_observation=True, previous_step_columns=columns
    )


def _observed(obs: jax.Array, before: jax.Array) -> jax.Array:
    return jnp.concatenate([obs, before], axis=-1)


def _actor(kind: str) -> Any:
    actor = Squashed(
        Actor(
            input_architecture=("16", "relu"),
            action_dim=ACT,
            continuous=True,
            memory=_memory(kind),
        )
    )
    x = jnp.zeros((1, OBS))
    return init_network_state(
        x, actor, _KEYS[4], optax.sgd(0.1), n_envs=B, memory=_memory(kind)
    )


def _carries(critic: Any, actor: Any = None, taken: jax.Array = TAKEN) -> Any:
    """A window whose rows took ``taken``, started from fresh carries; its
    observations carry the previous action where the critic reads it there."""
    hidden = zeros_carry_like(critic.hidden_state, B, batch_axis=1)
    actor_hidden = None if actor is None else zeros_carry_like(actor.hidden_state, B)
    positions = row_positions_with_final_observations(CUT)
    before = previous_actions(taken, RESETS)
    observed = critic.previous_action_in_observation
    return RecurrentCarries(
        resets=RESETS,
        next_resets=TERMINATED,
        actor_hidden=actor_hidden,
        critic_hidden=hidden,
        target_critic_hidden=hidden,
        obs=_observed(OBS_SEQ, before) if observed else OBS_SEQ,
        actions=taken,
        prev_actions=None if observed else before,
        row_positions_with_final_observations=positions,
    )


@pytest.mark.parametrize("observed", [False, True], ids=["appended", "observed"])
@pytest.mark.parametrize("bootstrap", [False, True])
@pytest.mark.parametrize("kind", MEMORY_KINDS)
def test_a_queried_action_moves_its_own_rows_value_only(
    kind: str, bootstrap: bool, observed: bool
) -> None:
    """Whether the replay appends the previous action or the observation
    carries it: a next observation carries the row's own taken action, zero
    after a termination."""
    state = _critic(kind, observed=observed)
    carries, obs = _carries(state), NEXT_OBS if bootstrap else OBS_SEQ
    if observed:
        taken_before = jnp.where(TERMINATED[..., None], 0.0, TAKEN)
        obs = _observed(obs, taken_before if bootstrap else carries.obs[..., OBS:])

    def q(queries: jax.Array) -> jax.Array:
        return q_values(state, state.params, obs, queries, carries, bootstrap=bootstrap)

    values, moved = q(QUERIES), q(QUERIES.at[1].add(0.5))
    rows = np.arange(S) != 1
    np.testing.assert_array_equal(values[:, rows], moved[:, rows])
    assert not np.allclose(values[:, 1], moved[:, 1])


@pytest.mark.parametrize("bootstrap", [False, True])
@pytest.mark.parametrize("kind", MEMORY_KINDS)
def test_a_quantile_critics_atoms_average_to_its_values_along_a_window(
    kind: str, bootstrap: bool
) -> None:
    """A distributional critic (TQC's) answers every replayed query, a row's
    or its bootstrap's, with its quantiles, whose mean is the value the
    scalar query reads."""
    state = _critic(kind, n_quantiles=3)
    carries, obs = _carries(state), NEXT_OBS if bootstrap else OBS_SEQ
    args = (state, state.params, obs, QUERIES, carries)
    values = q_values(*args, bootstrap=bootstrap)
    atoms = q_values(*args, bootstrap=bootstrap, quantiles=True)
    assert atoms.shape == values.shape[:-1] + (3,)
    np.testing.assert_allclose(values, atoms.mean(-1, keepdims=True), atol=1e-6)


@pytest.mark.parametrize("kind", MEMORY_KINDS)
def test_the_memory_reads_the_action_taken_before_each_row(kind: str) -> None:
    """Row 1's taken action reaches the later rows of its episode (envs 1
    and 2), not row 1 itself nor env 0's next episode (row 2 on)."""
    state = _critic(kind)
    taken = q_values(state, state.params, OBS_SEQ, QUERIES, _carries(state))
    changed = _carries(state, taken=TAKEN.at[1].add(0.5))
    moved = q_values(state, state.params, OBS_SEQ, QUERIES, changed)
    np.testing.assert_array_equal(taken[:, :2], moved[:, :2])
    np.testing.assert_array_equal(taken[:, 2:, 0], moved[:, 2:, 0])
    assert not np.allclose(taken[:, 2:, 1:], moved[:, 2:, 1:])


def _after(rows: jax.Array, t: int, boot: jax.Array) -> tuple:
    """Rows 0..t, then row t's bootstrap step: the reference history."""
    xs = jnp.concatenate([rows[: t + 1], boot[None]])
    return xs, jnp.concatenate([RESETS[: t + 1], TERMINATED[t][None]])


@pytest.mark.parametrize("kind", MEMORY_KINDS)
def test_a_bootstrap_reads_each_rows_next_observation_after_the_row(
    kind: str,
) -> None:
    """The target critic and the actor answer row t's next observation from
    the history up to row t, through env 0's time limit and env 2's two;
    after env 1's termination at row 2, from a fresh start."""
    critic, actor = _critic(kind), _actor(kind)
    carries = _carries(critic, actor)
    values = q_values(
        critic, critic.target_params, NEXT_OBS, QUERIES, carries, bootstrap=True
    )
    pi = actor_dist(actor, actor.params, NEXT_OBS, carries, bootstrap=True)
    rows = action_value_input(OBS_SEQ, QUERIES, carries.prev_actions)
    taken = jnp.where(TERMINATED[..., None], 0.0, TAKEN)
    for t in range(S):
        boot = action_value_input(NEXT_OBS[t], QUERIES[t], taken[t])
        xs, resets = _after(rows, t, boot)
        want = predict_value_sequence(
            critic, critic.target_params, xs, resets, carries.target_critic_hidden
        )[0][:, -1]
        np.testing.assert_allclose(values[:, t], want, atol=1e-5)
        obs, resets = _after(OBS_SEQ, t, NEXT_OBS[t])
        mean = get_pi_sequence(actor, actor.params, obs, resets, carries.actor_hidden)
        np.testing.assert_allclose(pi.mean()[t], mean[0].mean()[-1], atol=1e-5)


def test_a_replayed_window_bootstraps_a_time_limit_on_its_final_observation() -> None:
    """Rows store the observation their target bootstraps on; the window
    reads it, flags a bootstrap reset after terminations only, and places
    each time limit's final observation after its row."""
    burn_in, length = 1, 3
    buffer = get_buffer(64, 16, sequence_length=burn_in + length + 1)
    # Each end's row: (terminated, truncated).
    ends = {3: (0.0, 1.0), 7: (1.0, 0.0), 11: (1.0, 1.0)}

    def row(t: int) -> dict:
        terminated, truncated = ends.get(t, (0.0, 0.0))
        return {
            "obs": jnp.full((1, OBS), float(t)),
            "action": jnp.full((1, ACT), 0.1 * t),
            "reward": jnp.zeros((1, 1)),
            "terminated": jnp.full((1, 1), terminated),
            "truncated": jnp.full((1, 1), truncated),
            # The final observation where the time limit alone fired.
            "next_obs": jnp.full((1, OBS), 100.0 + t if t == 3 else t + 1.0),
        }

    buffer_state = buffer.init(jax.tree.map(lambda x: x[0], row(0)))
    for t in range(16):
        buffer_state = buffer.add(buffer_state, row(t))
    agent_state: Any = SimpleNamespace(
        # No env state: an env without a reward normaliser, outside a sweep.
        collector_state=SimpleNamespace(
            buffer_state=buffer_state, env_state=None, swept_reward_normalization=None
        ),
        actor_state=_actor("gru"),
        critic_state=_critic("gru"),
    )
    batch, carries = sample_and_burnin_sequences(
        agent_state, buffer, jax.random.PRNGKey(1), burn_in
    )
    row_t = batch.obs[..., 0]
    np.testing.assert_array_equal(
        batch.next_obs[..., 0], jnp.where(row_t == 3, 103, row_t + 1)
    )
    np.testing.assert_array_equal(
        carries.next_resets, jnp.isin(row_t, jnp.array([7, 11]))
    )
    np.testing.assert_array_equal(
        carries.resets, jnp.isin(row_t, jnp.array([4, 8, 12]))
    )
    after_limit = jnp.cumsum(row_t == 3, 0) - (row_t == 3)
    np.testing.assert_array_equal(
        carries.row_positions_with_final_observations,
        jnp.arange(length)[:, None] + after_limit,
    )


def test_sequence_buffer_shapes():
    """get_buffer(sequence_length=L) samples time-major (L, B, ...) batches
    from single-step (n_envs, ...) adds."""
    n_envs, seq_len, batch_size, obs_dim = 2, 5, 3, 4
    buffer = get_buffer(
        buffer_size=1000,
        batch_size=batch_size,
        n_envs=n_envs,
        sequence_length=seq_len,
    )
    transition = {
        "obs": jnp.zeros((n_envs, obs_dim)),
        "reward": jnp.zeros((n_envs, 1)),
    }
    state = buffer.init({k: v[0] for k, v in transition.items()})
    for t in range(20):
        state = buffer.add(
            state,
            {
                "obs": jnp.full((n_envs, obs_dim), float(t)),
                "reward": jnp.full((n_envs, 1), float(t)),
            },
        )
    batch = get_sequence_batch_from_buffer(buffer, state, jax.random.PRNGKey(0))
    assert batch["obs"].shape == (seq_len, batch_size, obs_dim)
    assert batch["reward"].shape == (seq_len, batch_size, 1)
    # sequences must be temporally contiguous: consecutive steps differ by 1
    diffs = jnp.diff(batch["reward"][:, :, 0], axis=0)
    assert jnp.all(diffs == 1.0)

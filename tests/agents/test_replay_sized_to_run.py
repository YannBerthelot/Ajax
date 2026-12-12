"""A flat replay sized to its run (ReplayAgent.replay_length, ajax.buffers.ring).

Contract (the owner's plan of 2026-10-27, section 4, buffer_size's
docstring and ajax.buffers.ring): a run's replay holds, per env, the rows
the run writes up to its horizon (train's total_timesteps) plus one, at
most buffer_size // n_envs and at least the rows it holds before it can
sample, so it never reports full before buffer_size // n_envs rows per env.
A run in calls told its horizon allocates its ring in its first call and
keeps it, so its calls run the same programs. The sizing changes no number:
the rows written, and every other leaf, equal those of the same run on a
replay of another length. A state from a run given a nearer horizon grows
to the uninterrupted run's ring, so two calls give that run's state, and
the resume frees the shorter ring it replaces. The rows written before
training (ExpertPrefill, PriorData, an offline dataset) count. A 0-step
skeleton keeps the smallest ring and restores a longer one.

Equality is exact: the runs take the same steps on the same rows, the
ring's length moving only where the unwritten rows sit.
"""

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ajax import DQN, SAC, TD3
from ajax.checkpoint import load_checkpoint, restore_into, save_checkpoint
from ajax.extensions.pretrain import ExpertPrefill, PriorData
from ajax.networks.memory import MemoryConfig
from tests.agents.test_offline import ROWS, episodes

N_ENVS, TICKS, HUGE = 2, 32, 10**6
NET = ("16", "relu")
AGENTS: dict[str, tuple[Any, dict[str, Any]]] = {
    "SAC": (SAC, {"env_id": "Pendulum-v1", "actor_architecture": NET}),
    "DQN": (DQN, {"env_id": "CartPole-v1", "architecture": NET}),
    "TD3-gru": (
        TD3,
        {
            "env_id": "Pendulum-v1",
            "actor_architecture": NET,
            "memory": MemoryConfig(kind="gru", hidden_size=8),
            "burn_in": 2,
            "sequence_length": 4,
            "learning_starts": 16,  # 8 steps an env: more than a window of 7
        },
    ),
}


def build(name: str, buffer_size: int, **options: Any) -> Any:
    cls, kwargs = AGENTS[name]
    base = {"n_envs": N_ENVS, "learning_starts": 8, "batch_size": 8}
    return cls(**{**base, **kwargs, "buffer_size": buffer_size, **options})


def train(agent: Any, ticks: int, **options: Any) -> Any:
    """One seed's state after ticks ticks, on the host: a state passed as
    initial_state may be donated."""
    options.setdefault("logging_config", None)
    state, _ = agent.train(
        seed=[0], n_timesteps=N_ENVS * ticks, num_episode_test=1, **options
    )
    return jax.device_get(state)


def ring(state: Any) -> int:
    return np.shape(state.collector_state.buffer_state.experience["reward"])[2]


def written(state: Any) -> int:
    return int(state.collector_state.buffer_state.current_index[0])


def leaves(state: Any, replay: bool = True) -> dict[str, np.ndarray]:
    """Every leaf of state (the replay's too, unless replay is False), PRNG
    keys as their data."""
    out = {}
    for path, leaf in jax.tree_util.tree_flatten_with_path(state)[0]:
        name = jax.tree_util.keystr(path)
        if not replay and ".buffer_state." in name:
            continue
        if jnp.issubdtype(np.asarray(leaf).dtype, jax.dtypes.prng_key):
            leaf = jax.random.key_data(leaf)
        out[name] = np.asarray(leaf)
    return out


def rows_written(state: Any) -> dict[str, np.ndarray]:
    """Seed 0's replay fields, its written rows alone, oldest first: those
    before current_index, or a full ring's from current_index round."""
    replay = state.collector_state.buffer_state
    index, full = int(replay.current_index[0]), bool(replay.is_full[0])
    if full:
        return {
            field: np.roll(values[0], -index, axis=1)
            for field, values in replay.experience.items()
        }
    return {field: values[0][:, :index] for field, values in replay.experience.items()}


def assert_equal(got: dict, want: dict) -> None:
    assert got.keys() == want.keys()
    for key, values in want.items():
        np.testing.assert_array_equal(got[key], values, err_msg=key)


@pytest.fixture(scope="module")
def sac() -> dict[str, Any]:
    """SAC over 2 * TICKS ticks in one call and in two told that horizon;
    the first call again on a replay its capacity bounds to TICKS rows per
    env; and a first call of TICKS given no further horizon (near), then
    resumed to 2 * TICKS."""
    agent = build("SAC", HUGE)
    total = {"total_timesteps": 2 * N_ENVS * TICKS}
    half, near = train(agent, TICKS, **total), train(agent, TICKS)
    return {
        "agent": agent,
        "whole": train(agent, 2 * TICKS),
        "half": half,
        "resumed": train(agent, TICKS, initial_state=half, **total),
        "bound": train(build("SAC", N_ENVS * TICKS), TICKS, **total),
        "near": near,
        "near_resumed": train(agent, TICKS, initial_state=near, **total),
    }


@pytest.mark.parametrize("name", ["SAC", "DQN", "TD3-gru"])
def test_a_run_writes_and_reads_the_rows_of_a_replay_of_another_length(
    name: str, sac: dict
) -> None:
    """A run on its sized ring, its horizon's rows plus one per env (SAC's
    run is told 2 * TICKS, the others' end with their call), and on the
    ring its capacity bounds to TICKS, which the run fills."""
    if name == "SAC":
        sized, bound, rows = sac["half"], sac["bound"], 2 * TICKS + 1
    else:
        sized = train(build(name, HUGE), TICKS)
        bound = train(build(name, N_ENVS * TICKS), TICKS)
        rows = TICKS + 1
    assert (ring(sized), ring(bound)) == (rows, TICKS)
    assert_equal(rows_written(sized), rows_written(bound))
    assert_equal(leaves(sized, replay=False), leaves(bound, replay=False))


def test_a_resume_frees_the_replay_it_grows() -> None:
    """Catches a resumed run that keeps the shorter replay of the state it is
    given alive beside the grown one for the whole call: late in a run
    resumed chunk by chunk, as the benchmark suite runs, the replay would
    take twice its memory. A resume donates the state it is given, so the
    replay it replaces is freed as it starts."""
    agent = build("SAC", HUGE)
    options = {
        "seed": [0],
        "num_episode_test": 1,
        "n_timesteps": N_ENVS * TICKS,
        "logging_config": None,
    }
    # No horizon past each call: the resume grows the first call's ring.
    given, _ = agent.train(**options)
    shorter = given.collector_state.buffer_state.experience
    state, _ = agent.train(**options, initial_state=given)
    assert ring(state) == 2 * TICKS + 1
    assert [field for field, values in shorter.items() if not values.is_deleted()] == []


def test_a_run_told_its_horizon_keeps_one_ring_and_its_calls_one_shape(
    sac: dict,
) -> None:
    """Catches a ring sized to each call again: every resumed call of a run
    in calls would then grow the ring, and a state of new shapes is a new
    program to compile (EVarEst's calls of 1e4 steps compiled theirs anew,
    about 45 s each on bob's L40S, 2026-12-12)."""
    assert ring(sac["half"]) == ring(sac["resumed"]) == 2 * TICKS + 1

    def shapes(state: Any) -> Any:
        return jax.tree.map(lambda x: (np.shape(x), np.asarray(x).dtype), state)

    assert shapes(sac["half"]) == shapes(sac["resumed"])


def test_a_resumed_call_sizes_the_ring_for_the_run_not_the_call(sac: dict) -> None:
    """A state from a run given a nearer horizon, resumed by a call shorter
    than the rest of the run, grows to the whole run's ring at once, which
    its later calls keep. Catches a resume sizing the ring for its call: it
    would grow again at every call."""
    total = {"total_timesteps": 2 * N_ENVS * TICKS}
    resumed = train(sac["agent"], TICKS // 2, initial_state=sac["near"], **total)
    assert ring(resumed) == 2 * TICKS + 1


def test_a_resumed_run_grows_its_ring_into_the_uninterrupted_runs(sac: dict) -> None:
    assert ring(sac["near"]) == TICKS + 1
    assert ring(sac["near_resumed"]) == ring(sac["whole"]) == 2 * TICKS + 1
    got, want = leaves(sac["near_resumed"]), leaves(sac["whole"])
    assert got.keys() == want.keys()
    for key, values in want.items():
        if key.startswith(".critic_state."):
            # A resumed call runs another program, whose float32 sums XLA may
            # order otherwise (on main too): the critic drifts by under 1e-6
            # here, far less than a batch of other rows would move it.
            np.testing.assert_allclose(got[key], values, atol=1e-5, err_msg=key)
        else:  # the replay, ring included, the actor and the counters
            np.testing.assert_array_equal(got[key], values, err_msg=key)


def test_a_ring_is_full_only_at_its_capacity() -> None:
    agent = build("SAC", N_ENVS * 20, batch_size=16)  # 20 rows an env, 9 to sample
    capacity, smallest = 20, 9
    for rows in range(3 * capacity):
        length = agent.replay_length(rows)
        assert smallest <= length <= capacity
        # A ring of length rows per env reports full once it holds length.
        assert rows < length or length == capacity


def pendulum_expert(obs: jax.Array) -> jax.Array:
    return jnp.zeros((*obs.shape[:-1], 1))


def test_the_rows_written_before_training_count_in_the_ring() -> None:
    ticks, prefill, per_env = 8, 6, ROWS // N_ENVS
    data = episodes(3, discrete=False)  # Pendulum's observations
    expert = {"expert_policy": pendulum_expert}
    agent = build("SAC", HUGE, extensions=(ExpertPrefill(n_steps=prefill),), **expert)
    state = train(agent, ticks)
    assert (ring(state), written(state)) == (prefill + ticks + 1, prefill + ticks)
    state = train(build("SAC", HUGE, extensions=(PriorData(data),)), ticks)
    assert (ring(state), written(state)) == (per_env + ticks + 1, per_env + ticks)
    agent = build("SAC", HUGE)
    offline, _ = agent.train_offline(data, n_updates=4, seed=[0], num_episode_test=1)
    assert (ring(offline), written(offline)) == (per_env + 1, per_env)
    online = train(agent, ticks, initial_state=jax.device_get(offline))
    assert (ring(online), written(online)) == (per_env + ticks + 1, per_env + ticks)


def test_a_wrapped_ring_refuses_a_larger_buffer_size() -> None:
    """A ring that has overwritten rows cannot hold what the uninterrupted
    run of a larger buffer_size would: the resumed run refuses, naming
    buffer_size, rather than keep the smaller ring (owner, 2026-10-28)."""
    wrapped = train(build("SAC", N_ENVS * 8), 12)  # 8 rows an env, 12 written
    with pytest.raises(ValueError, match="buffer_size"):
        train(build("SAC", HUGE), 4, initial_state=wrapped)


def test_a_skeleton_restores_and_resumes_a_longer_ring(sac: dict, tmp_path) -> None:
    agent, half = sac["agent"], sac["half"]
    path = str(tmp_path / "half.pkl")
    save_checkpoint(half, path)
    skeleton, _ = agent.train(seed=[0], n_timesteps=0, logging_config=None)
    assert ring(skeleton) == 8 // N_ENVS + 1 < ring(half)  # the rows to sample
    assert_equal(leaves(restore_into(skeleton, path)), leaves(half))
    loaded = load_checkpoint(agent, path)
    assert_equal(leaves(loaded), leaves(half))
    total = {"total_timesteps": 2 * N_ENVS * TICKS}
    resumed = train(agent, TICKS, initial_state=loaded, **total)
    assert_equal(leaves(resumed), leaves(sac["resumed"]))

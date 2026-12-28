"""The DreamerV3 agent end to end (milestone M7; DESIGN 6, 5.5, 5.7).

Tiny configurations, trained once per module: gymnax CartPole-v1 (discrete,
terminating episodes) with extensions and logging, Pendulum-v1 (continuous,
torque bounds ``[-2, 2]``) and mujoco_playground CartpoleBalance (action
repeat 2, short episodes). Checked on the same runs: finite outputs and
per-seed shapes, the optimizer step counters against the schedule, the
replay contents, the logging cadence and metrics, resume, extensions; and,
through spies on the CartPole run (``jax.debug.callback`` records of every
training step, batch draw and write-back), what each update trains on: rows
already written, fresh noise, the online items of 2411f7d's loop, and its
posterior written back.
"""

from __future__ import annotations

import dataclasses
import importlib
import inspect
from types import SimpleNamespace
from typing import Any

import gymnax
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import struct

from ajax import DreamerV3
from ajax.agents import loop
from ajax.agents.DreamerV3.replay import ReplayState, StreamReplay, is_on_host
from ajax.agents.DreamerV3.state import MODEL_SIZES, WIDTHS
from ajax.checkpoint import restore_into, save_checkpoint
from ajax.extensions.observe import PIDTermsInput, TrainingProgressInput
from ajax.logging.wandb_logging import LoggingConfig
from tests.agents.extension_stubs import METRIC, CounterExt, MetricExt, TargetTweak

from .reference_loop import reference_train_loop

#: A tiny model (d = 16) and batch (4 windows of 8 + 1 rows), imagination 3
#: steps, warmup 10 updates: a few ms per update on CPU.
TINY: dict[str, Any] = {
    "model_size": "1m",
    "units": 16,
    "hidden": 16,
    "deter": 32,
    "classes": 4,
    "stoch": 4,
    "blocks": 4,
    "imag_horizon": 3,
    "batch_size": 4,
    "batch_length": 8,
    "warmup": 10,
}
#: The agent's module, whose names the spies replace (the package exports
#: the class under the same name).
AGENT_MODULE = importlib.import_module("ajax.agents.DreamerV3.DreamerV3")
#: The module of its evaluation and env measurement.
WIRING_MODULE = importlib.import_module("ajax.agents.DreamerV3.wiring")
SEEDS = [0, 1]
N_ENVS = 4
ROWS = 480  # 120 ticks
#: A 100-row ring per env: it wraps within the 120-tick run, and a first
#: half of 60 ticks sizes its ring by its own length (60 rows), which the
#: resumed second half must grow.
CAPACITY = N_ENVS * 100
TRAIN_RATIO = 8  # an update every 4 transitions with 4 x 8 batches: 1 a tick
LOG_EVERY = N_ENVS * 30  # rows


def cartpole_agent(**kwargs) -> DreamerV3:
    return DreamerV3(
        "CartPole-v1",
        n_envs=N_ENVS,
        train_ratio=TRAIN_RATIO,
        replay_capacity=CAPACITY,
        **TINY,
        **kwargs,
    )


def _recorder(records: list) -> Any:
    """A host callback appending its arguments, as NumPy arrays, to ``records``."""

    def append(*args):
        records.append(tuple(np.asarray(a) for a in args))

    return append


@pytest.fixture(scope="module")
def cartpole():
    """CartPole with a counter and a metric extension, logging every 30 ticks.

    The logging worker is not started and the log callback records what it
    is sent, so the run is hermetic. Spies record, per update and per seed
    (the seed ``vmap`` unrolls a callback over the seeds, in no guaranteed
    order within an update): the trained observations and every noise draw
    (``train_step``), the rows and the drawn windows (``sample``) and
    the written-back windows and latents (``write_back``). They call the
    originals, so the run is the unspied one.
    """
    agent = cartpole_agent(extensions=[CounterExt(), MetricExt()])
    logged: list = []
    spied = SimpleNamespace(batches=[], samples=[], writes=[])
    train_step = AGENT_MODULE.train_step
    sample, write_back = StreamReplay.sample, StreamReplay.write_back

    def record(metrics, index, run_ids):
        logged.append((int(index), {k: np.asarray(v) for k, v in metrics.items()}))

    def train_step_spy(state, batch, noise, *, config):
        jax.debug.callback(_recorder(spied.batches), batch.obs, *noise)
        return train_step(state, batch, noise, config=config)

    def sample_spy(self, state, rows, key):
        state, index = sample(self, state, rows, key)
        jax.debug.callback(
            _recorder(spied.samples), rows, index.env, index.start, index.online
        )
        return state, index

    def write_back_spy(self, state, index, entries):
        jax.debug.callback(
            _recorder(spied.writes), index.env, index.start, entries.deter
        )
        return write_back(self, state, index, entries)

    config = LoggingConfig(log_frequency=LOG_EVERY, backends=())
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(loop, "vmap_log", record)
        patch.setattr(AGENT_MODULE, "train_step", train_step_spy)
        patch.setattr(StreamReplay, "sample", sample_spy)
        patch.setattr(StreamReplay, "write_back", write_back_spy)
        state, metrics = agent.train(
            seed=SEEDS, n_timesteps=ROWS, num_episode_test=3, logging_config=config
        )
        jax.effects_barrier()
    return SimpleNamespace(
        agent=agent, state=state, metrics=metrics, logged=logged, spied=spied
    )


def test_cartpole_trains_with_finite_outputs_and_per_seed_shapes(cartpole):
    state, agent = cartpole.state, cartpole.agent
    c = agent.model_config
    assert state.world_model_state.params["rssm"]["dynhid0"]["kernel"].shape[0] == 2
    for leaf in jax.tree.leaves(
        (state.world_model_state.params, state.actor_state.params, state.critic_state)
    ):
        assert leaf.shape[0] == len(SEEDS)
        if jnp.issubdtype(leaf.dtype, jnp.floating):
            assert bool(jnp.all(jnp.isfinite(leaf)))
    replay = state.replay_state
    assert agent.replay_rows_per_env == 100
    assert replay.obs.shape == (2, N_ENVS, 100, 4)
    assert replay.action.shape == (2, N_ENVS, 100)  # discrete: int32 indices
    assert replay.deter.shape == (2, N_ENVS, 100, c.deter)
    assert replay.stoch.shape == (2, N_ENVS, 100, c.stoch)
    assert replay.stoch.dtype == jnp.uint8
    assert state.collector_state.policy_carry.stoch.shape == (
        2,
        N_ENVS,
        c.stoch,
        c.classes,
    )
    np.testing.assert_array_equal(state.collector_state.rows, [ROWS, ROWS])
    np.testing.assert_array_equal(state.collector_state.timestep, [ROWS, ROWS])
    # Terminating episodes: CartPole's random-ish policy falls within ~20 steps.
    assert np.all(np.isfinite(state.collector_state.episodic_mean_return))
    assert bool(replay.is_terminal.any()) and bool(replay.is_first.any())


def test_every_optimizer_steps_once_per_scheduled_update(cartpole):
    state, agent = cartpole.state, cartpole.agent
    expected = agent.schedule.total_updates(ROWS // N_ENVS)
    assert expected > 100
    for steps in (
        state.n_updates,
        state.world_model_state.step,
        state.actor_state.step,
        state.critic_state.step,
    ):
        np.testing.assert_array_equal(steps, [expected, expected])
    # The slow critic left the critic after its first (hard-copy) update.
    assert not np.allclose(
        jax.tree.leaves(state.critic_state.params)[0],
        jax.tree.leaves(state.critic_state.target_params)[0],
    )


def test_the_replay_holds_the_last_rows_and_their_latents(cartpole):
    """The ring holds rows 20..119 of every env; their stored ``deter`` were
    refreshed by the write-back or set by the policy (never all zero), and
    the online queue consumed every pushed window (an update a tick, 4 windows, pops
    faster than 4 envs push one window per 9 rows)."""
    replay = cartpole.state.replay_state
    assert bool(jnp.all(jnp.abs(replay.deter).sum(-1) > 0))
    pushed = N_ENVS * ((ROWS // N_ENVS - 1) // 9)
    np.testing.assert_array_equal(replay.popped, [pushed, pushed])


def test_logs_at_the_cadence_with_house_and_train_metrics(cartpole):
    logged, metrics = cartpole.logged, cartpole.metrics
    every = LOG_EVERY // N_ENVS
    ticks = [t for t in range(ROWS // N_ENVS) if (t + 1) % every == 0]
    timesteps = sorted({int(m["timestep"]) for _, m in logged})
    assert timesteps == [(t + 1) * N_ENVS for t in ticks]
    assert sorted({index for index, _ in logged}) == [0, 1]
    last = logged[-1][1]
    for key in (
        "timestep",
        "env_frames",
        "Train/n_updates",
        "Train/episodic mean reward",
        "Eval/episodic mean reward",
        "Eval/mean episodic length",
        "Train/opt_loss",
        "Train/rec_loss",
        "Train/actor_loss",
        METRIC,
    ):
        assert key in last, key
    assert int(last["env_frames"]) == int(last["timestep"])  # action_repeat 1
    # The returned evaluations: what was logged, one row per log in order.
    np.testing.assert_array_equal(
        metrics["timestep"], [[(t + 1) * N_ENVS for t in ticks]] * 2
    )
    assert np.all(np.isfinite(np.asarray(metrics["Eval/episodic mean reward"])))
    np.testing.assert_array_equal(np.asarray(metrics[METRIC]), 1.0)
    # Episodes last at least one step and at most CartPole's 500.
    length = np.asarray(metrics["Eval/mean episodic length"])
    assert np.all((length >= 1) & (length <= 500))
    expected = [cartpole.agent.schedule.total_updates(t + 1) for t in ticks]
    np.testing.assert_array_equal(metrics["Train/n_updates"], [expected, expected])
    # Train metrics are means over the updates since the previous log (every
    # logged window has updates), and the accumulator restarts at each log:
    # the run ends on a logging tick, so it holds nothing.
    assert np.all(np.isfinite(np.asarray(metrics["Train/opt_loss"])))
    np.testing.assert_array_equal(cartpole.state.train_metrics.count, [0, 0])


def test_the_evaluation_draws_from_the_key_it_is_handed(cartpole, monkeypatch):
    """The episodes draw from the key the shared path hands the evaluation,
    fresh at each one (``ajax.log.evaluation_keys``), not from a key of
    their own; the agent state goes with it, for the features' progress."""
    keys: list = []
    states: list = []

    def spy(env_args, policy, init_carry, num_episodes, key, agent_state):
        keys.append(np.asarray(key))
        states.append(agent_state)
        return jnp.zeros(()), jnp.zeros(())

    monkeypatch.setattr(WIRING_MODULE, "evaluate_policy", spy)
    agent, key = cartpole.agent, jax.random.PRNGKey(3)
    _, context = agent.make_context(ROWS)
    state = jax.tree.map(lambda x: x[0], cartpole.state)
    agent.evaluation_metrics(state, key, context=context, num_episode_test=1)
    np.testing.assert_array_equal(keys, [key])
    assert len(states) == 1 and states[0] is state


def _per_update(records: list, n_updates: int) -> list:
    """Records of both seeds, grouped by update (two per update)."""
    assert len(records) == len(SEEDS) * n_updates
    return [records[i : i + 2] for i in range(0, len(records), 2)]


def test_updates_train_on_written_rows_with_fresh_noise(cartpole):
    """Every update samples after its tick's rows were added (deviation D3):
    no trained row is an unwritten ring slot (CartPole observations are
    never exactly zero; an empty slot is); and each draws fresh noise, for
    the posterior, the imagined priors and the actions alike."""
    total = cartpole.agent.schedule.total_updates(ROWS // N_ENVS)
    batches = _per_update(cartpole.spied.batches, total)
    for pair in batches:
        for obs, *_ in pair:
            assert np.all(np.any(obs != 0, -1)), "an update read an unwritten row"
    for draw in range(len(batches[0][0]) - 1):
        noise = {rec[1 + draw].tobytes() for pair in batches for rec in pair}
        assert len(noise) == len(SEEDS) * total, draw


def test_online_items_follow_the_reference_loop(cartpole):
    """Per update: the rows in the replay (every row of the update's tick)
    and the online items popped, against the Python port of 2411f7d's loop
    (``train.py`` + ``Replay.add`` / ``_sample`` + ``when.Ratio``) with each
    tick's updates after its adds; the uniform rows are the rest."""
    ticks = ROWS // N_ENVS
    counts, reference = reference_train_loop(
        N_ENVS, 4, 8, TRAIN_RATIO, ticks, updates_after_tick=True
    )
    samples = _per_update(cartpole.spied.samples, len(reference))
    tick_of_update = np.repeat(np.arange(ticks), counts)
    for update, (pair, expected) in enumerate(zip(samples, reference, strict=False)):
        for rows, env, start, online in pair:
            assert int(rows) == tick_of_update[update] + 1
            np.testing.assert_array_equal(online, [k is not None for k in expected])
            popped = list(
                zip(env[online].tolist(), start[online].tolist(), strict=False)
            )
            assert popped == [k for k in expected if k is not None], update
    assert any(k is not None for batch in reference for k in batch)  # exercised


def test_the_last_update_writes_back_its_posterior(cartpole):
    """The last update's posterior latents of rows ``1..T`` of its windows
    are in the final ring, later batch rows winning (nothing is added after
    a tick's updates). The spy records the two seeds in either order."""
    deter = np.asarray(cartpole.state.replay_state.deter)
    capacity = deter.shape[2]
    writes = _per_update(
        cartpole.spied.writes, cartpole.agent.schedule.total_updates(ROWS // N_ENVS)
    )

    def stored_by(seed, record):
        env, start, entries = record
        expected = {}
        for b in range(len(env)):
            for k in range(entries.shape[1]):
                slot = int((start[b] + 1 + k) % capacity)
                expected[int(env[b]), slot] = entries[b, k]  # later rows win
        return all(
            np.array_equal(deter[seed][e, t], v) for (e, t), v in expected.items()
        )

    matches = [[stored_by(seed, record) for record in writes[-1]] for seed in (0, 1)]
    assert matches in ([[True, False], [False, True]], [[False, True], [True, False]])


def test_extensions_count_every_update(cartpole):
    state = cartpole.state
    np.testing.assert_array_equal(state.ext_state[0], state.n_updates)
    assert state.ext_state[1] == ()


def _counters(state) -> list:
    """The keys and the integer leaves of the three train states."""
    trains = (state.world_model_state, state.actor_state, state.critic_state)
    ints = [x for x in jax.tree.leaves(trains) if np.asarray(x).dtype.kind in "iu"]
    return [state.rng, state.eval_rng, *ints]


def _compared(state) -> tuple:
    critic = state.critic_state.target_params  # the slow critic
    return state.world_model_state.params, critic, state.replay_state.deter


def test_resume_continues_the_schedule_and_matches_an_uninterrupted_run(
    cartpole, tmp_path
):
    """Half the rows, saved to disk, then the other half by a new agent from
    the checkpoint restored into its 0-tick skeleton (``ajax.checkpoint``'s
    flow, the paper-protocol CLI's): the absolute tick continues (the
    training-start gate is not re-applied, the queue and ratio go on), and
    the first half's ring -- sized by its own 60 rows per env -- grows to
    the 100 rows of the whole run's, so the updates, the replay, the
    parameters and the extensions' states are those of one run of all the
    rows, with the same extensions (whose ``post_update`` keys come from the
    agent's stream; the logging of the uninterrupted run does not touch the
    training state)."""
    agent = cartpole_agent(extensions=[CounterExt(), MetricExt()])
    half = agent.train(seed=SEEDS, n_timesteps=ROWS // 2, logging_config=None)
    assert half[0].replay_state.obs.shape == (2, N_ENVS, 60, 4)
    assert agent.resume_iteration_offset(half[0]) == ROWS // 2 // N_ENVS
    path = str(tmp_path / "half.pkl")
    save_checkpoint(half, path)
    resumer = cartpole_agent(extensions=[CounterExt(), MetricExt()])
    skeleton = resumer.train(seed=SEEDS, n_timesteps=0, logging_config=None)
    state, _ = resumer.train(
        seed=SEEDS,
        n_timesteps=ROWS // 2,
        initial_state=restore_into(skeleton, path),
        logging_config=None,
    )
    full = cartpole.state
    assert resumer.replay_rows_per_env == 100
    np.testing.assert_array_equal(state.n_updates, full.n_updates)
    np.testing.assert_array_equal(state.world_model_state.step, full.n_updates)
    np.testing.assert_array_equal(state.collector_state.rows, full.collector_state.rows)
    np.testing.assert_array_equal(state.replay_state.popped, full.replay_state.popped)
    jax.tree.map(np.testing.assert_array_equal, state.ext_state, full.ext_state)
    # No rounding moves the keys or the train states' steps and optimizer
    # counts; a resume that restarted an optimizer resets its count.
    for ours, theirs in zip(_counters(state), _counters(full), strict=True):
        np.testing.assert_array_equal(ours, theirs)
    # The values come from two separately compiled programs, which XLA need
    # not round alike: after two ticks, 1e-7 apart locally and 2e-5 on some
    # CI runners, as far as a one-ulp nudge of the restored world model moves
    # them. Training amplifies that (1e-4 after the half run, and on CI a
    # flipped action), so they are compared after a short continuation, to
    # a hundredth of what a lost world-model optimizer, key or slow critic
    # moves them. The actor and the critic are left out: the nudge moves them
    # as much as a lost optimizer does, which the counts above catch.
    two_ticks = 2 * N_ENVS  # rows
    short_resumer = cartpole_agent(extensions=[CounterExt(), MetricExt()])
    short_skeleton = short_resumer.train(seed=SEEDS, n_timesteps=0, logging_config=None)
    short, _ = short_resumer.train(
        seed=SEEDS,
        n_timesteps=two_ticks,
        initial_state=restore_into(short_skeleton, path),
        logging_config=None,
    )
    whole, _ = cartpole_agent(extensions=[CounterExt(), MetricExt()]).train(
        seed=SEEDS, n_timesteps=ROWS // 2 + two_ticks, logging_config=None
    )
    for ours, theirs in zip(
        jax.tree.leaves(_compared(short)),
        jax.tree.leaves(_compared(whole)),
        strict=True,
    ):
        np.testing.assert_allclose(ours, theirs, rtol=1e-5, atol=1e-4)
    # The return normaliser's percentiles jump with the return that ranks
    # 5th or 95th: the nudge moves them by 1%, a reset by 90%.
    np.testing.assert_allclose(short.retnorm.lo, whole.retnorm.lo, rtol=0.1)
    np.testing.assert_allclose(short.retnorm.hi, whole.retnorm.hi, rtol=0.1)
    # Exact: CartPole's observations depend on the networks only through the
    # discrete actions, which a different stream or update would flip.
    np.testing.assert_array_equal(short.replay_state.obs, whole.replay_state.obs)
    # A checkpoint skeleton (a 0-tick run) gets the latest run's ring.
    assert resolve(resumer, 0) == (100, None)


@pytest.mark.parametrize(
    "train_ratio",
    # An update every 4 ticks from tick 8; one on tick 8, then 2 a tick.
    [2, 16],
    ids=["groups", "two-counts"],
)
def test_planned_counts_update_after_the_ticks_the_device_counts_do(
    train_ratio: float, monkeypatch
):
    """The counts planned on the host (plans_ticks=True, the default on
    accelerators) against those read on the device (CPU's default): the same
    updates after the same ticks, for a fresh call, then a call resumed at
    tick 22 (inside a group), in chunks between evaluations. The
    bugs: a resumed call planning its ticks from tick 0, a chunk planning
    its own from its call's first tick, a stretch making another's count."""
    held: list = []
    sample = StreamReplay.sample

    def sample_spy(self, state, rows, key):
        jax.debug.callback(_recorder(held), rows)
        return sample(self, state, rows, key)

    def agent(plans: bool) -> DreamerV3:
        built = DreamerV3(
            "CartPole-v1",
            n_envs=N_ENVS,
            train_ratio=train_ratio,
            replay_capacity=CAPACITY,
            **TINY,
        )
        built.plans_ticks = plans
        return built

    def rows_held() -> list[int]:
        jax.effects_barrier()
        rows = [int(np.asarray(r[0]).reshape(-1)[0]) for r in held]
        held.clear()
        return rows

    monkeypatch.setattr(StreamReplay, "sample", sample_spy)
    monkeypatch.setattr(loop, "vmap_log", lambda *_, **__: None)
    # 48 ticks: at most 79 updates, inside the fast tier's 128.
    n_rows, first = N_ENVS * 48, N_ENVS * 22
    counted, _ = agent(False).train(seed=0, n_timesteps=n_rows, logging_config=None)
    on_device = rows_held()
    planner = agent(True)
    half, _ = planner.train(seed=0, n_timesteps=first, logging_config=None)
    planned, _ = planner.train(
        seed=0,
        n_timesteps=n_rows - first,
        initial_state=half,
        num_episode_test=1,
        logging_config=LoggingConfig(log_frequency=LOG_EVERY, backends=()),
    )
    assert rows_held() == on_device
    np.testing.assert_array_equal(planned.n_updates, counted.n_updates)


@struct.dataclass
class _Resumable:
    """The fields of a state that the ring resolution reads."""

    collector_state: Any
    replay_state: ReplayState


def _resumable(rows: int, ring: int) -> _Resumable:
    """Two seeds after ``rows`` rows per env in a ``ring``-row replay (the
    written rows' rewards are 1)."""
    replay = StreamReplay(N_ENVS, ring, 4, 8).init(4, 2, True, 32, 4, 4)
    written = min(rows, ring)
    replay = replay.replace(reward=replay.reward.at[:, :written].set(1.0))
    return _Resumable(
        collector_state=SimpleNamespace(rows=np.full(2, rows * N_ENVS)),
        replay_state=jax.tree.map(lambda x: jnp.stack([x, x]), replay),
    )


def resolve(agent: DreamerV3, n_timesteps: int, state: Any = None) -> tuple:
    """The ring length of a call of n_timesteps rows from state (a fresh
    run without one), and the state it resumes from (prepare_replay)."""
    start = 0 if state is None else agent.resume_iteration_offset(state)
    end = start + n_timesteps // N_ENVS
    replay, state = agent.prepare_replay(start, end, state)
    return replay.capacity, state


def test_each_call_resolves_its_ring():
    """Host-side, no training: a fresh run sizes the ring by its own length
    (not an earlier run's), a 0-tick skeleton takes the latest run's, a
    resumed run grows a run-clamped ring to its total length and keeps a
    ring that is long enough; a wrapped ring cannot grow."""
    agent = DreamerV3(
        "CartPole-v1", n_envs=N_ENVS, replay_capacity=N_ENVS * 1000, **TINY
    )
    minimal = agent.schedule.min_ring_rows()
    assert resolve(agent, 0, None) == (minimal, None)
    assert agent.replay_rows_per_env is None
    assert resolve(agent, N_ENVS * 20, None) == (20, None)
    assert resolve(agent, N_ENVS * 300, None) == (300, None)
    # The run config records the resolved ring (DESIGN.md section 5.6).
    assert agent.config["replay_rows_per_env"] == 300
    assert agent.config["replay_bytes_per_seed"] == agent.replay_bytes_per_seed > 0
    assert resolve(agent, N_ENVS * 5000, None) == (1000, None)
    assert resolve(agent, 0, None) == (1000, None)

    rows, state = resolve(agent, N_ENVS * 280, _resumable(20, 20))
    assert rows == 300 == agent.replay_rows_per_env
    reward = np.asarray(state.replay_state.reward)
    assert reward.shape == (2, N_ENVS, 300)
    np.testing.assert_array_equal(reward[..., :20], 1.0)
    np.testing.assert_array_equal(reward[..., 20:], 0.0)
    assert state.replay_state.stoch.shape == (2, N_ENVS, 300, 4)

    long = _resumable(1500, 1000)
    rows, state = resolve(agent, N_ENVS * 10, long)
    assert rows == 1000 and state is long
    with pytest.raises(ValueError, match="replay_capacity"):
        resolve(agent, N_ENVS * 10, _resumable(50, 40))


def test_a_run_naming_its_horizon_holds_the_whole_runs_ring_from_its_first_chunk():
    """Catches a run in chunks that grows its ring at every chunk: XLA's
    pinned host pool keeps the shorter ring beside the longer one, each
    rounded up to a power of two, and a 10-seed run of 1M steps would have
    ended near 260 GB of host memory. A call naming the run's horizon
    (total_timesteps) sizes the ring for it: the capacity's 100 rows per
    env from the first chunk, which has seen 60, and no growth after."""
    agent = cartpole_agent()
    first, _ = agent.train(
        seed=SEEDS, n_timesteps=ROWS // 2, total_timesteps=ROWS, logging_config=None
    )
    assert first.replay_state.obs.shape == (2, N_ENVS, 100, 4)
    state, _ = agent.train(
        seed=SEEDS,
        n_timesteps=ROWS // 2,
        total_timesteps=ROWS,
        initial_state=first,
        logging_config=None,
    )
    assert state.replay_state.obs.shape == (2, N_ENVS, 100, 4)


def test_a_resume_frees_the_rings_it_grows():
    """Catches a resumed run that keeps the shorter rings of the state it is
    given alive beside the grown ones for the whole call: the last chunk of a
    10-seed benchmark run would hold its replay twice in host memory, 75 GB
    beside 80 GB. A resume donates the state it is given, so the rings it
    replaces are freed as it starts."""
    agent = cartpole_agent(replay_on_host=True)
    given, _ = agent.train(seed=SEEDS, n_timesteps=ROWS // 2, logging_config=None)
    shorter = given.replay_state
    state, _ = agent.train(
        seed=SEEDS, n_timesteps=N_ENVS * 8, initial_state=given, logging_config=None
    )
    # 60 rows per env seen, then 8 more: a 68-row ring, under the capacity's 100.
    assert state.replay_state.obs.shape == (2, N_ENVS, 68, 4)
    assert is_on_host(state.replay_state.deter)
    assert shorter.deter.is_deleted() and shorter.obs.is_deleted()


def test_a_resumed_ring_goes_where_the_option_keeps_the_latents():
    """Host-side, no training: under replay_on_host, prepare_replay grows a
    host-memory deter ring in place and moves a device one to the host;
    without it, a host ring comes back to the device; the stored rows keep
    their values. A resume that left the ring where the last run had it
    would ignore the option: a host run's 8 GB per seed on the device, or
    no saving at all."""
    on_host = DreamerV3(
        "CartPole-v1",
        n_envs=N_ENVS,
        replay_capacity=N_ENVS * 1000,
        replay_on_host=True,
        **TINY,
    )
    on_device = DreamerV3(
        "CartPole-v1", n_envs=N_ENVS, replay_capacity=N_ENVS * 1000, **TINY
    )
    state = _resumable(20, 20)
    replay = state.replay_state
    state = state.replace(replay_state=replay.replace(deter=replay.deter + 1.0))

    rows, grown = resolve(on_host, N_ENVS * 280, state)
    assert rows == 300 and is_on_host(grown.replay_state.deter)
    _, moved = resolve(on_host, N_ENVS * 280, state)  # from the device
    _, back = resolve(on_device, N_ENVS * 280, grown)
    assert is_on_host(moved.replay_state.deter)
    assert not is_on_host(back.replay_state.deter)
    for deter in (grown, moved, back):
        stored = np.asarray(deter.replay_state.deter)
        assert stored.shape == (2, N_ENVS, 300, 32)
        np.testing.assert_array_equal(stored[..., :20, :], 1.0)
        np.testing.assert_array_equal(stored[..., 20:, :], 0.0)


def test_latents_kept_on_the_host_train_as_on_the_device(cartpole):
    """replay_on_host keeps the deter ring in pinned host memory and changes
    no number: the fixture's run (its spies call the originals and its
    logging leaves the state alone) with the option on gives every leaf
    bitwise. A host-side gather or scatter on other rows than the device's
    -- a flat index off by an env, a dropped write landing in the next env's
    ring, the row add at the wrong slot -- moves the latents the replay
    context reads, and with them the parameters."""
    config = LoggingConfig(log_frequency=LOG_EVERY, backends=())
    agent = cartpole_agent(extensions=[CounterExt(), MetricExt()], replay_on_host=True)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(loop, "vmap_log", lambda *args, **kwargs: None)
        state, _ = agent.train(
            seed=SEEDS, n_timesteps=ROWS, num_episode_test=3, logging_config=config
        )
        jax.effects_barrier()
    assert state.replay_state.deter.sharding.memory_kind == "pinned_host"
    for ours, theirs in zip(
        jax.tree.leaves(state), jax.tree.leaves(cartpole.state), strict=True
    ):
        np.testing.assert_array_equal(ours, theirs)


@pytest.fixture(scope="module")
def pendulum():
    # One update (train_ratio 1/16): the run checks the stored actions.
    agent = DreamerV3("Pendulum-v1", n_envs=2, train_ratio=0.0625, **TINY)
    state, _ = agent.train(seed=0, n_timesteps=400, logging_config=None)
    return SimpleNamespace(agent=agent, state=state)


def test_pendulum_trains_on_raw_continuous_actions(pendulum):
    state, agent = pendulum.state, pendulum.agent
    assert agent.replay_rows_per_env == 200  # the whole run: min(capacity, rows)
    replay = state.replay_state
    assert replay.action.shape == (1, 2, 200, 1)
    # The replay stores the raw samples (std ~0.9 at init: some beyond +-1);
    # the collector clipped and mapped them to the torque bounds [-2, 2].
    assert float(jnp.abs(replay.action).max()) > 1.0
    expected = agent.schedule.total_updates(200)
    np.testing.assert_array_equal(state.actor_state.step, [expected])
    for leaf in jax.tree.leaves(state.actor_state.params):
        assert bool(jnp.all(jnp.isfinite(leaf)))
    # 200 rows per env are one unfinished 200-step episode.
    assert bool(replay.is_first[0, :, 0].all())
    assert not bool(replay.is_first[0, :, 1:].any() | replay.is_last.any())


@pytest.mark.parametrize("env_id, env_width", [("CartPole-v1", 4), ("Pendulum-v1", 3)])
def test_the_world_model_reads_and_reconstructs_the_features(env_id, env_width):
    """Each stored row holds its features after the env's columns (the
    progress, then a PID's e, I and D on obs[1] - obs[0]), which the encoder
    reads and the decoder reconstructs; the logged evaluations add them at
    the progress the state holds."""
    pid = PIDTermsInput(current_idx=(0,), target_idx=(1,))
    agent = DreamerV3(
        env_id,
        n_envs=2,
        train_ratio=8,
        extensions=(TrainingProgressInput(), pid),
        **TINY,
    )
    logging = LoggingConfig(log_frequency=40, backends=())
    state, evaluations = agent.train(seed=0, n_timesteps=80, logging_config=logging)
    width = agent.spec.obs_dim
    params = state.world_model_state.params
    assert width == env_width + 4
    assert params["enc"]["Dense_0"]["kernel"].shape[-2] == width
    assert params["dec"]["out"]["bias"].shape[-1] == width
    obs = np.asarray(state.replay_state.obs[0])
    progress, error = obs[..., env_width], obs[..., env_width + 1]
    np.testing.assert_allclose(error, obs[..., 1] - obs[..., 0], rtol=1e-6, atol=1e-6)
    assert np.all(np.diff(progress, axis=-1) >= 0) and 0 < progress.max() < 1
    assert np.isfinite(evaluations["Eval/episodic mean reward"]).all()


def test_playground_cartpole_with_action_repeat():
    """Action repeat 2 and 40 simulator steps: 20 agent steps per episode,
    so rows ``0, 21, 42, ...`` start episodes and ``20, 41, ...`` end them
    (dynamic reset mode: the terminal row, then the reset row)."""
    agent = DreamerV3(
        "CartpoleBalance",
        n_envs=2,
        action_repeat=2,
        episode_length=40,
        train_ratio=0.0625,  # one update: the run checks the rows and the logs
        **TINY,
    )
    state, _ = agent.train(seed=0, n_timesteps=200, logging_config=None)
    replay = jax.tree.map(lambda x: x[0], state.replay_state)
    rows = np.arange(100)
    np.testing.assert_array_equal(
        replay.is_first[:, rows], np.tile(rows % 21 == 0, (2, 1))
    )
    np.testing.assert_array_equal(
        replay.is_last[:, rows], np.tile(rows % 21 == 20, (2, 1))
    )
    assert not bool(replay.is_terminal.any())
    assert float(jnp.abs(replay.action).max()) > 1.0  # raw samples stored
    np.testing.assert_array_equal(state.n_updates, [agent.schedule.total_updates(100)])
    logged = agent.report(jax.tree.map(lambda x: x[0], state), None)
    assert int(logged["env_frames"]) == 2 * 200
    assert np.isfinite(float(logged["Train/episodic mean reward"]))


def test_unsupported_extension_phases_are_rejected():
    with pytest.raises(ValueError, match="on_target"):
        cartpole_agent(extensions=[TargetTweak()])
    assert DreamerV3.supported_extension_phases == frozenset(
        {"pretrain", "post_update", "eval_metrics", "observe"}
    )


def test_construction_resolves_the_configuration():
    agent = DreamerV3(
        "CartPole-v1", n_envs=2, model_size="25m", deter=96, return_horizon=50
    )
    c = agent.model_config
    d = MODEL_SIZES["25m"]
    assert (c.units, c.hidden, c.deter, c.classes) == (d, d, 96, d // 16)
    resolved = {
        f"resolved_{k}": v for k, v in zip(WIDTHS, (d, d, 96, d // 16), strict=False)
    }
    assert agent.config.items() >= resolved.items()
    assert c.gamma == pytest.approx(0.98)
    assert agent.config["algo_name"] == "DreamerV3"
    assert agent.config["model_size"] == "25m"
    assert agent.train_ratio == 512
    assert agent.replay_rows_per_env is None and agent.replay_bytes_per_seed == 0
    with pytest.raises(ValueError, match="replay_capacity"):
        DreamerV3("CartPole-v1", n_envs=2, replay_capacity=100)
    with pytest.raises(ValueError, match="model_size"):
        DreamerV3("CartPole-v1", model_size="3m")


def test_constructor_defaults_are_the_reference_pinned_configs():
    """The constructor's defaults are a second copy of the configs' (pinned
    against the reference's ``configs.yaml`` by the parity tests): the two
    must agree field by field."""
    from ajax.agents.DreamerV3.state import DreamerV3Config

    agent = DreamerV3("CartPole-v1")
    assert agent.model_config == DreamerV3Config()


def test_the_config_is_built_from_the_constructor_arguments():
    """``from_arguments`` takes ``model_size`` and the fields the arguments
    name, ignoring the others; the constructor names every field, with the
    field's default (the widths: None, the preset's), so none silently
    keeps its default. ``compute_dtype`` is ``train(precision=...)``'s, not
    the constructor's: precision is how a run computes (ajax.precision)."""
    from ajax.agents.DreamerV3.state import DreamerV3Config

    got = DreamerV3Config.from_arguments({"model_size": "1m", "lam": 0.9, "n_envs": 4})
    assert got == DreamerV3Config.from_model_size("1m", lam=0.9)
    parameters = inspect.signature(DreamerV3).parameters
    for field in dataclasses.fields(DreamerV3Config):
        if field.name == "compute_dtype":
            continue
        default = parameters[field.name].default
        assert default is None if field.name in WIDTHS else default == field.default


def test_a_rank_2_observation_with_features_is_refused(monkeypatch):
    """The features join a rank-2 observation's last axis, which the flat
    width the encoder reads does not count yet: refused at construction."""
    shapes = WIRING_MODULE.get_state_action_shapes
    monkeypatch.setattr(
        WIRING_MODULE,
        "get_state_action_shapes",
        lambda env: ((2, 2), shapes(env)[1]),
    )
    with pytest.raises(ValueError, match="rank-2"):
        DreamerV3(
            "CartPole-v1", n_envs=2, extensions=(TrainingProgressInput(),), **TINY
        )


def test_image_observations_are_refused_at_construction():
    """Rank 3 needs the CNN encoder, out of scope: a prebuilt MinAtar env
    (not flattened, unlike one built from its id) raises."""
    env, params = gymnax.make("Breakout-MinAtar")
    with pytest.raises(ValueError, match="CNN encoder"):
        DreamerV3(env, env_params=params, n_envs=2, model_size="1m")


def test_resume_offset_needs_one_tick_for_all_seeds():
    agent = cartpole_agent()
    state = SimpleNamespace(collector_state=SimpleNamespace(rows=np.array([8, 12])))
    with pytest.raises(ValueError, match="cannot resume"):
        agent.resume_iteration_offset(state)
    state = SimpleNamespace(collector_state=SimpleNamespace(rows=np.array([8, 8])))
    assert agent.resume_iteration_offset(state) == 2

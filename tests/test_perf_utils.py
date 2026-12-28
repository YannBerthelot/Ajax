"""perf_utils: the resume iteration offset and the shared input of
build_resumable_train / ActorCritic.train, build_chunked_train's evaluations
between chunks, callback_per_member's one call to the host,
final_aux_scan's last aux, and the ticks planned before a run (plan_ticks,
run_planned)."""

import re
from functools import partial
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import struct

from ajax.agents.base import ActorCritic, shared_counters
from ajax.perf_utils import (
    PlannedTicks,
    build_chunked_train,
    build_resumable_train,
    callback_per_member,
    final_aux_scan,
    plan_counts,
    plan_ticks,
    run_counted,
    run_planned,
)

# ---------------------------------------------------------------------------
# Resume offset
# ---------------------------------------------------------------------------


def make_toy_train(num_updates, on_index=None):
    """A make_train whose scan body records the iteration index it sees.

    ``on_index=(k, record)`` adds a schedule gated on the index: a
    ``lax.cond`` on ``i == k`` whose branch appends ``i`` to ``record``.
    """

    def init_fn(key, index):
        del key, index
        return {"ticks": jnp.zeros((), jnp.int32)}

    def body(state, i):
        if on_index is not None:
            at, record = on_index
            jax.lax.cond(
                i == at,
                lambda: jax.debug.callback(lambda v: record.append(int(v)), i),
                lambda: None,
            )
        return {"ticks": state["ticks"] + 1}, i

    return build_resumable_train(
        init_fn=init_fn, make_scan_fn=lambda *_: body, num_updates=num_updates
    )


def test_resumed_scan_sees_absolute_iteration_indices():
    train = make_toy_train(4)
    state, seen = train(jax.random.PRNGKey(0))
    np.testing.assert_array_equal(seen, np.arange(4))
    state, seen = train(
        jax.random.PRNGKey(0),
        initial_state=state,
        resume_from_state=True,
        iteration_offset=jnp.int32(4),
    )
    np.testing.assert_array_equal(seen, np.arange(4, 8))
    assert int(state["ticks"]) == 8
    # without an offset a resumed scan restarts at 0 (historical behaviour)
    _, seen = train(jax.random.PRNGKey(0), initial_state=state, resume_from_state=True)
    np.testing.assert_array_equal(seen, np.arange(4))


def test_offset_is_unbatched_under_the_seed_vmap():
    train = make_toy_train(3)
    states = {"ticks": jnp.array([3, 3], jnp.int32)}
    _, seen = jax.vmap(
        lambda key, state, offset: train(
            key, initial_state=state, resume_from_state=True, iteration_offset=offset
        ),
        in_axes=(0, 0, None),
    )(jax.random.split(jax.random.PRNGKey(0), 2), states, jnp.int32(3))
    np.testing.assert_array_equal(seen, [[3, 4, 5], [3, 4, 5]])


class ToyAgent(ActorCritic):
    """An agent whose schedule is absolute: it resumes at its tick counter."""

    def __init__(self, absolute=True, on_index=None):
        super().__init__(env_id="CartPole-v1", n_envs=1)
        self.absolute = absolute
        self.on_index = on_index

    def get_make_train(self):
        def make_train(call, /, **_):
            return make_toy_train(call.total_timesteps, self.on_index)

        return make_train

    def resume_iteration_offset(self, initial_state):
        if not self.absolute:
            return super().resume_iteration_offset(initial_state)
        ticks = np.asarray(initial_state["ticks"])
        assert (ticks == ticks[0]).all(), "seeds out of step"
        return int(ticks[0])


def test_actor_critic_train_passes_the_resume_offset():
    agent = ToyAgent()
    state, seen = agent.train(seed=[0, 1], n_timesteps=3, logging_config=None)
    np.testing.assert_array_equal(seen, [[0, 1, 2]] * 2)
    state, seen = agent.train(
        seed=[0, 1], n_timesteps=2, initial_state=state, logging_config=None
    )
    np.testing.assert_array_equal(seen, [[3, 4]] * 2)
    np.testing.assert_array_equal(state["ticks"], [5, 5])


def test_actor_critic_keeps_the_resume_offset_unbatched_under_the_seed_vmap():
    """A schedule gated on the absolute index stays a real ``cond`` on the
    resume path (seeds vmapped, agent state batched): its branch runs once,
    at index 3. A batched offset would turn it into a select running the
    branch on every iteration of every seed."""
    record = []
    agent = ToyAgent(on_index=(3, record))
    state, _ = agent.train(seed=[0, 1], n_timesteps=2, logging_config=None)
    agent.train(seed=[0, 1], n_timesteps=3, initial_state=state, logging_config=None)
    jax.effects_barrier()
    assert record == [3]


def test_a_resume_reads_the_counters_its_seeds_share():
    """The resumed timestep, logged evaluations and update count, unbatched;
    none for a state without them; seeds standing at different points are
    refused, unless the update counts of an agent whose seeds may update
    unequally differ: those stay batched."""

    def state(timesteps, n_updates=(4, 4)):
        collector = SimpleNamespace(timestep=jnp.array(timesteps, jnp.int32))
        return SimpleNamespace(
            collector_state=collector,
            n_logs=jnp.array([2, 2]),
            n_updates=jnp.array(n_updates),
        )

    counters = shared_counters(state([5, 5]))
    want = {"timestep": 5, "n_logs": 2, "n_updates": 4}
    assert {k: int(v) for k, v in counters.items()} == want
    assert all(v.shape == () for v in counters.values())
    unequal = state([5, 5], n_updates=(4, 3))
    assert "n_updates" not in shared_counters(unequal, per_seed_updates=True)
    assert shared_counters({"ticks": jnp.array([3, 3])}) == {}
    with pytest.raises(ValueError, match="timestep differ"):
        shared_counters(state([5, 6]))
    with pytest.raises(ValueError, match="n_updates differ"):
        shared_counters(unequal)


@struct.dataclass
class Counted:
    n_updates: jax.Array


class CountingAgent(ActorCritic):
    """A scan whose step ``at`` (counted by ``n_updates``) calls back."""

    def __init__(self, at, record):
        super().__init__(env_id="CartPole-v1", n_envs=1)
        self.at, self.record = at, record

    def get_make_train(self):
        def body(state, i):
            jax.lax.cond(
                state.n_updates == self.at,
                lambda: jax.debug.callback(self.record.append, i),
                lambda: None,
            )
            return state.replace(n_updates=state.n_updates + 1), i

        def make_train(call, /, **_):
            return build_resumable_train(
                init_fn=lambda *_: Counted(jnp.zeros((), jnp.int32)),
                make_scan_fn=lambda *_: body,
                num_updates=call.total_timesteps,
            )

        return make_train


def test_a_resumed_update_schedule_stays_a_cond_under_the_seed_vmap():
    """A schedule gated on the update count (TD3's policy delay, DQN's
    target refresh) runs its branch once on the resume path, at update 3:
    a batched count would turn it into a select running the branch on
    every iteration."""
    record: list = []
    agent = CountingAgent(at=3, record=record)
    state, _ = agent.train(seed=[0, 1], n_timesteps=2, logging_config=None)
    agent.train(seed=[0, 1], n_timesteps=3, initial_state=state, logging_config=None)
    jax.effects_barrier()
    assert len(record) == 1


class PerSeedCountingAgent(CountingAgent):
    """A CountingAgent whose seeds may update unequally, declared per
    instance as TD-MPC2's episodic mode does."""

    def __init__(self, at, record):
        super().__init__(at, record)
        self.per_seed_update_counts = True


def test_a_resume_keeps_unequal_update_counts_only_where_declared():
    """Seeds resumed at update counts 2 and 1: an agent declaring per-seed
    counts continues each seed's own (to 5 and 4); any other agent refuses
    the state."""

    def unequal():  # a fresh state each call: a resume donates its own
        return Counted(jnp.array([2, 1], jnp.int32))

    state, _ = PerSeedCountingAgent(at=-1, record=[]).train(
        seed=[0, 1], n_timesteps=3, initial_state=unequal(), logging_config=None
    )
    np.testing.assert_array_equal(state.n_updates, [5, 4])
    with pytest.raises(ValueError, match="n_updates differ"):
        CountingAgent(at=-1, record=[]).train(
            seed=[0, 1], n_timesteps=3, initial_state=unequal(), logging_config=None
        )


def test_default_resume_offset_keeps_existing_agents_unchanged():
    agent = ToyAgent(absolute=False)
    assert agent.resume_iteration_offset({"ticks": jnp.array([7])}) == 0
    state, _ = agent.train(seed=0, n_timesteps=3, logging_config=None)
    _, seen = agent.train(
        seed=0, n_timesteps=2, initial_state=state, logging_config=None
    )
    np.testing.assert_array_equal(seen, [[0, 1]])


# ---------------------------------------------------------------------------
# build_resumable_train: the shared input
# ---------------------------------------------------------------------------


def make_shared_train(num_updates):
    """A scan that reads ``shared["w"][i]`` and carries its running sum."""

    def init_fn(key, index):
        return {"total": jnp.zeros(())}

    def make_scan_fn(agent_state, resume_from_state, key, index, *, shared):
        def body(state, i):
            w = shared["w"][i]
            return {"total": state["total"] + w}, w

        return body

    return build_resumable_train(
        init_fn=init_fn, make_scan_fn=make_scan_fn, num_updates=num_updates
    )


def test_shared_input_reaches_the_body_as_one_argument_of_the_seed_vmap():
    """``shared`` reaches ``make_scan_fn`` (as ``shared=``), unbatched under
    the seed vmap (``in_axes=None``): the program takes it as one argument,
    neither a per-seed copy nor a constant."""
    train = make_shared_train(3)
    shared = {"w": jnp.arange(1.0, 6.0)}
    keys = jax.random.split(jax.random.PRNGKey(0), 2)

    def run(key, data):
        return train(key, shared=data)

    states, seen = jax.vmap(run, in_axes=(0, None))(keys, shared)
    np.testing.assert_array_equal(seen, [[1.0, 2.0, 3.0]] * 2)
    np.testing.assert_array_equal(states["total"], [6.0, 6.0])
    text = jax.jit(jax.vmap(run, in_axes=(0, None))).lower(keys, shared).as_text()
    assert "tensor<5xf32>" in text and "tensor<2x5xf32>" not in text
    # Resumed with the same input: the scan continues from the carried sum.
    states, _ = jax.vmap(
        lambda key, state, data: train(
            key, initial_state=state, resume_from_state=True, shared=data
        ),
        in_axes=(0, 0, None),
    )(keys, states, shared)
    np.testing.assert_array_equal(states["total"], [12.0, 12.0])


def test_builders_without_a_shared_input_are_unchanged():
    """Without ``shared`` the builder is called with its four positional
    arguments, as before the slot existed."""
    train = make_toy_train(2)
    _, seen = train(jax.random.PRNGKey(0))
    np.testing.assert_array_equal(seen, [0, 1])


# ---------------------------------------------------------------------------
# build_chunked_train: evaluations between chunks of ticks
# ---------------------------------------------------------------------------
#
# Contract (build_chunked_train's docstring): the ticks run in order on one
# state, as one scan would; log_fn runs after exactly the ticks due marks,
# on the state after that tick and with that tick's aux; ticks are absolute
# on a resume. ``loops`` trains the chunks with one program for any length
# or with a scan per chunk length (by default the loop on CPU when a call's
# chunks have more than one length); both keep the contract. The toy state
# sums the ticks it has run, and each tick's aux is ten times the tick, so
# every expected value below is worked out by hand.
CHUNK_WAYS = pytest.mark.parametrize("loops", [True, False], ids=["loop", "scan"])


def make_chunked_toy(
    num_updates,
    every=3,
    progress=None,
    reports_inside=None,
    on_tick=None,
    progress_reports=100,
    loops=None,
    traces=None,
):
    """``on_tick``: called in the host with each tick, as the tick runs.
    ``progress_reports``: a hundred a call, either way of reporting, unless
    None (each way's own default). ``traces``: a list the tick appends to
    each time it is traced."""

    def init_fn(key, index):
        del key, index
        return {"sum": jnp.zeros((), jnp.int32)}

    def tick_fn(state, index, tick):
        del index
        if on_tick is not None:
            jax.debug.callback(on_tick, tick)
        if traces is not None:
            traces.append(tick)
        return {"sum": state["sum"] + tick}, 10 * tick

    def log_fn(state, aux, out, index, tick):
        del index
        rows, count = out
        row = jnp.stack([tick, state["sum"], aux])
        return state, (rows.at[count].set(row), count + 1)

    def carry_out(state, index):
        del state, index
        return jnp.full((4, 3), -1, jnp.int32), jnp.zeros((), jnp.int32)

    return build_chunked_train(
        init_fn=init_fn,
        tick_fn=tick_fn,
        log_fn=log_fn,
        due=lambda ticks: (ticks + 1) % every == 0,
        num_updates=num_updates,
        carry_out=carry_out,
        progress=progress,
        reports_inside=reports_inside,
        progress_reports=progress_reports,
        loops=loops,
    )


@CHUNK_WAYS
def test_chunks_evaluate_after_each_due_tick_on_that_ticks_state(loops):
    """Catches a chunk boundary off by one tick, an evaluation reading the
    chunk's first aux instead of its last, and a final chunk that does not
    end on a due tick being dropped (the sum would fall short of 0+...+7)."""
    train = make_chunked_toy(8, loops=loops)
    state, (rows, count) = jax.vmap(train)(
        jax.random.split(jax.random.PRNGKey(0), 2), jnp.arange(2)
    )
    # Ticks 2 and 5 are due ((t + 1) % 3 == 0); the sums after them are
    # 0+1+2 = 3 and 0+...+5 = 15, the aux 10 t; tick 7 ends the call.
    expected = [[2, 3, 20], [5, 15, 50], [-1, -1, -1], [-1, -1, -1]]
    np.testing.assert_array_equal(rows, [expected, expected])
    np.testing.assert_array_equal(count, [2, 2])
    np.testing.assert_array_equal(state["sum"], [28, 28])  # 0+1+...+7


@pytest.mark.parametrize(
    "loops, reports, traces",
    [(None, False, 3), (False, False, 5), (None, True, 3)],
    ids=["default", "scans", "between reports"],
)
def test_a_cpu_run_whose_last_chunk_is_shorter_compiles_one_program(
    loops, reports, traces
):
    """Catches the default compiling a scan per chunk length on CPU: PQN's
    last chunk at agent_bench's size, 6 ticks after chunks of 7, compiled
    while the earlier chunks trained, and those took 1.3 to 6 times as long;
    and the same for the pieces the bar's reports come between, which train
    as the chunks do. 8 ticks evaluated after ticks 2 and 5 make chunks of 3,
    3 and 2; one report a call aimed at keeps each chunk one piece. The
    start traces the tick once (a scan of no ticks), and a chunk program
    twice, its loop's body and the last tick apart: three traces with one
    program for every length, five with a scan per length. The suite runs on
    CPU."""
    seen = []
    train = make_chunked_toy(
        8,
        loops=loops,
        traces=seen,
        progress=(lambda *report: None) if reports else None,
        reports_inside=False,
        progress_reports=1,
    )
    state, _ = train(jax.random.PRNGKey(0))
    jax.effects_barrier()
    assert int(state["sum"]) == 28  # 0+1+...+7
    assert len(seen) == traces


@pytest.mark.parametrize(
    "reports", [False, True], ids=["without reports", "between reports"]
)
def test_a_run_of_one_tick_chunks_traces_the_tick_once_a_program(reports):
    """Catches a one-tick chunk, or a one-tick piece between the bar's
    reports, tracing its tick a second time in a scan of no ticks before it:
    XLA drops that loop, but the tracing is Python's time, and APO's and
    PPO's runs at agent_bench's size, of one-tick chunks, took 3-4% longer.
    3 ticks, each evaluated: the start's scan of no ticks and the chunk
    program trace the tick once each."""
    seen = []
    train = make_chunked_toy(
        3,
        every=1,
        traces=seen,
        progress=(lambda *report: None) if reports else None,
        reports_inside=False,
    )
    state, (rows, count) = train(jax.random.PRNGKey(0))
    jax.effects_barrier()
    # Each tick t is evaluated on the sum 0+...+t and its aux 10 t.
    np.testing.assert_array_equal(rows[:3], [[0, 0, 0], [1, 1, 10], [2, 3, 20]])
    assert int(count) == 3
    assert len(seen) == 2


# Contract of ``progress`` (build_chunked_train's and reporting_chunk's
# docstrings): it is called per member each time a piece of a chunk has
# trained, with the fraction of the call's ticks done, 1.0 after the last,
# once the piece has trained (up to a tick early from inside the chunk). A
# chunk's pieces are of one length, the divisor of its length nearest the
# call's ticks / progress_reports (a hundred in these toys), at least a
# quarter of that, or the whole chunk without one; the ticks, evaluations
# and states are those of the run without it. Both ways of reporting keep
# it: from inside the chunk's program (reports_inside=True) or between its
# pieces (False). By default the first reports a hundred times a call, the
# second, CPU's way, twenty.
REPORT_WAYS = pytest.mark.parametrize(
    "reports_inside", [True, False], ids=["inside", "between"]
)


@REPORT_WAYS
def test_a_run_reporting_progress_runs_and_evaluates_as_one_without_it(
    reports_inside,
):
    """Catches reporting ticks that skip or repeat a tick, or an evaluation
    moved off its tick: the rows and sums would differ from the run without
    progress (test_chunks_evaluate_after_each_due_tick_...)."""
    reports = []
    train = make_chunked_toy(
        8,
        progress=lambda *report: reports.append(report),
        reports_inside=reports_inside,
    )
    state, (rows, count) = jax.vmap(train)(
        jax.random.split(jax.random.PRNGKey(0), 2), jnp.arange(2)
    )
    jax.effects_barrier()
    expected = [[2, 3, 20], [5, 15, 50], [-1, -1, -1], [-1, -1, -1]]
    np.testing.assert_array_equal(rows, [expected, expected])
    np.testing.assert_array_equal(count, [2, 2])
    np.testing.assert_array_equal(state["sum"], [28, 28])
    # 8 ticks, under the hundred reports a call aims for: pieces of a tick,
    # each member's fraction done after each.
    for member in (0, 1):
        done = [d for d, index in reports if index == member]
        assert done == [tick / 8 for tick in range(1, 9)]


@REPORT_WAYS
def test_a_resumed_run_reports_the_fraction_of_its_own_call(reports_inside):
    """Catches a fraction counted from tick 0 on a resume: after ticks 4..8
    of a call resumed at tick 4, it would pass 1 before the call ends."""
    reports = []
    train = make_chunked_toy(
        5,
        progress=lambda *report: reports.append(report),
        reports_inside=reports_inside,
    )
    train(
        jax.random.PRNGKey(0),
        initial_state={"sum": jnp.int32(6)},
        resume_from_state=True,
        iteration_offset=jnp.int32(4),
    )
    jax.effects_barrier()
    assert reports == [(tick / 5, None) for tick in range(1, 6)]


@pytest.mark.parametrize(
    "num_updates, every, done",
    [
        # 1M steps of 2,048-step rollouts, evaluated every 49 (100,352
        # steps): 9 chunks of 49 and a last of 47. A hundredth of the call is
        # 4.88 ticks; 49's nearest divisor is 7, and 47, a prime, reports at
        # its end only.
        (488, 49, [7 * k for k in range(1, 64)] + [488]),
        # Evaluated every 100 ticks of 1,000: a report every 10.
        (1_000, 100, [10 * k for k in range(1, 101)]),
        # Chunks of 97, a prime with no divisor within a quarter of a
        # hundredth of the call (9.7): a report at each chunk's end, where
        # pieces of a tick would make 970.
        (970, 97, [97 * k for k in range(1, 11)]),
    ],
)
@REPORT_WAYS
def test_a_chunk_reports_after_each_piece_of_its_ticks(
    num_updates, every, done, reports_inside
):
    """Catches reports at the chunks' ends only (the bar would wait for each
    evaluation), pieces of a tick in a chunk with no divisor near a hundredth
    of the call (a report per tick), reports at the pieces' first ticks
    instead of their last, and a tick skipped or repeated (the sum would
    differ)."""
    reports = []
    train = make_chunked_toy(
        num_updates, every, lambda *r: reports.append(r), reports_inside
    )
    state, _ = train(jax.random.PRNGKey(0))
    jax.effects_barrier()
    assert reports == [(ticks / num_updates, None) for ticks in done]
    assert state["sum"] == num_updates * (num_updates - 1) // 2  # 0+1+...


@pytest.mark.parametrize(
    "reports_inside, count",
    [(False, 20), (True, 100)],
    ids=["between, CPU's way", "inside"],
)
def test_each_way_reports_its_own_count_a_call(reports_inside, count):
    """Catches the reports between pieces, CPU's way, coming a hundred times
    a call: there each costs two dispatches, a few milliseconds of Python
    under the seed vmap taken from the cores that train (DQN's chunks took
    30% longer at the bench's size); and the reports from inside a chunk
    thinned with them, where more reports cost about nothing. 1,000 ticks in
    chunks of 100: pieces of 50 (1,000 / 20) or of 10 (1,000 / 100)."""
    reports = []
    train = make_chunked_toy(
        1000,
        every=100,
        progress=lambda *report: reports.append(report),
        reports_inside=reports_inside,
        progress_reports=None,
    )
    train(jax.random.PRNGKey(0))
    jax.effects_barrier()
    assert reports == [(k / count, None) for k in range(1, count + 1)]


@REPORT_WAYS
def test_a_report_comes_once_the_ticks_it_counts_have_trained(reports_inside):
    """Catches a report that runs ahead of the training it counts: one that
    waits on nothing the training computes can run as soon as its program
    starts (the chunk's end reported inside the chunk, behind an
    optimisation barrier over its state, came before the chunk's ticks).
    Each tick tells the host it ran. A report of ``done`` ticks between the
    pieces comes after all of them; from inside the chunk it shares its
    last tick's loop turn, so it may come before that tick's own message,
    never before the one of the tick before."""
    events = []
    train = make_chunked_toy(
        40,
        every=20,
        progress=lambda done, index: events.append(("report", round(done * 40))),
        reports_inside=reports_inside,
        on_tick=lambda tick: events.append(("tick", int(tick))),
    )
    train(jax.random.PRNGKey(0))
    jax.effects_barrier()
    early = 1 if reports_inside else 0
    ticks_heard, reported = set(), []
    for kind, value in events:
        if kind == "tick":
            ticks_heard.add(value)
        else:
            assert set(range(value - early)) <= ticks_heard
            reported.append(value)
    assert reported == list(range(1, 41))  # 40 ticks: a report after each


@CHUNK_WAYS
def test_a_resumed_chunked_run_evaluates_on_absolute_ticks(loops):
    """Catches a resume whose chunks restart at tick 0: it would evaluate
    after ticks 2 and 5 of the call, not after absolute ticks 5 and 8."""
    train = make_chunked_toy(5, loops=loops)
    state = {"sum": jnp.int32(6)}  # ticks 0..3 ran: 0+1+2+3
    state, (rows, count) = train(
        jax.random.PRNGKey(0),
        initial_state=state,
        resume_from_state=True,
        iteration_offset=jnp.int32(4),
    )
    # Ticks 4..8 run; 5 and 8 are due: sums 6+4+5 = 15 and 15+6+7+8 = 36.
    np.testing.assert_array_equal(rows[:2], [[5, 15, 50], [8, 36, 80]])
    assert int(count) == 2
    assert int(state["sum"]) == 36


@CHUNK_WAYS
def test_a_chunked_run_updates_its_replay_in_place_through_its_evaluations(loops):
    """Catches an evaluation that returns a copy of the state it reads: each
    one would hold the replay twice (DreamerV3's replay in host memory ran out
    of its 64 GB pool there), and the run would end on another buffer."""

    def tick_fn(state, index, tick):
        del index  # a replay-like write: slot ``tick`` holds ``tick``
        return {"replay": state["replay"].at[tick].set(tick)}, 10 * tick

    def log_fn(state, aux, out, index, tick):
        del aux, index
        rows, count = out
        return state, (rows.at[count].set(state["replay"][tick]), count + 1)

    train = build_chunked_train(
        init_fn=lambda key, index: {"replay": jnp.full((1 << 16,), -1, jnp.int32)},
        tick_fn=tick_fn,
        log_fn=log_fn,
        due=lambda ticks: (ticks + 1) % 3 == 0,
        num_updates=8,
        carry_out=lambda state, index: (jnp.full((4,), -1), jnp.zeros((), int)),
        loops=loops,
    )
    replay = jnp.full((1 << 16,), -1, jnp.int32)
    storage = replay.unsafe_buffer_pointer()
    state, (rows, count) = train(
        jax.random.PRNGKey(0), initial_state={"replay": replay}, resume_from_state=True
    )
    # Ticks 2 and 5 are due; each evaluation reads the slot its tick wrote.
    np.testing.assert_array_equal(rows, [2, 5, -1, -1])
    np.testing.assert_array_equal(state["replay"][:9], [0, 1, 2, 3, 4, 5, 6, 7, -1])
    assert state["replay"].unsafe_buffer_pointer() == storage


# ---------------------------------------------------------------------------
# callback_per_member: one call to the host for the members of a vmap
# ---------------------------------------------------------------------------
#
# Contract (its docstring): as jax.debug.callback(callback, *args), with the
# leaves as NumPy arrays; under a vmap the callback runs once per member, in
# the members' order, on the member's row of each batched leaf and on the
# other leaves whole, and the program calls the host once.


def host_calls(program_text: str) -> int:
    """The calls to Python a lowered program makes: its custom calls to a
    Python callback (``xla_ffi_python_cpu_callback`` on a CPU)."""
    return len(re.findall(r"custom_call @\w*python\w*callback", program_text))


def test_the_members_of_a_vmap_share_one_host_call_each_on_its_rows():
    """Catches the callback unrolled per member (JAX's own rule: a host call
    per member, each on a GPU a sync of the device), a member handed
    another's row or the rows of the wrong axis, a leaf the vmap does not
    batch cut into rows, and the members out of order."""
    calls = []

    def record(rows, shared, nothing):
        arrays = isinstance(rows["x"], np.ndarray) and isinstance(shared, np.ndarray)
        row = (rows["x"].tolist(), rows["y"].tolist(), shared.tolist(), nothing)
        calls.append((*row, arrays))

    def program(x, y, shared):
        callback_per_member(record, {"x": x, "y": y}, shared, None)

    # Four members: x on its first axis, y on its second, shared by all.
    args = (jnp.arange(4.0), jnp.arange(12).reshape(3, 4), jnp.array([7, 8]))
    batched = jax.jit(jax.vmap(program, in_axes=(0, 1, None)))
    batched(*args)
    jax.effects_barrier()
    assert calls == [
        (0.0, [0, 4, 8], [7, 8], None, True),
        (1.0, [1, 5, 9], [7, 8], None, True),
        (2.0, [2, 6, 10], [7, 8], None, True),
        (3.0, [3, 7, 11], [7, 8], None, True),
    ]
    assert host_calls(batched.lower(*args).as_text()) == 1


# ---------------------------------------------------------------------------
# final_aux_scan
# ---------------------------------------------------------------------------


def running_sum(total: jax.Array, x: jax.Array) -> tuple[jax.Array, dict]:
    """The carry adds x; the aux is the new total times 10 and the x read."""
    total = total + x
    return total, {"scaled": total * 10.0, "x": x}


@pytest.mark.parametrize(
    "length, total, scaled, x",
    # xs = 1, 2, ..., length: the total is length (length + 1) / 2 and the
    # last step reads x = length.
    [(1, 1.0, 10.0, 1.0), (2, 3.0, 30.0, 2.0), (5, 15.0, 150.0, 5.0)],
)
def test_final_aux_scan_returns_the_carry_and_the_last_steps_aux(
    length: int, total: float, scaled: float, x: float
) -> None:
    """The bugs: the second-to-last step's aux, or the last step skipped or
    run twice (the steps before it run apart from it)."""
    xs = jnp.arange(1.0, length + 1.0)
    carry, aux = jax.jit(final_aux_scan, static_argnums=(0, 2))(
        running_sum, jnp.asarray(0.0), length, xs
    )
    assert float(carry) == total
    assert (float(aux["scaled"]), float(aux["x"])) == (scaled, x)


def test_final_aux_scan_without_inputs_counts_its_steps() -> None:
    def count(steps: jax.Array, x: None) -> tuple[jax.Array, jax.Array]:
        assert x is None
        return steps + 1, steps * 100

    carry, aux = final_aux_scan(count, jnp.asarray(0), 4)
    # Four steps; the last starts from 3.
    assert (int(carry), int(aux)) == (4, 300)


# ---------------------------------------------------------------------------
# Planned ticks
# ---------------------------------------------------------------------------
#
# Contract (plan_ticks): a run of ticks, given which of them update, as its
# segments in order: ("collect", n), ("update", n) or ("groups", n, size),
# a group of size ticks updating at its last alone; None past
# MOST_TICK_SEGMENTS segments. Contract (run_planned): those ticks in order,
# each with its own tick, collecting or updating as its segment says, and
# the last tick's aux.


def updating_at(n: int, ticks: list[int]) -> np.ndarray:
    updates = np.zeros(n, bool)
    updates[ticks] = True
    return updates


@pytest.mark.parametrize(
    "n, ticks, size, layout",
    [
        # A fresh DQN run: learning_starts 20 and an update every 10 steps,
        # one env, update at ticks 19 and 29.
        (30, [19, 29], 10, (("collect", 10), ("groups", 2, 10))),
        # A call resumed 7 steps before an update: that update stands alone.
        (
            25,
            [3, 13, 23],
            10,
            (("collect", 3), ("update", 1), ("groups", 2, 10), ("collect", 1)),
        ),
        # An update every tick after a warm-up of 5 (train_frequency 1).
        (8, [5, 6, 7], 1, (("collect", 5), ("update", 3))),
        # A call inside the warm-up.
        (6, [], 10, (("collect", 6),)),
    ],
)
def test_plan_ticks_cuts_a_run_into_its_segments(
    n: int, ticks: list[int], size: int, layout: tuple
) -> None:
    """The bugs: a group that ends anywhere but at its update, or ticks
    lost or counted twice between segments."""
    assert plan_ticks(updating_at(n, ticks), size) == layout


def test_plan_ticks_leaves_uneven_updates_to_the_gate() -> None:
    """Four envs and an update every 10 steps: the updates come 3 then 2
    ticks apart (after 12, 20, 32, 40, ... steps), more segments than the
    plan takes."""
    updates = updating_at(20, [2, 4, 7, 9, 12, 14, 17, 19])
    assert plan_ticks(updates, 2) is None


def recording_tick(kind: int, first: int):
    """A tick writing kind at its place, and itself into the order."""

    def tick(state: dict, index: None, at: jax.Array) -> tuple[dict, dict]:
        del index
        recorded = {
            "kinds": state["kinds"].at[at - first].set(kind),
            "order": state["order"].at[state["count"]].set(at),
            "count": state["count"] + 1,
        }
        return recorded, {"tick": at, "kind": jnp.asarray(kind)}

    return tick


@pytest.mark.parametrize("unroll", [False, True])
@pytest.mark.parametrize(
    "layout, kinds",
    [
        (
            (("collect", 3), ("update", 1), ("groups", 2, 10), ("collect", 1)),
            [1, 1, 1, 2] + ([1] * 9 + [2]) * 2 + [1],
        ),
        # The run ending with a group: its update's aux.
        ((("collect", 2), ("groups", 2, 3)), [1, 1, 1, 1, 2, 1, 1, 2]),
    ],
)
def test_run_planned_runs_its_layout_s_ticks_in_order(
    layout: tuple, kinds: list[int], unroll: bool
) -> None:
    """The bugs: an update on another tick of its group, a tick run twice
    or skipped, a wrong tick passed, the aux of another tick."""
    first, n = 7, len(kinds)
    state = {
        "kinds": jnp.zeros(n, jnp.int32),
        "order": jnp.full(n, -1, jnp.int32),
        "count": jnp.zeros((), jnp.int32),
    }

    def run(state: dict) -> tuple[dict, dict]:
        collect, update = recording_tick(1, first), recording_tick(2, first)
        start = jnp.asarray(first, jnp.int32)
        return run_planned(collect, update, state, None, start, layout, unroll)

    state, aux = jax.jit(run)(state)
    np.testing.assert_array_equal(state["kinds"], kinds)
    np.testing.assert_array_equal(state["order"], np.arange(first, first + n))
    assert (int(aux["tick"]), int(aux["kind"])) == (first + n - 1, kinds[-1])


# Contract (plan_counts, run_counted): a run of ticks, given each tick's
# update count, run tick by tick in order, each tick making its own count
# of updates with no count read on the device; None past
# MOST_TICK_SEGMENTS segments.


@pytest.mark.parametrize("unroll", [False, True])
@pytest.mark.parametrize(
    "counts",
    [
        # DreamerV3's train ratio at an update every 4 ticks, from tick 5.
        [0] * 5 + [1, 0, 0, 0] * 3 + [1, 0],
        # Its first updating tick's share of the ratio, then 8 a tick.
        [0] * 3 + [1] + [8] * 5,
        # A call inside the warm-up.
        [0] * 6,
    ],
    ids=["groups", "two-counts", "warm-up"],
)
def test_counted_ticks_make_each_tick_s_updates_in_order(
    counts: list[int], unroll: bool
) -> None:
    """The bugs: an update a tick early or late, a stretch of ticks making
    another stretch's count, a tick run twice or skipped between
    stretches."""
    first, n = 7, len(counts)
    state = {
        "made": jnp.full(n, -1, jnp.int32),
        "order": jnp.full(n, -1, jnp.int32),
        "count": jnp.zeros((), jnp.int32),
    }

    def tick_with(count: int):
        def tick(state: dict, index: None, at: jax.Array) -> tuple[dict, None]:
            del index
            made = jax.lax.fori_loop(0, count, lambda _, k: k + 1, jnp.int32(0))
            return {
                "made": state["made"].at[at - first].set(made),
                "order": state["order"].at[state["count"]].set(at),
                "count": state["count"] + 1,
            }, None

        return tick

    layout = plan_counts(np.asarray(counts))
    assert layout is not None
    start = jnp.asarray(first, jnp.int32)
    state, _ = jax.jit(
        lambda s: run_counted(tick_with, s, None, start, layout, unroll)
    )(state)
    np.testing.assert_array_equal(state["made"], counts)
    np.testing.assert_array_equal(state["order"], np.arange(first, first + n))


def test_plan_counts_leaves_uneven_counts_to_the_ticks() -> None:
    """TD-MPC2's fixed-length schedule: a burst of 6, then 2 updates a tick
    and none on each episode's held tick. Each stretch between held ticks
    is a segment of its own, more than the plan takes: past the cap the
    ticks count their updates on the device, as before."""
    counts = np.asarray([0] * 4 + [6] + ([2] * 4 + [0]) * 3)
    assert plan_counts(counts) is None


def planned_toy_tick(updates: bool):
    """A tick adding itself to the sum, and a hundred times itself where it
    updates; its aux ten times the tick, plus one where it updates."""

    def tick(state: dict, index: None, at: jax.Array) -> tuple[dict, jax.Array]:
        del index
        gain = 100 * at if updates else at
        return {**state, "sum": state["sum"] + gain}, 10 * at + int(updates)

    return tick


@pytest.mark.parametrize("inside", [False, True], ids=["no reports", "reports inside"])
def test_planned_chunks_evaluate_as_their_ticks_say(inside: bool) -> None:
    """build_chunked_train with PlannedTicks: 8 ticks updating at 2 and 5
    (every third), evaluated after 2 and 5, run as their layouts say, the
    plan counting each chunk from the call's first tick. The gated tick_fn
    counts its runs, so a chunk left gated shows. The bugs: a chunk's layout
    counted from the wrong tick, a planned chunk run gated, the reporting
    chunk dropping the plan."""
    updates = np.array([(tick + 1) % 3 == 0 for tick in range(8)])
    collect, update = planned_toy_tick(False), planned_toy_tick(True)
    planned = PlannedTicks(
        layout=lambda begin, length: plan_ticks(updates[begin : begin + length], 3),
        run=partial(run_planned, collect, update),
    )

    def gated(state: dict, index: None, tick: jax.Array) -> tuple[dict, jax.Array]:
        del index
        return {**state, "gated": state["gated"] + 1}, 10 * tick

    def log_fn(state, aux, out, index, tick):
        del index
        rows, count = out
        return state, (
            rows.at[count].set(jnp.stack([tick, state["sum"], aux])),
            count + 1,
        )

    reports: list = []
    train = build_chunked_train(
        init_fn=lambda key, index: {
            "sum": jnp.zeros((), jnp.int32),
            "gated": jnp.zeros((), jnp.int32),
        },
        tick_fn=gated,
        log_fn=log_fn,
        due=lambda ticks: (ticks + 1) % 3 == 0,
        num_updates=8,
        carry_out=lambda state, index: (
            jnp.full((3, 3), -1, jnp.int32),
            jnp.zeros((), jnp.int32),
        ),
        progress=(lambda done, index: reports.append(done)) if inside else None,
        reports_inside=inside,
        loops=False,
        planned=planned,
    )
    state, (rows, count) = train(jax.random.PRNGKey(0))
    jax.effects_barrier()
    # After tick 2: 0 + 1 + 100*2 = 201, its aux 10*2 + 1; after tick 5:
    # 201 + 3 + 4 + 100*5 = 708; at the end 708 + 6 + 7 = 721.
    np.testing.assert_array_equal(rows, [[2, 201, 21], [5, 708, 51], [-1, -1, -1]])
    assert (int(count), int(state["sum"]), int(state["gated"])) == (2, 721, 0)
    if inside:
        assert reports[-1] == 1.0

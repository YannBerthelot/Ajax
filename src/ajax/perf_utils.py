"""Shared JAX-pure performance helpers for Ajax agents.

Patterns the perf audits found across agents (PERFORMANCE_LOG.md),
written once so a fix lands in one place instead of in every agent's
training files.
"""

import math
import warnings
from functools import partial
from typing import Any, Callable, NamedTuple, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from ajax.interrupt import StopRequest

#: About how many times a call reports its progress (build_chunked_train's
#: progress) from inside its chunks, on accelerators: a bar that moves every
#: hundredth of the run.
PROGRESS_REPORTS = 100
#: The same between pieces of the chunks, on CPU. There each report costs
#: two dispatches, a few milliseconds of Python under the seed vmap, taken
#: from the cores that train: at the bench's size, DQN's chunks took 30%
#: longer with a hundred reports a call, and 7% longer with twenty.
CPU_PROGRESS_REPORTS = 20
#: The most segments a planned run of ticks (plan_ticks) is cut into; one
#: that would take more gates its updates tick by tick.
MOST_TICK_SEGMENTS = 6

#: A run of ticks whose updates are known before it runs (plan_ticks): its
#: segments in order, each ("collect", n), n ticks that collect only;
#: ("update", n), n ticks that also update; or ("groups", n, size), n groups
#: of size ticks, of which the last updates.
TickLayout = tuple


def plan_ticks(updates: np.ndarray, size: int) -> Optional[TickLayout]:
    """The layout of a run of ticks updating where updates (a bool per
    tick) says, size the ticks from one update to the next: groups where
    the updates come every size ticks, runs of ticks that collect only
    or that all update elsewhere. None where that takes more than
    MOST_TICK_SEGMENTS segments (updates at uneven intervals, as
    when n_envs does not divide the update period): the ticks then gate
    their updates one by one, with a lax.cond each."""
    n = len(updates)
    updating, idle = np.flatnonzero(updates), np.flatnonzero(~updates)

    def first_at_or_after(ticks: np.ndarray, i: int) -> int:
        k = int(np.searchsorted(ticks, i))
        return int(ticks[k]) if k < len(ticks) else n

    def group_at(i: int) -> bool:
        return (
            size > 1
            and i + size <= n
            and bool(updates[i + size - 1])
            and not updates[i : i + size - 1].any()
        )

    segments: list = []
    i = 0
    while i < n:
        if group_at(i):
            j = i
            while group_at(j):
                j += size
            segments.append(("groups", (j - i) // size, size))
        elif updates[i]:
            # A run of updating ticks: no group starts inside it.
            j = first_at_or_after(idle, i)
            segments.append(("update", j - i))
        else:
            # Ticks that collect only, up to the next update or the start of
            # the group that ends with it.
            j = first_at_or_after(updating, i)
            if size > 1 and j < n and j - size + 1 > i:
                j -= size - 1
            segments.append(("collect", j - i))
        if len(segments) > MOST_TICK_SEGMENTS:
            return None
        i = j
    return tuple(segments)


def run_planned(
    collect: Callable[[Any, Any, Any], Tuple[Any, Any]],
    update: Callable[[Any, Any, Any], Tuple[Any, Any]],
    agent_state: Any,
    index: Any,
    first_tick: Any,
    layout: TickLayout,
    unroll: bool = False,
    after: Optional[Callable[[Any], None]] = None,
    keep_aux: bool = True,
) -> Tuple[Any, Any]:
    """The ticks of layout from first_tick on, each segment a scan:
    collect and update, (agent_state, index, tick) ->
    (agent_state, aux), for its ticks that collect only and those that
    also update. Returns the state and the last tick's aux (None without
    keep_aux). after(tick) runs after each tick (the progress
    reports).

    A group's ticks before its update are an inner scan, or with unroll
    one after another in its body: on a GPU the inner scan's loop runs from
    the host, the unrolled ticks in the group's CUDA graph, faster but
    compiled for longer. PERFORMANCE_REPORT.md, "Ticks in groups"."""

    def tick_of(
        step: Callable[[Any, Any, Any], Tuple[Any, Any]],
    ) -> Callable[[Any, Any], Tuple[Any, Any]]:
        def tick(state: Any, at: Any) -> Tuple[Any, Any]:
            state, aux = step(state, index, at)
            if after is not None:
                after(at)
            return state, aux

        return tick

    collect_tick, update_tick = tick_of(collect), tick_of(update)

    def scan_ticks(body: Callable, state: Any, starts: Any) -> Any:
        def step(carry: Any, at: Any) -> Tuple[Any, None]:
            return body(carry, at)[0], None

        return jax.lax.scan(step, state, starts)[0]

    def scan_groups_keeping_aux(body: Callable, state: Any, starts: Any) -> Any:
        # A group's metrics are its update's, which a logging run keeps on
        # the state anyway (last_update_metrics): carried, they cost no
        # more, and no group compiles twice, as final_aux_scan would.
        shape = jax.eval_shape(body, state, starts[0])[1]
        none_yet = jax.tree.map(lambda s: jnp.zeros(s.shape, s.dtype), shape)

        def step(carry: Any, at: Any) -> Tuple[Any, None]:
            return body(carry[0], at), None

        return jax.lax.scan(step, (state, none_yet), starts)[0]

    def group_of(size: int) -> Callable[[Any, Any], Tuple[Any, Any]]:
        def group(state: Any, start: Any) -> Tuple[Any, Any]:
            if unroll:
                for offset in range(size - 1):
                    state = collect_tick(state, start + offset)[0]
            else:
                state = scan_ticks(collect_tick, state, start + jnp.arange(size - 1))
            return update_tick(state, start + size - 1)

        return group

    aux = None
    start = first_tick
    for position, segment in enumerate(layout):
        kind, count = segment[0], segment[1]
        if kind == "groups":
            size = segment[2]
            body, starts = group_of(size), start + size * jnp.arange(count)
            start = start + size * count
        else:
            body = update_tick if kind == "update" else collect_tick
            starts, start = start + jnp.arange(count), start + count
        if position < len(layout) - 1 or not keep_aux:
            agent_state = scan_ticks(body, agent_state, starts)
        elif kind == "groups":
            agent_state, aux = scan_groups_keeping_aux(body, agent_state, starts)
        else:
            agent_state, aux = final_aux_scan(body, agent_state, count, starts)
    return agent_state, aux


def ticks_in(layout: TickLayout) -> int:
    """The ticks of a plan_ticks layout."""
    return sum(s[1] * s[2] if s[0] == "groups" else s[1] for s in layout)


def plan_counts(counts: np.ndarray) -> Optional[tuple]:
    """The layout of a run of ticks making counts[i] updates on tick i:
    stretches of ticks whose updating ticks make one count, each a pair
    (count, plan_ticks' layout of where it updates, with size the spacing
    of its updates where that is even). A stretch ends before the first
    updating tick of another count. None where that takes more than
    MOST_TICK_SEGMENTS segments in all."""
    updating = np.flatnonzero(counts)
    changes = updating[1:][counts[updating[1:]] != counts[updating[:-1]]]
    stretches, segments, begin = [], 0, 0
    for end in [*changes.tolist(), len(counts)]:
        part = counts[begin:end]
        at = np.flatnonzero(part)
        spacing = np.diff(at)
        even = len(spacing) > 0 and bool((spacing == spacing[0]).all())
        layout = plan_ticks(part > 0, int(spacing[0]) if even else 1)
        if layout is None or segments + len(layout) > MOST_TICK_SEGMENTS:
            return None
        segments += len(layout)
        stretches.append((int(part[at[0]]) if len(at) else 0, layout))
        begin = end
    return tuple(stretches)


def run_counted(
    tick_with: Callable[[int], Callable[[Any, Any, Any], Tuple[Any, Any]]],
    agent_state: Any,
    index: Any,
    first_tick: Any,
    layout: tuple,
    unroll: bool = False,
    after: Optional[Callable[[Any], None]] = None,
    keep_aux: bool = True,
) -> Tuple[Any, Any]:
    """The ticks of plan_counts' layout from first_tick on, each stretch as
    run_planned runs it: tick_with(0) its ticks that collect only,
    tick_with(count) those that update, each (agent_state, index, tick)
    -> (agent_state, aux). Returns the state and the last tick's aux."""
    aux = None
    for position, (count, ticks) in enumerate(layout):
        agent_state, aux = run_planned(
            tick_with(0),
            tick_with(count),
            agent_state,
            index,
            first_tick,
            ticks,
            unroll=unroll,
            after=after,
            keep_aux=keep_aux and position == len(layout) - 1,
        )
        first_tick = first_tick + ticks_in(ticks)
    return agent_state, aux


class PlannedTicks(NamedTuple):
    """Ticks whose updates are known before the run (TrainLoop.off_policy):
    layout(begin, length), on the host, the layout of the call's ticks
    begin to begin + length - 1, counted from its first (None: tick
    by tick, gating each update); run(agent_state, index, first_tick,
    layout, after) those ticks (run_planned)."""

    layout: Callable[[int, int], Optional[TickLayout]]
    run: Callable[..., Tuple[Any, Any]]


def start_state(
    init_fn: Callable[[Any, Any], Any],
    resume_transform: Callable[[Any, Any], Any] | None,
    key: Any,
    index: Any,
    initial_state: Any,
    resume_from_state: bool,
) -> Any:
    """A train call's first state: init_fn(key, index) on a fresh run;
    on a resumed one, the state passed in, through resume_transform when
    given."""
    if not resume_from_state:
        return init_fn(key, index)
    agent_state = initial_state
    if resume_transform is not None:
        agent_state = resume_transform(agent_state, key)
    return agent_state


def build_resumable_train(
    *,
    init_fn: Callable[[Any, Any], Any],
    make_scan_fn: Callable[..., Callable[..., Tuple[Any, Any]]],
    num_updates: int,
    resume_transform: Callable[[Any, Any], Any] | None = None,
    carry_out: Callable[[Any, Any], Any] | None = None,
    run_ticks: Callable[[Any, Any, Any], Any] | None = None,
) -> Callable:
    """Build the canonical init-or-resume + lax.scan inner train fn.

    Every Ajax agent shares this skeleton, written once here so it cannot
    drift between agents: build a fresh agent_state with init_fn
    (its one-shot initialisation included, so a continued run does not
    re-run it) or, with resume_from_state=True, reuse the
    initial_state handed in from a checkpoint; then jax.lax.scan
    the per-iteration body num_updates times, its input the iteration
    index. Each agent's make_train keeps its own setup (networks,
    optimisers, action pipeline, logging) and hands the pieces over.

    The returned train function has the signature

        train(key, index=None, initial_state=None, resume_from_state=False,
              iteration_offset=0, shared=None)

    and is jitted with resume_from_state static (the init-fresh vs
    load-from-checkpoint branch is dead-code-eliminated) and
    initial_state donated: XLA reuses the incoming agent-state buffers
    on the resume path, saving one agent state of peak memory (donating
    None, the init path, is a no-op).

    The scan input is the iteration index iteration_offset +
    arange(num_updates): a resumed run passes the number of iterations
    already done so the body sees *absolute* iteration indices and every
    schedule computed from them (seed phase, update bursts, static resets,
    logging cadence) continues instead of restarting. A passed offset is a
    traced scalar (one compilation serves every offset) and must be
    unbatched -- pass it through jax.vmap with in_axes=None -- so
    the index, and every predicate derived from it, stays unbatched under
    the seed vmap. The default (the Python int 0, not passed) adds nothing
    to the program.

    shared is an optional pytree the body reads but never carries -- an
    offline dataset, say -- handed to make_scan_fn as the keyword
    argument shared (only when it is not None, so builders that do
    not take it are unchanged). Pass it through the seed vmap with
    in_axes=None: it then enters the compiled program once, as an
    argument shared by every seed. Closing over it instead would bake it into
    the program as a constant (HLO bloat, a recompilation per dataset), and
    a batched argument would copy it per seed.

    Args:
        init_fn: (key, index) -> agent_state. Builds a fresh agent
            state. Called only on the fresh-init path. index is the
            per-seed index (or None); agents that don't need it
            simply ignore it.
        make_scan_fn: a *builder*
            (agent_state, resume_from_state, key, index) -> body of
            the per-iteration body (carry, x) -> (carry, aux), invoked
            once at trace time, after init/resume is resolved, so the body
            can be finished from the resolved state, branch on whether
            this is a resume, or use the per-call key / per-seed
            index or the shared input (passed as shared= when
            given).
        num_updates: number of scan iterations (static int).
        resume_transform: optional one-shot (agent_state, key) ->
            agent_state applied on the resume path only (e.g.
            re-initialising the optimizer for a new curriculum stage while
            keeping the learned parameters).
        carry_out: optional (agent_state, index) -> out, the initial
            value of an output the body writes into as it goes (in place)
            instead of stacking one per iteration. The body then maps
            ((agent_state, out), x) to ((agent_state, out), None)
            and train returns the final (agent_state, out).
        run_ticks: optional (agent_state, index, first_tick) ->
            agent_state, the call's iterations from first_tick on in
            place of the scan of make_scan_fn's body: planned ticks
            (PlannedTicks). train then returns
            (agent_state, None).
    """

    @partial(
        jax.jit,
        static_argnames=("resume_from_state",),
        donate_argnames=("initial_state",),
    )
    def train(
        key: Any,
        index: Any = None,
        initial_state: Any = None,
        resume_from_state: bool = False,
        iteration_offset: Any = 0,
        shared: Any = None,
    ) -> Tuple[Any, Any]:
        agent_state = start_state(
            init_fn, resume_transform, key, index, initial_state, resume_from_state
        )
        if run_ticks is not None:
            first = jnp.asarray(iteration_offset, jnp.arange(0).dtype)
            return run_ticks(agent_state, index, first), None

        if shared is None:
            body = make_scan_fn(agent_state, resume_from_state, key, index)
        else:
            body = make_scan_fn(
                agent_state, resume_from_state, key, index, shared=shared
            )

        # The body receives the (unbatched) iteration index as its scan input:
        # a body that gates periodic work on it gets a predicate that stays a
        # real lax.cond under vmap, unlike anything derived from the
        # (possibly batched, on resume) agent state.
        iterations = jnp.arange(num_updates)
        if not (isinstance(iteration_offset, int) and iteration_offset == 0):
            iterations = jnp.asarray(iteration_offset, iterations.dtype) + iterations
        if carry_out is None:
            return jax.lax.scan(body, agent_state, iterations, length=num_updates)
        carry = (agent_state, carry_out(agent_state, index))
        carry, _ = jax.lax.scan(body, carry, iterations, length=num_updates)
        return carry

    return train


def build_chunked_train(
    *,
    init_fn: Callable[[Any, Any], Any],
    tick_fn: Callable[[Any, Any, Any], Tuple[Any, Any]],
    log_fn: Callable[[Any, Any, Any, Any, Any], Tuple[Any, Any]],
    due: Callable[[np.ndarray], np.ndarray],
    num_updates: int,
    carry_out: Callable[[Any, Any], Any],
    resume_transform: Callable[[Any, Any], Any] | None = None,
    progress: Optional[Callable[[float, Any], None]] = None,
    reports_inside: Optional[bool] = None,
    progress_reports: Optional[int] = None,
    loops: Optional[bool] = None,
    planned: Optional[PlannedTicks] = None,
    stop: Optional[StopRequest] = None,
    check: Callable[[Any], None] = lambda _: None,
) -> Callable:
    """build_resumable_train's train with the evaluations between
    chunks of ticks, as Brax trains: the ticks up to the next one that
    evaluates are one jitted program of tick_fn's ticks, and log_fn
    runs on the state the chunk ends with, as a program of its own. The
    training program then holds no evaluation, which slowed every tick of it
    (about 4% for SAC on MuJoCo Warp, evaluations aside); the states, and so
    the evaluations, are those of one scan.

    tick_fn(agent_state, index, tick) -> (agent_state, aux) is one tick,
    tick its absolute, unbatched index. log_fn(agent_state, aux, out,
    index, tick) -> (agent_state, out) evaluates after the tick it is given,
    reading the tick's aux, and writes into out, which starts as
    carry_out(agent_state, index). due(ticks), of a NumPy array of
    absolute ticks, marks those after which log_fn runs: it must be known
    before the run, so the chunks are. A chunk is a scan of its ticks, and
    each chunk length compiles once; they are one or two when the
    evaluations come every so many ticks or steps. loops True trains
    every chunk with one program for any length (ticks_in_a_loop),
    False with the scans; by default a call on CPU whose chunks have more
    than one length takes the loop, so that a last chunk shorter than the
    others compiles no program of its own while the earlier ones train, and
    every other call takes the scans. The start, every chunk and every evaluation take the state by
    donation, so a run updates one copy of it in place.

    The evaluation compiles once too: the start hands the first chunk its
    state, and the first evaluation its out, laid out as every later one
    gets them.

    progress(done, index), when given, is called in the training process
    as training goes on, about progress_reports times a call, with the
    fraction of the call's ticks done (1.0 after the last) and the member's
    index (reporting_chunk): after each piece of a chunk, the
    pieces of one length, the divisor of the chunk's length nearest the
    call's ticks / progress_reports (the whole chunk when none is near,
    a prime length). With reports_inside each chunk reports from inside
    its program, else between its pieces, each piece trained as a chunk is
    without reports: by default inside on accelerators and between on CPU,
    where a program that calls the host runs synchronously. Between reports
    loops then goes by the pieces' lengths. progress_reports
    defaults to PROGRESS_REPORTS inside and
    CPU_PROGRESS_REPORTS between. Either way the ticks and the
    evaluations stay those of the run without reports.

    With planned (PlannedTicks), a chunk or a piece of one
    whose ticks it lays out runs them so, its layout compiled with its
    length; the loop (ticks_in_a_loop) runs tick_fn's ticks.

    With stop (ajax.interrupt.StopRequest) each chunk trains in
    its pieces, each one waited for, and the train returns after the first
    piece the stop asks to stop after (a signal, a save due), its last tick
    stop.stopped_at, the evaluation due on that tick done: a call
    resuming the state goes on as the run would have.

    check(agent_state) reads the state after each chunk (each piece with
    stop), before its evaluation and before a save could take it: it
    raises to end a run that is no longer sound.

    The train function has build_resumable_train's signature but shared,
    and returns (agent_state, out). It is a Python loop over jitted
    programs: vmap it over the seeds or call it per seed, as
    ActorCritic.train does. Jitting it whole would put every chunk into
    one program, and it reads iteration_offset as a number.
    """

    @partial(
        jax.jit,
        static_argnames=("resume_from_state",),
        donate_argnames=("initial_state",),
    )
    def start(key: Any, index: Any, initial_state: Any, resume_from_state: bool) -> Any:
        agent_state = start_state(
            init_fn, resume_transform, key, index, initial_state, resume_from_state
        )

        def tick_then_evaluate(carry: Any, tick: Any) -> Tuple[Any, None]:
            agent_state, aux = tick_fn(carry[0], index, tick)
            return log_fn(agent_state, aux, carry[1], index, tick), None

        # A scan of no ticks returns the state and out unchanged, laid out as
        # the loop carries them, so that the first chunk and evaluation run
        # the programs every later one runs, each compiled once, not twice.
        # Fresh, they hold constants (an optimiser's zeros, a replay's, the
        # rows' NaN): under the seed vmap one value the members share, where
        # a chunk returns them per member; and Python floats (gymnax
        # Pendulum's last torque), weakly typed, where a chunk returns them
        # strongly typed. A scan's carry takes the layout its body gives it:
        # vmap batches it where the body does, and the scan promotes its weak
        # types. With no tick nothing runs, and XLA drops the empty loop.
        carry = (agent_state, carry_out(agent_state, index))
        carry, _ = jax.lax.scan(tick_then_evaluate, carry, jnp.arange(0))
        return carry

    # The state is donated: a chunk updates the replay in place instead of
    # holding two copies of it.
    @partial(jax.jit, static_argnames=("length", "layout"), donate_argnums=(0,))
    def chunk(
        agent_state: Any,
        index: Any,
        first_tick: Any,
        length: int,
        layout: Optional[TickLayout] = None,
    ) -> Any:
        if layout is not None and planned is not None:
            return planned.run(agent_state, index, first_tick, layout)
        ticks = first_tick + jnp.arange(length)
        return final_aux_scan(
            lambda state, tick: tick_fn(state, index, tick), agent_state, length, ticks
        )

    in_a_loop = ticks_in_a_loop(tick_fn)
    on_cpu = jax.default_backend() == "cpu"

    # So are the evaluation's state and rows: it returns the state it reads,
    # which without donation is a copy of all of it, replay included
    # (DreamerV3's replay in host memory ran out of its 64 GB pool there).
    log = jax.jit(log_fn, donate_argnums=(0, 2))
    if reports_inside is None:
        reports_inside = not on_cpu
    if progress_reports is None:
        progress_reports = PROGRESS_REPORTS if reports_inside else CPU_PROGRESS_REPORTS
    reporting = (
        None
        if progress is None
        else reporting_chunk(tick_fn, progress, num_updates, reports_inside, planned)
    )

    def train(
        key: Any,
        index: Any = None,
        initial_state: Any = None,
        resume_from_state: bool = False,
        iteration_offset: Any = 0,
    ) -> Tuple[Any, Any]:
        first = int(iteration_offset)
        ticks = np.arange(first, first + num_updates)
        evaluates = set(ticks[np.asarray(due(ticks), dtype=bool)].tolist())
        agent_state, out = start(key, index, initial_state, resume_from_state)
        ends = sorted(evaluates.union(ticks[-1:].tolist()))
        begins = [first] + [end + 1 for end in ends[:-1]]
        lengths = [end - begin + 1 for begin, end in zip(begins, ends, strict=False)]
        # With reports a chunk reports after each piece of it, of one length.
        pieces = lengths
        if reporting is not None:
            share = num_updates / progress_reports
            pieces = [nearest_divisor(length, share) for length in lengths]
        one_program = loops
        if one_program is None:
            # A program trains a piece (a whole chunk without reports); with
            # one length of them the loop saves no compile (ticks_in_a_loop
            # says what it costs).
            one_program = on_cpu and len(set(pieces)) > 1

        # Ticks first_tick to last_tick as one program, keeping the last
        # one's aux: a chunk, or a piece of one between reports.
        def train_ticks(agent_state: Any, first_tick: int, last_tick: int) -> Any:
            if one_program:
                return in_a_loop(agent_state, index, first_tick, last_tick)
            length = last_tick - first_tick + 1
            layout = (
                None if planned is None else planned.layout(first_tick - first, length)
            )
            return chunk(agent_state, index, first_tick, length, layout)

        def trained(agent_state: Any, begin: int, end: int, piece: int) -> Any:
            if reporting is None:
                return train_ticks(agent_state, begin, end)
            # A stop's piece reports in the report's pieces where they divide it.
            length = end - begin + 1
            piece = piece if length % piece == 0 else length
            return reporting(agent_state, index, begin, end, piece, first, train_ticks)

        if stop is not None:
            stop.plan(lengths, first)
        for begin, end, piece in zip(begins, ends, pieces, strict=False):
            cuts = [(begin, end)] if stop is None else stop.pieces(begin, end)
            for cut_begin, cut_end in cuts:
                with warnings.catch_warnings():
                    # A leaf a chunk or an evaluation leaves as it was (the
                    # parameters before the first update) is passed through,
                    # not copied, so its donated buffer has no use.
                    warnings.filterwarnings(
                        "ignore", message="Some donated buffers were not usable"
                    )
                    if stop is not None:
                        stop.begin()
                    agent_state, aux = trained(agent_state, cut_begin, cut_end, piece)
                    check(agent_state)
                    length = cut_end - cut_begin + 1
                    stops = stop is not None and stop.trained(agent_state, length)
                    if cut_end in evaluates:
                        agent_state, out = log(agent_state, aux, out, index, cut_end)
                if stop is not None and stops and cut_end < ticks[-1]:
                    stop.stopped_at = cut_end
                    return agent_state, out
        return agent_state, out

    return train


def ticks_in_a_loop(
    tick_fn: Callable[[Any, Any, Any], Tuple[Any, Any]],
) -> Callable[[Any, Any, Any, Any], Tuple[Any, Any]]:
    """train_ticks(agent_state, index, first_tick, last_tick) ->
    (agent_state, aux): ticks first_tick to last_tick of
    tick_fn as one jitted program for any number of them, the state
    donated. The ticks but the last run in a fori_loop with traced
    bounds, keeping no aux, and the last apart, keeping its own, as
    final_aux_scan lays out a scan.

    A scan compiles once per length: a run whose last chunk was shorter than
    the others compiled it while the earlier chunks trained, Python tracing
    it and XLA compiling it on the cores they trained on (PQN's chunks at
    agent_bench's size took 1.3 to 6 times as long then). On CPU the loop
    trains as fast as a scan of the ticks: its body compiles to the scan's
    instructions but for the bound it carries. It saves nothing where a
    run's chunks have one length, and compiles a tick twice where a one-tick
    chunk's program is the tick alone: APO's and PPO's runs, of one-tick
    chunks, took 23% and 29% longer in it at agent_bench's size. On a GPU a
    loop with traced bounds goes back to the host every tick, which a scan
    does not: on an L40S SAC's chunks of 200 ticks trained 5.7 times slower
    in one. PERFORMANCE_REPORT.md, "The chunk's scan and the bar's loops"."""
    tick_dtype = jnp.arange(0).dtype  # a scan's ticks' (first_tick + arange)

    @partial(jax.jit, donate_argnums=(0,))
    def train_ticks(
        agent_state: Any, index: Any, first_tick: Any, last_tick: Any
    ) -> Any:
        first = jnp.asarray(first_tick, tick_dtype)
        last = jnp.asarray(last_tick, tick_dtype)
        agent_state = jax.lax.fori_loop(
            first, last, lambda tick, state: tick_fn(state, index, tick)[0], agent_state
        )
        return tick_fn(agent_state, index, last)

    return train_ticks


def reporting_chunk(
    tick_fn: Callable[[Any, Any, Any], Tuple[Any, Any]],
    progress: Callable[[float, Any], None],
    num_updates: int,
    inside: bool,
    planned: Optional[PlannedTicks] = None,
) -> Callable:
    """build_chunked_train's chunk as reporting(agent_state, index,
    first_tick, last_tick, piece, call_first, train_ticks), calling
    progress(done / num_updates, index) in the training process each time
    piece more of its ticks have trained (piece divides the chunk's
    length), with done the call's ticks so far (from call_first, its
    first tick). Under the seed vmap the members share each call to the
    host, then progress is called once per member.

    inside: the chunk stays one scan of its ticks, as without reports,
    and a tick that ends a piece calls the host under a cond, in that tick's
    loop turn, so in order and up to a tick early. Otherwise each piece is
    one program, train_ticks(agent_state, first_tick, last_tick) ->
    (agent_state, aux), the caller's: the chunk's aux is its last piece's.
    A small program after the chunk, or after each piece, takes a leaf of
    the state that returns, so it reports once that has trained. Why the two
    ways, and not barriers or a call per member: "Evaluation and logging" in
    docs/developer/architecture.md. Inside, a chunk planned lays out
    (PlannedTicks) runs its ticks so, each still reporting where it
    ends a piece."""

    def reported(done: Any, index: Any) -> None:
        members = [None] if index is None else np.ravel(index).tolist()
        for member in members:
            progress(int(done) / num_updates, member)

    @jax.custom_batching.custom_vmap
    def report(done: Any, index: Any) -> None:
        jax.debug.callback(reported, done, index)

    @report.def_vmap
    def report_members(axis_size: int, in_batched: Any, done: Any, index: Any) -> Any:
        # The members a vmap trains side by side are at the same tick: one call
        # to the host for all of them, where JAX makes one per member, each a
        # sync of the device.
        del axis_size, in_batched
        jax.debug.callback(reported, done, index)
        return None, None

    @partial(jax.jit, keep_unused=True)
    def report_after(after: Any, done: Any, index: Any) -> None:
        del after  # an input only: the program waits for it
        report(done, index)

    def reported_after(agent_state: Any, done: int, index: Any) -> None:
        report_after(min(jax.tree.leaves(agent_state), key=np.size), done, index)

    @partial(
        jax.jit, static_argnames=("length", "piece", "layout"), donate_argnums=(0,)
    )
    def reporting_scan(
        agent_state: Any,
        index: Any,
        first_tick: Any,
        length: int,
        piece: int,
        call_first: Any,
        layout: Optional[TickLayout] = None,
    ) -> Any:
        def report_if_due(tick: Any) -> None:
            trained = tick - first_tick + 1
            jax.lax.cond(
                (trained % piece == 0) & (trained < length),
                lambda done: report(done, index),
                lambda _: None,
                tick - call_first + 1,
            )

        if layout is not None and planned is not None:
            return planned.run(
                agent_state, index, first_tick, layout, after=report_if_due
            )

        def reporting_tick(state: Any, tick: Any) -> Tuple[Any, Any]:
            state, aux = tick_fn(state, index, tick)
            report_if_due(tick)
            return state, aux

        ticks = first_tick + jnp.arange(length)
        return final_aux_scan(reporting_tick, agent_state, length, ticks)

    def reporting(
        agent_state: Any,
        index: Any,
        first_tick: int,
        last_tick: int,
        piece: int,
        call_first: int,
        train_ticks: Callable[[Any, int, int], Tuple[Any, Any]],
    ) -> Any:
        if inside:
            length = last_tick - first_tick + 1
            layout = None
            if planned is not None:
                layout = planned.layout(first_tick - call_first, length)
            agent_state, aux = reporting_scan(
                agent_state, index, first_tick, length, piece, call_first, layout
            )
            reported_after(agent_state, last_tick + 1 - call_first, index)
            return agent_state, aux
        for start in range(first_tick, last_tick + 1, piece):
            agent_state, aux = train_ticks(agent_state, start, start + piece - 1)
            reported_after(agent_state, start + piece - call_first, index)
        return agent_state, aux

    return reporting


def callback_per_member(callback: Callable[..., None], *args: Any) -> None:
    """jax.debug.callback applied to callback and args, with the leaves of args
    handed over as NumPy arrays and one call to the host however many members
    a vmap batches: there callback runs once per member, in their
    order, on the member's row of each batched leaf and on the other leaves
    whole, as under JAX's own rule. That rule calls the host once per member,
    each call on a GPU a sync of the device: at 50 seeds a chunk of SAC on
    Pendulum and its evaluation took 772 ms, against 732 ms with one call
    (PERFORMANCE_REPORT.md). A vmap around another still calls
    the host once per member of the outer one."""

    @jax.custom_batching.custom_vmap
    def call(*args: Any) -> None:
        jax.debug.callback(partial(call_each_member, callback, None, None), *args)

    @call.def_vmap
    def call_members(axis_size: int, in_batched: list, *args: Any) -> Any:
        members_call = partial(call_each_member, callback, axis_size, in_batched)
        jax.debug.callback(members_call, *args)
        return None, None

    call(*args)


def call_each_member(
    callback: Callable[..., None], members: Optional[int], in_batched: Any, *args: Any
) -> None:
    """In the host, callback applied to args once per member of members (None:
    once, unbatched), with the member's row of each leaf in_batched marks
    and the other leaves whole."""
    leaves, structure = jax.tree.flatten(args)
    leaves = [np.asarray(leaf) for leaf in leaves]
    if members is None:
        callback(*jax.tree.unflatten(structure, leaves))
        return
    batched = jax.tree.leaves(in_batched)
    for member in range(members):
        rows = [
            leaf[member, ...] if row else leaf
            for leaf, row in zip(leaves, batched, strict=True)
        ]
        callback(*jax.tree.unflatten(structure, rows))


def nearest_divisor(n: int, target: float) -> int:
    """The divisor of n nearest target by ratio, the larger on a tie,
    among those of at least a quarter of it, so a chunk reports at most
    about four times as often as it aims to; n when none is."""
    small = [d for d in range(1, math.isqrt(n) + 1) if n % d == 0]
    divisors = [d for d in small + [n // d for d in small] if d >= target / 4]
    if not divisors:
        return n
    return min(divisors, key=lambda d: (abs(math.log(d / target)), -d))


def final_aux_scan(
    body: Callable[[Any, Any], Tuple[Any, Any]],
    init_carry: Any,
    length: int,
    xs: Any = None,
):
    """length steps of body(carry, x) -> (new_carry, aux), returning
    the final carry and the last step's aux alone (aux a pytree of
    arrays, any structure).

    It replaces lax.scan and keeping ys[-1], which would stack every
    step's aux, of shape seeds by length by the aux shape under the seed vmap, to throw
    all but one away. The steps before the last run in a scan that keeps no
    aux, so XLA computes none of it there (a training chunk's per-update
    logs, which only its last tick's evaluation reads); the last step runs
    once more in the program, keeping its own. The body is traced twice, or
    once for one step.

    Args:
        xs: optional pytree of per-step inputs; if None, the body
            receives None as x each step (matches scan semantics).

    Returns:
        (final_carry, last_aux); with length 0, init_carry and
        an aux of zeros.
    """
    if length < 1:
        sample_x = jax.tree.map(lambda a: a[0], xs) if xs is not None else None
        aux_shape = jax.eval_shape(lambda c: body(c, sample_x)[1], init_carry)
        return init_carry, jax.tree.map(
            lambda s: jnp.zeros(s.shape, s.dtype), aux_shape
        )

    def step_keeping_no_aux(carry: Any, x: Any) -> Tuple[Any, None]:
        return body(carry, x)[0], None

    if length == 1:
        # The step alone: a scan of none would trace the body once more, for
        # a loop XLA drops.
        carry = init_carry
    elif xs is None:
        carry, _ = jax.lax.scan(
            step_keeping_no_aux, init_carry, None, length=length - 1
        )
    else:
        before_last = jax.tree.map(lambda a: a[:-1], xs)
        carry, _ = jax.lax.scan(step_keeping_no_aux, init_carry, before_last)
    return body(carry, None if xs is None else jax.tree.map(lambda a: a[-1], xs))


__all__ = ["build_chunked_train", "build_resumable_train", "final_aux_scan"]

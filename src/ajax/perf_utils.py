"""Shared JAX-pure performance helpers for Ajax agents.

Patterns the perf audits found across agents (``PERFORMANCE_LOG.md``),
written once so a fix lands in one place instead of in every agent's
``train_*.py``.
"""

import math
import warnings
from functools import partial
from typing import Any, Callable, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

#: About how many times a call reports its progress (build_chunked_train's
#: progress) from inside its chunks, on accelerators: a bar that moves every
#: hundredth of the run.
PROGRESS_REPORTS = 100
#: The same between pieces of the chunks, on CPU. There each report costs
#: two dispatches, a few milliseconds of Python under the seed vmap, taken
#: from the cores that train: at the bench's size, DQN's chunks took 30%
#: longer with a hundred reports a call, and 7% longer with twenty.
CPU_PROGRESS_REPORTS = 20


def start_state(
    init_fn: Callable[[Any, Any], Any],
    resume_transform: Callable[[Any, Any], Any] | None,
    key: Any,
    index: Any,
    initial_state: Any,
    resume_from_state: bool,
) -> Any:
    """A train call's first state: ``init_fn(key, index)`` on a fresh run;
    on a resumed one, the state passed in, through ``resume_transform`` when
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
) -> Callable:
    """Build the canonical init-or-resume + ``lax.scan`` inner train fn.

    Every Ajax agent shares this skeleton, written once here so it cannot
    drift between agents: build a fresh ``agent_state`` with ``init_fn``
    (its one-shot initialisation included, so a continued run does not
    re-run it) or, with ``resume_from_state=True``, reuse the
    ``initial_state`` handed in from a checkpoint; then ``jax.lax.scan``
    the per-iteration body ``num_updates`` times, its input the iteration
    index. Each agent's ``make_train`` keeps its own setup (networks,
    optimisers, action pipeline, logging) and hands the pieces over.

    The returned ``train`` function has the signature

        train(key, index=None, initial_state=None, resume_from_state=False,
              iteration_offset=0, shared=None)

    and is jitted with ``resume_from_state`` static (the init-fresh vs
    load-from-checkpoint branch is dead-code-eliminated) and
    ``initial_state`` donated: XLA reuses the incoming agent-state buffers
    on the resume path, saving one agent state of peak memory (donating
    ``None``, the init path, is a no-op).

    The scan input is the iteration index ``iteration_offset +
    arange(num_updates)``: a resumed run passes the number of iterations
    already done so the body sees *absolute* iteration indices and every
    schedule computed from them (seed phase, update bursts, static resets,
    logging cadence) continues instead of restarting. A passed offset is a
    traced scalar (one compilation serves every offset) and must be
    unbatched -- pass it through ``jax.vmap`` with ``in_axes=None`` -- so
    the index, and every predicate derived from it, stays unbatched under
    the seed vmap. The default (the Python int 0, not passed) adds nothing
    to the program.

    ``shared`` is an optional pytree the body reads but never carries -- an
    offline dataset, say -- handed to ``make_scan_fn`` as the keyword
    argument ``shared`` (only when it is not ``None``, so builders that do
    not take it are unchanged). Pass it through the seed vmap with
    ``in_axes=None``: it then enters the compiled program once, as an
    argument shared by every seed. Closing over it instead would bake it into
    the program as a constant (HLO bloat, a recompilation per dataset), and
    a batched argument would copy it per seed.

    Args:
        init_fn: ``(key, index) -> agent_state``. Builds a fresh agent
            state. Called only on the fresh-init path. ``index`` is the
            per-seed index (or ``None``); agents that don't need it
            simply ignore it.
        make_scan_fn: a *builder*
            ``(agent_state, resume_from_state, key, index) -> body`` of
            the per-iteration body ``(carry, x) -> (carry, aux)``, invoked
            once at trace time, after init/resume is resolved, so the body
            can be finished from the resolved state, branch on whether
            this is a resume, or use the per-call ``key`` / per-seed
            ``index`` or the ``shared`` input (passed as ``shared=`` when
            given).
        num_updates: number of scan iterations (static int).
        resume_transform: optional one-shot ``(agent_state, key) ->
            agent_state`` applied on the resume path only (e.g.
            re-initialising the optimizer for a new curriculum stage while
            keeping the learned parameters).
        carry_out: optional ``(agent_state, index) -> out``, the initial
            value of an output the body writes into as it goes (in place)
            instead of stacking one per iteration. The body then maps
            ``((agent_state, out), x)`` to ``((agent_state, out), None)``
            and ``train`` returns the final ``(agent_state, out)``.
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

        if shared is None:
            body = make_scan_fn(agent_state, resume_from_state, key, index)
        else:
            body = make_scan_fn(
                agent_state, resume_from_state, key, index, shared=shared
            )

        # The body receives the (unbatched) iteration index as its scan input:
        # a body that gates periodic work on it gets a predicate that stays a
        # real ``lax.cond`` under vmap, unlike anything derived from the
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
) -> Callable:
    """:func:`build_resumable_train`'s train with the evaluations between
    chunks of ticks, as Brax trains: the ticks up to the next one that
    evaluates are one jitted program of ``tick_fn``'s ticks, and ``log_fn``
    runs on the state the chunk ends with, as a program of its own. The
    training program then holds no evaluation, which slowed every tick of it
    (about 4% for SAC on MuJoCo Warp, evaluations aside); the states, and so
    the evaluations, are those of one scan.

    ``tick_fn(agent_state, index, tick) -> (agent_state, aux)`` is one tick,
    ``tick`` its absolute, unbatched index. ``log_fn(agent_state, aux, out,
    index, tick) -> (agent_state, out)`` evaluates after tick ``tick``,
    reading the tick's ``aux``, and writes into ``out``, which starts as
    ``carry_out(agent_state, index)``. ``due(ticks)``, of a NumPy array of
    absolute ticks, marks those after which ``log_fn`` runs: it must be known
    before the run, so the chunks are. A chunk is a scan of its ticks, and
    each chunk length compiles once; they are one or two when the
    evaluations come every so many ticks or steps. ``loops`` True trains
    every chunk with one program for any length (:func:`ticks_in_a_loop`),
    False with the scans; by default a call on CPU whose chunks have more
    than one length takes the loop, so that a last chunk shorter than the
    others compiles no program of its own while the earlier ones train, and
    every other call takes the scans. The start, every chunk and every evaluation take the state by
    donation, so a run updates one copy of it in place.

    The evaluation compiles once too: the start hands the first chunk its
    state, and the first evaluation its ``out``, laid out as every later one
    gets them.

    ``progress(done, index)``, when given, is called in the training process
    as training goes on, about ``progress_reports`` times a call, with the
    fraction of the call's ticks done (1.0 after the last) and the member's
    ``index`` (:func:`reporting_chunk`): after each piece of a chunk, the
    pieces of one length, the divisor of the chunk's length nearest the
    call's ticks / ``progress_reports`` (the whole chunk when none is near,
    a prime length). With ``reports_inside`` each chunk reports from inside
    its program, else between its pieces, each piece trained as a chunk is
    without reports: by default inside on accelerators and between on CPU,
    where a program that calls the host runs synchronously. Between reports
    ``loops`` then goes by the pieces' lengths. ``progress_reports``
    defaults to :data:`PROGRESS_REPORTS` inside and
    :data:`CPU_PROGRESS_REPORTS` between. Either way the ticks and the
    evaluations stay those of the run without reports.

    The train function has build_resumable_train's signature but ``shared``,
    and returns ``(agent_state, out)``. It is a Python loop over jitted
    programs: vmap it over the seeds or call it per seed, as
    ``ActorCritic.train`` does. Jitting it whole would put every chunk into
    one program, and it reads ``iteration_offset`` as a number.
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
    @partial(jax.jit, static_argnames=("length",), donate_argnums=(0,))
    def chunk(agent_state: Any, index: Any, first_tick: Any, length: int) -> Any:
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
        else reporting_chunk(tick_fn, progress, num_updates, reports_inside)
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
            return chunk(agent_state, index, first_tick, last_tick - first_tick + 1)

        for begin, end, piece in zip(begins, ends, pieces, strict=False):
            with warnings.catch_warnings():
                # A leaf a chunk or an evaluation leaves as it was (the
                # parameters before the first update) is passed through, not
                # copied, so its donated buffer has no use: nothing is lost.
                warnings.filterwarnings(
                    "ignore", message="Some donated buffers were not usable"
                )
                if reporting is not None:
                    agent_state, aux = reporting(
                        agent_state, index, begin, end, piece, first, train_ticks
                    )
                else:
                    agent_state, aux = train_ticks(agent_state, begin, end)
                if end in evaluates:
                    agent_state, out = log(agent_state, aux, out, index, end)
        return agent_state, out

    return train


def ticks_in_a_loop(
    tick_fn: Callable[[Any, Any, Any], Tuple[Any, Any]],
) -> Callable[[Any, Any, Any, Any], Tuple[Any, Any]]:
    """``train_ticks(agent_state, index, first_tick, last_tick) ->
    (agent_state, aux)``: ticks ``first_tick`` to ``last_tick`` of
    ``tick_fn`` as one jitted program for any number of them, the state
    donated. The ticks but the last run in a ``fori_loop`` with traced
    bounds, keeping no aux, and the last apart, keeping its own, as
    :func:`final_aux_scan` lays out a scan.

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
) -> Callable:
    """build_chunked_train's chunk as ``reporting(agent_state, index,
    first_tick, last_tick, piece, call_first, train_ticks)``, calling
    ``progress(done / num_updates, index)`` in the training process each time
    ``piece`` more of its ticks have trained (``piece`` divides the chunk's
    length), with ``done`` the call's ticks so far (from ``call_first``, its
    first tick). Under the seed vmap the members share each call to the
    host, then ``progress`` is called once per member.

    ``inside``: the chunk stays one scan of its ticks, as without reports,
    and a tick that ends a piece calls the host under a cond, in that tick's
    loop turn, so in order and up to a tick early. Otherwise each piece is
    one program, ``train_ticks(agent_state, first_tick, last_tick) ->
    (agent_state, aux)``, the caller's: the chunk's aux is its last piece's.
    A small program after the chunk, or after each piece, takes a leaf of
    the state that returns, so it reports once that has trained. Why the two
    ways, and not barriers or a call per member: "Evaluation and logging" in
    docs/developer/architecture.md."""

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

    @partial(jax.jit, static_argnames=("length", "piece"), donate_argnums=(0,))
    def reporting_scan(
        agent_state: Any,
        index: Any,
        first_tick: Any,
        length: int,
        piece: int,
        call_first: Any,
    ) -> Any:
        def reporting_tick(state: Any, tick: Any) -> Tuple[Any, Any]:
            state, aux = tick_fn(state, index, tick)
            trained = tick - first_tick + 1
            jax.lax.cond(
                (trained % piece == 0) & (trained < length),
                lambda done: report(done, index),
                lambda _: None,
                tick - call_first + 1,
            )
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
            agent_state, aux = reporting_scan(
                agent_state, index, first_tick, length, piece, call_first
            )
            reported_after(agent_state, last_tick + 1 - call_first, index)
            return agent_state, aux
        for start in range(first_tick, last_tick + 1, piece):
            agent_state, aux = train_ticks(agent_state, start, start + piece - 1)
            reported_after(agent_state, start + piece - call_first, index)
        return agent_state, aux

    return reporting


def callback_per_member(callback: Callable[..., None], *args: Any) -> None:
    """``jax.debug.callback(callback, *args)``, with the leaves of ``args``
    handed over as NumPy arrays and one call to the host however many members
    a ``vmap`` batches: there ``callback`` runs once per member, in their
    order, on the member's row of each batched leaf and on the other leaves
    whole, as under JAX's own rule. That rule calls the host once per member,
    each call on a GPU a sync of the device: at 50 seeds a chunk of SAC on
    Pendulum and its evaluation took 772 ms, against 732 ms with one call
    (PERFORMANCE_REPORT.md, 2026-11-29). A vmap around another still calls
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
    """In the host, ``callback(*args)`` once per member of ``members`` (None:
    once, unbatched), with the member's row of each leaf ``in_batched`` marks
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
    """The divisor of ``n`` nearest ``target`` by ratio, the larger on a tie,
    among those of at least a quarter of it, so a chunk reports at most
    about four times as often as it aims to; ``n`` when none is."""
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
    """``length`` steps of ``body(carry, x) -> (new_carry, aux)``, returning
    the final carry and the last step's aux alone (``aux`` a pytree of
    arrays, any structure).

    It replaces ``lax.scan`` and keeping ``ys[-1]``, which would stack every
    step's aux, ``[seeds, length, *aux_shape]`` under the seed vmap, to throw
    all but one away. The steps before the last run in a scan that keeps no
    aux, so XLA computes none of it there (a training chunk's per-update
    logs, which only its last tick's evaluation reads); the last step runs
    once more in the program, keeping its own. The body is traced twice, or
    once for one step.

    Args:
        xs: optional pytree of per-step inputs; if None, the body
            receives ``None`` as ``x`` each step (matches scan semantics).

    Returns:
        ``(final_carry, last_aux)``; with ``length`` 0, ``init_carry`` and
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

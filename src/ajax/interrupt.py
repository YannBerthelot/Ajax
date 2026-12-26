"""Stopping a training run on SIGINT or SIGTERM, between two compiled
pieces of its ticks, so that train(..., checkpoint_path=path) saves it
and a later call resumes it (docs/guide/checkpoints.md).

A signal only sets a flag; the training loop, a Python loop over jitted
chunks (ajax.perf_utils.build_chunked_train), reads it after each
piece. Pieces are cut inside the chunks, the ticks between two evaluations,
to about PIECE_SECONDS of training each, so that a stop and its
save fit a reboot's grace (systemd waits 90 s by default); the evaluations
stay on their ticks. A second signal stops at once, as it would without
Ajax.
"""

from __future__ import annotations

import contextlib
import signal
import threading
import time
from collections.abc import Iterator
from typing import Any, Callable, Optional

import jax
import numpy as np

#: The training time a piece aims at: a stop waits for the running piece.
#: The finest that costs under about 2% of training time against 30 s
#: pieces (docs/developer/performance.md gives the measurements).
PIECE_SECONDS = 1.0
#: The ticks of a piece before its ticks are timed (the first runs compile).
PROBE_TICKS = 16
#: train's checkpoint_every by default: the training time between saves.
SAVE_SECONDS = 900.0
#: A save slower than this warns: half a reboot's grace (systemd waits 90 s
#: by default), far above the time a large state takes to save
#: (docs/developer/performance.md gives a measurement).
SLOW_SAVE_SECONDS = 45.0


class TrainingInterrupted(KeyboardInterrupt):
    """Raised by train(..., checkpoint_path=path) once a signal stopped it
    and its state is saved at path: the same call resumes it. A
    KeyboardInterrupt, so a script stops instead of taking the half run for
    its result."""

    def __init__(self, path: str, signum: int) -> None:
        self.path, self.signum = path, signum
        super().__init__(f"{signal.Signals(signum).name}: training saved at {path}")


class StopRequest:
    """When a training loop stops, and the pieces it trains in.

    The loop stops after a piece once a signal came (signum) or once
    save_every seconds of training passed since the last save
    (saved), counted from the end of the call's first piece: each
    call compiles anew, for minutes when many runs are packed, and a timer
    counting that compile would save after every piece. stopped_at is then the
    last tick trained (None: it trained the whole call). piece is the piece
    length in ticks: chosen once, then kept, by the resumed calls too (stored
    with the state), so every piece of a chunk of the usual length is one
    program; chosen again only when a piece trains in over twice its target or
    under half."""

    def __init__(
        self,
        save_every: float = SAVE_SECONDS,
        piece: Optional[int] = None,
        piece_seconds: Optional[float] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.save_every, self.piece, self.clock = save_every, piece, clock
        self.piece_seconds = PIECE_SECONDS if piece_seconds is None else piece_seconds
        self.signum: Optional[int] = None
        self.stopped_at: Optional[int] = None
        self._started = clock()
        self._saved: Optional[float] = None  # set once a call's first piece ran
        self._spacing: Optional[int] = None
        self._compiled: set[int] = set()
        #: The ticks of the call before its first update (an off-policy
        #: agent's learning_starts): the warmup's ticks are faster.
        self.updates_from = 0
        self._first = 0

    def plan(self, chunks: list[int], first: int = 0) -> None:
        """The call's chunk lengths, from tick first: the piece divides
        the usual one."""
        self._spacing = max(set(chunks), key=chunks.count) if chunks else None
        self._first = first
        self._compiled = set()  # a new call: its programs compile again

    def pieces(self, first: int, last: int) -> Iterator[tuple[int, int]]:
        """Ticks first to last as consecutive (begin, end) pieces:
        PROBE_TICKS ticks until a piece of a length already compiled
        is timed, then pieces of piece ticks, the last shorter;
        timed again from updates_from on, the warmup's ticks being
        faster."""
        updates = self._first + self.updates_from
        begin = first
        while begin <= last:
            if begin == updates and self.updates_from > 0:
                self.piece = None  # timed again, now that ticks update
            length = PROBE_TICKS if self.piece is None else self.piece
            end = min(begin + length - 1, last)
            if begin < updates:  # no piece across the first update
                end = min(end, updates - 1)
            yield begin, end
            begin = end + 1

    def _choose(self, tick_seconds: float) -> int:
        """About piece_seconds of ticks, a divisor of the usual chunk near
        it when there is one. Chosen from one timing: timing every piece
        would shrink them (a piece's fixed cost weighs more on a short one)
        and compile each new length."""
        target = max(1, int(self.piece_seconds / max(tick_seconds, 1e-9)))
        spacing = self._spacing or target
        if target >= spacing:
            return spacing
        near = [d for d in range(target // 2, target + 1) if d and spacing % d == 0]
        return max(near) if near else target

    def begin(self) -> None:
        """Mark a piece's start."""
        self._started = self.clock()

    def trained(self, state: Any, length: int) -> bool:
        """Wait for the piece of length ticks begun last to train, time
        it (the first run of a length compiles: untimed), and whether to stop
        after it."""
        jax.block_until_ready(_wrapped_arrays(state))
        took = self.clock() - self._started
        # Timed again when a piece runs past twice its target: ticks slow
        # down once updates start (learning_starts), and a piece chosen from
        # the faster ticks would outlast the grace. And when a piece of the
        # usual length trains in under half of it: a length chosen from a
        # slow timing, or brought by a resumed call, would keep paying each
        # piece's fixed cost: 250 SAC Hopper runs packed in one process kept
        # 4-tick pieces for a 1 s target and trained at 0.5 steps/s a run.
        # Under a quarter, 1-tick pieces paying 0.3 s each never grew back.
        if length in self._compiled:
            chosen = self._choose(took / length)
            if self.piece is None:
                self.piece = chosen
            elif took > 2 * self.piece_seconds:
                self.piece = min(chosen, self.piece)
            elif length == self.piece and took < self.piece_seconds / 2:
                self.piece = max(chosen, self.piece)
        self._compiled.add(length)
        if self._saved is None:
            self._saved = self.clock()
        due = self.clock() - self._saved >= self.save_every
        return self.signum is not None or due

    def saved(self) -> None:
        """A save was made: the next is due save_every of training after the
        next call's first piece."""
        self._saved, self.stopped_at = None, None


def _wrapped_arrays(state: Any) -> Any:
    """state with each vmap tracer replaced by the array it wraps. Packed
    runs train in a Python loop under jax.vmap, where block_until_ready on a
    tracer returns at once: a piece was timed by its dispatch, and the work
    of the pieces before it fell into a later piece's timing."""

    def unwrap(leaf: Any) -> Any:
        while isinstance(leaf, jax.core.Tracer) and hasattr(leaf, "val"):
            leaf = leaf.val
        return leaf

    return jax.tree.map(unwrap, state)


@contextlib.contextmanager
def stop_on_signals(request: StopRequest) -> Iterator[StopRequest]:
    """SIGINT and SIGTERM set request.signum; a second one restores the
    handlers there were and delivers itself to them, stopping at once. Those
    handlers come back on leaving. Outside the main thread, where Python
    takes no handler, and where a handler was set outside Python, which
    cannot be put back, nothing is installed."""
    if threading.current_thread() is not threading.main_thread():
        yield request
        return
    previous = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    if None in previous.values():
        yield request
        return

    def restore() -> None:
        for signum, handler in previous.items():
            signal.signal(signum, handler)

    def handle(signum: int, frame: Any) -> None:
        del frame
        if request.signum is None:
            request.signum = signum
            return
        restore()
        signal.raise_signal(signum)

    for signum in previous:
        signal.signal(signum, handle)
    try:
        yield request
    finally:
        restore()


def joined_evaluations(saved: Any, new: Any) -> Any:
    """The evaluations of an interrupted call (saved, a row per member
    and a column per evaluation, its last columns unfilled) followed by those
    of the call resuming it (new), in saved's columns: the
    evaluations of the call had it not stopped."""
    if saved is None or new is None:
        return new
    done = int(np.sum(np.asarray(saved["timestep"])[0] >= 0))
    joined = {}
    for name, columns in saved.items():
        columns = np.array(columns)
        more = np.asarray(new[name])[:, : columns.shape[1] - done]
        columns[:, done : done + more.shape[1]] = more
        joined[name] = columns
    return type(new)(joined)


__all__ = [
    "PIECE_SECONDS",
    "SAVE_SECONDS",
    "SLOW_SAVE_SECONDS",
    "StopRequest",
    "TrainingInterrupted",
    "stop_on_signals",
]

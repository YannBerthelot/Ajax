"""train(..., checkpoint_path=...) on SIGINT and SIGTERM (ajax.interrupt).

Contract: a signal stops training at the end of
the running piece, the evaluation due on that piece's last tick done; the
state and the evaluations so far are saved and TrainingInterrupted raised.
The same call made again resumes from the file and returns what the call
returns uninterrupted (states, RNG keys, evaluations), then removes the
file. A second signal stops at once. Pieces tile the ticks in order.
"""

from __future__ import annotations

import os
import signal
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ajax import PPO
from ajax.interrupt import StopRequest, TrainingInterrupted, stop_on_signals
from ajax.logging import LoggingConfig
from ajax.perf_utils import build_chunked_train


class StopAfter(StopRequest):
    """A signal arriving during the ``piece``-th piece."""

    def __init__(self, at: int, **kw: object) -> None:
        super().__init__(**kw)  # type: ignore[arg-type]
        self.at, self.seen = at, 0

    def trained(self, state: object, length: int) -> bool:
        self.seen += 1
        if self.seen == self.at:
            self.signum = signal.SIGINT
        return super().trained(state, length)


def ticking_train(num_updates: int, stop: StopRequest | None = None):
    """A train of a random walk, evaluated (its value kept) every 20 ticks."""

    def init_fn(key, index):
        return {"key": key, "total": jnp.zeros(())}

    def tick_fn(state, index, tick):
        key, sub = jax.random.split(state["key"])
        state = {"key": key, "total": state["total"] + jax.random.uniform(sub) + tick}
        return state, state["total"]

    def log_fn(state, aux, out, index, tick):
        rows, count = out
        return state, (rows.at[count].set(aux), count + 1)

    return build_chunked_train(
        init_fn=init_fn,
        tick_fn=tick_fn,
        log_fn=log_fn,
        due=lambda ticks: (ticks + 1) % 20 == 0,
        num_updates=num_updates,
        carry_out=lambda state, index: (jnp.full(4, jnp.nan), jnp.asarray(0)),
        stop=stop,
    )


@pytest.mark.parametrize("piece", [1, 2, 3])
def test_a_loop_stopped_after_any_piece_resumes_to_the_uninterrupted_run(piece):
    """Catches a stop that skips the evaluation due on its last tick, or
    that loses or repeats a tick: the resumed walk, its key and its
    evaluations would differ from one uninterrupted call's."""
    key = jax.random.PRNGKey(0)
    whole, (rows, _) = ticking_train(80)(key)

    stop = StopAfter(piece)
    state, (first_rows, done) = ticking_train(80, stop)(key)
    assert stop.stopped_at is not None
    rest = 80 - (stop.stopped_at + 1)
    state, (more_rows, _) = ticking_train(rest)(
        key,
        initial_state=state,
        resume_from_state=True,
        iteration_offset=stop.stopped_at + 1,
    )

    np.testing.assert_array_equal(state["key"], whole["key"])
    np.testing.assert_allclose(state["total"], whole["total"], rtol=1e-6)
    joined = np.concatenate([first_rows[: int(done)], more_rows])[:4]
    np.testing.assert_allclose(joined, rows, rtol=1e-6)


class TickClock:
    """A clock that a piece of n ticks moves on by n times the tick time."""

    def __init__(self, tick_seconds: float) -> None:
        self.now, self.tick_seconds = 0.0, tick_seconds

    def __call__(self) -> float:
        return self.now

    def train(self, stop: StopRequest, begin: int, end: int) -> int:
        stop.begin()
        self.now += (end - begin + 1) * self.tick_seconds
        stop.trained(jnp.zeros(()), end - begin + 1)
        return end - begin + 1


def test_pieces_tile_the_ticks_and_keep_the_length_chosen_once():
    """Catches pieces that skip, repeat or reorder ticks, pieces that stay
    long once a tick is timed (a stop would miss a reboot's grace), and a
    resumed call cutting other lengths (each a new compile)."""
    clock = TickClock(tick_seconds=1 / 16)
    stop = StopRequest(piece_seconds=0.25, clock=clock)
    stop.plan([64, 64, 10])
    covered, lengths = [], []
    for begin, end in stop.pieces(0, 63):
        lengths.append(clock.train(stop, begin, end))
        covered += list(range(begin, end + 1))
    assert covered == list(range(64))
    # 16 untimed (compiling), 16 timed at 1/16 s a tick, then 0.25 s: 4 ticks.
    assert lengths[:2] == [16, 16] and set(lengths[2:]) == {4}
    resumed = StopRequest(piece=stop.piece)
    assert [e - b + 1 for b, e in resumed.pieces(36, 63)] == [4] * 7


def test_pieces_shrink_once_ticks_slow_down():
    """Catches a piece chosen while ticks were fast (an off-policy agent
    before learning_starts) kept once updates make them slow: one SAC run
    trained 180 s pieces for a 30 s target, past a reboot's grace."""
    clock = TickClock(tick_seconds=1 / 64)
    stop = StopRequest(piece_seconds=1.0, clock=clock)
    stop.plan([1024])
    lengths = []
    for begin, end in stop.pieces(0, 1023):
        if begin >= 128:  # updates start: ticks 16 times slower
            clock.tick_seconds = 1 / 4
        lengths.append(clock.train(stop, begin, end))
    # 64-tick pieces (1 s at 1/64 s) until the slow ticks; the first slow 64
    # is timed (compiled already): 16 s for 1 s, so 4 ticks from then on.
    assert lengths[2] == 64 and lengths[-2:] == [4, 4]
    assert stop.piece == 4


def test_pieces_are_timed_again_once_updates_start():
    """Catches a piece chosen from the warmup's fast ticks (before an
    off-policy agent's learning_starts) kept for the slow ticks that update:
    one SAC run trained one 200 s piece for a 30 s target, which a signal
    could not stop within a reboot's grace."""
    clock = TickClock(tick_seconds=1 / 64)
    stop = StopRequest(piece_seconds=1.0, clock=clock)
    stop.updates_from = 100
    stop.plan([1024], first=10)  # a resumed call: its ticks start at 10
    spans = []
    for begin, end in stop.pieces(10, 1033):
        if begin >= 110:  # updates start: ticks 16 times slower
            clock.tick_seconds = 1 / 4
        clock.train(stop, begin, end)
        spans.append((begin, end))
    assert not any(b < 110 <= e for b, e in spans)  # none across the update
    after = [e - b + 1 for b, e in spans if b >= 110]
    # 16 ticks timed at once (16 compiled in the warmup): 4 ticks of 1/4 s.
    assert after[0] == 16 and set(after[1:-1]) == {4}


def piece_taking(stop: StopRequest, clock: TickClock, ticks: int, seconds: float):
    """A piece of ``ticks`` ticks that ``seconds`` of the clock pass in;
    whether the stop asks to stop after it."""
    stop.begin()
    clock.now += seconds
    return stop.trained(jnp.zeros(()), ticks)


def test_a_call_resumed_after_a_save_trains_before_its_next_save():
    """Catches a save timer counting a call's compile as training. After a
    save the run goes on in a new train call, which compiles again: 250
    packed SAC Hopper runs compiled for 15 min, past checkpoint_every,
    so each call trained one tick and saved (68 times in 19 h)."""
    clock = TickClock(tick_seconds=0.0)
    stop = StopRequest(save_every=60.0, piece=4, clock=clock)
    for _call in range(2):
        stop.plan([64])
        assert not piece_taking(stop, clock, 4, seconds=900.0)  # compiles
        stops = [piece_taking(stop, clock, 4, seconds=20.0) for _ in range(3)]
        assert stops == [False, False, True]  # 60 s of training, then a save
        stop.saved()


def test_a_call_resumed_after_a_save_keeps_its_piece_length():
    """Catches a new call's first piece, compiled again, timed as training:
    the compile's minutes shrank the piece to one tick (250 packed SAC
    Hopper runs), each piece then a program call of its own."""
    clock = TickClock(tick_seconds=0.0)
    stop = StopRequest(piece_seconds=1.0, piece=8, clock=clock)
    stop.plan([64])
    piece_taking(stop, clock, 8, seconds=30.0)  # compiles
    piece_taking(stop, clock, 8, seconds=1.0)
    stop.saved()
    stop.plan([64])  # the call resumed after the save compiles again
    piece_taking(stop, clock, 8, seconds=30.0)
    assert stop.piece == 8


def test_a_second_signal_stops_at_once_and_the_handlers_come_back():
    """Catches a handler that swallows every signal (a hung job labd must
    kill) or that stays installed after train returns."""
    before = signal.getsignal(signal.SIGINT)
    with stop_on_signals(StopRequest()) as stop:
        signal.raise_signal(signal.SIGINT)
        assert stop.signum == signal.SIGINT
        with pytest.raises(KeyboardInterrupt):
            signal.raise_signal(signal.SIGINT)
    assert signal.getsignal(signal.SIGINT) is before


def test_a_handler_set_outside_python_is_left_in_place(monkeypatch):
    """Bug caught: Python reads a handler installed from C as None, which
    signal.signal refuses, so putting it back raised TypeError on leaving
    (or on a second signal). No handler is installed in such a host."""
    python_getsignal = signal.getsignal

    def c_handler_on_sigterm(signum):
        return None if signum == signal.SIGTERM else python_getsignal(signum)

    monkeypatch.setattr(signal, "getsignal", c_handler_on_sigterm)
    before = python_getsignal(signal.SIGINT)
    with stop_on_signals(StopRequest()):
        assert python_getsignal(signal.SIGINT) is before
    assert python_getsignal(signal.SIGINT) is before


def evaluations(on_evaluation=None) -> LoggingConfig:
    return LoggingConfig(log_frequency=64, backends=(), on_evaluation=on_evaluation)


def test_a_train_call_interrupted_by_sigint_resumes_from_its_file(tmp_path):
    """Catches a resume that loses the evaluations made before the signal,
    restarts the RNG streams or the timestep, or leaves the file behind."""
    path = str(tmp_path / "run.ckpt")
    options = {"seed": [0, 1], "n_timesteps": 32 * 12}
    # One update an iteration: 24 over the three calls (the fast tier's cap is 128).
    agent = PPO(env_id="CartPole-v1", n_envs=2, n_steps=16, n_epochs=1, batch_size=32)
    whole, whole_out = agent.train(**options, logging_config=evaluations())

    seen = []

    def interrupt_at_the_second(metrics, index):
        seen.append(index)
        if seen.count(0) == 2 and index == 0:
            signal.raise_signal(signal.SIGINT)

    with pytest.raises(TrainingInterrupted):
        agent.train(
            **options,
            logging_config=evaluations(interrupt_at_the_second),
            checkpoint_path=path,
        )
    assert os.path.exists(path)
    state, out = agent.train(
        **options, logging_config=evaluations(), checkpoint_path=path
    )

    assert not os.path.exists(path)
    # The resumed call is a program of its own: float32 rounding differs
    # (seen: 5e-6 relative on approx_kl, a difference of near-equal
    # log-probabilities). A lost or repeated evaluation or tick moves far more.
    close = {"rtol": 1e-5, "atol": 1e-6}
    for name, values in whole_out.items():
        np.testing.assert_allclose(out[name], values, **close, err_msg=name)
    for (where, a), b in zip(
        jax.tree_util.tree_leaves_with_path(whole), jax.tree.leaves(state), strict=True
    ):
        np.testing.assert_allclose(
            np.asarray(b), np.asarray(a), **close, err_msg=jax.tree_util.keystr(where)
        )


def test_checkpoint_path_refuses_runs_trained_in_groups(tmp_path):
    """Catches groups stopped at different ticks: their saved state could
    not resume as one."""
    agent = PPO(env_id="CartPole-v1", n_envs=2, n_steps=16)
    with pytest.raises(ValueError, match="runs_at_once"):
        agent.train(
            seed=[0, 1],
            n_timesteps=64,
            runs_at_once=1,
            checkpoint_path=str(tmp_path / "x"),
        )


@pytest.mark.parametrize(
    "sweep", [None, [{"actor_learning_rate": 1e-3}, {"actor_learning_rate": 1e-4}]]
)
def test_a_run_saving_as_it_goes_resumes_from_its_last_save_after_a_crash(
    tmp_path, sweep
):
    """Catches periodic saves that stop the run, that record only their own
    segment's evaluations, or that a crash (no signal, no chance to save)
    loses: the run resumed from the last save ends as the uninterrupted one.
    A sweep does too, and is not refused because it saves itself."""
    path = str(tmp_path / "run.ckpt")
    options = {"seed": [0, 1], "n_timesteps": 32 * 12, "sweep": sweep}
    agent = PPO(env_id="CartPole-v1", n_envs=2, n_steps=16, n_epochs=1, batch_size=32)
    whole, whole_out = agent.train(**options, logging_config=evaluations())

    seen = []

    def crash_at_the_fourth(metrics, index):
        seen.append(index)
        if seen.count(0) == 4 and index == 0:
            raise RuntimeError("the process died")

    with pytest.raises(Exception, match="the process died"):
        agent.train(
            **options,
            logging_config=evaluations(crash_at_the_fourth),
            checkpoint_path=path,
            checkpoint_every=0.0,  # a save at every stop point
        )
    assert os.path.exists(path)
    state, out = agent.train(
        **options,
        logging_config=evaluations(),
        checkpoint_path=path,
        checkpoint_every=0.0,
    )

    assert not os.path.exists(path)
    close = {"rtol": 1e-5, "atol": 1e-6}  # as in the test above
    for name, values in whole_out.items():
        np.testing.assert_allclose(out[name], values, **close, err_msg=name)
    np.testing.assert_array_equal(state.rng, whole.rng)


def crashed_run(path: str, **agent_arguments) -> dict:
    """The options of a PPO call that crashed at its second evaluation,
    after saving at every stop point to path."""
    options: dict[str, Any] = {
        "seed": [0, 1],
        "n_timesteps": 32 * 6,
        "checkpoint_path": path,
    }
    seen = []

    def crash_at_the_second(metrics, index):
        seen.append(index)
        if seen.count(0) == 2 and index == 0:
            raise RuntimeError("the process died")

    agent = PPO(**agent_arguments)
    with pytest.raises(RuntimeError, match="the process died"):
        agent.train(
            **options,
            logging_config=evaluations(crash_at_the_second),
            checkpoint_every=0.0,
        )
    return options


TINY_PPO = {"env_id": "CartPole-v1", "n_envs": 2, "n_steps": 16, "n_epochs": 1}


@pytest.mark.parametrize(
    "changed, train_change, named",
    [
        ({"gamma": 0.9}, {}, ["gamma", "saved 0.99", "new 0.9"]),
        ({}, {"num_episode_test": 3}, ["num_episode_test", "saved 10", "new 3"]),
    ],
)
def test_a_resume_under_other_settings_is_refused_naming_them(
    tmp_path, changed, train_change, named
):
    """Catches an interrupted run resumed under an edited agent argument or
    evaluation option: the old state went on under the new settings, its
    evaluations joined to those made before the edit."""
    path = str(tmp_path / "run.ckpt")
    options = crashed_run(path, **TINY_PPO, gamma=0.99, batch_size=32)
    edited = PPO(**{**TINY_PPO, "gamma": 0.99, "batch_size": 32, **changed})
    with pytest.raises(ValueError, match="remove it to train afresh") as refused:
        edited.train(**options, logging_config=evaluations(), **train_change)
    for text in named:
        assert text in str(refused.value)
    assert os.path.exists(path)


def test_a_rerun_of_the_same_script_resumes_from_a_new_agent(tmp_path):
    """Catches a false refusal of an unchanged rerun: the script builds its
    agent again with the same arguments and must resume, removing the file."""
    path = str(tmp_path / "run.ckpt")
    options = crashed_run(path, **TINY_PPO, batch_size=32)
    _, out = PPO(**TINY_PPO, batch_size=32).train(
        **options, logging_config=evaluations()
    )
    assert not os.path.exists(path)
    # log_frequency 64 over 192 steps: evaluations at 64, 128 and 192.
    np.testing.assert_array_equal(out.timesteps, [64, 128, 192])


def test_periodic_saves_keep_the_default_evaluation_points(tmp_path):
    """Catches each save restarting the default logging from what is left:
    its about ten evaluations were then spread over the remainder, off the
    points of the run that never saved."""
    agent = PPO(**TINY_PPO, batch_size=32)
    _, out = agent.train(
        seed=[0, 1],
        n_timesteps=32 * 12,
        num_episode_test=1,
        checkpoint_path=str(tmp_path / "run.ckpt"),
        checkpoint_every=0.0,  # a save at every stop point
    )
    # The default evaluates about every tenth of the 384 steps, 39, rounded
    # up to whole iterations of 2 envs x 16 steps: 64. A piece trained after
    # a save from 320 steps left or fewer would evaluate every 32.
    np.testing.assert_array_equal(out.timesteps, np.arange(64, 385, 64))


def test_a_save_slower_than_the_grace_allows_warns(tmp_path, monkeypatch):
    """Catches a save too slow for a reboot's grace passing silently: the
    user then learns only after a reboot that the run was lost."""
    import ajax.agents.base as base

    monkeypatch.setattr(base, "SLOW_SAVE_SECONDS", -1.0)  # any save is slow
    agent = PPO(env_id="CartPole-v1", n_envs=2, n_steps=16, n_epochs=1, batch_size=32)
    with pytest.warns(UserWarning, match="grace"):
        agent.train(
            seed=[0],
            n_timesteps=32 * 4,
            logging_config=evaluations(),
            checkpoint_path=str(tmp_path / "run.ckpt"),
            checkpoint_every=0.0,
        )


def test_pieces_grow_back_when_they_train_well_under_their_target():
    """Catches a piece length kept although its pieces train far faster than
    the target: chosen from a slow timing, or brought by a resumed call,
    4-tick pieces of 250 packed SAC Hopper runs each paid a
    piece's fixed cost, and the search trained at 0.5 steps/s a run."""
    clock = TickClock(tick_seconds=0.0)
    stop = StopRequest(piece_seconds=1.0, piece=4, clock=clock)
    stop.plan([64])
    piece_taking(stop, clock, 4, seconds=30.0)  # compiles
    piece_taking(stop, clock, 4, seconds=0.0625)  # 1/64 s a tick
    # 1 s at 1/64 s a tick: 64 ticks, the chunk itself.
    assert stop.piece == 64


def test_a_one_tick_piece_paying_a_fixed_cost_grows_back():
    """Catches pieces that never grow back once a piece's fixed cost alone
    passes the growth bound: 1-tick pieces of 250 packed SAC Hopper runs took
    0.3 s each, over a quarter of the 1 s target, and the search resumed with
    them trained at 2 steps/s a run."""
    clock = TickClock(tick_seconds=0.0)
    stop = StopRequest(piece_seconds=1.0, piece=1, clock=clock)
    stop.plan([10_000])
    piece_taking(stop, clock, 1, seconds=30.0)  # compiles
    piece_taking(stop, clock, 1, seconds=0.3)
    # 1 s at 0.3 s a tick: 3 ticks; the divisor of the 10,000-tick chunk
    # from 1 to 3 nearest it is 2.
    assert stop.piece == 2


def test_a_piece_is_timed_by_its_training_not_its_dispatch_under_vmap():
    """Catches a piece timed by when its work was sent rather than done:
    packed runs train in a Python loop under jax.vmap, where waiting on a
    tracer returns at once, so the work of earlier pieces fell into later
    timings and the piece length came out of noise (4 ticks for a 1 s
    target). Once trained() returns, the piece's work is done: little
    is left to wait for outside the vmap."""
    import time

    @jax.jit
    def piece(x):  # about a tenth of a second of work on a CPU
        return jax.lax.fori_loop(0, 150, lambda i, y: jnp.tanh(y @ y.T), x)

    returned = []

    def run(x):
        stop = StopRequest()
        stop.begin()
        state = piece(x)
        stop.trained(state, 1)
        returned.append(time.perf_counter())
        return state

    x = jnp.ones((2, 300, 300))
    jax.block_until_ready(jax.vmap(run)(x))  # compiles
    start = time.perf_counter()
    jax.block_until_ready(jax.vmap(run)(x))
    end = time.perf_counter()
    left = end - returned[-1]
    assert left < 0.25 * (end - start), (left, end - start)


class OneSecondAPiece(StopRequest):
    """Each piece begun moves the clock on by one second; counts the saves."""

    made: list[OneSecondAPiece] = []

    def __init__(self, **kw: object) -> None:
        self.now = 0.0
        super().__init__(clock=lambda: self.now, **kw)  # type: ignore[arg-type]
        self.saves, self.lengths = 0, list[int]()
        OneSecondAPiece.made.append(self)

    def begin(self) -> None:
        self.now += 1.0
        super().begin()

    def trained(self, state: object, length: int) -> bool:
        self.lengths.append(length)
        return super().trained(state, length)

    def saved(self) -> None:
        self.saves += 1
        super().saved()


@pytest.mark.parametrize(
    "sweep", [None, [{"actor_learning_rate": 1e-3}, {"actor_learning_rate": 1e-4}]]
)
def test_a_resumed_packed_call_trains_until_its_save_comes_due(
    tmp_path, monkeypatch, sweep
):
    """Catches a resumed call whose save timer runs while its training is
    only traced: packed runs resuming after a save trace their training
    abstractly first (kept_unbatched), and a stop that took the traced pieces
    as trained saved after the first real piece of every call (250 packed SAC
    Hopper runs trained one tick an hour, between hourly saves)."""
    import ajax.agents.base as base

    monkeypatch.setattr(base, "StopRequest", OneSecondAPiece)
    OneSecondAPiece.made.clear()
    agent = PPO(env_id="CartPole-v1", n_envs=2, n_steps=16, n_epochs=1, batch_size=32)
    agent.train(
        seed=[0, 1],
        sweep=sweep,
        n_timesteps=32 * 12,
        logging_config=evaluations(),
        checkpoint_path=str(tmp_path / "run.ckpt"),
        checkpoint_every=2.0,
    )

    (stop,) = OneSecondAPiece.made
    # 12 iterations, evaluated every 2: six pieces of 2. A call's save timer
    # starts at its first piece's end (clock 1) and is due 2 s on, at the
    # third's: the first call saves there, the second trains pieces 4 to 6
    # (due at the sixth, the last: no save). Timed in the trace too, the
    # pieces of each resumed call came twice, and a save followed each
    # call's first real piece: 3 saves.
    assert stop.lengths == [2] * 6
    assert stop.saves == 1


@pytest.mark.parametrize("agent, first_update", [("SAC", 9), ("AVG", 10)])
def test_the_warmup_pieces_end_at_the_first_tick_that_updates(agent, first_update):
    """Bug caught: a replay agent's warm-up was counted one tick too long,
    so the last warm-up piece held an update tick and timed the piece length
    as if every tick were a fast warm-up one. Contract (StopRequest's
    updates_from: the ticks before the first update): with learning_starts
    10 and one env, SAC's replay holds 10 steps once tick 9 collected,
    while AVG learns from each step as it was collected, from tick 10."""
    import ajax

    stop = StopRequest()
    tiny = ajax.__dict__[agent](
        "Pendulum-v1",
        learning_starts=10,
        actor_architecture=("8", "relu"),
        critic_architecture=("8", "relu"),
    )
    tiny.stops_on = stop
    tiny.train(seed=0, n_timesteps=12, logging_config=None)
    assert stop.updates_from == first_update

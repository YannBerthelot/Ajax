"""LoggingConfig and the logging worker, which passes every run's
evaluations to its backends (ajax.logging.backends)."""

import dataclasses
import json
import multiprocessing as mp
import os
import pickle
import queue
import secrets
import string
import struct as pystruct
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np
from flax import struct
from tensorboardX.proto import event_pb2  # tensorboardX includes this!
from tqdm import tqdm

from ajax.logging.backends import (
    LoggingBackend,
    RunInfo,
    TensorBoardBackend,
    WandbBackend,
)
from ajax.user_warnings import warn_user


@struct.dataclass
class LoggingConfig:
    """Evaluation and logging for a train call: every log_frequency
    environment steps the agent is evaluated, train returns the evaluations,
    and each run (one per seed) logs them to the backends.

    backends: the LoggingBackend objects every run logs to, such as
        TensorBoardBackend(folder) and WandbBackend(project, group), or one
        of your own (see LoggingBackend). When backends is not given and
        neither flag below is set, each run writes TensorBoard files to
        folder/tensorboard/RUN_ID/. Pass backends=() to keep the
        evaluations in memory only: train still returns them. The deprecated
        flags use_wandb (on unless set False, once either flag is set) and
        use_tensorboard (off unless set True) still name backends; with
        backends given, setting either flag is refused.
    config: stored with each run, with the agent's run configuration merged in.
    project_name, group_name: the W&B project and group of use_wandb.
    run_name: the prefix of each run's name: a run's name is
        the run_name, an underscore, then the run id, or the run id alone
        when run_name is None.
    log_frequency: environment steps between evaluations.
    folder: where TensorBoard writes, folder/tensorboard/RUN_ID/ (the
        working directory when None).
    evaluate_last_fifth_only: evaluate only in the last fifth of training,
        for hyperparameter searches that read the final scores; with
        use_wandb, the W&B run gets no steps (WandbBackend(steps=False)).
    sweep: deprecated, the earlier name of evaluate_last_fifth_only (not
        train's sweep, which trains several configurations in one program).
    episode_returns: each evaluation also logs every test episode's
        return, Eval/episode returns, (num_episode_test,), so train's
        evaluations hold it as (members, evaluations, num_episode_test);
        every other evaluation metric is one number. On the agents
        evaluating through the shared loop (ajax.agents.loop).
    training_metrics: what an evaluation logs of the training metrics (the
        losses, the gradient norms, the extensions' training metrics):
        "last", the update just before it, or "mean", each metric's mean
        over the updates since the last log, which computes the metrics on
        every update (docs/guide/logging.md gives the cost). On the agents
        training through the shared loop's ticks (ajax.agents.loop).
    evaluation_device: a JAX device, such as jax.devices("cpu")[0] or a
        second GPU, to evaluate on in a thread while training goes on
        (ajax.async_evaluation); None: training waits for each evaluation.
        Not the training GPU: one process's programs on a GPU run one after
        the other. On the CPU, a MuJoCo Warp run is evaluated on pure-JAX
        physics.
    on_evaluation: a function called in the training process with each
        member's evaluation, on_evaluation(metrics, index): the metrics as
        NumPy arrays and the member's position among train's members. A backend
        logs in a process of its own; this is for what must happen here,
        such as printing (ajax.logging.progress.ProgressPrinter).
    on_progress: a function called in the training process as training goes
        on, on_progress(done, index): the fraction of the call's training
        that member index has done, 1.0 at its end, about a hundred times a
        call on accelerators and twenty on CPU, from the training's programs
        (ajax.perf_utils.build_chunked_train); train's own bar uses it
        (ajax.logging.progress.ProgressBar).
    """

    config: dict = struct.field(default_factory=dict)
    project_name: Optional[str] = None
    run_name: Optional[str] = None
    log_frequency: int = 10_000
    group_name: Optional[str] = None
    folder: Optional[str] = None
    # None: not set, which tells the flags apart from backends.
    use_tensorboard: Optional[bool] = None
    use_wandb: Optional[bool] = None
    evaluate_last_fifth_only: bool = False
    episode_returns: bool = False
    training_metrics: str = struct.field(pytree_node=False, default="last")
    # Deprecated for evaluate_last_fifth_only.
    sweep: bool = False
    # None: not given, so the flags decide; () names no backend at all.
    backends: Optional[tuple] = struct.field(pytree_node=False, default=None)
    evaluation_device: Any = struct.field(pytree_node=False, default=None)
    on_evaluation: Any = struct.field(pytree_node=False, default=None)
    on_progress: Any = struct.field(pytree_node=False, default=None)

    def __post_init__(self) -> None:
        if self.log_frequency < 1:
            raise ValueError(
                f"log_frequency={self.log_frequency}: pass the number of"
                " environment steps between two evaluations, 1 or more. A run"
                " without evaluations is train(logging_config=None)."
            )
        if self.training_metrics not in ("last", "mean"):
            raise ValueError(
                "LoggingConfig's training_metrics is 'last' or 'mean', got"
                f" {self.training_metrics!r}."
            )
        if self.sweep:
            warn_user(
                "LoggingConfig's sweep is deprecated: it is now"
                " evaluate_last_fifth_only (train's sweep is another thing).",
                FutureWarning,
            )
            object.__setattr__(self, "evaluate_last_fifth_only", True)
            # Read once: a copy (replace) does not warn again.
            object.__setattr__(self, "sweep", False)
        flag_set = self.use_wandb is not None or self.use_tensorboard is not None
        if flag_set and self.backends is None:
            warn_user(
                "LoggingConfig's use_wandb and use_tensorboard are deprecated:"
                " name the backends instead, such as"
                " backends=(TensorBoardBackend(folder),),"
                " backends=(WandbBackend(project, group),), or backends=() for"
                " none.",
                FutureWarning,
            )
        if self.backends is not None and flag_set:
            raise ValueError(
                "LoggingConfig takes its backends either as backends=(...) or"
                " through use_wandb and use_tensorboard, not both: name every"
                " one in backends, such as backends=(TensorBoardBackend(folder),"
                " WandbBackend(project, group))."
            )
        if isinstance(self.backends, LoggingBackend):
            raise TypeError(
                "LoggingConfig's backends is a tuple of backends: write"
                f" backends=({type(self.backends).__name__}(...),), with the"
                " trailing comma."
            )
        for backend in self.backends or ():
            if not isinstance(backend, LoggingBackend):
                raise TypeError(
                    f"{backend!r} is not a logging backend: it needs open, log"
                    " and close methods (see LoggingBackend)."
                )

    @property
    def run_backends(self) -> tuple:
        """The backends every run logs to: backends, else those the flags
        name, else TensorBoard's (folder/tensorboard/RUN_ID/)."""
        if self.backends is not None:
            return tuple(self.backends)
        if self.use_wandb is None and self.use_tensorboard is None:
            return (TensorBoardBackend(folder=self.folder or "."),)
        backends: list = []
        # As before the flags were deprecated: W&B on unless set False.
        if self.use_wandb is None or self.use_wandb:
            backends.append(
                WandbBackend(
                    project=self.project_name,
                    group=self.group_name,
                    steps=not self.evaluate_last_fifth_only,
                )
            )
        if self.use_tensorboard:
            backends.append(TensorBoardBackend(folder=self.folder or "."))
        return tuple(backends)

    def with_agent_config(self, agent_config: dict) -> "LoggingConfig":
        """The copy a train call logs with: the agent's run configuration
        merged into config, and the backends named, so the flags are read
        (and warned about) once. A copy, so one LoggingConfig can serve
        several agents' runs."""
        merged = dict(self.config)
        merged.update(agent_config)
        return dataclasses.replace(
            self,
            config=merged,
            backends=self.run_backends,
            use_wandb=None,
            use_tensorboard=None,
        )

    @property
    def backend(self) -> bool:
        """Whether a run writes anywhere, so needs the logging worker;
        without a backend it still evaluates (train returns the
        evaluations)."""
        return bool(self.run_backends)


def new_run_id() -> str:
    """A fresh run id in W&B's format (wandb.sdk.lib.runid.generate_id:
    8 random base-36 digits), without importing wandb."""
    alphabet = string.ascii_lowercase + string.digits
    return "".join(secrets.choice(alphabet) for _ in range(8))


# 'spawn' is required: we start the process AFTER JAX has initialised CUDA,
# so 'fork' would copy a live CUDA context into the child and cause crashes.
_mp_ctx = mp.get_context("spawn")

_log_queue: Optional[Any] = None  # _mp_ctx.Queue at runtime
_log_process: Optional[Any] = None  # _mp_ctx.Process at runtime
_pending_init_msgs: list = []  # messages buffered before worker starts
# The backends sent to the worker, each at the index the worker holds it at.
_sent_backends: list = []


def _call(backend: Any, method: str, *args: Any) -> None:
    """One backend call in the worker. A failure is reported, not raised:
    logging must never stop training, nor the other backends."""
    try:
        getattr(backend, method)(*args)
    except Exception as exc:
        print(f"[logging worker] {type(backend).__name__}.{method} failed: {exc}")


def _logging_worker(q: Any) -> None:
    """
    Single worker process: passes every run's messages to its backends.

    Message protocol:
        ("backend", index, backend)   — a backend, at its index
        ("open",    indices, run)     — a run (RunInfo) and its backends
        ("log",     run_id, metrics, step) — one evaluation of a run
        None                          — poison pill / shutdown
    """
    backends: dict = {}
    # run_id -> the backends its steps go to
    routes: dict = {}

    while True:
        try:
            item = q.get(timeout=1.0)
        except queue.Empty:
            continue
        except Exception as exc:
            # A message this process cannot unpickle, such as a backend whose
            # class it cannot import (one defined in a notebook): reported
            # and dropped.
            print(f"[logging worker] dropped a message it cannot read: {exc}")
            continue

        if item is None:  # poison pill — close every backend and shut down
            break

        kind = item[0]
        if kind == "backend":
            _, index, backend = item
            backends[index] = backend
        elif kind == "open":
            _, indices, run = item
            routes[run.run_id] = [backends[i] for i in indices if i in backends]
            for backend in routes[run.run_id]:
                _call(backend, "open", run)
        elif kind == "log":
            _, run_id, metrics, step = item
            for backend in routes.get(run_id, []):
                _call(backend, "log", run_id, step, metrics)

    for backend in backends.values():
        _call(backend, "close")


UNGUARDED_SCRIPT = (
    "Ajax's logging runs in a process of its own, which imports your script:"
    " a script that trains at its top level then trains again inside it, and"
    " the run's logs are lost. Put the training under"
    ' `if __name__ == "__main__":`.'
)


def start_async_logging() -> None:
    """Spawn the logging process (once; no-op if already running)."""
    global _log_queue, _log_process, _pending_init_msgs
    if _log_process is None or not _log_process.is_alive():
        _log_queue = _mp_ctx.Queue()
        # Force CPU in the child: importing this module imports ajax, and so
        # jax, which would otherwise pre-allocate GPU memory in the worker.
        _old = os.environ.get("JAX_PLATFORMS")
        os.environ["JAX_PLATFORMS"] = "cpu"
        _log_process = _mp_ctx.Process(
            target=_logging_worker, args=(_log_queue,), daemon=True
        )
        try:
            _log_process.start()
        except RuntimeError as error:
            # Python refuses a process started while another is being
            # imported: this is the worker, importing a script that trains
            # at its top level. It ends with the message alone: a traceback
            # of the spawn machinery buried it. Python names this refusal
            # in its message only (the worker's parent_process is not set
            # until the import ends).
            if "bootstrapping phase" in str(error):
                raise SystemExit(UNGUARDED_SCRIPT) from error
            raise
        finally:
            _restore_platforms(_old)
        for msg in _pending_init_msgs:
            _log_queue.put(msg)
        _pending_init_msgs.clear()


def _restore_platforms(old: Optional[str]) -> None:
    """JAX_PLATFORMS as it was before the worker started."""
    if old is None:
        os.environ.pop("JAX_PLATFORMS", None)
    else:
        os.environ["JAX_PLATFORMS"] = old


def stop_async_logging() -> None:
    """Drain the queue, then stop the logging process."""
    global _log_queue, _log_process, _pending_init_msgs
    if _log_process is not None and _log_queue is not None:
        stop_logging_worker(_log_process, _log_queue)
    _log_queue = None
    _log_process = None
    _pending_init_msgs.clear()
    _sent_backends.clear()


def stop_logging_worker(process: Any, log_queue: Any) -> None:
    """Stop the logging worker running in process and reading log_queue: the
    poison pill, then up to 300 s for the process to end, after which it is
    terminated. A worker that exited non-zero is reported.

    The worker ends once it has taken the pill, after every earlier message,
    so its end is the end of the drain. The wait is on the process, not the
    queue: a worker that dies first, such as one importing a script that
    trains at its top level, never takes the pill, and a wait for the queue
    to empty never ended.
    """
    if process.is_alive():
        log_queue.put(None)  # poison pill
        process.join(timeout=300)
    if process.is_alive():
        process.terminate()
    elif process.exitcode not in (None, 0):
        warn_user(
            f"The logging process stopped early (exit code"
            f" {process.exitcode}): this run's logs are missing or"
            f" incomplete; train's evaluations are whole. {UNGUARDED_SCRIPT}"
        )
    # What the worker left unread has no reader: exiting must not wait to
    # flush it into the pipe, which it can fill.
    log_queue.cancel_join_thread()


def _send(message: tuple) -> None:
    """A backend or a run to the worker, or held until it starts.

    Checked to pickle here, before training: the queue pickles in a thread
    of its own, where a failure is only printed and the message lost.
    """
    try:
        pickle.dumps(message)
    except Exception as exc:
        raise TypeError(
            f"{message[-1]!r} cannot be copied into the logging worker, a"
            f" process of its own: it must be picklable ({exc})."
        ) from exc
    if _log_queue is not None:
        _log_queue.put(message)
    else:
        _pending_init_msgs.append(message)


def _worker_index(backend: Any) -> int:
    """backend's index in the worker, sent there on first use: one object
    serves every run of a train call, and equal backends are one sink."""
    for index, sent in enumerate(_sent_backends):
        if sent == backend:
            return index
    index = len(_sent_backends)
    _send(("backend", index, backend))
    _sent_backends.append(backend)
    return index


def init_logging(
    run_id: str, logging_config: LoggingConfig, run_seed: Optional[int] = None
) -> None:
    """
    Register a run with the logging config's backends: each backend's start,
    if it has one, runs here, before training (W&B creates the run, so it
    appears in the W&B UI immediately); the worker then opens the run.

    When run_seed is given (one call per seed), it is recorded alongside the
    config so every run is reproducible and can be paired across conditions by
    seed (see the per-run config.json written for TensorBoard runs).
    """
    if logging_config.run_name is None:
        name = run_id
    else:
        name = f"{logging_config.run_name}_{run_id}"
    run = RunInfo(
        run_id=run_id,
        name=name,
        config=logging_config.config,
        seed=run_seed,
    )
    # Each backend once, by its index in the worker (equal ones are one).
    backends: dict = {}
    for backend in logging_config.run_backends:
        backends.setdefault(_worker_index(backend), backend)
    for backend in backends.values():
        start = getattr(backend, "start", None)
        if start is not None:
            start(run)
    if backends:
        # The worker gets a copy, so the config's values that are not JSON
        # (an environment, a function), which may not pickle, go as their text.
        plain = json.loads(json.dumps(run.config, default=str))
        _send(("open", list(backends), dataclasses.replace(run, config=plain)))


def vmap_log(
    log_metrics: Dict[str, Any],
    index: int,
    run_ids: Sequence[str],
) -> None:
    """Forward per-seed metrics to the logging process."""
    if _log_queue is None:
        return None

    run_id = run_ids[index]
    # The callback gets CPU arrays: numpy reads them without dispatching
    # two JAX ops per metric.
    metrics_np = {k: np.asarray(v) for k, v in log_metrics.items()}
    metrics_np = {k: v for k, v in metrics_np.items() if not np.isnan(v).any()}
    step = int(metrics_np["timestep"])

    _log_queue.put(("log", run_id, metrics_np, step))
    return None


def iter_tfrecord(path):
    """
    Iterate raw record data from a TFRecord-style TensorBoard event file.
    (Each record is a length, its checksum, the data, then the data's checksum.)
    """
    with open(path, "rb") as f:
        while True:
            header = f.read(8)
            if len(header) < 8:
                break
            length = pystruct.unpack("<Q", header)[0]
            f.read(4)  # skip CRC of length
            data = f.read(length)
            f.read(4)  # skip CRC of data
            if not data:
                break
            yield data


def load_scalars_from_tfevents(log_dir):
    """
    Reads all scalar summaries from TensorBoard event files
    using only tensorboardX (no TensorFlow, no tensorboard).
    """
    log_dir = Path(log_dir)
    event_files = list(log_dir.glob("**/events.out.tfevents.*"))
    all_events = defaultdict(list)

    for event_file in tqdm(event_files, desc="Reading events"):
        for record in iter_tfrecord(event_file):
            e = event_pb2.Event()
            e.ParseFromString(record)
            if not e.summary:
                continue
            for v in e.summary.value:
                if v.HasField("simple_value"):
                    all_events[v.tag].append((e.step, v.simple_value))

    for tag in all_events:
        all_events[tag].sort(key=lambda x: x[0])

    return all_events

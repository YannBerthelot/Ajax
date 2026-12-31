"""What a train call shows and returns: without a logging configuration of
its own, a line per evaluation, printed in the training process
(ProgressPrinter), under it a progress bar on a terminal or in a
notebook (ProgressBar), and the evaluations by name
(Evaluations); with one, the line it starts with, saying where it
logs."""

from __future__ import annotations

import dataclasses
import json
import math
import os
import sys
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from typing import Any, Callable, Optional

import jax
import numpy as np
import setproctitle

from ajax.logging.backends import TensorBoardBackend, WandbBackend
from ajax.logging.wandb_logging import LoggingConfig
from ajax.user_warnings import warn_user

RETURN = "Eval/episodic mean reward"
TIMESTEP = "timestep"
# A train call without a logging configuration evaluates about this often.
DEFAULT_EVALUATIONS = 10


def default_log_frequency(n_timesteps: int, iteration_steps: int = 1) -> int:
    """Environment steps between evaluations for about
    DEFAULT_EVALUATIONS over n_timesteps: a tenth of them,
    rounded up to a whole number of the agent's iterations of
    iteration_steps steps, so every evaluation comes after as many
    iterations as the last and the run compiles one length of them."""
    tenth = max(1, -(-int(n_timesteps) // DEFAULT_EVALUATIONS))
    return -(-tenth // iteration_steps) * iteration_steps


class Evaluations(dict):
    """A train call's evaluations: the dict of every logged name to an array
    with a row per member (seed) and a column per evaluation, with the two
    most read by name. members: the call's members, as agent.members lists
    them when the call returns (None on evaluations built otherwise)."""

    members: Optional[list] = None

    def by_configuration(self, values: Any = None) -> list:
        """values (returns when None), a row per member of this call, as
        (configuration, rows) pairs in its sweep's order, each
        configuration's rows one per seed."""
        members = self._own_members()
        # Deferred: ajax.agents imports this module.
        from ajax.agents.sweep import by_configuration

        return by_configuration(members, self.returns if values is None else values)

    def to_records(self) -> list[dict[str, Any]]:
        """Every evaluation of every member as one row: a dict of the
        member's seed, its swept values, the timestep and every other
        logged name, in plain Python numbers. Rows go member by member, as
        the returns' rows do, each member's in time order. One row per
        evaluation and a column per logged name is the long form seaborn and
        pandas group and plot directly (hue="seed", x="timestep"), with no
        reshaping. An evaluation the call did not reach (a timestep of -1)
        makes no row."""
        members = self._own_members()
        arrays = {name: np.asarray(self[name]) for name in self}
        metrics = sorted(name for name in arrays if name != TIMESTEP)
        records = []
        for row, member in enumerate(members):
            steps = arrays[TIMESTEP][row].tolist()
            values = {name: arrays[name][row].tolist() for name in metrics}
            for column, step in enumerate(steps):
                if step < 0:
                    continue
                record = dict(member)
                record[TIMESTEP] = step
                for name in metrics:
                    record[name] = values[name][column]
                records.append(record)
        return records

    def to_frame(self) -> Any:
        """The rows of to_records as a pandas DataFrame."""
        try:
            import pandas
        except ImportError as error:
            raise ImportError(
                "Evaluations.to_frame needs pandas: pip install pandas."
                " Evaluations.to_records gives the same rows without it."
            ) from error
        return pandas.DataFrame.from_records(self.to_records())

    def save(self, path: Any) -> None:
        """Write these evaluations and their members to path, a NumPy .npz
        file that Evaluations.load reads back exactly."""
        names = sorted(self)
        # The names go in as text, not as the file's keys: a key becomes a
        # file name inside the archive, and logged names hold slashes.
        arrays: dict[str, Any] = {
            "names": np.array(json.dumps(names)),
            "members": np.array(json.dumps(self.members, default=float)),
        }
        for i, name in enumerate(names):
            arrays[f"array_{i}"] = np.asarray(self[name])
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path: Any) -> Evaluations:
        """The evaluations Evaluations.save wrote to path, with their
        members."""
        with np.load(path, allow_pickle=False) as stored:
            names = json.loads(str(stored["names"]))
            evaluations = cls(
                (name, stored[f"array_{i}"]) for i, name in enumerate(names)
            )
            evaluations.members = json.loads(str(stored["members"]))
        return evaluations

    def _own_members(self) -> list:
        if self.members is None:
            raise ValueError(
                "These evaluations do not record their train call's members:"
                " use the evaluations a train call returns."
            )
        return self.members

    @property
    def returns(self) -> Any:
        """The mean evaluation return: a row per member, a column per
        evaluation."""
        return self[RETURN]

    @property
    def timesteps(self) -> Any:
        """The environment step of each evaluation, the same for every
        member."""
        return self[TIMESTEP][0]

    def layout(self, rows: str = "seed") -> str:
        """How returns is laid out, on one line: a row per rows
        (a single seed has a row too), a column per evaluation, with its
        shape."""
        shape = tuple(np.shape(self[RETURN]))
        return (
            f"evaluations.returns has a row per {rows} and a column per"
            f" evaluation: shape {shape}."
        )

    def __repr__(self) -> str:
        # The layout before the arrays: a dict's own repr opens on them,
        # where the row of a single seed reads as one more bracket.
        if RETURN not in self:
            return f"Evaluations({dict.__repr__(self)})"
        names = ", ".join(sorted(self))
        return (
            f"Evaluations: {self.layout()} Every logged name has that"
            f" layout ({names}); dict(evaluations) shows the arrays."
        )


def _flatten(evaluations: Evaluations) -> tuple[list, tuple]:
    names = tuple(sorted(evaluations))
    return [evaluations[name] for name in names], names


def _unflatten(names: tuple, values: Sequence[Any]) -> Evaluations:
    return Evaluations(zip(names, values, strict=True))


# As a dict is: the leaves in the order of the sorted names.
jax.tree_util.register_pytree_node(Evaluations, _flatten, _unflatten)


def describe_duration(seconds: float) -> str:
    """A duration as a person reads it: seconds, then minutes, then hours."""
    if seconds < 90:
        return f"{seconds:.0f} s"
    if seconds < 90 * 60:
        return f"{seconds / 60:.0f} min"
    hours, minutes = divmod(round(seconds / 60), 60)
    return f"{hours} h {minutes:02d} min"


def summary(scores: Sequence[float], unit: str) -> str:
    """The mean return of scores, with their range when several."""
    text = f"return {np.mean(scores):.1f}"
    if len(scores) > 1:
        text += (
            f" (min {min(scores):.1f}, max {max(scores):.1f} over {len(scores)} {unit})"
        )
    return text


def bar_class() -> Any:
    """tqdm.auto's bar: a widget in a Jupyter notebook with ipywidgets, else
    text. Imported when a call draws one: in a notebook without ipywidgets,
    tqdm warns at import that it draws none."""
    from tqdm.auto import tqdm

    return tqdm


def draws_bars() -> bool:
    """Whether a bar shows here, as tqdm draws one: in a notebook, or when
    standard error is a terminal; not in a log file or CI, where a default
    run prints its lines alone."""
    notebook = any(cls.__module__ == "tqdm.notebook" for cls in bar_class().__mro__)
    isatty = getattr(sys.stderr, "isatty", None)
    return notebook or bool(isatty is not None and isatty())


class ProgressBar:
    """A train call's progress bar (tqdm): the steps trained, their rate and
    the time left. It moves as training goes on
    (LoggingConfig.on_progress: called with each member's fraction done)
    and appears once every member has reported once, so the compilation is
    not in its rate. together: the members train side by side and the bar
    stands at the slowest one; else in turn (one after another, or in groups),
    and it counts all their steps. make builds the tqdm bar."""

    def __init__(
        self,
        name: str,
        n_timesteps: int,
        members: int,
        together: bool = True,
        make: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.name, self.n_timesteps = name, int(n_timesteps)
        self.members, self.together = members, together
        self.make = make
        self.done: dict[int, float] = {}
        self.bar: Any = None
        self.lock = threading.Lock()

    @property
    def drawn(self) -> bool:
        """Whether the bar is on the screen, giving the time left."""
        return self.bar is not None and not self.bar.disable

    def __call__(self, done: float, index: Optional[int]) -> None:
        with self.lock:
            member = 0 if index is None else index
            self.done[member] = max(done, self.done.get(member, 0.0))
            if self.together and len(self.done) < self.members:
                return
            if self.together:
                total = self.n_timesteps
                steps = round(min(self.done.values()) * total)
            else:
                total = self.members * self.n_timesteps
                steps = round(sum(self.done.values()) * self.n_timesteps)
            if self.bar is None:
                make = self.make or bar_class()
                # Every report redrawn: they come about a hundred times a call.
                self.bar = make(
                    total=total,
                    initial=steps,
                    desc=self.name,
                    unit=" steps",
                    unit_scale=True,
                    mininterval=0,
                    miniters=1,
                )
            elif steps > self.bar.n:
                self.bar.update(steps - self.bar.n)

    def write(self, line: str) -> None:
        """Print line above the bar, which tqdm then draws again."""
        bar_class().write(line)

    def close(self) -> None:
        with self.lock:
            if self.bar is not None:
                self.bar.close()


class ProgressPrinter:
    """Prints a run's progress: a first line when training starts, one per
    evaluation, one at the end. From a run's second evaluation, a line ends
    with the call's time left, at the pace of the last interval between two
    evaluations: the first one's time holds the compilation, and the one
    after it can hold a second. With a bar, the lines print above it,
    and while it is drawn they leave it the time left.

    It is called in the training process with each member's metrics at each
    evaluation (LoggingConfig.on_evaluation). The members train
    runs_at_once at a time, consecutive members side by side, one set
    after another: an evaluation is one line per set, its mean return and
    range, printed once every member of the set has come, and labelled with
    the set unless it holds every member. runs_at_once None: every
    member at once when together, else (a Gymnasium environment) one
    after another. groups: each member's group (a sweep's
    configuration); a line over more than one group is followed by one per
    group. write and clock are the print and the timer.
    """

    def __init__(
        self,
        title: str,
        labels: Sequence[str],
        end_timestep: int,
        together: bool = True,
        write: Callable[[str], None] = print,
        clock: Callable[[], float] = time.perf_counter,
        groups: Sequence[str] | None = None,
        runs_at_once: Optional[int] = None,
        bar: Optional[ProgressBar] = None,
    ) -> None:
        self.title, self.labels = title, list(labels)
        self.groups = list(groups) if groups and len(set(groups)) > 1 else []
        self.end_timestep, self.together = int(end_timestep), together
        if runs_at_once is None:
            runs_at_once = len(self.labels) if together else 1
        self.runs_at_once = runs_at_once
        self.write = write if bar is None else bar.write
        self.clock, self.bar = clock, bar
        self.started = clock()
        # The scores that have come, by the set's first member and the step.
        self.waiting: dict[tuple[int, int], dict[int, float]] = {}
        self.lock = threading.Lock()
        # Each set's first evaluation step and its last (step, elapsed), by
        # the set's first member.
        self.first_step: dict[int, int] = {}
        self.last_seen: dict[int, tuple[int, float]] = {}

    def start(self) -> None:
        self.started = self.clock()
        self.write(
            f"{self.title}: compiling, then a line per evaluation"
            " (pass logging_config=None for a silent run with none)."
        )

    def time_left(self, step: int, elapsed: float, members: range) -> Optional[float]:
        """The call's seconds left after the evaluation at step of the
        set of members: None on its first evaluation and its last. The
        sets still to come add as long each as this one (its first
        evaluation comes one interval after its start)."""
        first = self.first_step.setdefault(members.start, step)
        previous = self.last_seen.get(members.start)
        self.last_seen[members.start] = (step, elapsed)
        if previous is None or step >= self.end_timestep:
            return None
        previous_step, previous_elapsed = previous
        interval = step - previous_step
        seconds_per_step = (elapsed - previous_elapsed) / interval
        steps_left = self.end_timestep - step
        sets_after = math.ceil((len(self.labels) - members.stop) / self.runs_at_once)
        steps_left += sets_after * (self.end_timestep - first + interval)
        return seconds_per_step * steps_left

    def __call__(self, metrics: Mapping[str, Any], index: Any) -> None:
        step = int(np.asarray(metrics[TIMESTEP]))
        score = float(np.asarray(metrics.get(RETURN, np.nan)))
        member = int(index)
        with self.lock:
            first = member - member % self.runs_at_once
            members = range(first, min(first + self.runs_at_once, len(self.labels)))
            scores = self.waiting.setdefault((first, step), {})
            scores[member] = score
            if len(scores) == len(members):
                del self.waiting[(first, step)]
                self.line(step, [scores[m] for m in members], members)

    def line(self, step: int, scores: list, members: range) -> None:
        elapsed = self.clock() - self.started
        text = f"{step:>11,} / {self.end_timestep:,} steps | "
        text += summary(scores, "runs" if self.groups else "seeds")
        if not (self.together and len(members) == len(self.labels)):
            text += f" | {self.labels[members.start]}"
            if len(members) > 1:
                text += f" to {self.labels[members.stop - 1]}"
        text += f" | {elapsed:.1f} s"
        left = self.time_left(step, elapsed, members)
        # Under a second left is no estimate worth a word; a drawn bar gives
        # its own.
        bar_drawn = self.bar is not None and self.bar.drawn
        if left is not None and round(left) >= 1 and not bar_drawn:
            text += f", about {describe_duration(left)} left"
        self.write(text)
        groups = self.groups[members.start : members.stop]
        if len(set(groups)) < 2:
            return
        for group in dict.fromkeys(groups):
            own = [s for s, g in zip(scores, groups, strict=True) if g == group]
            self.write(f"{'':>14}{group}: {summary(own, 'seeds')}")

    def close(self, evaluations: Any = None) -> None:
        """The last line, with how the returned evaluations are laid
        out: every call prints it, since a single seed has its row too."""
        if self.bar is not None:
            self.bar.close()
        text = f"Done in {self.clock() - self.started:.1f} s."
        if isinstance(evaluations, Evaluations) and RETURN in evaluations:
            text += " " + evaluations.layout("run" if self.groups else "seed")
        self.write(text)


class ProgressFile:
    """Writes a run's share done to path for a job scheduler or a
    dashboard (progress_file_path) as {"done": share, "total": 1}, from a train
    call's reports (LoggingConfig.on_progress). The file is replaced
    whole, never rewritten in place, so a reader never sees half of it.
    members side by side (together): the share of the slowest one;
    trained in turn: their mean. span: the run's share at the call's
    start and end, for a run trained in several calls. Writes come at
    most once per interval of clock time, the interval being every seconds,
    apart from the one at the call's end.
    """

    def __init__(
        self,
        path: str,
        members: int,
        together: bool = True,
        span: tuple[float, float] = (0.0, 1.0),
        clock: Callable[[], float] = time.monotonic,
        every: float = 10.0,
    ) -> None:
        self.path, self.members, self.together = path, members, together
        self.span, self.clock, self.every = span, clock, every
        self.done: dict[int, float] = {}
        self.written_at: Optional[float] = None
        self.lock = threading.Lock()

    def __call__(self, done: float, index: Optional[int]) -> None:
        with self.lock:
            member = 0 if index is None else int(index)
            self.done[member] = max(done, self.done.get(member, 0.0))
            shares = [self.done.get(m, 0.0) for m in range(self.members)]
            call = min(shares) if self.together else sum(shares) / self.members
            now = self.clock()
            recent = self.written_at is not None and now - self.written_at < self.every
            if call < 1.0 and recent:
                return
            self.written_at = now
            first, last = self.span
            self.write(first + call * (last - first))

    def write(self, done: float) -> None:
        try:
            handle, temporary = tempfile.mkstemp(dir=os.path.dirname(self.path))
            with os.fdopen(handle, "w") as file:
                json.dump({"done": done, "total": 1}, file)
            os.replace(temporary, self.path)
        except OSError as error:
            # A scheduler's display is not worth a run: it goes on without.
            warn_user(f"Could not write the progress file {self.path}: {error}")


#: The environment variables naming a progress file, the first set wins.
#: LAB_PROGRESS is the name the labd scheduler sets; AJAX_PROGRESS_FILE is
#: the scheduler-neutral one, for Slurm jobs or a dashboard.
PROGRESS_FILE_VARIABLES = ("AJAX_PROGRESS_FILE", "LAB_PROGRESS")


def progress_file_path(environ: Mapping[str, str] = os.environ) -> Optional[str]:
    """The progress file environ names, or None."""
    for variable in PROGRESS_FILE_VARIABLES:
        path = environ.get(variable)
        if path:
            return path
    return None


#: The environment variables naming a run for its process title, the first set
#: wins. labd sets LAB_NAME to <project>/<job id>, so htop and nvidia-smi show
#: it rather than the interpreter's path; AJAX_PROCESS_TITLE is the
#: scheduler-neutral one.
PROCESS_TITLE_VARIABLES = ("AJAX_PROCESS_TITLE", "LAB_NAME")


def title_process(environ: Mapping[str, str] = os.environ) -> None:
    """Sets this process's title to the name environ gives it, if any. A
    scheduler cannot set it at launch: renaming argv[0] makes Python lose
    its virtual environment."""
    for variable in PROCESS_TITLE_VARIABLES:
        title = environ.get(variable)
        if title:
            setproctitle.setproctitle(title)
            return


def with_progress_file(
    logging_config: Any,
    members: int,
    together: bool,
    span: tuple[float, float],
    environ: Mapping[str, str] = os.environ,
) -> Any:
    """logging_config reporting to a ProgressFile too, after its
    own on_progress, when environ names one (progress_file_path);
    unchanged otherwise. A run of logging_config=None trains as one
    program, with no reports to write (APG's too)."""
    path = progress_file_path(environ)
    if not path or not isinstance(logging_config, LoggingConfig):
        return logging_config
    writer = ProgressFile(path, members, together, span)
    given = logging_config.on_progress

    def report(done: float, index: Optional[int]) -> None:
        if given is not None:
            given(done, index)
        writer(done, index)

    return dataclasses.replace(logging_config, on_progress=report)


def run_title(agent_name: str, seeds: Sequence[int], n_timesteps: int) -> str:
    """What a train call's first line names: the agent, its runs, their steps."""
    return f"{agent_name}, {len(seeds)} run(s) of {n_timesteps:,} steps"


def logging_destinations(logging_config: LoggingConfig) -> str:
    """Where logging_config's runs are logged, in words."""
    destinations = []
    for backend in logging_config.run_backends:
        if isinstance(backend, TensorBoardBackend):
            folder = os.path.join(backend.folder, "tensorboard")
            destinations.append(f"TensorBoard in {folder}")
        elif isinstance(backend, WandbBackend):
            project = f" (project {backend.project})" if backend.project else ""
            destinations.append(f"Weights & Biases{project}")
        else:
            destinations.append(type(backend).__name__)
    if not destinations:
        return "memory only (train returns the evaluations)"
    return " and ".join(destinations)


def announce_logged_run(logging_config: LoggingConfig, title: str) -> str:
    """The line a run with a logging configuration of the caller's starts
    with: without it, such a run was silent until train returned, minutes
    later, with no word of where it logged."""
    when = f"an evaluation every {logging_config.log_frequency:,} steps"
    if logging_config.evaluate_last_fifth_only:
        when += " of the last fifth"
    line = (
        f"{title}: compiling, then {when}, logged to"
        f" {logging_destinations(logging_config)}."
    )
    if logging_config.on_evaluation is None:
        line += " Nothing more prints until train returns."
    return line


def run_logging(
    logging_config: Any,
    agent_name: str,
    seeds: Sequence[int],
    n_timesteps: int,
    end_timestep: int,
    together: bool,
    iteration_steps: int = 1,
    groups: Sequence[str] | None = None,
    runs_at_once: Optional[int] = None,
) -> tuple[Any, Any]:
    """train's logging_config as the call runs it, and the printer to
    close at its end (None unless the default prints): a LoggingConfig or
    None as given; "default" becomes about ten evaluations
    (default_log_frequency) with a started ProgressPrinter,
    above a ProgressBar where one shows (draws_bars), and
    no backend, or None for a call of
    no step (one that only builds the state). groups: each member's
    configuration in a sweep, and train's runs_at_once, for the
    printer."""
    if not isinstance(logging_config, str):
        frequency = getattr(logging_config, "log_frequency", None)
        if frequency is not None and 0 < end_timestep < frequency:
            warn_user(
                f"log_frequency={frequency} is past this run's last timestep"
                f" ({end_timestep}): no evaluation happens, and the evaluations"
                " come back empty. Pass LoggingConfig(log_frequency=...) of at"
                f" most {end_timestep}."
            )
        # The default's config, resolved once for a call trained in pieces
        # (checkpoint_path), printed its first line already.
        announced = isinstance(
            getattr(logging_config, "on_evaluation", None), ProgressPrinter
        )
        if isinstance(logging_config, LoggingConfig) and n_timesteps >= 1:
            if not announced:
                print(
                    announce_logged_run(
                        logging_config, run_title(agent_name, seeds, n_timesteps)
                    )
                )
        return logging_config, None
    if logging_config != "default":
        raise ValueError(
            f"logging_config={logging_config!r}: pass a LoggingConfig,"
            ' None (no evaluation) or leave it out ("default").'
        )
    if n_timesteps < 1:
        return None, None
    # Off a terminal, no bar: the training programs make no reports.
    bar = None
    if draws_bars():
        # Side by side, the bar stands at the slowest member; trained in turn
        # (one after another, or in groups of runs_at_once), it adds up their
        # steps, so it moves from the first group on.
        all_at_once = runs_at_once is None or runs_at_once >= len(seeds)
        bar = ProgressBar(agent_name, n_timesteps, len(seeds), together and all_at_once)
    printer = ProgressPrinter(
        run_title(agent_name, seeds, n_timesteps),
        [f"seed {seed}" for seed in seeds],
        end_timestep,
        together=together,
        groups=groups,
        runs_at_once=runs_at_once,
        bar=bar,
    )
    printer.start()
    config = LoggingConfig(
        log_frequency=default_log_frequency(n_timesteps, iteration_steps),
        backends=(),
        on_evaluation=printer,
        on_progress=bar,
    )
    return config, printer


def finished(result: Any, printer: Any) -> Any:
    """train's (state, out) at its end: the printer closed once every
    report of the training has come, a dict of evaluations as
    Evaluations."""
    state, out = result
    if isinstance(out, dict) and not isinstance(out, Evaluations):
        out = Evaluations(out)
    # The last report runs on the device's timeline, after the training:
    # the printer's line and a progress file's last write wait for it.
    jax.effects_barrier()
    if printer is not None:
        printer.close(out)
    return state, out


def stopped(printer: Any) -> None:
    """Close the bar of a train call that raised (an interrupt, an error),
    so what follows starts on a line of its own."""
    if printer is not None and printer.bar is not None:
        printer.bar.close()

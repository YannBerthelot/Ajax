"""LoggingConfig's backends.

Contract (ajax.logging.backends):
- backends given: every run logs to exactly those. Each backend's start(run),
  if it has one, runs in the caller before training; in the logging worker
  one backend object opens every run before its first log, then gets each
  evaluation train returns as log(run_id, step, metrics), NaN metrics left
  out, and close once at the end.
- backends=(): no backend at all; train still returns the evaluations.
- backends not given: TensorBoardBackend(folder, the working directory when
  None), the default.
- use_wandb or use_tensorboard set (deprecated, so they warn, pointing to
  backends): they name WandbBackend(project_name, group_name), on unless
  use_wandb is False, and TensorBoardBackend(folder), as before. A train
  call's copy names its backends itself, so the flags warn once.
- backends with either flag set: refused, the message naming the backends
  form. A backend that cannot be copied into the worker: refused before
  training; one the worker cannot read stops neither the others nor train.
- WandbBackend(steps=False) creates each run and sends it no evaluation;
  use_wandb with sweep=True names it.
- config defaults to an empty dict of each LoggingConfig's own.
- WandbBackend.log_episode resumes the run and logs the GIF as a video and
  its return, at the step given (tests/test_episode_video.py covers the
  rest of agent.log_episode).
"""

from __future__ import annotations

import dataclasses
import json
import os
import sys
import threading
import warnings
from typing import Any

import pytest

from ajax.logging import LoggingConfig, RunInfo, TensorBoardBackend, WandbBackend
from tests.logging import fake_wandb
from tests.logging.test_logging_pins import AGENTS, SEEDS, logged_rows


@dataclasses.dataclass(frozen=True)
class RecordingBackend:
    """Writes each call it gets to a file, with its process and object."""

    path: str

    def _write(self, call: str, **fields: Any) -> None:
        line = {"call": call, "pid": os.getpid(), "object": id(self), **fields}
        with open(self.path, "a") as handle:
            handle.write(json.dumps(line) + "\n")

    def start(self, run: RunInfo) -> None:
        self._write("start", run_id=run.run_id, seed=run.seed)

    def open(self, run: RunInfo) -> None:
        self._write("open", run_id=run.run_id, name=run.name, seed=run.seed)

    def log(self, run_id: str, step: int, metrics: Any) -> None:
        values = {k: v.item() for k, v in metrics.items()}
        self._write("log", run_id=run_id, step=step, metrics=values)

    def close(self) -> None:
        self._write("close")


def train_sac(backends: tuple, run_name: str | None = "run") -> tuple[dict, list[str]]:
    """A tiny two-seed SAC run logging to backends: its evaluations and run ids."""
    make, n_timesteps, every = AGENTS["SAC"]
    logging = LoggingConfig(run_name=run_name, log_frequency=every, backends=backends)
    run_ids: list[str] = []
    _, evaluations = make().train(
        seed=SEEDS,
        n_timesteps=n_timesteps,
        num_episode_test=2,
        logging_config=logging,
        on_ids_ready=run_ids.extend,
    )
    return evaluations, run_ids


#: A train_sac run takes about 2 s on a laptop's CPU, and the slowest CI
#: runners take a few times longer: past a minute, it waits on a stop that
#: never ends (a message the worker never counts done), which would
#: otherwise hang the test run instead of failing this test.
STOP_DEADLINE = 60.0


def train_sac_within_deadline(backends: tuple) -> tuple[dict, list[str]]:
    """train_sac in a thread of its own; fails, rather than hangs, when the
    run does not end within STOP_DEADLINE seconds, and raises what it raised."""
    outcome: dict = {}

    def run() -> None:
        try:
            outcome["result"] = train_sac(backends)
        except BaseException as exc:
            outcome["error"] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(STOP_DEADLINE)
    if thread.is_alive():
        pytest.fail(f"the run did not end within {STOP_DEADLINE:.0f} s: stop hangs")
    if "error" in outcome:
        raise outcome["error"]
    return outcome["result"]


def as_seen(call: dict) -> tuple[bool, str, dict]:
    """Whether this process made the call, its name and its run's fields."""
    fields = {k: v for k, v in call.items() if k not in ("pid", "call", "object")}
    fields.pop("run_id")
    return call["pid"] == os.getpid(), call["call"], fields


def test_a_custom_backend_receives_every_evaluation_of_each_run(
    tmp_path: Any, wandb_calls: str
) -> None:
    path = str(tmp_path / "calls.jsonl")
    evaluations, run_ids = train_sac((RecordingBackend(path),))

    calls = fake_wandb.read_calls(path)
    in_worker = [c for c in calls if c["pid"] != os.getpid()]
    assert len({c["object"] for c in in_worker}) == 1
    assert [c["call"] for c in calls].count("close") == 1
    assert calls[-1]["call"] == "close"
    for seed_index, (seed, run_id) in enumerate(zip(SEEDS, run_ids, strict=True)):
        rows = logged_rows(evaluations, seed_index)
        expected = [
            (True, "start", {"seed": seed}),
            (False, "open", {"seed": seed, "name": f"run_{run_id}"}),
            *[(False, "log", {"step": t, "metrics": m}) for t, m in rows],
        ]
        got = [as_seen(c) for c in calls if c.get("run_id") == run_id]
        assert got == expected
    assert not os.path.exists(wandb_calls)  # W&B was not named


def test_a_run_without_a_run_name_is_named_by_its_id_alone(tmp_path: Any) -> None:
    """Bug: with run_name left at None, each run was named "None_<run id>"."""
    path = str(tmp_path / "calls.jsonl")
    _, run_ids = train_sac((RecordingBackend(path),), run_name=None)

    opened = [c for c in fake_wandb.read_calls(path) if c["call"] == "open"]
    assert sorted(c["name"] for c in opened) == sorted(run_ids)


def test_a_backend_the_worker_cannot_read_stops_neither_the_others_nor_train(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A class on this module in this process only, as one defined in a
    # notebook cell: it pickles here, and the worker cannot unpickle it.
    late = type("Late", (RecordingBackend,), {"__module__": __name__})
    monkeypatch.setattr(sys.modules[__name__], "Late", late, raising=False)
    path = str(tmp_path / "calls.jsonl")
    backends = (late(path + ".late"), RecordingBackend(path))
    evaluations, run_ids = train_sac_within_deadline(backends)

    logged = [c for c in fake_wandb.read_calls(path) if c["call"] == "log"]
    assert len(logged) == len(SEEDS) * len(logged_rows(evaluations, 0))


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ({}, (TensorBoardBackend(),)),
        ({"folder": "runs"}, (TensorBoardBackend(folder="runs"),)),
        ({"backends": (WandbBackend(),)}, (WandbBackend(),)),
        ({"backends": ()}, ()),
        ({"sweep": True}, (TensorBoardBackend(),)),
    ],
    ids=["default", "folder", "backends", "none", "sweep"],
)
def test_runs_log_to_the_backends_given_else_to_tensorboard(
    fields: dict, expected: tuple
) -> None:
    assert LoggingConfig(**fields).run_backends == expected


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        ({"use_wandb": True}, (WandbBackend(),)),
        ({"use_wandb": False}, ()),
        (
            {"project_name": "p", "group_name": "g", "use_tensorboard": True},
            (WandbBackend(project="p", group="g"), TensorBoardBackend(folder=".")),
        ),
        (
            {"use_wandb": False, "use_tensorboard": True, "folder": "runs"},
            (TensorBoardBackend(folder="runs"),),
        ),
        ({"use_wandb": True, "sweep": True}, (WandbBackend(steps=False),)),
    ],
    ids=["wandb", "off", "both", "tensorboard", "sweep"],
)
def test_the_deprecated_flags_warn_and_name_the_backends_as_before(
    flags: dict, expected: tuple
) -> None:
    with pytest.warns(FutureWarning, match=r"backends=\("):
        config = LoggingConfig(**flags)
    assert config.run_backends == expected


def test_a_train_calls_copy_names_its_backends_and_warns_no_more() -> None:
    with pytest.warns(FutureWarning):
        config = LoggingConfig(config={"a": 1}, use_wandb=False, use_tensorboard=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        copy = config.with_agent_config({"b": 2})
    assert copy.run_backends == (TensorBoardBackend(),)
    assert copy.config == {"a": 1, "b": 2}
    assert config.config == {"a": 1}  # the caller's config is left as it was


@pytest.mark.parametrize(
    "flag", [{"use_wandb": True}, {"use_wandb": False}, {"use_tensorboard": False}]
)
def test_backends_with_a_flag_set_are_refused(flag: dict) -> None:
    with pytest.raises(ValueError, match=r"backends=\("):
        LoggingConfig(backends=(TensorBoardBackend(),), **flag)


def test_a_wandb_backend_sends_the_evaluations_unless_told_not_to(
    wandb_calls: str,
) -> None:
    """Catches a default that sends nothing: a run created by a plain
    WandbBackend() would show no curve. The evaluations are the run.log calls
    of a resumed run, which a run without steps never makes."""
    backend = WandbBackend(project="p", batch_size=1)
    run = RunInfo(run_id="abcd1234", name="run_abcd1234", config={})
    backend.start(run)
    backend.open(run)
    backend.log("abcd1234", 1, {"return": 1.0})

    calls = fake_wandb.read_calls(wandb_calls)
    assert "run.log" in {c["call"] for c in calls if c["run_id"] == "abcd1234"}


def test_a_wandb_backend_logs_an_episode_to_its_run_at_its_step(
    wandb_calls: str,
) -> None:
    """Catches an episode sent to a new run (W&B would show it apart from
    the run's curves), at another step, or as a file wandb cannot play."""
    WandbBackend(project="p").log_episode("abcd1234", 32, "episode.gif", 7.0)

    calls = [(c["call"], c["arguments"]) for c in fake_wandb.read_calls(wandb_calls)]
    assert calls == [
        ("init", {"project": "p", "id": "abcd1234", "resume": "must"}),
        (
            "run.log",
            {
                "metrics": {
                    "episode": "Video(episode.gif, format=gif)",
                    "episode/return": 7.0,
                },
                "step": 32,
            },
        ),
        ("run.finish", {}),
    ]


def test_a_wandb_backend_without_steps_creates_each_run_and_sends_it_nothing(
    wandb_calls: str,
) -> None:
    _, run_ids = train_sac((WandbBackend(project="p", steps=False),))

    calls = fake_wandb.read_calls(wandb_calls)
    assert {c["run_id"] for c in calls} == set(run_ids)
    # Each run: created with resume="never", timestep 0, finished; never resumed.
    for run_id in run_ids:
        run_calls = [c for c in calls if c["run_id"] == run_id]
        assert [c["call"] for c in run_calls] == ["init", "log", "finish"]
        assert run_calls[0]["arguments"]["resume"] == "never"
        assert all(c["pid"] == os.getpid() for c in run_calls)


@dataclasses.dataclass(frozen=True)
class Unpicklable(RecordingBackend):
    lock: Any = dataclasses.field(default_factory=threading.Lock)


def test_a_backend_that_cannot_be_pickled_is_refused_before_training(
    tmp_path: Any,
) -> None:
    with pytest.raises(TypeError, match="picklable"):
        train_sac_within_deadline((Unpicklable(str(tmp_path / "calls.jsonl")),))


def test_each_config_gets_an_empty_dict_of_its_own() -> None:
    LoggingConfig().config["seen"] = True
    assert LoggingConfig().config == {}

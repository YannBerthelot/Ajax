"""The progress file labd reads to show a job's share done.

Contract (labd's, from the lab scheduler's design; the reader is not here):
``$AJAX_PROGRESS_FILE``, else ``$LAB_PROGRESS`` (the name labd sets), names
an absolute file path, replaced whole at each write
(a temporary file in its directory, then ``os.replace``), holding
``{"done": <0..1>, "total": 1}``; ``done`` is the slowest member's share; a
write at most every 10 s, and one at the end; nothing when neither variable
is set. A run trained in several calls reports its share of the whole run.
"""

from __future__ import annotations

import json
import os

import setproctitle

from ajax import PPO
from ajax.logging.progress import ProgressFile, title_process, with_progress_file
from ajax.logging.wandb_logging import LoggingConfig


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def read(path) -> dict:
    return json.loads(path.read_text())


def test_no_file_is_written_when_labd_names_none():
    """Catches a writer switched on by a run outside labd: it would write to
    a path of None or to the working directory."""
    config = LoggingConfig(backends=())
    assert with_progress_file(config, 1, True, (0.0, 1.0), environ={}) is config


def finished_report(tmp_path, environ: dict) -> list[str]:
    """The files a one-member run's last report writes, given environ."""
    config = with_progress_file(
        LoggingConfig(backends=()), 1, True, (0.0, 1.0), environ=environ
    )
    config.on_progress(1.0, 0)
    return sorted(os.listdir(tmp_path))


def test_ajax_progress_file_wins_over_lab_progress(tmp_path):
    """Catches LAB_PROGRESS read first: a Slurm job that sets
    AJAX_PROGRESS_FILE inside a labd job would report to labd's file only."""
    environ = {
        "AJAX_PROGRESS_FILE": str(tmp_path / "ajax.json"),
        "LAB_PROGRESS": str(tmp_path / "lab.json"),
    }
    assert finished_report(tmp_path, environ) == ["ajax.json"]


def test_lab_progress_alone_still_names_the_file(tmp_path):
    """Catches the labd name dropped when the generic one was added: labd's
    Gantt page would show every job at 0."""
    environ = {"LAB_PROGRESS": str(tmp_path / "lab.json")}
    assert finished_report(tmp_path, environ) == ["lab.json"]


def test_an_empty_ajax_progress_file_falls_back_to_lab_progress(tmp_path):
    """Catches an empty AJAX_PROGRESS_FILE (a job script's unset default)
    taken as a path: the run would warn and write nothing."""
    environ = {"AJAX_PROGRESS_FILE": "", "LAB_PROGRESS": str(tmp_path / "lab.json")}
    assert finished_report(tmp_path, environ) == ["lab.json"]


def test_the_file_is_replaced_whole_not_rewritten_in_place(tmp_path):
    """Catches a write in place (open(path, "w")): labd reading meanwhile
    would see an empty or half-written file. A replace gives the path a new
    file, so its inode changes, and leaves no temporary file behind."""
    path = tmp_path / "progress.json"
    path.write_text('{"done": 0.0, "total": 1}')
    before = os.stat(path).st_ino
    ProgressFile(str(path), members=1)(0.25, None)
    assert read(path) == {"done": 0.25, "total": 1}
    assert os.stat(path).st_ino != before
    assert os.listdir(tmp_path) == ["progress.json"]


def test_members_side_by_side_report_the_slowest_ones_share(tmp_path):
    """Catches the last reporting member's share, or the fastest's, written
    instead of the slowest's: labd would show the job further on than it is.
    A member not heard from yet counts as nothing done."""
    path, clock = tmp_path / "progress.json", FakeClock()
    writer = ProgressFile(str(path), members=3, clock=clock)
    shares = []
    for done, member in [(0.5, 0), (0.9, 2), (0.2, 1), (0.6, 1)]:
        clock.now += 10
        writer(done, member)
        shares.append(read(path)["done"])
    assert shares == [0.0, 0.0, 0.2, 0.5]


def test_writes_come_at_most_every_ten_seconds(tmp_path):
    """Catches a write on every report: about a hundred a call, each a file
    replaced on a shared disk. Reports at 0, 5 and 10 s: the one at 5 s is
    not written."""
    path, clock = tmp_path / "progress.json", FakeClock()
    writer = ProgressFile(str(path), members=1, clock=clock)
    written = []
    for now, done in [(0.0, 0.1), (5.0, 0.2), (10.0, 0.3)]:
        clock.now = now
        writer(done, 0)
        written.append(read(path)["done"])
    assert written == [0.1, 0.1, 0.3]


def test_the_end_of_the_call_is_written_however_soon(tmp_path):
    """Catches a last report dropped by the throttle: a finished job would
    stay short of 1.0 in labd's view."""
    path, clock = tmp_path / "progress.json", FakeClock()
    writer = ProgressFile(str(path), members=2, clock=clock)
    for done, member in [(0.9, 0), (0.9, 1), (1.0, 0), (1.0, 1)]:
        clock.now += 1
        writer(done, member)
    assert read(path)["done"] == 1.0


def test_a_run_in_two_calls_reports_its_share_of_the_whole_run(tmp_path, monkeypatch):
    """Catches each call reported from 0 to 1 (EVarEst trains a run in
    segments, train's total_timesteps the horizon): labd would show a job
    done after its first segment. Two calls of 48 steps on a horizon of 96:
    0.5, then 1.0. The run's own on_progress still runs: catches a writer
    that replaces it."""
    path = tmp_path / "progress.json"
    reports = []
    config = LoggingConfig(
        backends=(),
        log_frequency=48,
        on_progress=lambda done, index: reports.append(done),
    )
    agent = PPO("CartPole-v1", n_envs=2, n_steps=8, n_epochs=1)
    monkeypatch.setenv("LAB_PROGRESS", str(path))
    shares = []
    state = None
    for _ in range(2):
        state, _ = agent.train(
            seed=[0, 1],
            n_timesteps=48,
            total_timesteps=96,
            logging_config=config,
            initial_state=state,
        )
        shares.append(read(path)["done"])
    assert shares == [0.5, 1.0]
    assert reports and reports[-1] == 1.0


def test_a_run_takes_the_name_its_scheduler_gives_it_as_its_process_title():
    """Owner 12-31: htop and nvidia-smi showed every labd job as a venv's
    python path. Bug caught: LAB_NAME is ignored, or the neutral variable
    does not win over it."""
    before = setproctitle.getproctitle()
    try:
        title_process({"LAB_NAME": "evarest/panda-dct-seed3"})
        assert setproctitle.getproctitle() == "evarest/panda-dct-seed3"
        title_process({"AJAX_PROCESS_TITLE": "mine", "LAB_NAME": "theirs"})
        assert setproctitle.getproctitle() == "mine"
    finally:
        setproctitle.setproctitle(before)

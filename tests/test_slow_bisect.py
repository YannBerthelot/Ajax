"""The slow tier's bisect (.github/scripts/slow_bisect.sh), on a small
repository whose stand-in for uv runs "tests" that read the checked-out tree.

Contract (the script's header): the first bad commit since the last green one
is named; tests passing at the head are flaky; a bisect that names no commit
says so."""

import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / ".github" / "scripts" / "slow_bisect.sh"
# The test fails where the tree says "bad", and does not exist (pytest's exit
# code 4) where it says "absent".
UV = """#!/bin/sh
[ "$1" = sync ] && exit 0
case $(cat state) in bad) exit 1 ;; absent) exit 4 ;; *) exit 0 ;; esac
"""


@pytest.fixture
def bisect(tmp_path):
    """Run the script over commits in the given states, the first one the
    last green run's: its result, and the commits."""
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "uv").write_text(UV)
    (tmp_path / "bin" / "uv").chmod(0o755)
    repo, output = tmp_path / "repo", tmp_path / "output"
    repo.mkdir()
    env = {
        **os.environ,
        "PATH": f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}",
        "GITHUB_OUTPUT": str(output),
        "GIT_CONFIG_GLOBAL": os.devnull,
        **{f"GIT_{who}_NAME": "t" for who in ("AUTHOR", "COMMITTER")},
        **{f"GIT_{who}_EMAIL": "t@t" for who in ("AUTHOR", "COMMITTER")},
    }

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args],
            cwd=repo,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    def run(*states: str) -> tuple[str, list[str]]:
        git("init", "-q")
        commits = []
        for i, state in enumerate(states):
            (repo / "state").write_text(state)
            (repo / "commit").write_text(str(i))
            git("add", ".")
            git("commit", "-q", "-m", str(i))
            commits.append(git("rev-parse", "HEAD"))
        subprocess.run(
            [str(SCRIPT), commits[0], "tests/test_x.py::test_y[SAC]"],
            cwd=repo,
            env=env,
            check=True,
            capture_output=True,
        )
        return output.read_text().strip().removeprefix("result="), commits

    return run


def test_the_first_bad_commit_is_named_not_the_head(bisect) -> None:
    """Bug: git could not run the check, and the head was blamed (#650)."""
    result, commits = bisect("good", "good", "bad", "bad", "bad", "bad")
    assert result == commits[2]


def test_a_commit_without_the_test_is_skipped(bisect) -> None:
    """Bug: a commit older than the failing test counted as bad."""
    result, commits = bisect("good", "absent", "good", "bad", "bad")
    assert result == commits[3]


def test_tests_passing_at_the_head_are_flaky(bisect) -> None:
    """Bug: a commit blamed for a failure that does not repeat."""
    assert bisect("good", "good", "good")[0] == "flaky"


def test_a_bisect_that_names_no_commit_says_so(bisect) -> None:
    """Bug: an undecided bisect reported the head as the first bad commit."""
    assert bisect("good", "absent", "absent", "bad")[0] == "failed"

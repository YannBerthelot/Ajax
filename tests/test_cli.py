"""python -m ajax: train an agent from the command line.

Contract (from the feature request, A22-18 of the 2026-12-25 review):
- "train AGENT ENV" builds ajax.AGENT(ENV, **settings), or AGENT.preset(NAME,
  ENV, **settings) with --preset, and trains it with seed=[0, ..., N-1] for
  --steps timesteps: the evaluations it writes are those of that Python call.
- Each --set key=value reaches the agent with the value's Python type, read
  by a literal parser that never runs code; a value that is not a literal is
  kept as text.
- OUT/config.json records the agent, the env, the preset, the settings as
  given, the seeds, the steps and the Ajax version, and rebuilds the same
  agent through ajax.cli.agent_from_config.
- An unknown agent, env, preset or setting exits non-zero before training,
  with the library's message.
"""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

import ajax
from ajax.cli import agent_from_config, main, parse_setting
from ajax.logging.progress import Evaluations

# PPO on CartPole: 2 iterations of 2 envs x 16 steps, one epoch each.
TINY = [
    "--set",
    "n_envs=2",
    "--set",
    "n_steps=16",
    "--set",
    "n_epochs=1",
    "--steps",
    "64",
]


def train_tiny(out, *extra):
    return main(
        [
            "train",
            "PPO",
            "CartPole-v1",
            *TINY,
            "--seeds",
            "2",
            "--out",
            str(out),
            *extra,
        ]
    )


def test_the_run_writes_the_evaluations_of_the_same_python_call(tmp_path):
    """Catches a CLI that trains other seeds, steps or settings than it says."""
    assert train_tiny(tmp_path) == 0
    written = Evaluations.load(tmp_path / "evaluations.npz")

    agent = ajax.PPO("CartPole-v1", n_envs=2, n_steps=16, n_epochs=1)
    _, expected = agent.train(seed=[0, 1], n_timesteps=64)

    np.testing.assert_array_equal(written.timesteps, expected.timesteps)
    np.testing.assert_allclose(written.returns, expected.returns, rtol=1e-6)


def test_config_json_records_the_call_and_rebuilds_the_same_agent(tmp_path):
    """Catches a config.json that loses a setting or the preset, so the run
    cannot be repeated from it."""
    assert (
        train_tiny(
            tmp_path,
            "--preset",
            "SB3",
            "--set",
            "batch_size=32",
            "--set",
            "actor_learning_rate=0.001",
        )
        == 0
    )
    config = json.loads((tmp_path / "config.json").read_text())

    assert config["agent"] == "PPO"
    assert config["env"] == "CartPole-v1"
    assert config["preset"] == "SB3"
    assert config["settings"] == {
        "n_envs": 2,
        "n_steps": 16,
        "n_epochs": 1,
        "batch_size": 32,
        "actor_learning_rate": 0.001,
    }
    assert config["seeds"] == [0, 1]
    assert config["steps"] == 64
    assert config["ajax_version"] == ajax.__version__
    rebuilt = agent_from_config(config)
    direct = ajax.PPO.preset(
        "SB3",
        "CartPole-v1",
        n_envs=2,
        n_steps=16,
        n_epochs=1,
        batch_size=32,
        actor_learning_rate=0.001,
    )
    assert repr(rebuilt.config) == repr(direct.config)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("n_envs=4", ("n_envs", 4)),
        ("learning_rate=3e-4", ("learning_rate", 3e-4)),
        ("normalize_observations=True", ("normalize_observations", True)),
        ("widths=(64, 64)", ("widths", (64, 64))),
        ("activation=tanh", ("activation", "tanh")),
        ("name=a=b", ("name", "a=b")),
    ],
)
def test_set_values_keep_their_python_type(text, expected):
    """Catches every value reaching the agent as text: n_envs="4" breaks
    the agent's shapes."""
    key, value = parse_setting(text)
    assert (key, value) == expected
    assert type(value) is type(expected[1])


def test_set_values_reach_the_agent_with_their_types(tmp_path):
    """Catches a setting parsed right but not passed to the agent."""
    train_tiny(tmp_path, "--set", "gamma=0.9")
    agent = agent_from_config(json.loads((tmp_path / "config.json").read_text()))
    assert agent.gamma == 0.9 and agent.n_envs == 2
    assert type(agent.n_envs) is int


def test_literal_parsing_never_runs_code(tmp_path):
    """Catches a parser built on eval: a --set value would run any code."""
    marker = tmp_path / "ran"
    text = f"x=__import__('pathlib').Path({str(marker)!r}).touch()"
    _, value = parse_setting(text)
    assert not marker.exists()
    assert isinstance(value, str)


def test_a_setting_without_an_equals_sign_is_refused():
    """Catches "--set n_envs 4" silently dropping the setting."""
    with pytest.raises(ValueError, match="key=value"):
        parse_setting("n_envs")


@pytest.mark.parametrize(
    "argv, message",
    [
        (["train", "NoSuchAgent", "CartPole-v1"], "no agent 'NoSuchAgent'"),
        (["train", "PPO", "NoSuchEnv-v0"], "not found"),
        (["train", "PPO", "CartPole-v1", "--preset", "nope"], "has no preset 'nope'"),
        (["train", "PPO", "CartPole-v1", "--set", "bogus=1"], "no argument 'bogus'"),
    ],
)
def test_unknown_names_are_refused_before_training(argv, message, tmp_path, capsys):
    """Catches a typo that trains the defaults, or fails with a traceback,
    instead of saying what is wrong."""
    code = main([*argv, "--out", str(tmp_path / "run")])
    assert code != 0
    assert message in capsys.readouterr().err
    assert not (tmp_path / "run" / "evaluations.npz").exists()


def test_list_names_every_agent_with_its_presets(capsys):
    """Catches a list that misses agents or their presets."""
    assert main(["list"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert sorted(line.split(":")[0] for line in lines) == sorted(ajax.__all__)
    assert "PPO: Atari, SB3" in lines


def test_python_dash_m_ajax_trains_and_prints_the_summary(tmp_path):
    """Catches a missing or broken ajax/__main__.py: the in-process tests
    call main directly."""
    command = [sys.executable, "-m", "ajax", "train", "PPO", "CartPole-v1", *TINY]
    result = subprocess.run(
        [*command, "--seeds", "1", "--out", str(tmp_path)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "config.json").exists()
    assert (tmp_path / "evaluations.npz").exists()
    assert "seed 0:" in result.stdout

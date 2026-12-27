"""The command line: python -m ajax (or ajax, once installed).

    python -m ajax train PPO CartPole-v1 --steps 100000 --seeds 3 --out run
    python -m ajax list

train builds the agent as the Python call ajax.PPO("CartPole-v1", ...) does,
trains it, and writes OUT/config.json, which agent_from_config rebuilds the
agent from, and OUT/evaluations.npz, which Evaluations.load reads.
"""

from __future__ import annotations

import argparse
import ast
import json
import pathlib
import sys
from collections.abc import Sequence
from typing import Any, Optional

import numpy as np

import ajax
from ajax.agents.presets import presets_of


def parse_setting(text: str) -> tuple[str, Any]:
    """The name and value of a key=value setting. The value is read as a
    Python literal (4, 3e-4, True, (64, 64)); anything else, such as tanh,
    stays text. ast.literal_eval only reads literals, so no value runs code."""
    key, equals, value = text.partition("=")
    if not equals or not key:
        raise ValueError(f"A setting is written key=value, as n_envs=8; got {text!r}.")
    try:
        return key, ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return key, value


def agent_class(name: str) -> Any:
    if name not in ajax.__all__:
        known = ", ".join(sorted(ajax.__all__))
        raise ValueError(f"Ajax has no agent {name!r}; its agents: {known}.")
    return getattr(ajax, name)


def agent_from_config(config: dict[str, Any]) -> Any:
    """The agent a config.json written by train describes."""
    cls = agent_class(config["agent"])
    if config.get("preset") is None:
        return cls(config["env"], **config["settings"])
    return cls.preset(config["preset"], config["env"], **config["settings"])


def final_returns(evaluations: Any) -> list[float]:
    """Each seed's mean return at the call's last evaluation."""
    reached = np.flatnonzero(np.asarray(evaluations.timesteps) >= 0)
    return np.asarray(evaluations.returns)[:, reached[-1]].tolist()


def describe_run(arguments: argparse.Namespace) -> dict[str, Any]:
    settings = dict(parse_setting(text) for text in arguments.set)
    return {
        "agent": arguments.agent,
        "env": arguments.env,
        "preset": arguments.preset,
        "settings": settings,
        "seeds": list(range(arguments.seeds)),
        "steps": arguments.steps,
        "ajax_version": ajax.__version__,
    }


def train(arguments: argparse.Namespace) -> int:
    # The library's own messages name the unknown env, preset or setting;
    # they are caught only here, before training, so a training error keeps
    # its traceback.
    try:
        config = describe_run(arguments)
        agent = agent_from_config(config)
    except (ValueError, TypeError) as error:
        print(f"ajax train: {error}", file=sys.stderr)
        return 2
    out = pathlib.Path(arguments.out)
    out.mkdir(parents=True, exist_ok=True)
    # Written before training, so a run that fails still says what it was.
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    _, evaluations = agent.train(seed=config["seeds"], n_timesteps=arguments.steps)
    evaluations.save(out / "evaluations.npz")
    print(f"Mean evaluation return at the last evaluation, written to {out}:")
    for seed, value in zip(config["seeds"], final_returns(evaluations), strict=True):
        print(f"  seed {seed}: {value:.1f}")
    return 0


def list_agents() -> int:
    for name in sorted(ajax.__all__):
        presets = ", ".join(sorted(presets_of(getattr(ajax, name))))
        print(f"{name}: {presets}" if presets else name)
    return 0


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(prog="ajax", description="Train Ajax agents.")
    commands = top.add_subparsers(dest="command", required=True)
    run = commands.add_parser(
        "train",
        help="Train an agent on an environment and save its evaluations.",
        description="Train AGENT on ENV and write OUT/config.json and"
        " OUT/evaluations.npz.",
    )
    run.add_argument("agent", help="An agent's name, as PPO or SAC (see: ajax list).")
    run.add_argument(
        "env", help="An environment id, as CartPole-v1 or gymnasium:Hopper-v5."
    )
    run.add_argument("--preset", help="A task preset of the agent (see: ajax list).")
    run.add_argument(
        "--steps", type=int, default=100_000, help="Timesteps to train for."
    )
    run.add_argument(
        "--seeds", type=int, default=1, help="Train seeds 0 to N-1 together."
    )
    run.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="An agent setting, as n_envs=8 or learning_rate=3e-4; repeat for more.",
    )
    run.add_argument("--out", default="ajax-run", help="The folder to write to.")
    commands.add_parser("list", help="List the agents and their presets.")
    return top


def main(argv: Optional[Sequence[str]] = None) -> int:
    arguments = parser().parse_args(argv)
    if arguments.command == "list":
        return list_agents()
    return train(arguments)


def run() -> None:
    """The ajax console script."""
    sys.exit(main())

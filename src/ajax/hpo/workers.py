"""The funnel's workers: each trains one block at a time and shares its
results with the others through a folder.

Start the same call in as many processes as there are GPUs, on one machine
and one ``out_dir``. A worker takes a lock, reads every block's file, asks
:func:`ajax.hpo.funnel.next_block` what to train, writes its claim and lets
the lock go; it trains the block and writes the scores. So a block is drawn
knowing every result written before it (its file's ``known``).

A worker holds a lock of its own while it lives. A block claimed by a worker
whose lock is free was left by a crash or a stop: the next worker to look
takes it over, from the block's last checkpoint.
"""

from __future__ import annotations

import contextlib
import dataclasses
import fcntl
import glob
import json
import os
import uuid
from collections.abc import Callable, Iterator
from typing import Any, Optional

import numpy as np

from ajax import stats
from ajax.compare import last_third
from ajax.hpo.funnel import Block, Funnel, configurations, next_block, ranking, scores
from ajax.hpo.search import (
    Result,
    programs_of,
    progress_kept_from_train,
    read_record,
    write_record,
)
from ajax.hpo.space import Space
from ajax.interrupt import SAVE_SECONDS
from ajax.logging.progress import ProgressFile
from ajax.logging.wandb_logging import LoggingConfig


def search_funnel(
    make_agent: Callable[..., Any],
    space: Space,
    funnel: Funnel,
    out_dir: str,
    eval_every: int,
    score: Callable[[np.ndarray], np.ndarray] = last_third,
    num_episode_test: int = 10,
    seed: int = 0,
    max_programs: int = 8,
    checkpoint_every: float = SAVE_SECONDS,
) -> Optional[Result]:
    """Search ``space`` with ``funnel``, as one worker among those running on
    ``out_dir``, until no block is left to start.

    Returns the pick, the last stage's highest IQM, or None when another
    worker is still training: the last one to finish returns it. The pick is
    exploratory, as :func:`ajax.hpo.search`'s: :func:`ajax.hpo.confirm`
    tests it. A finished search goes on when called again with more
    ``candidates``.

    Args:
        make_agent: builds the agent, as in :func:`ajax.hpo.search`.
        eval_every: environment steps between evaluations; every stage's
            timesteps are a whole number of them.
        score: one score per seed, as in :func:`ajax.hpo.search`.
        num_episode_test: the episodes of an evaluation.
        seed: BOHB's; the training seeds are 0, 1, ...
        max_programs: the most programs the space may make.
        checkpoint_every: seconds of training between two saves of a block.
    """
    uneven = [s.timesteps for s in funnel.stages if s.timesteps % eval_every]
    if uneven:
        raise ValueError(f"stages of {uneven} steps are no multiple of {eval_every}")
    _, per_program = programs_of(make_agent, space, max_programs)
    os.makedirs(out_dir, exist_ok=True)
    plan = {
        "stages": [dataclasses.asdict(stage) for stage in funnel.stages],
        "space": {name: repr(dimension) for name, dimension in space.items()},
        "eval_every": eval_every,
        "seed": seed,
    }
    with _worker(out_dir) as name, progress_kept_from_train() as progress:
        while True:
            with _lock(os.path.join(out_dir, "lock")):
                _check_plan(out_dir, plan)
                block = _claim(out_dir, name, funnel, space, seed)
                done = [b for b in _blocks(out_dir) if "scores" in b]
            if block is None:
                return _result(funnel, out_dir)
            stage = funnel.stages[block["stage"]]
            before = sum(_steps(funnel, b) for b in done)
            spans = np.array([before, before + _steps(funnel, block)])
            first, last = np.minimum(spans / funnel.timesteps(), 1.0).tolist()
            seeds = list(range(*block["seeds"]))
            block.update(scores={}, curves={})
            groups = _programs(block["configurations"], per_program)
            for i, (program, names) in enumerate(groups):
                share = (last - first) / len(groups)
                span = (first + i * share, first + (i + 1) * share)
                report = (
                    ProgressFile(progress, len(names) * len(seeds), span=span)
                    if progress
                    else None
                )
                swept = [
                    {
                        k: v
                        for k, v in block["configurations"][n].items()
                        if k not in program
                    }
                    for n in names
                ]
                _, evaluations = make_agent(**program).train(
                    seed=seeds,
                    n_timesteps=stage.timesteps,
                    total_timesteps=funnel.horizon,
                    sweep=swept if swept[0] else None,
                    logging_config=LoggingConfig(
                        log_frequency=eval_every, backends=(), on_progress=report
                    ),
                    num_episode_test=num_episode_test,
                    checkpoint_path=_path(out_dir, block["id"], f"-{i}.ckpt"),
                    checkpoint_every=checkpoint_every,
                )
                # Configuration-major: configuration j's seeds are the rows
                # j * len(seeds) to (j + 1) * len(seeds).
                returns = np.asarray(evaluations.returns, dtype=float)
                rows = returns.reshape(len(names), len(seeds), -1)
                for n, curves in zip(names, rows, strict=True):
                    block["curves"][n] = curves.tolist()
                    block["scores"][n] = np.asarray(score(curves), float).tolist()
            write_record(_path(out_dir, block["id"]), block)


def _path(out_dir: str, block: int, suffix: str = ".json") -> str:
    return os.path.join(out_dir, "blocks", f"{block:04d}{suffix}")


def _blocks(out_dir: str) -> list[Block]:
    """Every block claimed so far, in the order of their claims."""
    paths = sorted(glob.glob(os.path.join(out_dir, "blocks", "*.json")))
    return [block for path in paths if (block := read_record(path)) is not None]


def _claim(
    out_dir: str, name: str, funnel: Funnel, space: Space, seed: int
) -> Optional[Block]:
    """The block worker ``name`` trains next, claimed in its file: one a dead
    worker left, else the funnel's next. The caller holds the lock."""
    blocks = _blocks(out_dir)
    left = (b for b in blocks if "scores" not in b and not _alive(out_dir, b["worker"]))
    block = next(left, None) or next_block(funnel, blocks, space, seed)
    if block is None:
        return None
    block.setdefault("known", [b["id"] for b in blocks if "scores" in b])
    block["worker"] = name
    write_record(_path(out_dir, block["id"]), block)
    return block


@contextlib.contextmanager
def _lock(path: str) -> Iterator[None]:
    with open(path, "a") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        yield  # closing the file lets the lock go


@contextlib.contextmanager
def _worker(out_dir: str) -> Iterator[str]:
    """This worker's name, and its lock held: the system lets it go when the
    process ends, however it ends."""
    name = uuid.uuid4().hex[:8]
    path = os.path.join(out_dir, f"worker-{name}")
    with _lock(path):
        try:
            yield name
        finally:
            os.remove(path)


def _alive(out_dir: str, name: str) -> bool:
    try:
        with open(os.path.join(out_dir, f"worker-{name}")) as file:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except FileNotFoundError:
        return False
    except BlockingIOError:
        return True
    return False


def _check_plan(out_dir: str, plan: dict) -> None:
    """Refuse a search other than the one ``out_dir`` holds: its blocks would
    be decided by two plans."""
    path = os.path.join(out_dir, "plan.json")
    plan = json.loads(json.dumps(plan))
    held = read_record(path)
    if held is None:
        write_record(path, plan)
    elif held != plan:
        raise ValueError(
            f"{out_dir} holds another search: {held}, not {plan}. Give a new"
            " out_dir, or the same arguments to join it."
        )


def _programs(
    drawn: dict[str, dict[str, Any]], per_program: list[str]
) -> list[tuple[dict[str, Any], list[str]]]:
    """The block's configurations by program: the settings no sweep varies,
    and the configurations that share them."""
    found: dict[str, tuple[dict[str, Any], list[str]]] = {}
    for name, configuration in drawn.items():
        program = {k: configuration[k] for k in per_program}
        found.setdefault(json.dumps(program), (program, []))[1].append(name)
    return list(found.values())


def _steps(funnel: Funnel, block: Block) -> int:
    first, last = block["seeds"]
    timesteps = funnel.stages[block["stage"]].timesteps
    return len(block["configurations"]) * (last - first) * timesteps


def _result(funnel: Funnel, out_dir: str) -> Optional[Result]:
    blocks = _blocks(out_dir)
    if any("scores" not in block for block in blocks):
        return None
    last = len(funnel.stages) - 1
    pick = ranking(funnel, blocks, last)[0]
    values = scores(funnel, blocks, last)[pick]
    iqm, interval = stats.interval(values)
    seeds = list(range(funnel.stages[last].seeds))
    steps = sum(_steps(funnel, block) for block in blocks)
    return Result(
        configurations(blocks)[pick], iqm, interval, values, seeds, steps, out_dir
    )

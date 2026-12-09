"""Learning curves of one agent on Gymnasium's MuJoCo task and on Ajax's.

The same agent, settings and seeds train on "gymnasium:<task>" (Gymnasium on
MuJoCo's C library, stepped in Python) and on "mujoco:<task>" (Ajax's task on
MJX). If the tasks are the same, the curves agree within seed noise. Each
call trains one side and appends its evaluations to a JSON-lines file;
--plot draws both sides' mean and 95% band per task from that file.

    python benchmarks/mujoco_curves.py train --side mujoco --task Hopper-v5 \
        --seeds 0 1 2 3 4 --steps 1000000 --out curves.jsonl
    python benchmarks/mujoco_curves.py plot --out curves.jsonl --figure curves.png

train runs in chunks of --chunk steps that share the run's horizon (a run
checkpointed and resumed is the run never interrupted): after each chunk the
state goes to OUT.ckpt/ and the chunk's evaluations to OUT.chunks.jsonl. The
same command run again after an interruption (a reboot) goes on from the
last chunk saved. Once the run reaches --steps, train appends its records to
OUT (wall_s: the chunks' training time, time lost to an interruption
excluded) and removes the checkpoints. --max-chunks N stops after N chunks
with exit code 3, "run the same command again" (labd's resume_exit).
"""

import argparse
import json
import pathlib
import shutil
import sys
import time
from collections import defaultdict
from typing import Any, Optional

import numpy as np

# AjaxTrainer, the agent suite's checkpointed trainer.
sys.path.append(str(pathlib.Path(__file__).parent / "suite"))


def train_in_chunks(
    trainer: Any, chunk: int, log: pathlib.Path, max_chunks: int = 0
) -> Optional[list[dict]]:
    """Train trainer (agent_suite.AjaxTrainer) to its budget chunk by chunk,
    from the last chunk recorded in log whose state it kept, appending each
    chunk's record to log. The records once the budget is reached; None
    when max_chunks (0: no limit) chunks ran first."""
    records = [json.loads(line) for line in log.open()] if log.exists() else []
    start = records[-1]["end"] if records else 0
    if start and start not in trainer.saved_steps():
        print(f"no state kept at step {start}: starting again from 0", flush=True)
        records, start = [], 0
        log.unlink()
    done = 0
    while start < trainer.budget:
        if max_chunks and done == max_chunks:
            return None
        end, began = min(start + chunk, trainer.budget), time.time()
        result = trainer.train(start, end)
        every = trainer.eval_every
        record = {
            "start": start,
            "end": end,
            "steps": list(range(start + every, end + 1, every)),
            "returns": result["returns"],
            "wall_s": time.time() - began,
        }
        with log.open("a") as file:
            file.write(json.dumps(record) + "\n")
        records.append(record)
        print(f"steps {start}-{end}: {record['wall_s']:.0f} s", flush=True)
        start, done = end, done + 1
    return records


def train(arguments: argparse.Namespace) -> int:
    from agent_suite import AjaxTrainer

    import ajax

    if arguments.steps % arguments.eval_every or arguments.chunk % arguments.eval_every:
        raise SystemExit("--steps and --chunk must be whole --eval-every intervals")
    agent = getattr(ajax, arguments.agent)(f"{arguments.side}:{arguments.task}")
    folder = pathlib.Path(f"{arguments.out}.ckpt")
    trainer = AjaxTrainer(
        agent, arguments.seeds, arguments.steps, arguments.eval_every, folder
    )
    log = pathlib.Path(f"{arguments.out}.chunks.jsonl")
    records = train_in_chunks(trainer, arguments.chunk, log, arguments.max_chunks)
    if records is None:
        return 3
    with open(arguments.out, "a") as file:
        for index, seed in enumerate(arguments.seeds):
            row = {
                "agent": arguments.agent,
                "task": arguments.task,
                "side": arguments.side,
                "seed": seed,
                "steps": [step for r in records for step in r["steps"]],
                "returns": [value for r in records for value in r["returns"][index]],
                "wall_s": sum(r["wall_s"] for r in records),
                "chunks": len(records),
            }
            file.write(json.dumps(row) + "\n")
    shutil.rmtree(folder, ignore_errors=True)
    log.unlink()
    return 0


def plot(arguments: argparse.Namespace) -> None:
    import matplotlib.pyplot as plt

    runs: dict = defaultdict(lambda: defaultdict(list))
    with open(arguments.out) as file:
        for line in file:
            row = json.loads(line)
            runs[row["task"]][row["side"]].append(row)
    tasks = sorted(runs)
    figure, axes = plt.subplots(
        1, len(tasks), figsize=(4.5 * len(tasks), 3.5), squeeze=False
    )
    labels = {"gymnasium": "Gymnasium (C MuJoCo)", "mujoco": "Ajax (MJX)"}
    for axis, task in zip(axes[0], tasks, strict=False):
        for side, rows in sorted(runs[task].items()):
            steps = np.asarray(rows[0]["steps"])
            returns = np.asarray([row["returns"] for row in rows])
            mean = returns.mean(axis=0)
            # A 95% band for the mean over seeds (normal approximation).
            band = 1.96 * returns.std(axis=0, ddof=1) / np.sqrt(len(rows))
            axis.plot(steps, mean, label=f"{labels[side]}, {len(rows)} seeds")
            axis.fill_between(steps, mean - band, mean + band, alpha=0.25)
        axis.set_title(task)
        axis.set_xlabel("environment steps")
        axis.set_ylabel("evaluation return")
        axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(arguments.figure, dpi=120)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("action", choices=("train", "plot"))
    parser.add_argument("--side", choices=("gymnasium", "mujoco"))
    parser.add_argument("--task")
    parser.add_argument("--agent", default="SAC")
    parser.add_argument("--seeds", type=int, nargs="*", default=[0])
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--eval-every", type=int, default=10_000)
    parser.add_argument("--chunk", type=int, default=100_000, help="steps a chunk")
    parser.add_argument("--max-chunks", type=int, default=0, help="0: no limit")
    parser.add_argument("--out", default="curves.jsonl")
    parser.add_argument("--figure", default="curves.png")
    arguments = parser.parse_args()
    if arguments.action == "train":
        return train(arguments)
    plot(arguments)
    return 0


if __name__ == "__main__":
    sys.exit(main())

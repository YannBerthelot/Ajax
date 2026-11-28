"""Times train(seed=[...]) on a CPU shown as one device or as several
(JAX_NUM_CPU_DEVICES), with the speed comparison's settings
(benchmarks/speed/speed_specs.py).

usage: taskset -c 0-3 uv run python benchmarks/cpu_devices.py \
    ALGORITHM TASK N_SEEDS N_DEVICES WARMUP SEGMENT [--no-prewarm] \
    >> benchmarks/cpu_devices.jsonl

N_DEVICES 1 is JAX's default, one CPU device; more sets JAX_NUM_CPU_DEVICES
before JAX starts, and train splits the seeds over the devices by itself.
As benchmarks/speed/run_ajax.py does, a first call trains WARMUP steps per
seed, then a call of one update's steps and one of SEGMENT steps resume from
its state; the difference of the two, each less its compile seconds, times
the SEGMENT steps. Each of them first runs once from a copy of the state, so
the timed call loads its programs from the compile cache (leave it on): with
several devices one thread compiles while another trains, which compile
seconds cannot be subtracted from. --no-prewarm skips that (one device).
No evaluation runs. Prints one JSON line; the cores used are the process's
CPU seconds per wall second over the SEGMENT steps.
"""

import json
import os
import pathlib
import sys
import time

BENCHMARKS = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(BENCHMARKS), str(BENCHMARKS / "speed")]

ALGORITHM, TASK = sys.argv[1:3]
N_SEEDS, N_DEVICES, WARMUP, SEGMENT = map(int, sys.argv[3:7])
PREWARM = "--no-prewarm" not in sys.argv[7:]
if N_DEVICES > 1:
    os.environ["JAX_NUM_CPU_DEVICES"] = str(N_DEVICES)

from agent_bench import compile_spans, covered_seconds  # noqa: E402
from run_ajax import keywords  # noqa: E402
from speed_specs import AJAX_IDS, settings  # noqa: E402


def copy_of(tree):
    import jax

    return jax.tree.map(
        lambda x: jax.numpy.copy(x) if isinstance(x, jax.Array) else x, tree
    )


def main() -> None:
    import jax

    import ajax

    agent = getattr(ajax, ALGORITHM)(
        AJAX_IDS.get(TASK, TASK), **keywords(ALGORITHM, TASK)
    )
    s = settings(ALGORITHM, TASK)
    unit = s["n_envs"] * s.get("n_steps", s.get("train_frequency", 1))
    seed = list(range(N_SEEDS))
    run = {"total_timesteps": WARMUP + SEGMENT, "logging_config": None}
    spans = compile_spans()
    start = time.time()
    state, _ = agent.train(seed=seed, n_timesteps=WARMUP, **run)
    first_call_s = time.time() - start
    if PREWARM:
        for steps in (unit, SEGMENT):
            agent.train(
                seed=seed, n_timesteps=steps, initial_state=copy_of(state), **run
            )
    windows = []
    # A resumed call takes over the state it is given: the short call
    # resumes from a copy, the long one from the state itself.
    for steps, start_state in ((unit, copy_of(state)), (SEGMENT, state)):
        spans.clear()
        start, cpu = time.time(), time.process_time()
        agent.train(seed=seed, n_timesteps=steps, initial_state=start_state, **run)
        windows.append(
            {
                "steps": steps,
                "wall_s": round(time.time() - start, 3),
                "cpu_s": round(time.process_time() - cpu, 3),
                "compile_s": round(covered_seconds(spans), 3),
            }
        )
    short, long = windows
    seconds = (long["wall_s"] - long["compile_s"]) - (
        short["wall_s"] - short["compile_s"]
    )
    cores_used = (long["cpu_s"] - short["cpu_s"]) / (long["wall_s"] - short["wall_s"])
    affinity = getattr(os, "sched_getaffinity", None)  # Linux only
    record = {
        "algorithm": ALGORITHM,
        "task": TASK,
        "seeds": N_SEEDS,
        "devices": agent.config["devices"],
        "env_steps_per_s": round(N_SEEDS * (SEGMENT - unit) / seconds, 1),
        "cores_used": round(cores_used, 2),
        "first_call_s": round(first_call_s, 1),
        "warmup": WARMUP,
        "segment": SEGMENT,
        "prewarmed": PREWARM,
        "windows": windows,
        "cores": sorted(affinity(0)) if affinity else None,
        "jax": jax.__version__,
        "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()

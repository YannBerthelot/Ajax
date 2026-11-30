"""Time the benchmark's agents: environment steps per second with 10 seeds
trained together (or --seeds), on four CPU cores and on one GPU.

usage, from the repository root, on the machine to time:
    uv run python benchmarks/suite/results/timing-0.6/time_agents.py cpu SAC 1024

The method of results/timing-gpu and PHASE0.md:
- each agent is built with the benchmark's settings (agent_suite.py), except
  that the off-policy agents start their updates by step 256 (learning_starts,
  TD-MPC2's seed_steps), so that the timed calls run updates throughout;
- a MuJoCo task runs the physics ``physics="auto"`` picks on the machine:
  MuJoCo Warp on the GPU, MJX's pure JAX on the CPU. It is named when the env
  is built, so a GPU where Warp cannot run fails instead of timing pure JAX;
- a first call trains the seeds until the updates run and compiles the run;
- every later call, in the same process, resumes from a copy of the first
  call's state, so all start at the same step (a resume at another step
  compiles another program);
- two pilot calls resume for the given steps. The first resumed call
  carries seconds of one-off work beyond compiling, which timed would count
  as training; the second, warm, gives the speed that sizes the timed call
  so that it lasts about --seconds more (within the benchmark's budget);
- the timed call resumes for longer. Each call is timed less the seconds JAX
  spends compiling (a resumed call compiles a program of its own), and the
  speed is that of the difference of the second pilot and the timed call:
  a call's fixed cost cancels, as in benchmarks/speed/run_ajax.py. With
  several CPU devices (JAX_NUM_CPU_DEVICES), over which train splits the
  seeds, one device's slice compiles while another's trains, so compile
  seconds cannot be taken out: there an untimed call of the same length runs
  before the timed one, which loads its programs from the compile cache, as
  the second pilot loads the first's;
- no evaluations run (logging_config=None).
Each record goes to cpu.jsonl or gpu.jsonl beside this file; with another
number of seeds (--seeds), to 1-seed/ or <n>-seeds/.
"""

import argparse
import inspect
import json
import os
import pathlib
import subprocess
import sys
import time
from typing import Any, Optional

HERE = pathlib.Path(__file__).resolve().parent
sys.path.append(str(HERE.parents[1]))
import agent_suite  # noqa: E402
from agent_bench import compile_spans, covered_seconds  # noqa: E402

N_SEEDS = 10
#: The step by which the off-policy agents start updating in these runs.
UPDATES_BY = 256
#: The physics ``physics="auto"`` picks for a MuJoCo task on each machine.
PHYSICS = {"cpu": "jax", "gpu": "warp"}
#: The settings the record keeps from the process's environment.
ENVIRONMENT = (
    "JAX_PLATFORMS",
    "CUDA_VISIBLE_DEVICES",
    "JAX_NUM_CPU_DEVICES",
    "AJAX_NO_COMPILE_CACHE",
    "AJAX_JAX_COMPILE_CACHE_DIR",
    "XLA_PYTHON_CLIENT_PREALLOCATE",
    "XLA_FLAGS",
)


def build_for_timing(label: str, machine: str) -> tuple[Any, dict, Optional[str]]:
    """The benchmark's agent, its options and its physics (None off MuJoCo):
    the benchmark's options, with learning_starts or seed_steps brought down
    to UPDATES_BY."""
    from mujoco_playground import registry

    import ajax
    from ajax.environments.create import build_env_from_id

    benchmark = agent_suite.BENCHMARKS[label]
    agent_class = getattr(ajax, label.split("-")[0])
    parameters = inspect.signature(agent_class).parameters
    options = dict(benchmark.options)
    for name in ("learning_starts", "seed_steps"):
        if name in parameters:
            default = parameters[name].default
            if default is None or default > UPDATES_BY:
                options[name] = UPDATES_BY
    mujoco = benchmark.env_id.startswith("mujoco:")
    if not mujoco and benchmark.env_id not in registry.ALL_ENVS:
        return agent_class(env_id=benchmark.env_id, **options), options, None
    physics = PHYSICS[machine]
    n_envs = options.get("n_envs", parameters["n_envs"].default)
    env, env_params = build_env_from_id(
        benchmark.env_id, n_envs=n_envs, physics=physics
    )
    return agent_class(env, env_params=env_params, **options), options, physics


def first_update_step(agent: Any) -> int:
    """The step the agent first updates at: its learning_starts; TD-MPC2's
    seed tick, which waits for at least one episode whatever seed_steps;
    DreamerV3's replay gate (batch_length x n_envs + batch_size, as its
    TrainRatio derives it); else 0 for the agents that update after each
    rollout."""
    if hasattr(agent, "learning_starts"):
        return agent.learning_starts
    if hasattr(agent, "resolved_seed_steps"):
        return agent.schedule.seed_step * agent.env_args.n_envs
    if hasattr(agent, "train_ratio"):
        return agent.batch_length * agent.env_args.n_envs + agent.batch_size
    return 0


def gpu_processes() -> Optional[list[str]]:
    """The compute processes on the visible GPU, as nvidia-smi lists them,
    to show whether anything shared the card; None on a CPU."""
    device = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not device:
        return None
    query = ["nvidia-smi", "-i", device, "--query-compute-apps=pid,used_memory"]
    result = subprocess.run(
        [*query, "--format=csv,noheader"], capture_output=True, text=True
    )
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def time_agent(
    label: str,
    machine: str,
    pilot_steps: int,
    n_seeds: int = N_SEEDS,
    seconds: float = 60,
) -> dict:
    import jax

    benchmark = agent_suite.BENCHMARKS[label]
    agent, options, physics = build_for_timing(label, machine)
    unit = agent_suite.iteration_steps(agent)
    first_steps = agent_suite.round_up(first_update_step(agent) + unit, unit)
    pilot_steps = agent_suite.round_up(pilot_steps, unit)
    seeds = list(range(n_seeds))
    run = {"total_timesteps": benchmark.budget, "logging_config": None}
    spans = compile_spans()

    def call(steps: int, state: Any = None) -> tuple[Any, float, float]:
        """Train steps more per seed: the state, wall and compile seconds."""
        spans.clear()
        began = time.perf_counter()
        state, _ = agent.train(
            seed=seeds, n_timesteps=steps, initial_state=state, **run
        )
        return state, time.perf_counter() - began, covered_seconds(spans)

    # A resumed call takes its state over (donates it): each takes a copy.
    def copy_of(tree: Any) -> Any:
        return jax.tree.map(
            lambda x: jax.numpy.copy(x) if isinstance(x, jax.Array) else x, tree
        )

    state, first_s, compile_s = call(first_steps)
    pilots = []
    for _ in range(2):
        _, wall_s, pilot_compile_s = call(pilot_steps, copy_of(state))
        pilots.append(
            {"steps": pilot_steps, "wall_s": wall_s, "compile_s": pilot_compile_s}
        )
    room = benchmark.budget - first_steps
    pilot_exec_s = pilots[-1]["wall_s"] - pilots[-1]["compile_s"]
    more = agent_suite.round_up(int(pilot_steps * seconds / pilot_exec_s), unit)
    timed_steps = min(pilot_steps + more, room // unit * unit)
    if timed_steps <= pilot_steps:
        raise ValueError(
            f"{label}: no room in the budget for a timed call longer than the"
            f" pilots' {pilot_steps} steps; give shorter pilots."
        )
    if len(jax.devices()) > 1:
        call(timed_steps, copy_of(state))
    processes_before = gpu_processes()
    _, timed_s, resume_compile_s = call(timed_steps, state)
    exec_s = timed_s - resume_compile_s
    stretch_steps, stretch_s = timed_steps - pilot_steps, exec_s - pilot_exec_s
    return {
        "agent": label,
        "env": benchmark.env_id,
        "machine": machine,
        "physics": physics,
        "devices": len(jax.devices()),
        "n_seeds": n_seeds,
        "options": options,
        "first_update_step": first_update_step(agent),
        "first_steps": first_steps,
        "pilots": [
            {key: round(value, 2) for key, value in pilot.items()} for pilot in pilots
        ],
        "timed_steps": timed_steps,
        "compile_s": round(compile_s, 1),
        "first_s": round(first_s, 1),
        "resume_compile_s": round(resume_compile_s, 1),
        "exec_s": round(exec_s, 2),
        # The timed call's steps beyond the second pilot's, and their seconds.
        "stretch_steps": stretch_steps,
        "stretch_s": round(stretch_s, 3),
        # A seed's steps count each of its envs; the run's count every seed.
        "run_steps_per_s": round(stretch_steps / stretch_s, 1),
        "env_steps_per_s": round(n_seeds * stretch_steps / stretch_s, 1),
        "peak_memory_gb": agent_suite.peak_memory_gb(),
        "device_peak_memory_gb": agent_suite.device_peak_memory_gb(),
        "cores": sorted(os.sched_getaffinity(0)),
        "environment": {name: os.environ.get(name, "") for name in ENVIRONMENT},
        "pid": os.getpid(),
        "gpu_processes": {"before": processes_before, "after": gpu_processes()},
        "manifest": agent_suite.manifest(physics or "jax"),
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("machine", choices=("cpu", "gpu"))
    parser.add_argument("label", choices=sorted(agent_suite.BENCHMARKS))
    parser.add_argument("steps", type=int, help="the pilot calls' steps per seed")
    parser.add_argument(
        "--seeds", type=int, default=N_SEEDS, help="seeds trained together"
    )
    parser.add_argument(
        "--seconds", type=float, default=60, help="the timed call's target length"
    )
    args = parser.parse_args(argv)
    record = time_agent(args.label, args.machine, args.steps, args.seeds, args.seconds)
    folder = "1-seed" if args.seeds == 1 else f"{args.seeds}-seeds"
    directory = HERE if args.seeds == N_SEEDS else HERE / folder
    directory.mkdir(exist_ok=True)
    agent_suite.append(directory / f"{args.machine}.jsonl", record)
    print(json.dumps(record), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

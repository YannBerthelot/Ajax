"""Per-agent speed benchmark — the no-regression guardrail.

Times a fixed, standardized train run for every Ajax agent and splits
compile+warmup wall-clock from steady-state throughput (steps/s). Used with
--compare to check a change against benchmarks/agent_baseline.jsonl (the
guardrail in docs/developer/performance.md).

Modes
-----
Capture::

    python benchmarks/agent_bench.py --tag baseline \
        --out benchmarks/agent_baseline.jsonl

Compare (exit code 1 if any agent regressed past --tol)::

    python benchmarks/agent_bench.py --compare \
        benchmarks/agent_baseline.jsonl benchmarks/agent_rework.jsonl

One process, one agent at a time: a short warmup run (``compile_s``), then
``--trials`` runs of a fresh agent (clean buffer and seed state). A fresh
agent jits a new closure, so every measured run traces and lowers its
program again, and compiles it unless the persistent cache holds it.
``measured_s`` and ``steps_per_s`` include that time; ``exec_s`` and
``exec_steps_per_s`` leave out the spans JAX reports for tracing, lowering
and compiling (:func:`compile_spans`). ``--compare`` judges
``exec_steps_per_s`` when both files have it, else ``steps_per_s``.
``--n-seeds N`` trains N seeds at once, the vmapped program experiments
run; steps/s then count every seed's steps. ``--logging default`` times
train's default run, ten evaluations between chunks of training, as off a
terminal; ``--logging mean`` the same logging window means
(LoggingConfig.training_metrics); ``--research-set`` adds ResearchDiagnostics
to each agent; ``--logging bar`` the default with the progress bar's
reports, as on a terminal (LoggingConfig.on_progress: a report after each piece of training).
"""

from __future__ import annotations

import argparse
import functools
import gc
import json
import os
import subprocess
import time

# The standardized run: every agent trains for TIMESTEPS steps over N_ENVS
# envs (the --n-envs and --timesteps defaults).
N_ENVS = 4
TIMESTEPS = 8000

# TD-MPC2 at its paper defaults (a 5M-parameter model, batch 256, 512
# planning candidates over 6 MPPI iterations per env step) would take
# minutes per bench run on CPU: it makes one update per env step and plans
# every env step. The preset keeps every code path (seed phase, burst,
# planner with policy-prior trajectories, episode ring, static resets on
# Pendulum's T = 200) at a small size: the model_size=1 preset narrowed to
# 64-unit layers and a 32-dim latent, batch 32, 64 candidates / 8 elites /
# 4 prior trajectories, 2 MPPI iterations; seed_steps stays
# max(1000, 5 T) = 1000. With N_ENVS and TIMESTEPS (--n-envs 4, --timesteps
# 8000) a run is 2010 ticks (2000 env steps per env and 10 held ticks):
# random actions up to the tick of per-env step 250, the first on which the
# total env steps exceed 1000 (the n_envs > 1 rule, deviation T7 in
# docs/world_models/deviations.md), a burst of 1000 updates right after it,
# then on every stepping tick one planner decision per env and 4 updates
# (one per env step): 7996 updates in total.
_TDMPC2_PRESET = {
    "model_size": 1,
    "enc_dim": 64,
    "mlp_dim": 64,
    "latent_dim": 32,
    "batch_size": 32,
    "num_samples": 64,
    "num_elites": 8,
    "num_pi_trajs": 4,
    "iterations": 2,
}

# SAC, ASAC and DQN default to learning_starts=10_000 and TD3 to 25,000,
# past the end of the TIMESTEPS-step run: their rows timed collection alone.
# 1,000, DQN's default until CleanRL's (2026-11-13), is the replay agents'
# one warm-up (REDQ, CrossQ, TQC and IQL too, whose defaults of 5,000, 5,000,
# 257 and 0 would time other shares of updates;
# DAgger's is its batch size, not an option): the updates start an
# eighth into the run and cover the other seven eighths, past SAC's
# policy_update_start and alpha_update_start (2,000), with more stored steps
# than any of their batch sizes. tests/benchmarks/test_agent_bench.py checks
# that every preset updates within the run.
_WARMUP_INSIDE_RUN = {"learning_starts": 1000}

# agent name -> (env_id, extra constructor kwargs). Discrete-action
# agents train on CartPole-v1, continuous ones on Pendulum-v1; an agent's
# second scenario is named <agent>/<env>. Only
# env_id / n_envs / n_timesteps are pinned, and a learning_starts that
# would outlast the run (_WARMUP_INSIDE_RUN); every other hyperparameter
# uses the agent default, so the benchmark tracks the agent's own code
# path rather than a tuned config. Agents that cannot train on a plain env
# id get a small documented preset in _CUSTOM_BUILDERS instead (env_id is
# then a label).
AGENTS: dict[str, tuple[str, dict]] = {
    "SAC": ("Pendulum-v1", _WARMUP_INSIDE_RUN),
    "PPO": ("CartPole-v1", {}),
    "DQN": ("CartPole-v1", _WARMUP_INSIDE_RUN),
    "PQN": ("CartPole-v1", {}),
    "TD3": ("Pendulum-v1", _WARMUP_INSIDE_RUN),
    "REDQ": ("Pendulum-v1", _WARMUP_INSIDE_RUN),
    "APO": ("Pendulum-v1", {}),
    "ASAC": ("Pendulum-v1", _WARMUP_INSIDE_RUN),
    "AVG": ("Pendulum-v1", {}),
    "APG": ("Pendulum-v1 (APG tracking)", {}),
    "UDRL": ("Pendulum-v1", {}),
    "CrossQ": ("Pendulum-v1", _WARMUP_INSIDE_RUN),
    "TQC": ("Pendulum-v1", _WARMUP_INSIDE_RUN),
    "IQL": ("Pendulum-v1", _WARMUP_INSIDE_RUN),
    "DAgger": ("Pendulum-v1 (PD expert)", {}),
    # Pendulum's episodes end on the time limit only. Brax's
    # inverted_pendulum ends them when the pole passes 0.2 rad, within tens
    # of steps for an untrained policy: the auto-reset and the terminal
    # targets of a state-terminating continuous task, on the off-policy
    # flagship.
    "SAC/inverted_pendulum": ("inverted_pendulum", _WARMUP_INSIDE_RUN),
    # DreamerV3 preset: the 1m model (d = 64, deter 512, 4 classes) on 8
    # windows of 16 + 1 rows, train ratio 8 (one update per 16 rows after
    # the training start: ~500 updates in 8000 rows), every other
    # hyperparameter at its paper-era default (the replay ring is the whole
    # run: min(capacity / n_envs, rows per env)). Tracing and lowering take
    # ~15-20% of a measured trial at this preset: exec_steps_per_s leaves
    # them out.
    "DreamerV3": (
        "CartPole-v1",
        {
            "model_size": "1m",
            "batch_size": 8,
            "batch_length": 16,
            "train_ratio": 8,
        },
    ),
    "TDMPC2": ("Pendulum-v1", _TDMPC2_PRESET),
    # TDMPC2MultiTask is left out: a run of it needs a set of tasks.
}

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=_REPO, text=True
        ).strip()
    except Exception:
        return "unknown"


def _apg_tracking(n_envs: int):
    """APG preset: the tests/agents/APG tracking task. APG differentiates
    through the env, so it needs a model-reference task rather than a reward
    env: gravity-free Pendulum-v1 under ModelReferenceWrapper (step
    references in [-0.5, 0.5] rad held 4-8 steps, the paper's first-order
    reference model), mass and length perturbed by 10 %, BPTT horizon 16, a
    16-unit ReLU actor, lr 3e-3. Logging is off (as for every agent here):
    a ``train`` with a logging config also starts and stops the logging
    worker process, which costs seconds and would dominate the timing."""
    import jax.numpy as jnp
    from gymnax import make as make_gymnax_env

    from ajax.agents.APG.APG import APG
    from ajax.environments.model_reference import (
        LinearReferenceModel,
        ModelReferenceWrapper,
        StepReference,
    )
    from ajax.environments.system_class import UniformPerturbation

    env, params = make_gymnax_env("Pendulum-v1")
    params = params.replace(g=0.0)
    reference = StepReference(
        horizon=16, min_value=-0.5, max_value=0.5, min_duration=4, max_duration=8
    )
    task = ModelReferenceWrapper(
        env,
        reference,
        LinearReferenceModel.first_order(),
        output_fn=lambda obs: jnp.arctan2(obs[1], obs[0]),
    )
    system_class = UniformPerturbation(params, fields=("m", "l"), scale=0.1)
    return APG(
        task,
        n_envs=n_envs,
        horizon=16,
        learning_rate=3e-3,
        actor_architecture=("16", "relu"),
        system_class=system_class,
        env_params=system_class.nominal,
    )


def _dagger_pd_expert(n_envs: int):
    """DAgger preset: DAgger needs an expert to imitate. Pendulum-v1 with
    the PD controller of the training guide (docs/guide/training.md), on
    the raw observation [cos theta, sin theta, theta dot]."""
    import jax.numpy as jnp

    from ajax import DAgger

    def pd_expert(obs):
        theta = jnp.arctan2(obs[..., 1], obs[..., 0])
        return jnp.clip(-(2.0 * theta + 0.5 * obs[..., 2]), -2.0, 2.0)[..., None]

    return DAgger("Pendulum-v1", n_envs=n_envs, expert_policy=pd_expert)


# agent name -> builder(n_envs) for the presets that are not a plain env id.
_CUSTOM_BUILDERS = {"APG": _apg_tracking, "DAgger": _dagger_pd_expert}


def _build(name: str, env_id: str, kw: dict, n_envs: int):
    import ajax

    if name in _CUSTOM_BUILDERS:
        return _CUSTOM_BUILDERS[name](n_envs, **kw)
    agent = getattr(ajax, name.split("/")[0])
    return agent(env_id=env_id, n_envs=n_envs, **kw)


# The JAX events whose spans are tracing, lowering and compiling; a load
# from the persistent cache happens inside the compile span.
_COMPILE_EVENTS = frozenset(
    {
        "/jax/core/compile/jaxpr_trace_duration",
        "/jax/core/compile/jaxpr_to_mlir_module_duration",
        "/jax/core/compile/backend_compile_duration",
    }
)


@functools.cache
def compile_spans() -> list[tuple[float, float]]:
    """The ``(start, end)`` of every trace, lowering and compile since the
    list was last cleared, appended by a JAX listener registered once."""
    import jax

    spans: list[tuple[float, float]] = []

    def listen(event: str, start: float, end: float, **_: object) -> None:
        if event in _COMPILE_EVENTS:
            spans.append((start, end))

    jax.monitoring.register_event_time_span_listener(listen)
    return spans


def covered_seconds(spans: list[tuple[float, float]]) -> float:
    """The length of the union of ``spans``: nested spans (a jit traced
    inside another's trace) count once."""
    total, reach = 0.0, float("-inf")
    for start, end in sorted(spans):
        if end > reach:
            total += end - max(start, reach)
            reach = end
    return total


def _logging_config(logging: str, agent, timesteps: int):
    """The measured runs' logging_config: None, or train's default (about ten
    evaluations, no backend) without its printed lines, and with the
    progress bar's reports for ``bar``."""
    if logging == "none":
        return None
    from ajax.logging import LoggingConfig
    from ajax.logging.progress import default_log_frequency

    frequency = default_log_frequency(timesteps, agent.smallest_evaluation_spacing())
    if logging == "default":
        return LoggingConfig(log_frequency=frequency, backends=())
    if logging == "mean":
        return LoggingConfig(
            log_frequency=frequency, backends=(), training_metrics="mean"
        )
    return LoggingConfig(
        log_frequency=frequency, backends=(), on_progress=lambda *_: None
    )


def _time_agent(
    name: str,
    env_id: str,
    kw: dict,
    *,
    n_envs: int,
    n_seeds: int,
    warmup: int,
    timesteps: int,
    trials: int,
    logging: str = "none",
    checkpoint: bool = False,
) -> list[dict]:
    """Warm the JIT cache, then time `trials` measured runs of `timesteps`,
    each training `n_seeds` seeds at once (one vmapped program); with
    `checkpoint`, through train's checkpoint_path (pieces of ticks)."""
    import tempfile

    import jax

    folder = tempfile.mkdtemp()
    stops = {"checkpoint_path": os.path.join(folder, "run.ckpt")} if checkpoint else {}

    rows: list[dict] = []
    t0 = time.perf_counter()
    agent = _build(name, env_id, kw, n_envs)
    out = agent.train(
        seed=list(range(n_seeds)),
        n_timesteps=warmup,
        logging_config=_logging_config(logging, agent, warmup),
        **stops,
    )
    jax.block_until_ready(out)
    compile_s = time.perf_counter() - t0
    del agent, out
    gc.collect()

    spans = compile_spans()
    for trial in range(trials):
        agent = _build(name, env_id, kw, n_envs)
        spans.clear()
        t0 = time.perf_counter()
        seeds = [1 + trial * n_seeds + i for i in range(n_seeds)]
        config = _logging_config(logging, agent, timesteps)
        out = agent.train(
            seed=seeds, n_timesteps=timesteps, logging_config=config, **stops
        )
        jax.block_until_ready(out)
        measured_s = time.perf_counter() - t0
        exec_s = measured_s - covered_seconds(spans)
        env_steps = timesteps * n_seeds  # every seed's
        rows.append(
            {
                "agent": name,
                "env": env_id,
                "trial": trial,
                "n_envs": n_envs,
                "n_seeds": n_seeds,
                "timesteps": timesteps,
                "compile_s": round(compile_s, 3),
                "measured_s": round(measured_s, 3),
                "steps_per_s": round(env_steps / measured_s, 1),
                "exec_s": round(exec_s, 3),
                "exec_steps_per_s": round(env_steps / exec_s, 1),
                "logging": logging,
            }
        )
        del agent, out
        gc.collect()
    return rows


def capture(
    tag: str,
    out_path: str,
    *,
    n_envs: int,
    n_seeds: int,
    warmup: int,
    timesteps: int,
    trials: int,
    only: list[str] | None,
    logging: str = "none",
    checkpoint: bool = False,
    research_set: bool = False,
) -> None:
    import jax

    sha = _git_sha()
    backend = jax.default_backend()
    # The device's model (e.g. "cpu", "NVIDIA A100-SXM4-40GB"): rows from
    # different GPUs share the backend "gpu".
    device_kind = jax.devices()[0].device_kind
    names = only if only else list(AGENTS)
    all_rows: list[dict] = []
    for name in names:
        if name not in AGENTS:
            print(f"  {name}: unknown agent, skipped", flush=True)
            continue
        env_id, kw = AGENTS[name]
        if research_set:
            from ajax.extensions.diagnostics import ResearchDiagnostics

            kw = {**kw, "extensions": (ResearchDiagnostics(),)}
        try:
            rows = _time_agent(
                name,
                env_id,
                kw,
                n_envs=n_envs,
                n_seeds=n_seeds,
                warmup=warmup,
                timesteps=timesteps,
                trials=trials,
                logging=logging,
                checkpoint=checkpoint,
            )
        except Exception as exc:  # - one agent must not abort all
            print(
                f"  {name}: FAILED to benchmark -- {type(exc).__name__}: "
                f"{str(exc)[:160]}",
                flush=True,
            )
            all_rows.append(
                {
                    "agent": name,
                    "env": env_id,
                    "error": f"{type(exc).__name__}: {str(exc)[:200]}",
                }
            )
            continue
        med = sorted(r["steps_per_s"] for r in rows)[len(rows) // 2]
        exec_med = sorted(r["exec_steps_per_s"] for r in rows)[len(rows) // 2]
        print(
            f"  {name:9s} compile={rows[0]['compile_s']:7.2f}s  "
            f"steps/s(median)={med:9.1f}  exec steps/s(median)={exec_med:9.1f}",
            flush=True,
        )
        for r in rows:
            r.update(tag=tag, git_sha=sha, jax_backend=backend, device_kind=device_kind)
        all_rows.extend(rows)

    with open(out_path, "w") as f:
        for r in all_rows:
            f.write(json.dumps(r) + "\n")
    print(
        f"baseline -> {out_path}  ({len(all_rows)} rows, git={sha}, backend={backend})",
        flush=True,
    )


def _medians(path: str, metric: str) -> dict[str, float]:
    per: dict[str, list[float]] = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if metric in r:
                per.setdefault(r["agent"], []).append(r[metric])
    return {a: sorted(v)[len(v) // 2] for a, v in per.items() if v}


def compare(baseline_path: str, new_path: str, tol: float) -> int:
    metric = "exec_steps_per_s"
    base, new = _medians(baseline_path, metric), _medians(new_path, metric)
    if not base or not new:  # rows recorded before exec_s existed
        metric = "steps_per_s"
        base, new = _medians(baseline_path, metric), _medians(new_path, metric)
    print(f"median {metric}")
    print(f"{'agent':10s} {'baseline':>12s} {'new':>12s} {'delta':>9s}")
    regressed = []
    for agent in sorted(base):
        if agent not in new:
            print(f"{agent:10s} {base[agent]:12.1f} {'MISSING':>12s}")
            continue
        b, n = base[agent], new[agent]
        delta = (n - b) / b if b > 0 else 0.0
        flag = ""
        if delta < -tol:
            flag = "  <-- REGRESSION"
            regressed.append((agent, delta))
        print(f"{agent:10s} {b:12.1f} {n:12.1f} {delta:+8.1%}{flag}")
    for agent in sorted(set(new).difference(base)):
        print(f"{agent:10s} {'NEW':>12s} {new[agent]:12.1f}   (no baseline)")
    if regressed:
        print(
            f"\n{len(regressed)} agent(s) regressed beyond {tol:.0%}: "
            + ", ".join(f"{a} ({d:+.1%})" for a, d in regressed)
        )
        return 1
    print(f"\nno regression beyond {tol:.0%}")
    return 0


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="baseline")
    # No default: one defaulting to the baseline file let a quick
    # `--only SAC` check replace the whole baseline with SAC's rows.
    ap.add_argument("--out", help="result file to write (required to capture)")
    ap.add_argument("--n-envs", type=int, default=N_ENVS)
    ap.add_argument(
        "--n-seeds",
        type=int,
        default=1,
        help="seeds trained at once (vmapped); steps/s count every seed's",
    )
    ap.add_argument("--warmup", type=int, default=400)
    ap.add_argument("--timesteps", type=int, default=TIMESTEPS)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument(
        "--only", nargs="*", default=None, help="benchmark only these agents"
    )
    ap.add_argument(
        "--logging",
        choices=("none", "default", "mean", "bar"),
        default="none",
        help="none: logging_config=None (the baseline); default: train's"
        " evaluations between chunks; mean: those logging each training"
        " metric's mean since the last log; bar: default with the progress"
        " bar's reports",
    )
    ap.add_argument(
        "--research-set",
        action="store_true",
        help="add ResearchDiagnostics to each agent's extensions (the"
        " agents built from their class; use with --logging default)",
    )
    ap.add_argument(
        "--checkpoint",
        action="store_true",
        help="train through checkpoint_path: in pieces a signal can stop",
    )
    ap.add_argument(
        "--piece-seconds",
        type=float,
        default=None,
        help="with --checkpoint: the training time a piece aims at"
        " (ajax.interrupt.PIECE_SECONDS)",
    )
    ap.add_argument(
        "--compare",
        nargs=2,
        metavar=("BASELINE", "NEW"),
        default=None,
        help="compare two result files and exit",
    )
    ap.add_argument(
        "--tol",
        type=float,
        default=0.10,
        help="regression tolerance for --compare (default 10%%)",
    )
    args = ap.parse_args(argv)

    if args.compare:
        raise SystemExit(compare(args.compare[0], args.compare[1], args.tol))
    if args.out is None:
        ap.error("--out is required when capturing")
    if args.piece_seconds is not None:
        import ajax.interrupt

        ajax.interrupt.PIECE_SECONDS = args.piece_seconds
    capture(
        args.tag,
        args.out,
        n_envs=args.n_envs,
        n_seeds=args.n_seeds,
        warmup=args.warmup,
        timesteps=args.timesteps,
        trials=args.trials,
        only=args.only,
        logging=args.logging,
        checkpoint=args.checkpoint,
        research_set=args.research_set,
    )


if __name__ == "__main__":
    main()

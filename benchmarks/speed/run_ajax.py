"""Times an Ajax agent, every seed in one compiled program: ``train(seed=0)``
for one seed, ``train(seed=list(range(10)))`` for ten.

usage: uv run python benchmarks/speed/run_ajax.py ALGORITHM TASK N_SEEDS WARMUP SEGMENT

A first call trains WARMUP steps per seed and compiles. Two calls then resume
from its state: one of a single update's worth of steps and one of SEGMENT
steps. Each is timed less the seconds JAX spends tracing and compiling its
program (each resumed call compiles a program of its own). The difference of
the two is the time of the SEGMENT steps after the warm-up, the stretch the
other libraries time, without a call's fixed cost (seconds on HalfCheetah),
as the other libraries' timings leave out their set-up. Each of the two calls
first runs once, untimed: the first resumed call carries seconds of one-off
work beyond compiling (3.4 s for PPO on HalfCheetah on four cores), which
timed would shorten the difference and overstate the speed. With several CPU
devices (JAX_NUM_CPU_DEVICES), over which train splits the seeds, one
device's slice compiles while another's trains, so compile seconds cannot be
taken out: there the timed calls load their programs from the compile cache.
No evaluation runs (logging_config=None). Prints one JSON line.
"""

import json
import os
import pathlib
import sys
import time

sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]))
from agent_bench import compile_spans, covered_seconds
from speed_specs import AJAX_IDS, settings


def layers(hidden: tuple, activation: str) -> tuple:
    return tuple(x for size in hidden for x in (str(size), activation))


#: The image of each MinAtar task, which gymnax hands over flattened.
IMAGES = {"Breakout-MinAtar": (10, 10, 4), "octax:brix": (32, 64, 4)}


def keywords(algorithm: str, task: str) -> dict:
    out = _keywords(algorithm, task)
    if task in IMAGES:
        out["cnn_image_shape"] = IMAGES[task]
        if algorithm == "PPO" and settings(algorithm, task).get("cnn") == "minatar":
            # DQN and PQN build MinAtar's network from the image's size
            # (reference_cnn); PPO's default CNN is another, so it is named.
            from ajax.networks.networks import MINATAR_CNN

            out["cnn_spec"] = MINATAR_CNN
    return out


def _keywords(algorithm: str, task: str) -> dict:
    s = settings(algorithm, task)
    net = layers(s["hidden"], s["activation"])
    if s.get("cnn") in ("minatar", "octax"):
        # The image network alone, no MLP after it: MinAtar's (reference_cnn,
        # or named in keywords()), whose 128 units are the CNN's projection,
        # or the networks an "octax:" game declares, octax's agents' own.
        net = ()
    if algorithm in ("SAC", "TD3"):
        out = {
            "n_envs": s["n_envs"],
            "buffer_size": s["buffer_size"],
            "batch_size": s["batch_size"],
            "learning_starts": s["learning_starts"],
            "train_frequency": 1,
            "actor_learning_rate": s["learning_rate"],
            "critic_learning_rate": s["learning_rate"],
            "gamma": s["gamma"],
            "tau": s["tau"],
            "actor_architecture": net,
            "critic_architecture": net,
        }
        if algorithm == "SAC":
            out["alpha_learning_rate"] = s["learning_rate"]
        else:
            out.update(
                {
                    "policy_delay": s["policy_delay"],
                    "target_policy_noise": s["target_noise"],
                    "target_noise_clip": s["target_noise_clip"],
                    "exploration_noise": s["exploration_noise"],
                }
            )
        return out
    if algorithm == "PPO":
        return {
            "n_envs": s["n_envs"],
            "n_steps": s["n_steps"],
            "n_epochs": s["n_epochs"],
            "num_minibatches": s["n_minibatches"],
            "actor_learning_rate": s["learning_rate"],
            "critic_learning_rate": s["learning_rate"],
            "gamma": s["gamma"],
            "gae_lambda": s["gae_lambda"],
            "clip_range": s["clip_range"],
            "ent_coef": s["ent_coef"],
            "vf_coef": s["vf_coef"],
            "max_grad_norm": s["max_grad_norm"],
            "actor_architecture": net,
            "critic_architecture": net,
            "normalize_observations": s["normalize"],
            "normalize_rewards": s["normalize"],
        }
    start, end, fraction = s["epsilon"]
    common = {
        "n_envs": s["n_envs"],
        "learning_rate": s["learning_rate"],
        "gamma": s["gamma"],
        "architecture": net,
        "epsilon_start": start,
        "epsilon_end": end,
        "epsilon_decay_frac": fraction,
    }
    if algorithm == "DQN":
        common.update(
            {
                "buffer_size": s["buffer_size"],
                "batch_size": s["batch_size"],
                "learning_starts": s["learning_starts"],
                "train_frequency": s["train_frequency"],
                "n_gradient_steps": 1,
                # Counted in gradient steps: one every train_frequency env steps.
                "target_update_interval": s["target_update"] // s["train_frequency"],
            }
        )
        return common
    common.update(
        {  # PQN, whose layers carry layer norm
            "n_steps": s["n_steps"],
            "n_epochs": s["n_epochs"],
            "num_minibatches": s["n_minibatches"],
            "q_lambda": s["q_lambda"],
            "max_grad_norm": s["max_grad_norm"],
        }
    )
    return common


def main() -> None:
    import jax

    import ajax

    algorithm, task = sys.argv[1:3]
    n_seeds, warmup, segment = map(int, sys.argv[3:6])
    s = settings(algorithm, task)
    # The fewest steps a call can take: a rollout, or one update's steps.
    unit = s["n_envs"] * s.get("n_steps", s.get("train_frequency", 1))
    env = AJAX_IDS.get(task, task)
    if env.startswith("mujoco:"):
        # The physics is named, not "auto", which would pick Warp on any GPU:
        # pure JAX on the GPU is timed too (docs/guide/environments.md).
        from ajax.environments.create import build_env_from_id

        physics = os.environ["SPEED_MJX"]
        env, _ = build_env_from_id(env, n_envs=s["n_envs"], physics=physics)
    agent = getattr(ajax, algorithm)(env, **keywords(algorithm, task))
    seed = 0 if n_seeds == 1 else list(range(n_seeds))
    run = {"total_timesteps": warmup + segment, "logging_config": None}
    spans = compile_spans()
    state, _ = agent.train(seed=seed, n_timesteps=warmup, **run)

    # A resumed call takes its state over (donates it), so the short call
    # resumes from a copy and the long one from the original.
    def copy_of(tree):
        return jax.tree.map(
            lambda x: jax.numpy.copy(x) if isinstance(x, jax.Array) else x, tree
        )

    for steps in (unit, segment):
        agent.train(seed=seed, n_timesteps=steps, initial_state=copy_of(state), **run)
    windows = []
    for steps, start_state in ((unit, copy_of(state)), (segment, state)):
        spans.clear()
        start, cpu = time.time(), time.process_time()
        agent.train(seed=seed, n_timesteps=steps, initial_state=start_state, **run)
        end = time.time()
        windows.append(
            {
                "steps": steps,
                "start": start,
                "end": end,
                "cpu_s": time.process_time() - cpu,
                "compile_s": covered_seconds(spans),
            }
        )
    short_s, long_s = (w["end"] - w["start"] - w["compile_s"] for w in windows)
    record = {
        "steps": n_seeds * (segment - unit),
        "seconds": long_s - short_s,
        "windows": windows,
        "device_kind": ajax_device(),
        "devices": agent.config.get("devices"),
    }
    print(json.dumps(record), flush=True)


def ajax_device() -> str:
    import jax

    return jax.devices()[0].device_kind


if __name__ == "__main__":
    main()

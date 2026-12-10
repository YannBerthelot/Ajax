"""CleanRL's DQN update, recorded for the conformance check (tests/conformance/test_dqn_cleanrl.py).

usage: python conformance_dqn.py ENV_ID OUT_DIR   (in envs/cleanrl: see its pyproject for the versions)

Imports nothing from Ajax. CleanRL's dqn_jax.py (vendor/cleanrl, unmodified) runs as its docs run it,
``python dqn_jax.py --env-id ENV_ID``, at its defaults but for a shorter warm-up and run (LEARNING_STARTS,
TOTAL): its update is the jitted ``update`` closure inside its ``__main__`` block, which this script
catches by wrapping ``jax.jit`` while the script runs. Update k (from 0) comes at global_step
LEARNING_STARTS + 10 (k + 1); before the ones in RECORDS the state and batch are kept, and the state
the script hands its next update (after the target's refresh, if global_step is a multiple of 500) is
the float32 result. The float64 result runs the same ``update`` on the same state and batch under
``jax.enable_x64``, then the script's refresh line where it would run: the difference is the float32
rounding the check tolerates. One .npz per record: ``in.*``, ``batch.*``, ``global_step``, ``f32.*``
and ``f64.*``, and ``versions.json``.
"""

import contextlib
import importlib.metadata
import json
import os
import pathlib
import platform
import runpy
import sys
import tempfile

import jax
import jax.numpy as jnp
import numpy as np
import optax

VENDOR = pathlib.Path(__file__).parent / "vendor" / "cleanrl"
COMMIT = "fe8d8a0"
LEARNING_STARTS, TRAIN_FREQUENCY, TARGET_FREQUENCY = (
    1_000,
    10,
    500,
)  # the last two: Args'
#: The first update, the one whose step refreshes the target (global_step 1500), the one after it.
RECORDS = (0, 49, 50)
TOTAL = LEARNING_STARTS + TRAIN_FREQUENCY * (max(RECORDS) + 2) + 1


def flat(q_state) -> dict:
    """A flax TrainState of optax.adam as float64 arrays: params, target, Adam's moments and count."""
    out = {
        "step": np.asarray(q_state.step),
        "opt.count": np.asarray(q_state.opt_state[0].count),
    }
    trees = {
        "params": q_state.params,
        "target": q_state.target_params,
        "opt.mu": q_state.opt_state[0].mu,
        "opt.nu": q_state.opt_state[0].nu,
    }
    for prefix, tree in trees.items():
        for layer, leaves in tree["params"].items():
            for leaf, x in leaves.items():
                out[f"{prefix}.{layer}.{leaf}"] = np.asarray(x, np.float64)
    return out


def float64(tree):
    return jax.tree.map(
        lambda x: jnp.asarray(x, jnp.float64)
        if jnp.issubdtype(jnp.result_type(x), jnp.floating)
        else x,
        tree,
    )


@contextlib.contextmanager
def catching_update(kept: dict):
    """While dqn_jax.py runs: its jitted ``update``, wrapped to keep RECORDS' states and batches."""
    jit, calls = jax.jit, [0]

    def wrapped_jit(fun=None, **kwargs):
        if getattr(fun, "__name__", None) != "update":
            return jit(fun, **kwargs)
        compiled = jit(fun, **kwargs)

        def update(q_state, *batch):
            k = calls[0]
            calls[0] += 1
            if (
                k - 1 in kept
            ):  # the state the script hands this update: record k - 1's result
                kept[k - 1]["f32"] = flat(q_state)
            if k in RECORDS:
                global_step = LEARNING_STARTS + TRAIN_FREQUENCY * (k + 1)
                with jax.enable_x64(True):
                    _, _, new = jit(fun)(float64(q_state), *float64(batch))
                    if (
                        global_step % TARGET_FREQUENCY == 0
                    ):  # the script's refresh, tau 1
                        new = new.replace(
                            target_params=optax.incremental_update(
                                new.params, new.target_params, 1.0
                            )
                        )
                    f64 = flat(new)
                kept[k] = {
                    "in": flat(q_state),
                    "batch": batch,
                    "f64": f64,
                    "global_step": global_step,
                }
            return compiled(q_state, *batch)

        return update

    jax.jit = wrapped_jit
    try:
        yield
    finally:
        jax.jit = jit


def record(env_id: str, out: pathlib.Path) -> None:
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    kept: dict = {}
    script = VENDOR / "cleanrl" / "dqn_jax.py"
    argv = [str(script), "--env-id", env_id, "--total-timesteps", str(TOTAL)]
    argv += ["--learning-starts", str(LEARNING_STARTS)]
    sys.path.insert(0, str(VENDOR))
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as runs, catching_update(kept):
        os.chdir(runs)  # its tensorboard logs
        sys.argv = argv
        try:
            runpy.run_path(str(script), run_name="__main__")
        finally:
            os.chdir(cwd)
    names = ("obs", "action", "next_obs", "reward", "done")
    for k in RECORDS:
        r = kept[k]
        arrays = {
            f"{side}.{n}": v
            for side in ("in", "f32", "f64")
            for n, v in r[side].items()
        }
        arrays |= {
            f"batch.{n}": np.asarray(v) for n, v in zip(names, r["batch"], strict=True)
        }
        arrays["global_step"] = np.asarray(r["global_step"])
        np.savez(out / f"{env_id}_{k}.npz", **arrays)
    libs = ("jax", "flax", "optax", "gymnasium", "torch", "numpy")
    versions = {lib: importlib.metadata.version(lib) for lib in libs}
    versions |= {"python": platform.python_version(), "cleanrl": COMMIT}
    (out / "versions.json").write_text(json.dumps(versions))


if __name__ == "__main__":
    record(sys.argv[1], pathlib.Path(sys.argv[2]))

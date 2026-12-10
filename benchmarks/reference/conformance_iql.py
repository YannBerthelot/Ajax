"""IQL's update, recorded for the conformance check (tests/conformance/test_iql_original.py).

usage: python conformance_iql.py ENV_ID OUT_DIR   (in envs/jax_offline: see its pyproject for the versions)

Imports nothing from Ajax. The original (vendor/ikostrikov_iql) learns from a D4RL dataset; here the
rows are uniform random actions in [-1, 1]^A on a gymnasium task, in dataset_utils.Dataset (masks 1 -
terminals), MountainCarEnds terminating every ENDS_EVERY-th step so that rows end episodes. The
Learner is train_offline.py's at configs/mujoco_config.py, with max_steps MAX_STEPS (the actor's cosine
decay spans it), and the loop is train_offline.py's: Dataset.sample, then Learner.update. Before the
updates in RECORDS, the state and batch are kept, and learner._update_jit is run on them in float32
and under jax.experimental.enable_x64 in float64 (it draws nothing: the dropout key is unused at dropout_rate None).
One .npz per record: ``in.*`` (the state), ``batch.*``, ``f32.*`` and ``f64.*``, and ``versions.json``.

The code is written for JAX 0.2-0.3: ``jax.tree_multimap``, which learner.target_update calls, is
``jax.tree_util.tree_map`` there, and JAX 0.3.16 removed the alias; and Model.create unpacks
``variables.pop('params')`` as a FrozenDict's, which flax's init returns again under its own flag
flax_return_frozendict (False by default from flax 0.7.1). Both are restored below, the only changes
to what the original runs on.
"""

import importlib.metadata
import json
import pathlib
import platform
import sys
import types

import flax
import gymnasium as gym
import jax
import jax.experimental
import jax.numpy as jnp
import numpy as np

jax.tree_multimap = jax.tree_util.tree_map  # removed in JAX 0.3.16 (module docstring)
flax.config.update(
    "flax_return_frozendict", True
)  # flax before 0.7.1's init (module docstring)
sys.path.insert(0, str(pathlib.Path(__file__).parent / "vendor" / "ikostrikov_iql"))
sys.path.insert(
    0, str(pathlib.Path(__file__).parent / "vendor" / "ikostrikov_iql" / "configs")
)
sys.modules["d4rl"] = types.ModuleType(
    "d4rl"
)  # dataset_utils reads D4RL's files with it
import dataset_utils  # noqa: E402
import learner  # noqa: E402
import mujoco_config  # noqa: E402
from common import Batch  # noqa: E402

RECORDS = (0, 1, 1000)
STEPS, SEED, ENDS_EVERY, BATCH, MAX_STEPS = 5_000, 0, 20, 256, 2_000
COMMIT = "09d700248117881a75cb21f0adb95c6c8a694cb2"


def rows(env_id: str) -> dataset_utils.Dataset:
    """Episodes of uniform random actions on ``env_id``, as dataset_utils.Dataset."""
    ends = env_id == "MountainCarEnds"
    env = gym.make("MountainCarContinuous-v0" if ends else env_id)
    rng = np.random.default_rng(SEED)
    data: dict = {k: [] for k in ("obs", "action", "reward", "terminal", "next_obs")}
    (obs, _), t = env.reset(seed=SEED), 0
    for _ in range(STEPS):
        action = rng.uniform(-1.0, 1.0, env.action_space.shape).astype(np.float32)
        nxt, reward, terminated, truncated, _ = env.step(action * env.action_space.high)
        t += 1
        terminal = terminated or (ends and t % ENDS_EVERY == 0)
        for k, v in zip(data, (obs, action, reward, terminal, nxt), strict=True):
            data[k].append(v)
        obs = nxt
        if terminal or truncated:
            (obs, _), t = env.reset(), 0
    d = {k: np.asarray(v, np.float32) for k, v in data.items()}
    return dataset_utils.Dataset(
        d["obs"],
        d["action"],
        d["reward"],
        1.0 - d["terminal"],
        d["terminal"],
        d["next_obs"],
        STEPS,
    )


def flat(prefix: str, tree) -> dict:
    out = {}
    for path, leaf in jax.tree_util.tree_leaves_with_path(tree):
        names = [
            str(getattr(p, "key", getattr(p, "name", getattr(p, "idx", p))))
            for p in path
        ]
        out[".".join([prefix, *names])] = np.asarray(leaf, np.float64)
    return out


def state(agent) -> dict:
    """The four models: parameters, optimiser states and steps (the target has no optimiser)."""
    out = {}
    for name in ("actor", "critic", "value", "target_critic"):
        model = getattr(agent, name)
        out |= flat(f"{name}.params", model.params) | {
            f"{name}.step": np.asarray(model.step)
        }
        if model.opt_state is not None:
            out |= flat(f"{name}.opt", model.opt_state)
    return out


def to64(tree):
    return jax.tree_util.tree_map(
        lambda x: jnp.asarray(x, jnp.float64)
        if jnp.issubdtype(jnp.asarray(x).dtype, jnp.floating)
        else x,
        tree,
    )


def update(agent, batch: Batch, double: bool) -> dict:
    """learner._update_jit on the agent's state and batch, as Learner.update calls it."""
    args = (
        agent.rng,
        agent.actor,
        agent.critic,
        agent.value,
        agent.target_critic,
        batch,
    )
    hyper = (agent.discount, agent.tau, agent.expectile, agent.temperature)
    with jax.experimental.enable_x64(double):
        args = to64(args) if double else args
        _, actor, critic, value, target, _ = learner._update_jit(*args, *hyper)
    new = types.SimpleNamespace(
        actor=actor, critic=critic, value=value, target_critic=target
    )
    return state(new)


def main(env_id: str, out: pathlib.Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    np.random.seed(SEED)  # Dataset.sample's np.random.randint
    dataset = rows(env_id)
    agent = learner.Learner(
        SEED,
        dataset.observations[:1],
        dataset.actions[:1],
        max_steps=MAX_STEPS,
        **dict(mujoco_config.get_config()),
    )
    for i in range(max(RECORDS) + 1):
        batch = dataset.sample(BATCH)
        if i in RECORDS:
            arrays = {f"in.{k}": v for k, v in state(agent).items()}
            arrays |= {f"batch.{k}": np.asarray(v) for k, v in batch._asdict().items()}
            for tag, double in (("f32", False), ("f64", True)):
                arrays |= {
                    f"{tag}.{k}": v for k, v in update(agent, batch, double).items()
                }
            np.savez(out / f"{env_id}_{i}.npz", **arrays)
        agent.update(batch)
    libs = (
        "jax",
        "jaxlib",
        "flax",
        "optax",
        "tensorflow-probability",
        "numpy",
        "gymnasium",
    )
    versions = {lib: importlib.metadata.version(lib) for lib in libs}
    versions |= {"python": platform.python_version(), "ikostrikov_iql": COMMIT}
    (out / "versions.json").write_text(json.dumps(versions))


if __name__ == "__main__":
    main(sys.argv[1], pathlib.Path(sys.argv[2]))

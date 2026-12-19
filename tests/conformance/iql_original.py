"""Ajax's side of the IQL check against ikostrikov/implicit_q_learning (test_iql_original.py): one
update from each of the original's recorded states (benchmarks/reference/conformance_iql.py), written
back in its names.

Both are flax, so the state maps one to one: the actor's MLP and its mean head onto Ajax's actor
trunk and mean, its state-independent log_stds onto log_std_param; the DoubleCritic's Critic_0 and
Critic_1 onto Ajax's two-critic ensemble (stacked on a leading axis), their target alike; the
ValueCritic onto the one-member value ensemble. The optimisers map by position: each Adam's count and
moments, and the actor's schedule count (optax.chain(scale_by_adam, scale_by_schedule) on both
sides). The models' ``step`` counters drive nothing on either side and are left out. The recorded
batch is injected where Ajax samples its replay (terminated = 1 - masks). Float64 runs under
``jax.enable_x64``; each task's update compiles once per mode.
"""

from __future__ import annotations

import pathlib
import re
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

import ajax
import ajax.agents.IQL.IQL as iql_module
from tests.conformance import kit

#: configs/mujoco_config.py, and the recorder's MAX_STEPS as the cosine decay's horizon.
SETTINGS: dict[str, Any] = {
    "actor_learning_rate": 3e-4,
    "critic_learning_rate": 3e-4,
    "value_learning_rate": 3e-4,
    "actor_architecture": ("256", "relu", "256", "relu"),
    "critic_architecture": ("256", "relu", "256", "relu"),
    "expectile": 0.7,
    "temperature": 3.0,
    "gamma": 0.99,
    "tau": 0.005,
    "batch_size": 256,
}
MAX_STEPS = 2_000
FAULTS: dict[str, dict[str, Any]] = {"expectile": {"expectile": 0.72}}
#: The gymnax task Ajax's agent is built on, per recorded task (MountainCarEnds only ends episodes).
TASK = {"MountainCarEnds": "MountainCarContinuous-v0"}
MLP = {
    "layers_0": "MLP_0.Dense_0",
    "layers_2": "MLP_0.Dense_1",
    "model": "MLP_0.Dense_2",
}
ACTOR = {"layers_0": "MLP_0.Dense_0", "layers_2": "MLP_0.Dense_1", "mean": "Dense_0"}
LEAF = re.compile(
    r"\.(actor|critic|value)_state\.(params|target_params|opt_state\[0\]\.(mu|nu))"
    r"\['params'\](?:\['ensemble'\])?(.*)"
)
COUNT = re.compile(r"\.(actor|critic|value)_state\.opt_state\[(\d)\]\.count")


def original_names(path: Any) -> tuple[list[str], bool] | None:
    """An Ajax leaf's names in the original's records (one per member of the critics' ensemble) and
    whether it is an ensemble's; None for leaves the original has no counterpart of."""
    key = jax.tree_util.keystr(path)
    m = COUNT.fullmatch(key)
    if m is not None:
        return [f"{m[1]}.opt.{m[2]}.count"], False
    m = LEAF.fullmatch(key)
    if m is None:
        return None
    side, kind, moment, rest = m.groups()
    if kind == "target_params" and side != "critic":  # only the critics' target is read
        return None
    keys = re.findall(r"\['([^']+)'\]", rest)
    owner = "target_critic" if kind == "target_params" else side
    where = f"{owner}.opt.0.{moment}" if moment else f"{owner}.params"
    if side == "actor":
        name = (
            "log_stds" if keys == ["log_std_param"] else f"{ACTOR[keys[-2]]}.{keys[-1]}"
        )
        return [f"{where}.{name}"], False
    leaf = f"{MLP[keys[-2]]}.{keys[-1]}"
    if side == "value":
        return [f"{where}.{leaf}"], True
    return [f"{where}.Critic_{i}.{leaf}" for i in (0, 1)], True


def to_ajax(template: Any, arrays: dict, dtype: Any) -> Any:
    def put(path: Any, x: Any) -> Any:
        found = original_names(path)
        if found is None:
            return jnp.asarray(x, dtype) if jnp.issubdtype(x.dtype, jnp.floating) else x
        names, ensemble = found
        parts = [np.asarray(arrays[f"in.{n}"]) for n in names]
        if names[0].endswith(".count"):
            return jnp.asarray(int(parts[0]), x.dtype)
        value = np.stack(parts) if ensemble else parts[0]
        return jnp.asarray(value.reshape(x.shape), dtype)

    return kit.map_with_path(put, template)


def to_original(state: Any) -> dict:
    out = {}
    for path, x in kit.leaves_with_path(state):
        found = original_names(path)
        if found is None:
            continue
        names, ensemble = found
        value = np.asarray(x, np.float64)
        for name, part in zip(names, value if ensemble else [value], strict=True):
            out[name] = part
    return out


def run(
    records: pathlib.Path, precision: str, fault: str | None = None
) -> dict[str, dict]:
    """Ajax's state after one update from each record, in the original's names, by record name."""
    dtype = np.float64 if precision == "f64" else np.float32
    # The batch the update samples, set while it is traced: the compiled update takes it as an
    # argument, so each task compiles once, not once per record.
    given: dict = {}
    sample = iql_module.sample_replay

    def injected(*args: Any, **kwargs: Any) -> Any:
        b, carries = sample(*args, **kwargs)
        if not given:  # outside a record: the fresh state's slot reads shapes alone
            return b, carries
        values = {
            "obs": given["observations"],
            "action": given["actions"],
            "next_obs": given["next_observations"],
            "reward": given["rewards"],
            "terminated": 1.0 - given["masks"],
            "raw_obs": given["observations"],
            "raw_next_obs": given["next_observations"],
        }
        new = {
            f: jnp.asarray(v, getattr(b, f).dtype).reshape(getattr(b, f).shape)
            for f, v in values.items()
            if getattr(b, f, None) is not None
        }
        if getattr(b, "truncated", None) is not None:
            new["truncated"] = jnp.zeros_like(b.truncated)
        return b.replace(**new), carries

    envs = sorted({p.name.rsplit("_", 1)[0] for p in records.glob("*.npz")})
    out: dict = {}
    iql_module.sample_replay = injected
    try:
        for env_id in envs:
            out.update(_task_updates(records, env_id, dtype, fault, given))
    finally:
        iql_module.sample_replay = sample
    return out


def _task_updates(
    records: pathlib.Path, env_id: str, dtype: Any, fault: str | None, given: dict
) -> dict[str, dict]:
    settings = dict(SETTINGS)
    settings.update(FAULTS.get(fault or "", {}))
    agent = ajax.IQL(TASK.get(env_id, env_id), **settings)
    step = kit.capture_step(agent, MAX_STEPS)
    given.clear()  # no record's batch while the fresh state is traced
    template, update = step.fresh(jax.random.PRNGKey(0)), step.update
    assert update is not None, "IQL passes its update to its train loop"

    def from_batch(state: Any, batch: dict) -> Any:
        given.clear()
        given.update(batch)
        return update(state, None)[0]

    out = {}
    with jax.enable_x64(dtype == np.float64):
        compiled = jax.jit(from_batch)
        for path in sorted(records.glob(f"{env_id}_*.npz")):
            a = dict(np.load(path))
            batch = {
                k.removeprefix("batch."): jnp.asarray(v, dtype)
                for k, v in a.items()
                if k.startswith("batch.")
            }
            out[path.stem] = to_original(compiled(to_ajax(template, a, dtype), batch))
    return out

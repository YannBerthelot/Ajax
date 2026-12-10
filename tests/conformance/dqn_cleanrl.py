"""Ajax's side of the DQN check against CleanRL's dqn_jax.py (test_dqn_cleanrl.py): one update from
each of CleanRL's recorded states (benchmarks/reference/conformance_dqn.py), written back in CleanRL's
names.

Both are flax, so the state maps one to one: CleanRL's QNetwork (Dense_0, Dense_1, Dense_2) onto
Ajax's Q-network (its two hidden layers and head), its target onto Ajax's target, its optax.adam onto
Ajax's (moments per coordinate). The Q-network lives in Ajax's actor_state (DQN's docstring). Ajax's
update counter is set from CleanRL's global_step by DQN's docstring: Ajax updates at learning_starts
itself, CleanRL from the next train_frequency-th step, so CleanRL's update at global_step g is Ajax's
(g - learning_starts) / train_frequency-th, counted from 0, and Ajax refreshes its target at that
update where target_update_interval divides the count. The recorded batch is injected where Ajax
samples its replay. Float64 runs under ``jax.enable_x64``; each env's update compiles once per mode.
"""

from __future__ import annotations

import pathlib
import re
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

import ajax
import ajax.agents.DQN.DQN as dqn_module
from tests.conformance import kit

#: dqn_jax.py's Args defaults, but the warm-up the recorder shortens (LEARNING_STARTS).
SETTINGS: dict[str, Any] = {
    "learning_rate": 2.5e-4,
    "architecture": ("120", "relu", "84", "relu"),
    "gamma": 0.99,
    "batch_size": 128,
    "learning_starts": 1_000,
    "train_frequency": 10,
    "tau": 1.0,
    "target_update_interval": 50,  # CleanRL's 500 env steps over train_frequency 10
}
FAULTS: dict[str, dict[str, Any]] = {"gamma": {"gamma": 0.991}}
LAYERS = {"layers_0": "Dense_0", "layers_2": "Dense_1", "head": "Dense_2"}
LEAF = re.compile(
    r"\.actor_state\.(params|target_params|opt_state\[0\]\.(mu|nu))\['params'\]"
    r"(?:\['encoder'\]\['network'\])?\['(\w+)'\]\['(kernel|bias)'\]"
)
COUNTS = {".actor_state.step": "step", ".actor_state.opt_state[0].count": "opt.count"}


def cleanrl_name(path: Any) -> str | None:
    """An Ajax leaf's name in CleanRL's records; None for leaves CleanRL has no counterpart of."""
    key = jax.tree_util.keystr(path)
    if key in COUNTS:
        return COUNTS[key]
    m = LEAF.fullmatch(key)
    if m is None:
        return None
    kind, moment, layer, leaf = m.groups()
    owner = {"params": "params", "target_params": "target"}.get(kind, f"opt.{moment}")
    return f"{owner}.{LAYERS[layer]}.{leaf}"


def to_ajax(template: Any, arrays: dict, n_updates: int, dtype: Any) -> Any:
    def put(path: Any, x: Any) -> Any:
        if jax.tree_util.keystr(path) == ".n_updates":
            return jnp.asarray(n_updates, x.dtype)
        name = cleanrl_name(path)
        if name is None:
            return jnp.asarray(x, dtype) if jnp.issubdtype(x.dtype, jnp.floating) else x
        value = np.asarray(arrays[f"in.{name}"])
        if name in COUNTS.values():
            return jnp.asarray(int(value), x.dtype)
        return jnp.asarray(value.reshape(x.shape), dtype)

    return kit.map_with_path(put, template)


def to_cleanrl(state: Any) -> dict:
    out = {}
    for path, x in kit.leaves_with_path(state):
        name = cleanrl_name(path)
        if name is not None:
            out[name] = np.asarray(x, np.float64)
    return out


def run(
    records: pathlib.Path, precision: str, fault: str | None = None
) -> dict[str, dict]:
    """Ajax's state after one update from each record, in CleanRL's names, by record name."""
    dtype = np.float64 if precision == "f64" else np.float32
    # The batch the update samples, set while it is traced: the compiled update takes it as an
    # argument, so each env compiles once, not once per record.
    given: dict = {}
    sample = dqn_module.get_batch_from_buffer

    def injected(*args: Any, **kwargs: Any) -> Any:
        b = sample(*args, **kwargs)
        if not given:  # outside a record: the fresh state's slot reads shapes alone
            return b
        values = {
            "obs": given["obs"],
            "action": given["action"],
            "next_obs": given["next_obs"],
            "reward": given["reward"],
            # CleanRL's dones are its terminations (handle_timeout_termination=False keeps a
            # time limit's row bootstrapping on its final observation, as Ajax's truncated rows do).
            "terminated": given["done"],
            "raw_obs": given["obs"],
            "raw_next_obs": given["next_obs"],
        }
        new = {
            f: jnp.asarray(v, getattr(b, f).dtype).reshape(getattr(b, f).shape)
            for f, v in values.items()
            if getattr(b, f, None) is not None
        }
        if getattr(b, "truncated", None) is not None:
            new["truncated"] = jnp.zeros_like(b.truncated)
        return b._replace(**new)

    envs = sorted({p.name.rsplit("_", 1)[0] for p in records.glob("*.npz")})
    out: dict = {}
    dqn_module.get_batch_from_buffer = injected
    try:
        for env_id in envs:
            out.update(_env_updates(records, env_id, dtype, fault, given))
    finally:
        dqn_module.get_batch_from_buffer = sample
    return out


def _env_updates(
    records: pathlib.Path, env_id: str, dtype: Any, fault: str | None, given: dict
) -> dict[str, dict]:
    settings = dict(SETTINGS)
    settings.update(FAULTS.get(fault or "", {}))
    step = kit.capture_step(ajax.DQN(env_id, **settings), 2_000)
    given.clear()  # no record's batch while the fresh state is traced
    template, update = step.fresh(jax.random.PRNGKey(0)), step.update
    assert update is not None, "DQN passes its update to its train loop"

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
                k.removeprefix("batch."): jnp.asarray(v)
                for k, v in a.items()
                if k.startswith("batch.")
            }
            batch = {
                k: v.astype(dtype) if jnp.issubdtype(v.dtype, jnp.floating) else v
                for k, v in batch.items()
            }
            n_updates = (
                int(a["global_step"]) - settings["learning_starts"]
            ) // settings["train_frequency"]
            new = compiled(to_ajax(template, a, n_updates, dtype), batch)
            out[path.stem] = to_cleanrl(new)
    return out

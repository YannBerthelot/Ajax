"""Ajax's side of the DAgger check against imitation's behaviour cloning (test_dagger_imitation.py):
one IterationFit from each of the reference's recorded fits (benchmarks/reference/conformance_dagger.py),
written back in SB3's names.

The policy maps one to one, kernels transposed: SB3's FeedForward32Policy's policy MLP
(mlp_extractor.policy_net) onto Ajax's actor trunk, its action_net onto the actor's head, its log_std
onto log_std_param, and its torch Adam onto Ajax's (per coordinate, one count); SB3's value network,
which the loss never reads, has no counterpart. The recorded rows fill Ajax's replay (one env, a ring
of exactly their number, full), the expert's labels as a_expert, and each epoch's order is the
reference's: the per-row uniform draws Ajax sorts are taped with each row's position in the
reference's randperm. Float64 runs under ``jax.enable_x64``.
"""

from __future__ import annotations

import re
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

import ajax
from tests.conformance import kit

#: bc.BC's defaults: batches of 32, Adam at 1e-3, 32-32 tanh layers (FeedForward32Policy).
SETTINGS: dict[str, Any] = {
    "batch_size": 32,
    "actor_learning_rate": 1e-3,
    "actor_architecture": ("32", "tanh", "32", "tanh"),
}
FAULTS: dict[str, dict[str, Any]] = {"learning_rate": {"actor_learning_rate": 1.1e-3}}
LAYERS = {
    "layers_0": "mlp_extractor.policy_net.0",
    "layers_2": "mlp_extractor.policy_net.2",
}
LEAF = re.compile(r"\.actor_state\.(params|opt_state\[0\]\.(mu|nu))\['params'\](.*)")


def sb3_name(path: Any) -> tuple[str, bool] | None:
    """An Ajax leaf's name in SB3's records and whether it is a kernel; None for leaves the
    reference has no counterpart of."""
    key = jax.tree_util.keystr(path)
    if key == ".actor_state.opt_state[0].count":
        return "opt.action_net.bias.step", False
    m = LEAF.fullmatch(key)
    if m is None:
        return None
    _, moment, rest = m.groups()
    keys = re.findall(r"\['([^']+)'\]", rest)
    prefix = "opt." if moment else ""
    tail = {None: "", "mu": ".exp_avg", "nu": ".exp_avg_sq"}[moment]
    if keys == ["log_std_param"]:
        return f"{prefix}log_std{tail}", False
    module = "action_net" if keys[0] in ("mean", "model") else LAYERS[keys[-2]]
    leaf = "weight" if keys[-1] == "kernel" else "bias"
    return f"{prefix}{module}.{leaf}{tail}", keys[-1] == "kernel"


def to_ajax(template: Any, arrays: dict, dtype: Any) -> Any:
    n = len(arrays["rows.obs"])

    def put(path: Any, x: Any) -> Any:
        found = sb3_name(path)
        if found is None:
            return jnp.asarray(x, dtype) if jnp.issubdtype(x.dtype, jnp.floating) else x
        name, kernel = found
        value = np.asarray(arrays[f"in.{name}"], np.float64)
        if name.endswith(".step"):
            return jnp.asarray(int(value), x.dtype)
        value = value.T if kernel else value
        return jnp.asarray(value.reshape(x.shape), dtype)

    state = kit.map_with_path(put, template)
    buffer = state.collector_state.buffer_state
    rows = {"obs": arrays["rows.obs"], "raw_obs": arrays["rows.obs"]}
    rows["a_expert"] = np.asarray(arrays["rows.acts"]).reshape(n, -1)
    experience = {
        k: jnp.asarray(rows[k], v.dtype).reshape(v.shape) if k in rows else v
        for k, v in buffer.experience.items()
    }
    full = buffer.replace(
        experience=experience,
        current_index=jnp.zeros_like(buffer.current_index),
        is_full=jnp.ones_like(buffer.is_full),
    )
    return state.replace(
        collector_state=state.collector_state.replace(buffer_state=full)
    )


def to_sb3(state: Any) -> dict:
    out = {}
    for path, x in kit.leaves_with_path(state):
        found = sb3_name(path)
        if found is None:
            continue
        name, kernel = found
        value = np.asarray(x, np.float64)
        out[name] = value.T if kernel else value.reshape(np.shape(value) or ())
    return out


def run(records: Any, precision: str, fault: str | None = None) -> dict[str, dict]:
    """Ajax's state after one fit from each record, in SB3's names, by record name."""
    dtype = np.float64 if precision == "f64" else np.float32
    out: dict = {}
    for path in sorted(records.glob("*.npz")):
        out[path.stem] = _fit(path, dtype, fault)
    return out


def _fit(path: Any, dtype: Any, fault: str | None) -> dict:
    a = dict(np.load(path))
    env_id = path.stem.rsplit("_", 1)[0]
    n = len(a["rows.obs"])
    discrete = a["rows.acts"].dtype.kind in "iu"
    width = 1 if discrete else a["rows.acts"].shape[-1]
    label = jnp.int32 if discrete else jnp.float32

    def expert(
        obs: Any, *args: Any, **kwargs: Any
    ) -> Any:  # shapes only: the rows hold the labels
        return jnp.zeros((obs.shape[0], width), label)

    settings = dict(SETTINGS, buffer_size=n)
    settings.update(FAULTS.get(fault or "", {}))
    step = kit.capture_step(
        ajax.DAgger(env_id, expert_policy=expert, **settings), 2 * n
    )
    template, update = step.fresh(jax.random.PRNGKey(0)), step.update
    assert update is not None, "DAgger passes its update to its train loop"

    def fit(state: Any) -> Any:
        return update(state, None)[0]

    # The shuffle's draws, by key: recorded once, then replayed as each row's position in the
    # reference's order, epoch by epoch (argsort of the draws is then the reference's order).
    with kit.recording() as rec:
        jax.block_until_ready(jax.jit(fit)(to_ajax(template, a, np.float32)))
    draws = kit.by_role(rec.log)
    [role] = draws
    assert role[0] == "uniform" and len(draws[role]) == len(a["perm"]) * n, role
    positions = [np.argsort(order).astype(np.float32) / n for order in a["perm"]]
    table = kit.key_table(draws, {role: [p for e in positions for p in e]})
    with jax.enable_x64(dtype == np.float64), kit.replaying(table) as replay:
        new = jax.jit(fit)(to_ajax(template, a, dtype))
    assert not replay.misses
    return to_sb3(new)

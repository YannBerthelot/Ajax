"""Ajax's side of the TD-JEPA check against facebookresearch/td_jepa (test_td_jepa_original.py): one
update from each of td_jepa's recorded states (benchmarks/reference/conformance_td_jepa.py, run on bob
only, its records committed), written back in td_jepa's names.

The state maps one to one. torch's nn.Linear weights are Ajax's kernels transposed; the predictors'
parallel layers (DenseParallel) are stored as Ajax's stacked members already, their biases and
LayerNorm weights with an extra axis. Adam's moments map per parameter. The recorded batch is
injected where Ajax samples its replay, and td_jepa's draws are taped by role: the task vectors'
normal, the goals' order and choice, the bootstrap's and the actor's action noise.
Float64 runs under ``jax.enable_x64``; each case compiles once per mode.
"""

from __future__ import annotations

import json
import pathlib
import re
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

import ajax.agents.TDJEPA.TDJEPA as tdjepa_module
from ajax.buffers.dataset import TransitionDataset
from tests.conformance import kit
from tests.probing.envs import Spec

LAYER_NORM = "layernorm(1e-5, two_pass=True)"
FAULTS: dict[str, dict[str, Any]] = {"discount": {"gamma": 0.97}}
#: Ajax's branches of a two-embedding network, by td_jepa's sub-module names.
PREDICTOR = {"condition_embedding": "embed_z", "action_embedding": "embed_sa"}
ACTOR = {"condition_embedding": "embed_z", "action_embedding": "embed_s"}
LEAF = re.compile(
    r"\.(critic|task|actor)_state\.(params|target_params|shared_params)(?:\['params'\])?"
    r"\['(encoder|predictor|policy)'\](.*)\['(kernel|bias|scale)'\]"
)
MOMENT = re.compile(r"\.(critic|task|actor)_state\.opt_state.*\.(mu|nu)(.*)")


def settings(meta: dict) -> dict[str, Any]:
    """The Ajax agent of a record's settings (the recorder's WIDTH-unit networks)."""
    width, half = str(meta["width"]), str(meta["width"] // 2)
    psi = (width, LAYER_NORM, "tanh", width, "relu", "4", "sphere")
    return {
        "phi_architecture": ("8", "sphere"),
        "psi_architecture": None if meta["symmetric"] else psi,
        "embedding_architecture": (width, LAYER_NORM, "tanh", half, "relu"),
        "predictor_architecture": (width, "relu"),
        "actor_architecture": (width, "relu"),
        "phi_learning_rate": meta["lr_phi"],
        "psi_learning_rate": meta["lr_psi"],
        "predictor_learning_rate": meta["lr_predictor"],
        "actor_learning_rate": meta["lr_actor"],
        "encoder_tau": meta["encoder_target_tau"],
        "predictor_tau": meta["predictor_target_tau"],
        "phi_orthonormality": meta["phi_ortho_coef"],
        "psi_orthonormality": meta["psi_ortho_coef"],
        "goal_ratio": meta["train_goal_ratio"],
        "gamma": meta["discount"],
        "whiten_goals": meta["scale_train_goals"],
        "batch_size": meta["batch_size"],
    }


def module_name(side: str, kind: str, part: str, rest: str) -> tuple[str, bool]:
    """td_jepa's name of an Ajax parameter's module, and whether it is a parallel (stacked) layer."""
    target = "target_" if kind == "target_params" else ""
    encoder = "phi" if side in ("critic", "actor") else "psi"
    layer = re.findall(r"\['layers_(\d+)'\]", rest)
    if part == "encoder":
        return f"_{target}{encoder}_mlp_encoder.net.{layer[0]}", False
    branch = re.search(r"\['(condition_embedding|action_embedding|trunk|head)'\]", rest)
    assert branch is not None, rest
    name = branch.group(1)
    if part == "predictor":
        tail = {"trunk": "Fs.0", "head": "Fs.2"}.get(
            name
        ) or f"{PREDICTOR[name]}.{layer[0]}"
        return f"_{target}{encoder}_predictor.{tail}", True
    tail = {"trunk": "policy.0", "head": "policy.2"}.get(
        name
    ) or f"{ACTOR[name]}.{layer[0]}"
    return f"_actor.{tail}", False


def reference_name(path: Any) -> tuple[str, bool, bool] | None:
    """An Ajax leaf's td_jepa name, whether it is parallel and whether a Linear kernel; None for
    leaves td_jepa has no counterpart of (the actor's unused target)."""
    key = jax.tree_util.keystr(path)
    if key == ".task_covariance":
        return "_z_cov", False, False
    m = LEAF.fullmatch(key)
    if m is not None:
        side, kind, part, rest, leaf = m.groups()
        if side == "actor" and kind == "target_params":
            return None
        module, parallel = module_name(side, kind, part, rest)
        weight = "bias" if leaf == "bias" else "weight"
        return f"{module}.{weight}", parallel, leaf == "kernel"
    m = MOMENT.fullmatch(key)
    if m is None:
        return None
    side, moment, rest = m.groups()
    inner = LEAF.fullmatch(f".{side}_state.params{rest}")
    if inner is None:
        return None
    _, _, part, sub, leaf = inner.groups()
    module, parallel = module_name(side, "params", part, sub)
    weight = "bias" if leaf == "bias" else "weight"
    tail = {"mu": "exp_avg", "nu": "exp_avg_sq"}[moment]
    return f"opt.{module}.{weight}.{tail}", parallel, leaf == "kernel"


def group_leaves(train_state: Any, side: str, group: str) -> list[tuple[str, Any]]:
    """The Ajax names and arrays of one optimiser group's parameters, in the order its flat moments
    hold them (an encoder and its predictor each step on an Adam of their own)."""
    found = jax.tree_util.tree_leaves_with_path(train_state.params["params"][group])
    prefix = f".{side}_state.params['params']['{group}']"
    return [(prefix + jax.tree_util.keystr(path), leaf) for path, leaf in found]


def moment_name(ajax_name: str, moment: str) -> tuple[str, bool]:
    """td_jepa's optimiser entry of an Ajax parameter's moment, and whether it is transposed."""
    m = LEAF.fullmatch(ajax_name)
    assert m is not None, ajax_name
    side, _, part, rest, leaf = m.groups()
    module, parallel = module_name(side, "params", part, rest)
    weight = "bias" if leaf == "bias" else "weight"
    tail = {"mu": "exp_avg", "nu": "exp_avg_sq"}[moment]
    return f"opt.{module}.{weight}.{tail}", leaf == "kernel" and not parallel


def with_group_moments(state: Any, arrays: dict, dtype: Any, steps: int) -> Any:
    """``state`` with each encoder's and predictor's Adam moments and count from the records."""
    for side in ("critic", "task"):
        train_state = getattr(state, f"{side}_state")
        if train_state is None:
            continue
        inner = dict(train_state.opt_state.inner_states)
        for group, masked in inner.items():
            leaves = group_leaves(train_state, side, group)
            adam = masked.inner_state[0]
            flat = {}
            for moment in ("mu", "nu"):
                pieces = []
                for name, leaf in leaves:
                    entry, transpose = moment_name(name, moment)
                    value = np.asarray(arrays[f"in.{entry}"])
                    pieces.append(
                        (value.T if transpose else value).reshape(leaf.shape).ravel()
                    )
                flat[moment] = jnp.asarray(np.concatenate(pieces), dtype)
            fields = {"count": jnp.asarray(steps, adam.count.dtype), **flat}
            adam = (
                adam._replace(**fields)
                if hasattr(adam, "_replace")
                else adam.replace(**fields)
            )
            inner[group] = masked._replace(inner_state=(adam, *masked.inner_state[1:]))
        opt_state = train_state.opt_state._replace(inner_states=inner)
        state = state.replace(
            **{f"{side}_state": train_state.replace(opt_state=opt_state, step=steps)}
        )
    return state


def group_moments(state: Any) -> dict:
    """Each encoder's and predictor's Adam moments, by td_jepa's names."""
    out = {}
    for side in ("critic", "task"):
        train_state = getattr(state, f"{side}_state")
        if train_state is None:
            continue
        for group, masked in train_state.opt_state.inner_states.items():
            leaves = group_leaves(train_state, side, group)
            sizes = np.cumsum([np.size(leaf) for _, leaf in leaves])[:-1]
            for moment in ("mu", "nu"):
                vector = np.asarray(getattr(masked.inner_state[0], moment), np.float64)
                for (name, leaf), piece in zip(
                    leaves, np.split(vector, sizes), strict=True
                ):
                    entry, transpose = moment_name(name, moment)
                    value = piece.reshape(leaf.shape)
                    out[entry] = value.T if transpose else value
    return out


def to_ajax(template: Any, arrays: dict, dtype: Any) -> Any:
    steps = int(np.asarray(arrays["in.opt._actor.policy.0.weight.step"]).reshape(-1)[0])

    def put(path: Any, x: Any) -> Any:
        name = jax.tree_util.keystr(path)
        if name in (".actor_state.step",) or re.fullmatch(
            r"\.actor_state\.opt_state\[0\]\.count", name
        ):
            return jnp.asarray(steps, x.dtype)
        found = reference_name(path)
        if found is None:
            return jnp.asarray(x, dtype) if jnp.issubdtype(x.dtype, jnp.floating) else x
        entry, parallel, kernel = found
        value = np.asarray(arrays[f"in.{entry}"])
        if kernel and not parallel:
            value = value.T
        return jnp.asarray(value.reshape(x.shape), dtype)

    state = kit.map_with_path(put, template)
    return with_group_moments(state, arrays, dtype, steps)


def to_reference(state: Any) -> dict:
    out = group_moments(state)
    for path, x in kit.leaves_with_path(state):
        found = reference_name(path)
        if found is None:
            continue
        name, parallel, kernel = found
        value = np.asarray(x, np.float64)
        out[name] = value.T if kernel and not parallel else value
    return out


def environment() -> tuple[Any, Any]:
    """A gymnax task of the recorder's sizes: observations of 5, actions of 2."""

    def step(state: Any, action: Any, key: Any) -> tuple[Any, float, bool]:
        return state, 0.0, True

    return Spec(
        "td-jepa-conformance",
        step,
        obs=lambda s: jnp.zeros(5),
        obs_dim=5,
        box=(-1.0, 1.0, 2),
    ).make()


def run(
    records: pathlib.Path, precision: str, fault: str | None = None
) -> dict[str, dict]:
    """Ajax's state after one update from each record, in td_jepa's names, by record name."""
    dtype = np.float64 if precision == "f64" else np.float32
    given: dict = {}
    sample = tdjepa_module.sample_replay

    def injected(
        agent_state: Any, buffer: Any, key: Any, *args: Any, **kwargs: Any
    ) -> Any:
        b, carries = sample(agent_state, buffer, key, *args, **kwargs)
        if not given:
            return b, carries
        values = {
            "obs": given["observation"],
            "action": given["action"],
            "next_obs": given["next_observation"],
            "terminated": given["terminated"],
        }
        new = {
            f: jnp.asarray(v, getattr(b, f).dtype).reshape(getattr(b, f).shape)
            for f, v in values.items()
        }
        return b.replace(**new), carries

    out: dict = {}
    tdjepa_module.sample_replay = injected
    try:
        for path in sorted(records.glob("tdjepa_*.npz")):
            out[path.stem] = _record_update(path, dtype, fault, given)
    finally:
        tdjepa_module.sample_replay = sample
    return out


def _record_update(
    path: pathlib.Path, dtype: Any, fault: str | None, given: dict
) -> dict:
    arrays = dict(np.load(path))
    meta = json.loads(str(arrays["meta"]))
    options = settings(meta)
    options.update(FAULTS.get(fault or "", {}))
    env, env_params = environment()
    rows = 2 * meta["batch_size"]
    data = TransitionDataset(
        obs=np.zeros((rows, 5)),
        action=np.zeros((rows, 2)),
        reward=np.zeros(rows),
        terminated=np.ones(rows, bool),
        truncated=np.zeros(rows, bool),
        next_obs=np.zeros((rows, 5)),
    )
    agent = tdjepa_module.TDJEPA(env, env_params=env_params, **options)
    step = kit.capture_step(agent, 10, offline_data=data)
    given.clear()
    template = step.fresh(jax.random.PRNGKey(0))
    update = step.update
    assert update is not None
    batch = {k[len("batch.") :]: v for k, v in arrays.items() if k.startswith("batch.")}
    draws = {k[len("draw.") :]: v for k, v in arrays.items() if k.startswith("draw.")}

    def from_batch(state: Any) -> Any:
        given.clear()
        given.update(batch)
        return update(state, None)[0]

    # Each draw's key, by role, in program order (keys do not depend on the precision).
    with kit.recording() as rec:
        jax.block_until_ready(
            jax.jit(from_batch)(to_ajax(template, arrays, np.float32))
        )
        roles = kit.by_role(rec.log)
    values = {
        "sample_task_vectors": {
            "normal": [draws["task_normal"]],
            "permutation": [draws["goal_order"].astype(np.int32)],
            "uniform": [draws["goal_choice"]],
        },
        "bootstrap_actions": {"normal": [draws["next_noise"]]},
        "compute_actor_loss": {"normal": [draws["actor_noise"]]},
    }
    table = {}
    for role, found in roles.items():
        sampler, site = role[0], role[1].rpartition(":")[2]
        if site in values:
            given_values = values[site][sampler]
            assert len(given_values) == len(found), (role, len(found))
            table[role] = (
                np.stack([k for k, _ in found]),
                np.stack([np.asarray(v).reshape(role[2]) for v in given_values]),
            )
    assert len(table) == 5, sorted(table)
    with jax.enable_x64(dtype == np.float64), kit.replaying(table) as replay:
        new = jax.jit(from_batch)(to_ajax(template, arrays, dtype))
        result = to_reference(new)
    assert not replay.misses
    # In td_jepa's shapes: a parallel layer's biases and LayerNorm weights are [P, 1, D].
    return {k: v.reshape(arrays[f"in.{k}"].shape) for k, v in result.items()}

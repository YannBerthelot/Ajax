"""Ajax's side of the FB check against facebookresearch/controllable_agent (test_fb_original.py):
from controllable_agent's recorded state (benchmarks/reference/conformance_fb.py, run on flanders, its
records committed), one update and five in a row, the state after them written back in
controllable_agent's names.

The state maps one to one. torch's nn.Linear weights are Ajax's kernels transposed and its LayerNorm
weights Ajax's scales; a Sequential's indices are Ajax's layers_<i>. F's two heads (F1, F2) are Ajax's
stacked members, which share the two embeddings as theirs do. Each optimiser group (F, B, the actor)
keeps its Adam moments as one flat vector in Ajax, in its parameters' leaf order. Each update's recorded
batch is injected where Ajax samples its replay, and the reference's draws are taped by role, in
update order: the task vectors' normal, the goals' order and choice, the bootstrap's and the actor's
action noise. The updates run as one program; float64 runs under ``jax.enable_x64``.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax.core import FrozenDict

import ajax.agents.FB.FB as fb_module
from ajax.buffers.dataset import TransitionDataset
from tests.conformance import kit
from tests.conformance.td_jepa_original import LAYER_NORM, environment

FAULTS: dict[str, dict[str, Any]] = {"discount": {"gamma": 0.97}}
#: Ajax's branches of a two-embedding network, by controllable_agent's sub-module names.
FORWARD = {"action_embedding": "obs_action_net", "condition_embedding": "obs_z_net"}
ACTOR = {"action_embedding": "obs_net", "condition_embedding": "obs_z_net"}


def settings(meta: dict) -> dict[str, Any]:
    """The Ajax agent of the record's settings (the recorder's narrow networks)."""
    width, features = str(meta["hidden_dim"]), str(meta["feature_dim"])
    backward = (width, LAYER_NORM, "tanh", str(meta["backward_hidden_dim"]), "relu")
    return {
        "backward_architecture": (*backward, str(meta["z_dim"]), "sphere"),
        "embedding_architecture": (width, LAYER_NORM, "tanh", features, "relu"),
        "forward_architecture": (width, "relu"),
        "actor_architecture": (width, "relu"),
        "forward_learning_rate": meta["lr"],
        "backward_learning_rate": meta["lr"],
        "actor_learning_rate": meta["lr"],
        "tau": meta["fb_target_tau"],
        "orthonormality": meta["ortho_coef"],
        "goal_ratio": meta["mix_ratio"],
        "gamma": meta["discount"],
        "action_noise": float(meta["stddev_schedule"]),
        "action_noise_clip": meta["stddev_clip"],
        "batch_size": meta["batch_size"],
    }


def reference_names(keys: tuple[str, ...], target: bool) -> list[str]:
    """controllable_agent's names of an Ajax parameter (``keys`` under ``params['params']``), one
    per member for F's stacked heads."""
    group, branch, leaf = keys[0], keys[1], keys[-1]
    weight = "bias" if leaf == "bias" else "weight"
    layers = [k for k in keys if k.startswith("layers_")]
    layer = layers[0].removeprefix("layers_") if layers else ""
    if group == "backward_map":
        net = "backward_target_net" if target else "backward_net"
        return [f"{net}.B.{layer}.{weight}"]
    if group == "forward_map":
        net = "forward_target_net" if target else "forward_net"
        if branch == "head":
            return [f"{net}.F{member}.{layer}.{weight}" for member in (1, 2)]
        return [f"{net}.{FORWARD[branch]}.{layer}.{weight}"]
    if branch in ("trunk", "head"):
        return [f"actor.policy.{0 if branch == 'trunk' else 2}.{weight}"]
    return [f"actor.{ACTOR[branch]}.{layer}.{weight}"]


def leaves(params: Any) -> list[tuple[tuple[str, ...], Any]]:
    """An Ajax parameter tree's leaves with their keys, in leaf order."""
    found = jax.tree_util.tree_leaves_with_path(params)
    return [(tuple(str(p.key) for p in path), leaf) for path, leaf in found]


def to_ajax_value(arrays: dict, names: list[str], key: str, shape: Any) -> np.ndarray:
    values = [np.asarray(arrays[name]) for name in names]
    if key == "kernel":
        values = [v.T for v in values]
    value = values[0] if len(values) == 1 else np.stack(values)
    return value.reshape(shape)


def with_params(
    params: Any, arrays: dict, prefix: str, target: bool, dtype: Any
) -> Any:
    def put(path: Any, x: Any) -> Any:
        keys = tuple(str(p.key) for p in path)
        names = [prefix + n for n in reference_names(keys, target)]
        return jnp.asarray(to_ajax_value(arrays, names, keys[-1], x.shape), dtype)

    return jax.tree_util.tree_map_with_path(put, params)


def flat_moments(params: Any, arrays: dict, dtype: Any) -> dict:
    """An optimiser group's Adam moments from the records, flat in its parameters' leaf order."""
    out = {}
    for moment, tail in (("mu", "exp_avg"), ("nu", "exp_avg_sq")):
        pieces = []
        for keys, leaf in leaves(params):
            names = [f"in.opt.{n}.{tail}" for n in reference_names(keys, False)]
            pieces.append(to_ajax_value(arrays, names, keys[-1], leaf.shape).ravel())
        out[moment] = jnp.asarray(np.concatenate(pieces), dtype)
    return out


def with_adam(adam: Any, moments: dict, steps: int) -> Any:
    return adam._replace(count=jnp.asarray(steps, adam.count.dtype), **moments)


def to_ajax(template: Any, arrays: dict, dtype: Any) -> Any:
    steps = int(np.asarray(arrays["in.opt.actor.policy.0.weight.step"]).reshape(-1)[0])
    critic, actor = template.critic_state, template.actor_state
    inner = dict(critic.opt_state.inner_states)
    for group, masked in inner.items():
        group_params = critic.params["params"][group]
        adam = with_adam(
            masked.inner_state[0],
            flat_moments({group: group_params}, arrays, dtype),
            steps,
        )
        inner[group] = masked._replace(inner_state=(adam, *masked.inner_state[1:]))
    critic = critic.replace(
        params=FrozenDict(
            {
                "params": with_params(
                    critic.params["params"], arrays, "in.", False, dtype
                )
            }
        ),
        target_params=FrozenDict(
            {"params": with_params(critic.params["params"], arrays, "in.", True, dtype)}
        ),
        opt_state=critic.opt_state._replace(inner_states=inner),
        step=steps,
    )
    adam = with_adam(
        actor.opt_state[0], flat_moments(actor.params["params"], arrays, dtype), steps
    )
    actor = actor.replace(
        params=FrozenDict(
            {"params": with_params(actor.params["params"], arrays, "in.", False, dtype)}
        ),
        opt_state=(adam, *actor.opt_state[1:]),
        step=steps,
    )
    return template.replace(critic_state=critic, actor_state=actor)


def to_reference(state: Any) -> dict:
    """The state's parameters, targets and Adam moments, by controllable_agent's names."""
    out: dict = {}

    def write(params: Any, target: bool, prefix: str = "", tail: str = "") -> None:
        for keys, leaf in leaves(params):
            value = np.asarray(leaf, np.float64)
            names = reference_names(keys, target)
            members = [value] if len(names) == 1 else list(value)
            for name, member in zip(names, members, strict=True):
                out[f"{prefix}{name}{tail}"] = (
                    member.T if keys[-1] == "kernel" else member
                )

    def write_flat(params: Any, adam: Any) -> None:
        sizes = np.cumsum([np.size(leaf) for _, leaf in leaves(params)])[:-1]
        for moment, tail in (("mu", ".exp_avg"), ("nu", ".exp_avg_sq")):
            pieces = np.split(np.asarray(getattr(adam, moment), np.float64), sizes)
            shaped = [
                piece.reshape(leaf.shape)
                for piece, (_, leaf) in zip(pieces, leaves(params), strict=True)
            ]
            write(
                jax.tree.unflatten(jax.tree.structure(params), shaped),
                False,
                "opt.",
                tail,
            )

    critic, actor = state.critic_state, state.actor_state
    write(critic.params["params"], False)
    write(critic.target_params["params"], True)
    write(actor.params["params"], False)
    for group, masked in critic.opt_state.inner_states.items():
        write_flat({group: critic.params["params"][group]}, masked.inner_state[0])
    write_flat(actor.params["params"], actor.opt_state[0])
    return out


def run(
    records: pathlib.Path, precision: str, fault: str | None = None
) -> dict[str, dict]:
    """Ajax's state after one update from each record, in controllable_agent's names, by record
    name."""
    dtype = np.float64 if precision == "f64" else np.float32
    given: dict = {}
    sample = fb_module.sample_replay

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
    fb_module.sample_replay = injected
    try:
        for path in sorted(records.glob("fb_*.npz")):
            out[path.stem] = _record_update(path, dtype, fault, given)
    finally:
        fb_module.sample_replay = sample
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
    agent = fb_module.FB(env, env_params=env_params, **options)
    step = kit.capture_step(agent, 10, offline_data=data)
    given.clear()
    template = step.fresh(jax.random.PRNGKey(0))
    update = step.update
    assert update is not None
    updates = meta["updates"]
    batches = [
        {
            k.split(".", 2)[2]: v
            for k, v in arrays.items()
            if k.startswith(f"batch.{t}.")
        }
        for t in range(updates)
    ]

    def draws(name: str) -> list:
        return [arrays[f"draw.{t}.{name}"] for t in range(updates)]

    def from_batch(state: Any) -> Any:
        for batch in batches:  # one program, each update's sample reading its own batch
            given.clear()
            given.update(batch)
            state = update(state, None)[0]
        return state

    # Each draw's key, by role, in program order (keys do not depend on the precision).
    with kit.recording() as rec:
        jax.block_until_ready(
            jax.jit(from_batch)(to_ajax(template, arrays, np.float32))
        )
        roles = kit.by_role(rec.log)
    values = {
        "sample_task_vectors": {
            "normal": draws("task_normal"),
            "permutation": [d.astype(np.int32) for d in draws("goal_order")],
            "uniform": draws("goal_choice"),
        },
        "bootstrap_actions": {"normal": draws("next_noise")},
        "compute_actor_loss": {"normal": draws("actor_noise")},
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
    return {k: v.reshape(arrays[f"in.{k}"].shape) for k, v in result.items()}

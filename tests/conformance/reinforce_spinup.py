"""Ajax's side of the REINFORCE check against Spinning Up's VPG (test_reinforce_spinup.py): one update
from each of vpg's recorded epochs (benchmarks/reference/conformance_reinforce.py), written back in
vpg's names.

The state maps one to one, kernels transposed: vpg's policy MLP (logits_net or mu_net: two tanh
layers and a head) onto Ajax's actor trunk and head, its log_std onto the state-independent log-std,
its value MLP onto the one-critic ensemble, its two torch Adams onto Ajax's two (per coordinate,
one count each). ``REINFORCE.update`` runs on the recorded rollout as one env of STEPS steps: a
termination is a termination, a time limit a truncation, next_obs each step's own next observation
(the episode's last one at its end), the Gaussian's sample read in the env's units (action_units
"env"), as vpg reads it. Each task's update compiles once per mode.
"""

from __future__ import annotations

import functools
import re
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

import ajax
from ajax.state import Transition
from tests.conformance import kit

STEPS = 500
#: vpg()'s defaults (vpg.py:79-81), in Ajax's names; an epoch is one env's rollout.
SETTINGS: dict[str, Any] = {
    "n_envs": 1,
    "n_steps": STEPS,
    "actor_learning_rate": 3e-4,
    "critic_learning_rate": 1e-3,
    "gamma": 0.99,
    "gae_lambda": 0.97,
    "value_steps": 80,
}
#: The tasks with a Gaussian policy, whose sample vpg reads in the env's units.
CONTINUOUS = ("Pendulum-v1",)
FAULTS: dict[str, dict[str, Any]] = {"gae_lambda": {"gae_lambda": 0.96}}
LAYERS = {"layers_0": "0", "layers_2": "2"}
LEAF = re.compile(
    r"\.(actor|critic)_state\.(params|opt_state\[0\]\.(mu|nu))\['params'\]"
    r"(?:\['ensemble'\])?(.*)"
)


def vpg_name(path: Any, discrete: bool) -> tuple[str, bool] | None:
    """An Ajax leaf's name in vpg's records and whether it is a kernel; None for leaves vpg has no
    counterpart of. The counts (each Adam's and each train state's step) are one name per side."""
    key = jax.tree_util.keystr(path)
    m = re.fullmatch(r"\.(actor|critic)_state\.(step|opt_state\[0\]\.count)", key)
    if m is not None:
        net = "pi.logits_net" if discrete else "pi.mu_net"
        return (
            f"opt.{net}.0.bias.step" if m[1] == "actor" else "opt.v.v_net.0.bias.step"
        ), False
    m = LEAF.fullmatch(key)
    if m is None:
        return None
    side, _, moment, rest = m.groups()
    keys = re.findall(r"\['([^']+)'\]", rest)
    net = (
        ("pi.logits_net" if discrete else "pi.mu_net") if side == "actor" else "v.v_net"
    )
    tail = {None: "", "mu": ".exp_avg", "nu": ".exp_avg_sq"}[moment]
    prefix = "opt." if moment else ""
    if keys == ["log_std_param"]:
        return f"{prefix}pi.log_std{tail}", False
    layer = "4" if keys[0] in ("mean", "model") else LAYERS[keys[-2]]  # the head
    return (
        f"{prefix}{net}.{layer}.{'weight' if keys[-1] == 'kernel' else 'bias'}{tail}",
        (keys[-1] == "kernel"),
    )


def to_ajax(template: Any, arrays: dict, discrete: bool, dtype: Any) -> Any:
    def put(path: Any, x: Any) -> Any:
        found = vpg_name(path, discrete)
        if found is None:
            return jnp.asarray(x, dtype) if jnp.issubdtype(x.dtype, jnp.floating) else x
        name, kernel = found
        value = np.asarray(arrays[f"in.{name}"], np.float64)
        if name.endswith(".step"):
            return jnp.asarray(int(value.reshape(-1)[0]), x.dtype)
        value = value.T if kernel else value
        return jnp.asarray(value.reshape(x.shape), dtype)

    return kit.map_with_path(put, template)


def to_vpg(state: Any, discrete: bool) -> dict:
    out = {}
    for path, x in kit.leaves_with_path(state):
        found = vpg_name(path, discrete)
        if found is None:
            continue
        name, kernel = found
        value = np.asarray(x, np.float64)
        if kernel:
            value = value.reshape(value.shape[-2:]).T
        elif name.endswith(".step"):
            value = value.reshape(())
        else:
            value = value.reshape(-1)
        out[name] = value
    return out


def rollout(arrays: dict, discrete: bool, dtype: Any) -> Transition:
    """vpg's epoch as Ajax's (STEPS, 1) rollout."""
    r = {
        k.removeprefix("rollout."): v
        for k, v in arrays.items()
        if k.startswith("rollout.")
    }
    cast = lambda x: jnp.asarray(np.asarray(x, np.float64), dtype)[:, None]  # noqa: E731
    action = (
        jnp.asarray(r["action"], jnp.int32)[:, None] if discrete else cast(r["action"])
    )
    return Transition(
        obs=cast(r["obs"]),
        action=action,
        reward=cast(r["reward"])[..., None],
        terminated=cast(r["terminated"])[..., None],
        truncated=cast(r["truncated"])[..., None],
        next_obs=cast(r["next_obs"]),
        raw_obs=cast(r["obs"]),
        log_prob=cast(r["log_prob"]),
        raw_action=None if discrete else cast(r["action"]),
    )


def one_update(agent: Any, context: Any, state: Any, roll: Transition) -> Any:
    return agent.update(state, roll, state, context)[0]


def run(records: Any, precision: str, fault: str | None = None) -> dict[str, dict]:
    """Ajax's state after one update from each record, in vpg's names, by record name."""
    dtype = np.float64 if precision == "f64" else np.float32
    envs = sorted({p.name.rsplit("_", 1)[0] for p in records.glob("*.npz")})
    out: dict = {}
    for env_id in envs:
        settings = dict(SETTINGS)
        settings.update(FAULTS.get(fault or "", {}))
        if env_id in CONTINUOUS:
            settings["action_units"] = "env"
        agent = ajax.REINFORCE(env_id, **settings)
        template = kit.capture_step(agent, 2 * STEPS).fresh(jax.random.PRNGKey(0))
        _, context = agent.make_context(2 * STEPS)
        discrete = env_id not in CONTINUOUS

        with jax.enable_x64(dtype == np.float64):
            compiled = jax.jit(functools.partial(one_update, agent, context))
            for path in sorted(records.glob(f"{env_id}_*.npz")):
                a = dict(np.load(path))
                new = compiled(
                    to_ajax(template, a, discrete, dtype), rollout(a, discrete, dtype)
                )
                out[path.stem] = to_vpg(new, discrete)
    return out

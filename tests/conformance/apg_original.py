"""Ajax's side of the APG check against buswayne/in-context-controller (test_apg_original.py): one update
from each recorded state (benchmarks/reference/conformance_apg.py), written back in the reference's names.

The task is the reference's closed loop, rebuilt for this test only. Plant: the record's linear system
stepped as GPTClosedLoop steps it, forced_response over the previous and the new control
(transformer_onestep_CL.py:53), so the state it carries has taken both and the output is the one after
the previous control (a reference bug, copied so that the records match; Ajax's own tasks are not
changed). Reference and model: the record's r, and its reference model M started at zero state, as
forced_response starts it (Ajax's LinearReferenceModel starts at the plant's output instead). Ajax's
ModelReferenceWrapper then gives the controller [r_t - y_t, u_{t-1}], GPTClosedLoop's (E, U) token.

The controller maps one to one, kernels transposed: wte onto the memory's embed, each block's ln_1,
c_attn (q, k and v stacked by rows), c_proj, ln_2, c_fc and c_proj onto ln_attn, q/k/v, attn_out,
ln_mlp, mlp_up and mlp_down, ln_f onto ln_f, lm_head onto out, the three PID coefficients onto kp, ki
and kd (contextual_controller drops the derivative term at the first step, as the reference); AdamW's moments and steps onto Ajax's (one Adam state and one schedule count). wpe and Ajax's
relative-distance biases have no counterpart: both start at zero (the recorder zeroes wpe) and are not
compared. APG runs as contextual_controller at the recorder's sizes, unsquashed (squash=False), its
schedule spanning the reference's 1,000,000 updates.
"""

from __future__ import annotations

import re
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from gymnax.environments import environment, spaces

import ajax
from ajax.environments.model_reference import (
    LinearReferenceModel,
    ModelReferenceWrapper,
)
from tests.conformance import kit

T, LAYERS, HEADS, WIDTH, MAX_ITERS = 50, 2, 2, 16, 1_000_000
FAULTS: dict[str, dict[str, Any]] = {"return": {"objective": "return"}}
GPT = "gpt_model.transformer"
PID = {"kp": "proportional", "ki": "integral", "kd": "derivative"}
LEAF = re.compile(r"\.actor_state\.(params|opt_state\[0\]\.(mu|nu))\['params'\](.*)")
COUNT = re.compile(r"\.actor_state\.(step|opt_state\[\d\]\.count)")


@struct.dataclass
class PlantParams(environment.EnvParams):
    A: Any = None
    B: Any = None
    C: Any = None
    D: Any = None
    max_steps_in_episode: int = 10 * T


@struct.dataclass
class PlantState(environment.EnvState):
    x: jax.Array
    previous: jax.Array
    time: int


class ReferencePlant(environment.Environment):
    """GPTClosedLoop's plant step: y = C (A x + B u_prev) + D u, x <- A (A x + B u_prev) + B u."""

    supports_transition_gradients = transition_gradients_enabled = True

    def __init__(self, params: PlantParams):
        super().__init__()
        self.params = params

    @property
    def default_params(self) -> PlantParams:
        return self.params

    def with_transition_gradients(self) -> ReferencePlant:
        return self

    def step_env(self, key: Any, state: PlantState, action: Any, params: PlantParams):
        u = jnp.reshape(action, (1,))
        x1 = params.A @ state.x + params.B @ state.previous
        y = params.C @ x1 + params.D @ u
        state = PlantState(
            x=params.A @ x1 + params.B @ u, previous=u, time=state.time + 1
        )
        return y, state, jnp.zeros(()), jnp.asarray(False), {}

    def reset_env(self, key: Any, params: PlantParams):
        zeros = jnp.zeros_like(params.B[:, 0])
        return jnp.zeros(1, zeros.dtype), PlantState(
            x=zeros, previous=zeros[:1], time=0
        )

    def observation_space(self, params: Any) -> spaces.Box:
        return spaces.Box(-jnp.inf, jnp.inf, (1,), jnp.float32)

    def action_space(self, params: Any) -> spaces.Box:
        return spaces.Box(-1.0, 1.0, (1,), jnp.float32)


class RecordedReference:
    """The record's r, whatever the key: StepReference's interface."""

    n_outputs = 1

    def __init__(self, r: Any):
        self.r, self.horizon = r, len(r)

    def sample(self, key: Any) -> jax.Array:
        return jnp.asarray(self.r)


class ZeroStartModel(LinearReferenceModel):
    """M started at zero state, as forced_response starts the desired response."""

    def init_state(self, y0: jax.Array, r0: jax.Array) -> jax.Array:
        return jnp.zeros(self.A.shape[0], r0.dtype)


def reference_name(path: Any) -> tuple[str, slice | None, bool] | None:
    """An Ajax leaf's reference name, the rows of it the leaf is (q, k, v of c_attn), and whether it
    is a kernel; None for leaves the reference has no counterpart of."""
    key = jax.tree_util.keystr(path)
    if COUNT.fullmatch(key):
        return "opt.gpt_model.lm_head.bias.step", None, False
    m = LEAF.fullmatch(key)
    if m is None:
        return None
    _, moment, rest = m.groups()
    keys = re.findall(r"\['([^']+)'\]", rest)
    prefix = {None: "", "mu": "opt.", "nu": "opt."}[moment]
    tail = {None: "", "mu": ".exp_avg", "nu": ".exp_avg_sq"}[moment]
    rows, kernel = None, keys[-1] == "kernel"
    if keys[0] == "pid_head":
        name = f"gpt_model.{PID[keys[1]]}_coefficient"
    elif keys[0] == "out":
        name = f"gpt_model.lm_head.{'weight' if kernel else 'bias'}"
    else:
        layer = keys[2]
        if layer.startswith("rel_bias"):
            return None
        kind, _, index = layer.rpartition("_")
        block = f"{GPT}.h.{index}"
        names = {
            "embed": f"{GPT}.wte",
            "ln_f": f"{GPT}.ln_f",
            "ln_attn": f"{block}.ln_1",
            "ln_mlp": f"{block}.ln_2",
            "attn_out": f"{block}.attn.c_proj",
            "mlp_up": f"{block}.mlp.c_fc",
            "mlp_down": f"{block}.mlp.c_proj",
        }
        if kind in ("q", "k", "v"):
            names[kind] = f"{block}.attn.c_attn"
            j = "qkv".index(kind)
            rows = slice(j * WIDTH, (j + 1) * WIDTH)
        name = names.get(kind) or names[layer]
        name = f"{name}.{'bias' if keys[-1] == 'bias' else 'weight'}"
    return f"{prefix}{name}{tail}", rows, kernel


def to_ajax(template: Any, arrays: dict, dtype: Any) -> Any:
    def put(path: Any, x: Any) -> Any:
        found = reference_name(path)
        if found is None:
            return jnp.asarray(x, dtype) if jnp.issubdtype(x.dtype, jnp.floating) else x
        name, rows, kernel = found
        value = np.asarray(arrays[f"in.{name}"], np.float64)
        if name.endswith(".step"):
            return jnp.asarray(int(value), x.dtype)
        value = value[rows] if rows is not None else value
        return jnp.asarray((value.T if kernel else value).reshape(x.shape), dtype)

    return kit.map_with_path(put, template)


def to_reference(state: Any) -> dict:
    """The state in the reference's names: q, k and v stacked back into c_attn; the counts (the
    train state's step, the Adam's and the schedule's) are one step, compared once."""
    out: dict = {}
    stacked: dict = {}
    for path, x in kit.leaves_with_path(state):
        found = reference_name(path)
        if found is None:
            continue
        name, rows, kernel = found
        value = np.asarray(x, np.float64)
        value = value.T if kernel else value.reshape(np.shape(value) or ())
        if rows is None:
            out.setdefault(name, value)
        else:
            stacked.setdefault(name, {})[rows.start] = value
    out |= {n: np.concatenate([p[k] for k in sorted(p)]) for n, p in stacked.items()}
    return out


def task(arrays: dict, dtype: Any) -> tuple[ModelReferenceWrapper, PlantParams]:
    cast = lambda k: jnp.asarray(arrays[k], dtype)  # noqa: E731
    params = PlantParams(
        A=cast("batch.A"), B=cast("batch.B"), C=cast("batch.C"), D=cast("batch.D")
    )
    model = ZeroStartModel(*(cast(f"model.{m}") for m in "ABCD"))
    return ModelReferenceWrapper(
        ReferencePlant(params),
        RecordedReference(cast("batch.r")),  # type: ignore[arg-type]  # StepReference duck type
        model,
    ), params


def run(records: Any, precision: str, fault: str | None = None) -> dict[str, dict]:
    """Ajax's state after one update from each record, in the reference's names, by record name.
    The fresh state is built in float32 (the PID head's and the memory's carries start float32) and
    cast; the float64 update runs under ``jax.enable_x64`` (the wrapper still hands the controller a
    float32 observation)."""
    dtype = np.float64 if precision == "f64" else np.float32
    out = {}
    for path in sorted(records.glob("apg_*.npz")):
        a = dict(np.load(path))
        env, params = task(a, np.float32)
        agent = ajax.APG.contextual_controller(
            env,
            n_envs=1,
            horizon=T,
            n_layers=LAYERS,
            n_heads=HEADS,
            d_model=WIDTH,
            context=T,
            squash=False,
            env_params=params,
            **FAULTS.get(fault or "", {}),
        )
        template = kit.capture_step(agent, MAX_ITERS * T).fresh(jax.random.PRNGKey(0))
        with jax.enable_x64(dtype == np.float64):
            env, params = task(a, dtype)
            agent = ajax.APG.contextual_controller(
                env,
                n_envs=1,
                horizon=T,
                n_layers=LAYERS,
                n_heads=HEADS,
                d_model=WIDTH,
                context=T,
                squash=False,
                env_params=params,
                **FAULTS.get(fault or "", {}),
            )
            _, context = agent.make_context(MAX_ITERS * T)
            update = jax.jit(lambda s: agent.iterate(s, context)[0])  # noqa: B023
            out[path.stem] = to_reference(update(to_ajax(template, a, dtype)))
    return out

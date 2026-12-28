"""Value chains: tiny MDPs whose values and actions an agent's own estimator
must reach exactly (P0a three actions, Q11 transition-gradient chain, Q9
alias chain, the package's known answers, P1 normalisation chain, P8 soft
chain, Q6 entropy bonus). Each judged case trains 8 seeds in one program and
reads them against right and named wrong answers (``verdict``); the last
test of the module judges every case.
"""

from __future__ import annotations

import functools
import math
import re
from typing import Any, Callable

import distrax
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from probing_environments import gymnax_envs as pe
from probing_environments.gymnax_envs import continuous_actions as continuous

from ajax.agents.PQN.PQN import compute_q_lambda_targets
from ajax.agents.returns import compute_gae
from ajax.environments.differentiable import with_transition_gradients
from ajax.environments.interaction import reward_statistics
from ajax.environments.obs_norm import apply_obs_norm
from ajax.environments.utils import action_centre_and_half_range
from ajax.networks.distributions import Squash
from ajax.networks.networks import predict_value

from . import agents, envs, oracles, runs
from . import readouts as R
from .verdict import CEILING, STAGE_1, Case, Query, check, params

CASES: dict[str, Case] = {}
ANSWER_DIGEST = "8a63d032d1d6"  # verdict.digest(CASES): every answer, pinned


# --- P0a: max bootstrap and action indexing ---------------------------------
# s0 (obs 0) -> s1 (obs 1) -> end; action a at s1 pays (0, 0.5, 1)[a]; gamma
# 0.8, so Q(s0) = 0.8 max_a Q(s1, a). PQN runs at q_lambda 0: at its default
# 0.65 the mean-bootstrap answer sits 0.14 away and no budget qualifies. Its
# 16-step rollouts of 2-step episodes put one s0 row in 8 at step T - 2,
# which reads step T - 1's terminal bootstrap, 0 (purejaxql's off-by-one).

R3, G3 = (0.0, 0.5, 1.0), 0.8


def _three(st: envs.State, a: jax.Array, key: Any) -> tuple:
    paid = jnp.asarray(R3, jnp.float32)[a]
    return st.replace(s=st.s + 1), jnp.where(st.s == 1, paid, 0.0), st.s >= 1


THREE = envs.Spec("three_actions", _three, obs_box=(0.0, 2.0), actions=3)
PERMUTED = {
    "gathered one index up": (1.0, 0.0, 0.5),
    "gathered one index down": (0.5, 1.0, 0.0),
    "actions reversed": (1.0, 0.5, 0.0),
}
Q_S1 = tuple(
    Query(
        f"Q(s1, a={a})", R3[a], {k: v[a] for k, v in PERMUTED.items() if v[a] != R3[a]}
    )
    for a in range(3)
)
Q_S0_WRONG = {"mean bootstrap (D01)": G3 * 0.5, "no discount": 1.0}
PJ0 = 1 - 2 / 16  # PQN's s0 rows away from step T - 2
PJ0_WRONG = {k: v * PJ0 for k, v in Q_S0_WRONG.items()}
GREEDY = Query("greedy action at s1", 2.0, {"readout one up": 0.0, "one down": 1.0})


def _three_q(n: R.Nets) -> dict:
    q0, q1 = R.q_values(n, 0.0), R.q_values(n, 1.0)
    out = {f"Q(s{s}, a={a})": q[a] for s, q in ((0, q0), (1, q1)) for a in range(3)}
    greedy = R.pi(n, 1.0).mode().reshape(()).astype(jnp.float32)
    return out | {"max_a Q(s0, a)": q0.max(), GREEDY.name: greedy}


def _three_ppo(n: R.Nets) -> dict:
    p2 = R.pi(n, 1.0).probs.reshape(-1)[2]
    return {"P(a=2 | s1)": p2, "V(s1)": R.critic(n, 1.0), "V(s0)": R.critic(n, 0.0)}


def _three_run(agent: str, **kw: Any) -> Callable:
    def build() -> Any:
        return agents.make(agent, *THREE.make(), gamma=G3, **kw)

    read = _three_ppo if agent == "PPO" else _three_q
    return runs.readings(build, lambda run: R.per_seed(read, R.nets(run.state)))


CASES["p0a-DQN"] = Case(
    "p0a-DQN",
    (*Q_S1, *(Query(f"Q(s0, a={a})", G3, Q_S0_WRONG) for a in range(3)), GREEDY),
    _three_run("DQN"),
    625,
    (0.021, 0.038, 0.074, 0.063, 0.061, 0.054, 0.02),
    note="with its reference optimiser (centered RMSProp) 625 qualifies, cert 31/32",
)
CASES["p0a-PQN"] = Case(
    "p0a-PQN",
    (*Q_S1, Query("max_a Q(s0, a)", G3 * PJ0, PJ0_WRONG), GREEDY),
    # PQN's own rate, not the preset's 1e-3: with RAdam no budget from 2500
    # to 40,000 qualified at 1e-3, the greedy Q(s0) jittering about 0.08 off.
    # 16 envs: with 8 the share of s0 rows at step T - 2 per update spread
    # the greedy Q(s0) 0.047 at any budget.
    _three_run("PQN", q_lambda=0.0, learning_rate=2.5e-4, n_envs=16),
    80_000,
    (0.022, 0.085, 0.02, 0.067, 0.02),
    note="cert 32/32; reads the greedy Q(s0): the others drift, rarely explored",
)
CASES["p0a-PPO"] = Case(
    "p0a-PPO",
    (
        Query("P(a=2 | s1)", 1.0, {"uniform policy": 1 / 3, "settled elsewhere": 0.0}),
        Query("V(s1)", 1.0, {"uniform policy": 0.5}),
        Query("V(s0)", G3, {"uniform policy": G3 * 0.5, "no discount": 1.0}),
    ),
    _three_run("PPO"),
    5000,
    (0.02, 0.036, 0.02),
    note="at its reference init 5000 qualifies; cert 32/32 (it read V(s1) 0.672)",
)


# The shipped DQN (CleanRL's dqn.py: an update every 10 steps after 10,000,
# on a replay of 10,000) on the same chain, at its gamma 0.99.
G_SHIPPED = 0.99


def _three_shipped(agent: str) -> Callable:
    build = functools.partial(agents.make, agent, *THREE.make(), preset=None)
    return runs.readings(build, lambda run: R.per_seed(_three_q, R.nets(run.state)))


_DROPPED = {"mean bootstrap (D01)": G_SHIPPED * 0.5, "untrained": 0.0}
CASES["p0a-DQN-defaults"] = Case(
    "p0a-DQN-defaults",
    (*Q_S1, *(Query(f"Q(s0, a={a})", G_SHIPPED, _DROPPED) for a in range(3)), GREEDY),
    _three_shipped("DQN"),
    15_000,
    (0.02, 0.02, 0.027, 0.021, 0.023, 0.027, 0.02),
    note="ladder 15000-40000 on 1000-1031, 15000-20000 on 2000-2031: 15000, its"
    " first rung, 500 updates",
)
# The shipped PQN (purejaxql's MinAtar config: 128 envs of 32 steps, lambda
# 0.65, the rate decayed to 0 over the run). Its Q(lambda) target at s0 is
# gamma ((1 - lambda) max_a Q(s1, a) + lambda r1), r1 its epsilon-greedy step's
# reward at s1, 0.975 on average once epsilon is 0.05; one s0 row in 16 sits
# at step T - 2 and loses the max term.
L_SHIPPED, R1_GREEDY = 0.65, 1 - 0.05 * 0.5


def pqn_shipped(v1: float) -> float:
    """PQN's Q(s0) when it bootstraps s1 on ``v1``."""
    trace = L_SHIPPED * R1_GREEDY
    return G_SHIPPED * (15 / 16 * ((1 - L_SHIPPED) * v1 + trace) + 1 / 16 * trace)


CASES["p0a-PQN-defaults"] = Case(
    "p0a-PQN-defaults",
    (
        *Q_S1,
        Query(
            "max_a Q(s0, a)",
            pqn_shipped(1.0),
            {"mean bootstrap (D01)": pqn_shipped(0.5), "untrained": 0.0},
        ),
        GREEDY,
    ),
    _three_shipped("PQN"),
    163_840,
    (0.02, 0.02, 0.02, 0.025, 0.02),
    note="ladder 81920-655360 on 1000-1031, 163840-327680 on 2000-2031: 163840,"
    " 40 updates (81920: Q(s0) worst error 0.042)",
)


def test_p0a_targets_are_the_max_bootstrap_fixed_point() -> None:
    """src's compute_q_lambda_targets gives Q(s0) = 0.8 with the max
    bootstrap and 0.4 with the mean at lambda 0 (0.787 and 0.647 at 0.65,
    where the decayed epsilon-greedy reward at s1, 0.975, weighs in); a
    terminal step's target is its reward whatever follows. A third row
    keeps s0 off step T - 2, which reads step T - 1's bootstrap."""
    for lam, right, wrong in ((0, 0.8, 0.4), (0.65, 0.787, 0.647)):
        for boot, want in ((1.0, right), (0.5, wrong)):
            rows = ([0.0, 0.975, 0], [boot, 123.0, 7], [0, 1, 0], [0, 0, 0])
            args = [jnp.array(x, jnp.float32).reshape(3, 1, 1) for x in rows]
            t = compute_q_lambda_targets(*args, G3, lam).reshape(-1)
            np.testing.assert_allclose(t[:2], [want, 0.975], atol=1e-6)


# --- Q11: APG through a differentiable transition ---------------------------
# x0 = +-1 drawn at reset (or pinned by ``start``); r0 = -3 a0^2, x1 = x0 + a0;
# r1 = -(x1 - 2)^2, terminal. The optimum a0* = (2 - x0) / 4 is reachable only
# through the transition. APG reads its action through apply_fn, as before.


def _grad_chain(st: envs.State, a: jax.Array, key: Any) -> tuple:
    a, first = a.reshape(()), st.s == 0
    reward = jnp.where(first, -3.0 * a**2, -((st.c - 2.0) ** 2))
    return st.replace(s=st.s + 1, c=jnp.where(first, st.c + a, st.c)), reward, st.s >= 1


def _grad_start(key: jax.Array, p: envs.Params) -> tuple:
    sign = jnp.where(jax.random.bernoulli(key), 1.0, -1.0)
    return 0, jnp.where(p.start == 0.0, sign, p.start)


def _grad_obs(st: envs.State) -> jax.Array:
    return st.c.reshape(1)


_GRAD: dict = {"obs_box": (-3.0, 3.0), "gradients": True}
GRAD_CHAIN = envs.Spec("grad_chain", _grad_chain, _grad_obs, _grad_start, **_GRAD)


def _ret(x0: float, a0: float) -> float:
    return -3.0 * a0**2 - (x0 + a0 - 2.0) ** 2


def _grad_queries(x0: float) -> tuple[Query, Query]:
    actions = {
        "gradient cut / horizon - 1 / done reward masked": 0.0,
        "horizon + 1": (2.0 - x0) / 7.0,
        "observation ignored": 0.5,
        "objective sign flipped (lower bound)": -1.0,
        "objective sign flipped (upper bound)": 1.0,
    }
    best, sign = (2.0 - x0) / 4.0, f"{x0:+.0f}"
    returns = {k: _ret(x0, a) for k, a in actions.items()}
    returns["evaluation drops the last reward"] = -3.0 * best**2
    returns["done reward masked in the shared rollout (a0 = 0)"] = 0.0
    j = Query(f"J({sign})", _ret(x0, best), returns)
    return Query(f"a({sign})", best, actions), j


def _apg_read(run: runs.Run) -> dict:
    def per_start(state: Any, x0: float) -> tuple[jax.Array, jax.Array]:
        a = R.action(R.nets(state), x0, clip=False)
        args = run.agent.env_args
        args = args.replace(env_params=args.env_params.replace(start=x0))
        context = run.agent.make_context(1, env_args=args)[1]
        m = run.agent.evaluation_metrics(state, R.KEY, context, 2)
        return a, m["Eval/episodic mean reward"]

    out: dict[str, Any] = {}
    for x0 in (1.0, -1.0):
        a, j = jax.vmap(lambda s, x0=x0: per_start(s, x0))(run.state)
        out |= {f"a({x0:+.0f})": a, f"J({x0:+.0f})": j}
    return out


def _apg() -> Any:
    kw: dict = {"horizon": 2, "learning_rate": 3e-3, "lr_schedule": "warmup_cosine"}
    return agents.make("APG", *GRAD_CHAIN.make(), **kw)


CASES["q11-APG"] = Case(
    "q11-APG",
    tuple(
        q
        for pair in zip(_grad_queries(1.0), _grad_queries(-1.0), strict=False)
        for q in pair
    ),
    runs.readings(_apg, _apg_read),
    16_000,
    (0.02, 0.073, 0.02, 0.02),
    note="16k the first rung, cert 32/32; cosine decay, as at a fixed rate Adam jitters",
)


def _episode(a0: jax.Array, env: Any, params: Any) -> tuple:
    _, st = env.reset(R.KEY, params)
    _, st, r0, t0, *_ = env.step(R.KEY, st, a0[None], params)
    _, st, r1, t1, *_ = env.step(R.KEY, st, a0[None], params)
    return r0 + r1, jnp.stack([t0, t1])


def test_q11_chain_passes_its_gradient_only_once_enabled() -> None:
    """d return / d a0 = -6 a0 - 2 (x0 + a0 - 2) with transition gradients
    enabled; gymnax's default detach leaves the myopic -6 a0. The episode
    terminates on its second step."""
    bare, params = GRAD_CHAIN.make()
    enabled, a0 = with_transition_gradients(bare), jnp.asarray(0.4)
    assert enabled.transition_gradients_enabled
    assert not bare.transition_gradients_enabled
    for x0 in (1.0, -1.0):
        p = params.replace(start=x0)
        for env, slope in ((enabled, -2.4 - 2 * (x0 - 1.6)), (bare, -2.4)):
            (total, ends), grad = jax.value_and_grad(_episode, has_aux=True)(a0, env, p)
            np.testing.assert_allclose(total, _ret(x0, 0.4), rtol=1e-6)
            np.testing.assert_allclose(grad, slope, rtol=1e-5)
            np.testing.assert_array_equal(ends, [False, True])


# --- Q9: an estimator's fingerprint under aliasing --------------------------
# Four hidden steps share observation 1.0 and pay (1, 1, -1, 0), the 4th
# terminal; gamma 0.9, lambda 0.3 (neither default). The value there is the
# fixed point of the agent's own estimator: 0.5378 for the lambda-return,
# 0.4790 for purejaxql's (PQN's: each rollout's step T - 2 reads step T - 1's
# bootstrap). PQN acts on Discrete(1), so max_a Q is the regressed value.

R9, G9, L9 = (1.0, 1.0, -1.0, 0.0), 0.9, 0.3


def _alias(st: envs.State, a: jax.Array, key: Any) -> tuple:
    return st.replace(s=st.s + 1), jnp.asarray(R9, jnp.float32)[st.s], st.s + 1 >= 4


ALIAS = {
    n: envs.Spec("alias", _alias, lambda st: jnp.ones(1), actions=n) for n in (0, 1)
}


def _alias_rows(n_steps: int) -> list[tuple]:
    return [(0, R9[t % 4], 0, 0, int(t % 4 == 3), 0) for t in range(n_steps)]


def alias_value(n_steps: int, gamma: float = G9, lam: float = L9, **rule: Any) -> float:
    """The fixed point of an estimator over rollouts of whole episodes."""
    rows = [(1.0, _alias_rows(n_steps))]
    ro = oracles.stack(rows)
    return float(oracles.fixed_point(ro, 1, gamma, lam, oracles.Rule(**rule))[0])


def forward_view(c: float, gamma: float, lam: float) -> np.ndarray:
    """Each step's lambda-return from its forward-view definition, V = c."""
    out = np.zeros(4)
    for t in range(4):
        sums = np.cumsum([gamma**k * R9[t + k] for k in range(4 - t)])
        cut = [lam ** (n - 1) * (sums[n - 1] + gamma**n * c) for n in range(1, 4 - t)]
        out[t] = (1.0 - lam) * sum(cut) + lam ** (3 - t) * sums[-1]
    return out


def q9_common(**rule: Any) -> dict[str, float]:
    kw: dict[str, dict] = {"gamma and lambda swapped": {"gamma": L9, "lam": G9}}
    kw |= {"TD(0)": {"lam": 0.0}}
    kw |= {"Monte Carlo": {"lam": 1.0}, "harness gamma 0.62": {"gamma": 0.62}}
    return {k: alias_value(16, **v, **rule) for k, v in kw.items()}


PJ = {"off_by_one": True}  # purejaxql's estimator, PQN's
Q9_WRONG = {
    # P03 (gamma off the GAE trace, i.e. lambda / gamma) reads 0.5095, too
    # close to gate; the src target test catches it.
    "PPO": {
        "PPO lambda not forwarded (default 0.95)": alias_value(32, lam=0.95),
        "GAE scan runs forward": alias_value(32, forward=True),
        "V-trace port wired": alias_value(32, vtrace=True),
    },
    "PQN": {
        "PQN lambda not forwarded (default 0.65)": alias_value(16, lam=0.65, **PJ),
        "Q01: lambda and 1 - lambda swapped": alias_value(16, lam=1.0 - L9, **PJ),
        "Q02: Q(lambda) scan runs forward": alias_value(16, forward=True, **PJ),
        "the lambda-return (Ajax's before purejaxql's)": alias_value(16),
    },
}
# PPO without gradient clipping: with the default 0.5 the flat path's
# critic leaves the fixed point in transient spikes and no budget met the
# rule (worst over 32 seeds 0.075 to 0.104); unclipped, 0.0002 from 625.
_PPO9 = {"gae_lambda": L9, "max_grad_norm": None}
_TIME9 = {"n_envs": 4, "num_minibatches": 2, "unroll_length": 32}  # whole rollouts
Q9_CELLS: dict[
    str, tuple[str, int, float, dict]
] = {  # n_envs 1 runs PPO's flat path, _TIME9 brax's time geometry
    "PPO": ("PPO", 625, 0.02, _PPO9),
    "PPO-minibatch": ("PPO", 1250, 0.023, _PPO9 | _TIME9),
    "PQN": ("PQN", 5000, 0.02, {"q_lambda": L9}),  # RAdam: 1250 and 2500 do not qualify
}


def _q9_read(run: runs.Run) -> dict:
    agent, keys = type(run.agent).__name__, ("reward", "terminated", "truncated")
    out = R.per_seed(lambda n: {"V": R.value(agent, n, 1.0)}, R.nets(run.state))
    return out | {k: v[..., 0] for k, v in R.rollout_rows(run.state, keys).items()}


def _q9_agent(agent: str, kw: dict) -> Callable:
    env, params = ALIAS[int(agent == "PQN")].make()
    return lambda: agents.make(
        agent, env, params, gamma=G9, expose_recent_rollout=True, **kw
    )


for cell, (agent, budget, tol, kw) in Q9_CELLS.items():
    rule = PJ if agent == "PQN" else {}
    truth, common = alias_value(16, **rule), q9_common(**rule)
    query = Query("V", truth, common | Q9_WRONG[agent])
    reads = runs.readings(_q9_agent(agent, kw), _q9_read)
    CASES[f"q9-{cell}"] = Case(f"q9-{cell}", (query,), reads, budget, (tol,))


def test_q9_oracle_is_the_forward_view_fixed_point() -> None:
    """The oracle's right answer is the forward-view lambda-return's fixed
    point, an independent derivation (as TD(0)'s is at lambda 0)."""
    for lam in (L9, 0.0):
        c = 0.0
        for _ in range(2000):
            c = float(np.mean(forward_view(c, G9, lam)))
        assert c == pytest.approx(alias_value(16, lam=lam), abs=1e-9)


@pytest.mark.parametrize("n_steps", [32, 16])
def test_q9_target_functions_return_the_lambda_return(n_steps: int) -> None:
    """returns.compute_gae (advantages + values) and PQN's
    compute_q_lambda_targets, on the probe's rollout with V = 0.5378, return
    each step's forward-view lambda-return, PQN's but in its last episode
    (off_by_one): a wrong recursion (Q01, Q02, P03, a forward GAE scan)
    fails here even where the trained cells cannot see it."""
    c, rows, shape = alias_value(16), np.array(_alias_rows(n_steps)), (n_steps, 1, 1)
    r, term = (jnp.asarray(rows[:, i], jnp.float32).reshape(shape) for i in (1, 4))
    v, zeros = jnp.full(shape, c), jnp.zeros(shape)
    want = np.tile(forward_view(c, G9, L9), n_steps // 4)
    g = compute_gae(r, v, v, term, zeros, G9, L9)[1]
    np.testing.assert_allclose(np.asarray(g).reshape(-1), want, atol=1e-5)
    q = compute_q_lambda_targets(r, v, term, zeros, G9, L9)
    ro, pj = oracles.stack([(1.0, _alias_rows(n_steps))]), oracles.Rule(off_by_one=True)
    pj = oracles.targets(ro, np.full(1, c), G9, L9, pj)[0]
    np.testing.assert_allclose(np.asarray(q).reshape(-1), pj, atol=1e-5)
    np.testing.assert_allclose(pj[:-4], want[:-4], atol=1e-9)


@pytest.mark.parametrize("cell", list(Q9_CELLS))
def test_q9_rollouts_hold_whole_episodes(cell: str) -> None:
    """The geometry the oracle assumes, from the last rollout of the
    trained cell: whole episodes from a reset, rewards (1, 1, -1, 0)
    repeated, terminated on every 4th step only, never truncated."""
    case = CASES[f"q9-{cell}"]
    r = case.readings(STAGE_1, case.budget)
    n_steps = r["reward"].shape[-1]
    assert n_steps == (16 if cell == "PQN" else 32)
    assert (r["reward"] == np.tile(R9, n_steps // 4)).all(), r["reward"]
    assert (r["terminated"] == np.tile([0, 0, 0, 1], n_steps // 4)).all()
    assert not r["truncated"].any()


# --- pilot: the package's known-answer probes -------------------------------
# Every probe an agent's action space fits, gamma 0.62; the continuous policy
# probes declared and clipped to [-1, 1], the coupling one paying clip(a) s;
# the value and discrete advantage probes observed at 1 (envs.package).
# Max-entropy agents settle below the reward bound (SAC near 0.91): policy
# readings are margins. A query's name is its reading: V(x), a(x) (the
# clipped mean action), Q(x, a=i) or a difference of two. Ladder on seeds
# 1000-1031 and 2000-2031; 638 of 640 seeds of 3000-3031 within.

G = agents.GAMMA
BLIND, NONE = {"observation ignored": 0.5}, {"no learning": 0.0}
SIGNS = {"observation ignored": 0.0, "reversed": -1.0}
_FLIP = "observation ignored or reversed"
_V = {"policy ignores the observation": 0.0, "reversed": -1.0}
_V0 = {"gamma squared": G**2, "1 - gamma": 1 - G, "no discount": 1.0}
_V0["done flag one step late"] = 0.0  # replay of the 0382f32 buffer bug
Probes = dict[str, tuple[Any, tuple[Query, ...]]]


def _pilot(pkg: Any) -> Probes:
    """The value probes, in either action flavour."""
    done = {"done mask ignored": 1 / (1 - G)}
    late = {"done mask ignored": 1 / (1 - G**2)}
    backprop = (Query("V(0)", 0.0, BLIND), Query("V(1)", 1.0, BLIND))
    return {
        "value": (pkg.ValueLossOrOptimizerEnv, (Query("V(1)", 1.0, done),)),
        "backprop": (pkg.ValueBackpropEnv, backprop),
        "discounting": (
            pkg.RewardDiscountingEnv,
            (Query("V(0)", G, _V0), Query("V(1)", 1.0, late)),
        ),
    }


PILOT = {"continuous": _pilot(continuous), "discrete": _pilot(pe)}
PILOT["continuous"]["advantage"] = (
    envs.symmetric(continuous.AdvantagePolicyLossPolicyUpdateEnv),
    (Query("a(1)", 1.0, NONE | {"policy gradient reversed": -1.0}, True),),
)
PILOT["continuous"]["coupling"] = (
    envs.SignedActionEnv,
    (
        Query("a(+1)", 1.0, NONE | {_FLIP: -1.0}, True),
        Query("a(-1)", -1.0, NONE | {_FLIP: 1.0}, True),
        Query("V(+1)", 1.0, _V, True),
        Query("V(-1)", 1.0, _V, True),
    ),
)
PILOT["discrete"]["advantage"] = (
    pe.AdvantagePolicyLossPolicyUpdateEnv,
    (
        Query("Q(1, a=0)", 1.0, {"actions swapped": 0.0}),
        Query("Q(1, a=0) - Q(1, a=1)", 1.0, NONE | {"actions swapped": -1.0}, True),
    ),
)
PILOT["discrete"]["coupling"] = (
    pe.PolicyAndValueEnv,
    (
        Query("Q(0, a=0)", 1.0, BLIND),
        Query("Q(1, a=1)", 1.0, BLIND),
        Query("Q(0, a=0) - Q(0, a=1)", 1.0, SIGNS, True),
        Query("Q(1, a=1) - Q(1, a=0)", 1.0, SIGNS, True),
    ),
)
PILOT_CAL = {  # budget, tolerances in query order
    "SAC-value": (625, (0.02,)),
    "SAC-backprop": (625, (0.02, 0.02)),
    "SAC-discounting": (10_000, (0.088, 0.02)),
    "SAC-advantage": (5000, (0.333,)),
    "SAC-coupling": (5000, (0.336, 0.342, 0.337, 0.341)),
    # CrossQ reads its critics through their running statistics, which lag
    # the training pass's: its readings settle slower and wider than SAC's.
    # Ladder on 1000-1031 + 2000-2031 (2.5k-20k): -discounting qualifies at
    # 20k, its first rung within the ceiling; -backprop's worst error stays
    # 0.057 at 20k (over the 0.05 it needs); -value dies on 3/32 seeds from
    # 5k: a ReLU unit dead over a batch gives the authors' Batch Renorm a
    # NaN gradient, which Ajax keeps (UPSTREAM_BUGS.md).
    # Certified 32/32 on 3000-3031.
    "CrossQ-discounting": (20_000, (0.072, 0.063)),
    # TQC on SAC's preset. The probes' returns are deterministic, so its
    # critics' quantiles agree and dropping the largest leaves the readings.
    # Ladder on 1000-1031 + 2000-2031: -value and -backprop qualify at 625,
    # their first rung (625-2500), -discounting at 10k (5k-20k). Certified
    # 32/32 on 3000-3031.
    "TQC-value": (625, (0.02,)),
    "TQC-backprop": (625, (0.02, 0.02)),
    "TQC-discounting": (10_000, (0.049, 0.02)),
    "PPO-value": (625, (0.065,)),
    "PPO-backprop": (1250, (0.02, 0.02)),
    "PPO-discounting": (5000, (0.02, 0.02)),
    "PPO-advantage": (625, (0.5,)),
    "PPO-coupling": (625, (0.5, 0.5, 0.309, 0.289)),
    "DQN-value": (625, (0.02,)),
    # DQN's, with its reference optimiser (centered RMSProp), but -value.
    "DQN-backprop": (625, (0.036, 0.056)),
    "DQN-discounting": (312, (0.093, 0.083)),
    "DQN-advantage": (312, (0.062, 0.483)),
    "DQN-coupling": (625, (0.038, 0.094, 0.487, 0.468)),
    "PQN-value": (40_000, (0.02,)),
    "PQN-backprop": (5000, (0.021, 0.02)),  # PQN's: with RAdam, but -value, -advantage
    "PQN-discounting": (5000, (0.02, 0.02)),
    "PQN-advantage": (40_000, (0.02, 0.498)),
    "PQN-coupling": (10_000, (0.05, 0.02, 0.486, 0.45)),
}
_TERM = re.compile(r"(V|a|Q)\(([-+]?\d)(?:, a=(\d))?\)")


def _pilot_read(agent: str, queries: tuple[Query, ...]) -> Callable:
    def term(n: R.Nets, kind: str, x: str, i: str) -> jax.Array:
        if kind == "V":
            return R.value(agent, n, float(x))
        return R.action(n, float(x)) if kind == "a" else R.q_values(n, float(x))[int(i)]

    def read(n: R.Nets) -> dict:
        out = {}
        for q in queries:
            v = [term(n, *t) for t in _TERM.findall(q.name)]
            out[q.name] = v[0] - v[1] if len(v) == 2 else v[0]
        return out

    return lambda run: R.per_seed(read, R.nets(run.state))


# PQN's 16-step rollouts of 2-step episodes put one s0 row in 8 at step
# T - 2, whose next value is step T - 1's terminal bootstrap, 0: its target
# is gamma lambda r, not gamma r (lambda 0.65; purejaxql's off-by-one).
PJ_V0 = G * (1 - (1 - 0.65) * 2 / 16)
for key, (steps, tols) in PILOT_CAL.items():
    agent, probe = key.split("-")
    env_cls, qs = PILOT["discrete" if agent in ("DQN", "PQN") else "continuous"][probe]
    if key == "PQN-discounting":
        qs = (Query("V(0)", PJ_V0, {k: v * PJ_V0 / G for k, v in _V0.items()}), qs[1])
    build = functools.partial(agents.make, agent, *envs.package(env_cls))
    reads = runs.readings(build, _pilot_read(agent, qs))
    CASES[f"pilot-{key}"] = Case(f"pilot-{key}", qs, reads, steps, tols)


# --- P1: observation normalisation in training, bootstrap and evaluation ----
# s0 -> s1 -> end, raw observations 5 then 1 (1 at the end too): the
# normaliser settles at mean 3, sd 2, so the networks see s0 as +1 and s1 as
# -1; raw s1 reads as normalised s0, twice-normalised s0 as s1. Discrete(3):
# r(s0) = 1[a = 0], r(s1) = 0.3 1[a = 0] + 1[a = 2]; Box: r(s0) = 1 -
# (a + 0.5)^2, r(s1) = 1 - (a - 0.5)^2. ASAC runs without its termination
# penalty (p_0 0): its authors' penalty reads two rows' rewards, noise p5
# and q1 own. Read: the last logged evaluation, and a value at s0 against
# its oracle from the final policy (with alpha or TD3's smoothing noise).
# Ladder on 1000-1031 and 2000-2031; 32/32 of 3000-3031 within (PPO-discrete
# 31/32). PPO-continuous, its log-std one parameter from std 1, on
# 4096-16,384 steps: V's worst error 0.153, 0.133, 0.099, 0.066, 0.035
# (12,288 misses); its evaluation reads 1.5, as untrained, on every seed at
# 4096 (cert worst 0.038 and 0.007).

S0, S1 = 5.0, 1.0


def _p1_reward(discrete: bool) -> Callable:
    def reward(s: Any, a: Any) -> jax.Array:
        if discrete:
            r0 = jnp.where(a == 0, 1.0, 0.0)
            r1 = jnp.where(a == 0, 0.3, 0.0) + jnp.where(a == 2, 1.0, 0.0)
        else:
            a = jnp.clip(a, -1.0, 1.0)
            r0, r1 = 1.0 - (a + 0.5) ** 2, 1.0 - (a - 0.5) ** 2
        return jnp.where(s == 0, r0, r1)

    return reward


def _p1_chain(reward: Callable, actions: int) -> envs.Spec:
    """The limit outlasts the episode; it is also the evaluation's length."""

    def transition(st: envs.State, a: jax.Array, key: Any) -> tuple:
        return st.replace(s=st.s + 1), reward(st.s, a.reshape(())), st.s >= 1

    def obs(st: envs.State) -> jax.Array:
        return jnp.where(st.s == 0, S0, S1).reshape(1)

    return envs.Spec("p1", transition, obs, obs_box=(0.0, S0), actions=actions, limit=4)


P1_REWARD = {"discrete": _p1_reward(True), "continuous": _p1_reward(False)}
P1_CHAIN = {k: _p1_chain(r, 3 if k == "discrete" else 0) for k, r in P1_REWARD.items()}
_ON = {"normalize_observations": True}
P1_CELLS: dict[str, tuple[str, str, int, dict]] = {  # agent, chain, budget, overrides
    "DQN": ("DQN", "discrete", 5000, _ON),
    # q_lambda 0, a one-step bootstrap: at 0.65 fault (a)'s gap shrinks to 0.17.
    "PQN": ("PQN", "discrete", 10_240, _ON | {"q_lambda": 0.0}),  # RAdam: 5120 fails
    "PPO-continuous": ("PPO", "continuous", 16_384, _ON),
    "PPO-discrete": ("PPO", "discrete", 4096, _ON),
    "APO-discrete": ("APO", "discrete", 4096, _ON | {"n_steps": 64, "batch_size": 64}),
    "AVG": ("AVG", "continuous", 10_000, {"gamma": G, "n_envs": 1}),  # its defaults
    "SAC": ("SAC", "continuous", 5000, _ON),
    "TD3": ("TD3", "continuous", 2500, _ON),
    "REDQ": ("REDQ", "continuous", 2500, _ON | {"num_critic_updates": 2}),
    "ASAC": ("ASAC", "continuous", 5000, _ON | {"p_0": 0.0}),
    "SAC-running": ("SAC", "continuous", 5000, {"normalize_observations": True}),
}


def _p1_read(model: Any, cell: str, n: R.Nets) -> dict:
    """One seed: the inputs the networks see, and a value at s0 minus its
    oracle (DQN and PQN: Q-values; APO: none)."""
    name, chain = P1_CELLS[cell][:2]
    r, (k0, k1) = P1_REWARD[chain], jax.random.split(R.KEY)
    pi0, pi1 = R.pi(n, S0), R.pi(n, S1)
    out = {"input error": R.input_error(n, *n.extra[:2])}
    info = getattr(n.actor, "obs_norm_info", None)
    for label, x in (("input(s0)", S0), ("input(s1)", S1)):
        seen = R.inp(n, x) if info is None else apply_obs_norm(R.inp(n, x), info)
        out[label] = seen.reshape(())
    if name in ("DQN", "PQN"):
        return out | {"Q(s0,0)": R.q_values(n, S0)[0], "Q(s1,2)": R.q_values(n, S1)[2]}
    if name == "APO":
        return out
    if name == "PPO" and chain == "discrete":
        a = jnp.arange(3)
        oracle = pi0.probs.reshape(-1) @ r(0, a) + G * (pi1.probs.reshape(-1) @ r(1, a))
        return out | {"V(s0) - oracle": R.critic(n, S0) - oracle}
    if name == "PPO":
        a0 = pi0.sample(seed=k0, sample_shape=(4096,)).reshape(-1)
        a1 = pi1.sample(seed=k1, sample_shape=(4096,)).reshape(-1)
        oracle = jnp.mean(r(0, a0)) + G * jnp.mean(r(1, a1))
        return out | {"V(s0) - oracle": R.critic(n, S0) - oracle}
    if name == "ASAC":
        # ASAC charges a learned penalty p at a termination, drops the next
        # value there and does not discount: Q(s1, .) = r1 - p - c, Q(s0, .) =
        # r0 - c + w1 - p - c, w1 s1's soft mean reward, so Q(s0, .) - 2 Q(s1, .)
        # = r0 - 2 r1 + w1 + p whatever the gauge c (theta plus the origin's Q).
        p, alpha = n.extra[2].reshape(()), R.alpha(n)
        w1 = R.soft_value(pi1, alpha, lambda a: r(1, a), k1)
        oracle = r(0, -0.5) - 2 * r(1, 0.5) + w1 + p
        gap = R.critic(n, S0, -0.5) - 2 * R.critic(n, S1, 0.5)
        return out | {"Q(s0,-0.5) - 2 Q(s1,0.5) - oracle": gap - oracle}
    if name == "TD3":
        c = model
        noise = c.target_policy_noise * jax.random.normal(R.KEY, (4096,))
        noise = jnp.clip(noise, -c.target_noise_clip, c.target_noise_clip)
        boot = jnp.mean(r(1, pi1.mean().reshape(()) + noise))
    else:
        boot = R.soft_value(pi1, R.alpha(n), lambda a: r(1, a), R.KEY)
    q = R.critic(n, S0, -0.5)
    return out | {"Q(s0,-0.5) - oracle": q - (r(0, -0.5) + G * boot)}


@functools.cache
def p1_readings(cell: str, seeds: tuple, budget: int) -> dict[str, np.ndarray]:
    """Train ``cell`` logging an evaluation at half and full budget."""
    agent, chain, _, kw = P1_CELLS[cell]
    preset = None if agent == "AVG" else "probe"
    model = agents.make(agent, *P1_CHAIN[chain].make(), preset=preset, **kw)
    run = runs.train(model, seeds, budget, log_every=budget // 2)
    if (run.timesteps().max(1) < 0.75 * budget).any():
        raise RuntimeError(f"{cell}: no evaluation logged in the last quarter")
    s = run.state
    raw = np.where(R.field(s, "s") == 0, S0, S1)[..., None].astype(np.float32)
    penalty = getattr(s, "episode_termination_penalty", None)
    n = R.nets(s, (raw, s.collector_state.last_obs, penalty), R.env_stats(run))
    out = R.per_seed(functools.partial(_p1_read, model, cell), n)
    return out | {"eval": run.logged("Eval/episodic mean reward")}


CLIP = "(c) training clip sends action 2 as 1"
RAW = "(a) raw next obs: s0 bootstraps on s0"
_D, _ALONE = (
    "(d) evaluation without the normaliser",
    "(b) alone: s0 plays s1's action 2",
)
_TWICE = "(b) normalised twice / (d) raw, at the optimum: at most"
EVAL_D = Query("eval", 2.0, {CLIP: 1.3, _ALONE: 1.0, _D: 1.3})
EVAL_C = Query("eval", 2.0, {_TWICE: 1.0, "untrained (actions near 0)": 1.5})
_GREEDY = {RAW: 1 / (1 - G), "(c) training clip: V(s1) = 0.3": 1 + G * 0.3}
Q_GREEDY = Query("Q(s0,0)", 1 + G, _GREEDY | {"untrained": 0.0})
Q_A2 = Query("Q(s1,2)", 1.0, {CLIP: 0.0})
# Under (a), gamma^2 w / (1 - gamma) above the oracle, w ~ 0.95 a soft value
# at the optimum; discrete PPO's oracle today is 1.186 (it avoids action 2).
Q_SOFT = Query("Q(s0,-0.5) - oracle", 0.0, {RAW: 0.95, "untrained": -1.58})
V_CONTINUOUS = Query("V(s0) - oracle", 0.0, {RAW: 1.0, "untrained": -1.2})
V_DISCRETE = Query("V(s0) - oracle", 0.0, {RAW: 1.45, "untrained": -1.19})
# (a) differs only at an end, which ASAC's target masks: it reads the truth
# (planted, seeds 0-7). Untrained: the median at 64 steps (seeds 1000-2031).
ASAC_GAP = Query("Q(s0,-0.5) - 2 Q(s1,0.5) - oracle", 0.0, {"untrained": 0.52})
P1_CASES = {  # cell, queries, tolerances (none for a live defect: half the gap)
    "SAC": ("SAC", (EVAL_C, Q_SOFT), (0.036, 0.081)),
    "TD3": ("TD3", (EVAL_C, Q_SOFT), (0.02, 0.048)),
    "REDQ": ("REDQ", (EVAL_C, Q_SOFT), (0.049, 0.084)),
    "SAC-running": ("SAC-running", (EVAL_C, Q_SOFT), (0.036, 0.087)),
    "ASAC": ("ASAC", (EVAL_C, ASAC_GAP), (0.02, 0.098)),
    "AVG": ("AVG", (EVAL_C,), (0.077,)),
    "PPO-continuous": ("PPO-continuous", (V_CONTINUOUS,), (0.069,)),
    "PPO-discrete": ("PPO-discrete", (V_DISCRETE,), (0.072,)),
    "DQN-c": ("DQN", (EVAL_D, Q_GREEDY, Q_A2), ()),
    "PQN-c": ("PQN", (EVAL_D, Q_A2), ()),
    "PQN-a": ("PQN", (Q_GREEDY,), ()),
    "PPO-continuous-b": ("PPO-continuous", (EVAL_C,), ()),
    "PPO-discrete-bc": ("PPO-discrete", (EVAL_D,), ()),
    "APO-discrete-c": ("APO-discrete", (EVAL_D,), ()),
    "AVG-a": ("AVG", (Q_SOFT,), ()),
}
for label, (cell, p1_queries, p1_tols) in P1_CASES.items():
    reads, steps = functools.partial(p1_readings, cell), P1_CELLS[cell][2]
    CASES[f"p1-{label}"] = Case(f"p1-{label}", p1_queries, reads, steps, p1_tols)


@pytest.mark.parametrize("cell", list(P1_CELLS))
def test_p1_readout_feeds_what_training_does(cell: str) -> None:
    """The readout's input equals the last observation training gave the
    agent, and the networks see s0 at +1 and s1 at -1 (to 0.01)."""
    r = p1_readings(cell, STAGE_1, P1_CELLS[cell][2])
    assert np.max(r["input error"]) < 1e-5, r["input error"]
    np.testing.assert_allclose(r["input(s0)"], 1.0, atol=0.01)
    np.testing.assert_allclose(r["input(s1)"], -1.0, atol=0.01)


# --- P8: the soft bootstrap with alpha pinned; TD3's target smoothing --------
# s0 (obs 0) -> s1 (obs 1) -> end, gamma 0.62. SoftChain-M, actions in
# [-1, 1]^2: r(s0, a) = -20 (a1 - 0.5)^2 - 5 (a2 + 0.5)^2, r(s1) = 1. At
# alpha = 1 the critic's Q(s0, a) - r(s0, a) is gamma (1 + 2 H*) = 1.4677,
# H* the max-entropy tanh-Gaussian's entropy (actor, soft target with summed
# log-probs and the Jacobian, target networks and alpha at once), read on
# policy samples at s0, where the critic was fitted. SoftChain-T: r(s1, a) =
# 1 - 4 a^2, TD3's target noise N(0, 2) clipped to 0.8 (non-default, as its
# exploration noise 0.4): Q(s0) = -0.6348. Every cell 32/32 of 3000-3031.


def _soft_reward(s: Any, a: jax.Array) -> jax.Array:
    r0 = -20.0 * (a[..., 0] - 0.5) ** 2 - 5.0 * (a[..., 1] + 0.5) ** 2
    return jnp.where(s == 0, r0, 1.0)


def _soft_chain(dim: int, reward: Callable) -> envs.Spec:
    def transition(st: envs.State, a: jax.Array, key: Any) -> tuple:
        a = jnp.clip(a.reshape(dim), -1.0, 1.0)
        return st.replace(s=st.s + 1), reward(st.s, a), st.s >= 1

    return envs.Spec(f"soft{dim}", transition, obs_box=(0.0, 2.0), box=(-1.0, 1.0, dim))


SOFT_M = _soft_chain(2, _soft_reward)
SOFT_T = _soft_chain(1, lambda s, a: jnp.where(s == 0, 0.0, 1.0 - 4.0 * a[0] ** 2))
H = oracles.tanh_gaussian_entropy(oracles.max_entropy_sigma())


def td3_q(noise: float, clip: float) -> float:
    """SoftChain-T's Q(s0) with target noise N(0, noise) clipped to ``clip``."""
    return G * (1.0 - 4.0 * oracles.clipped_square_mean(noise, min(clip, 1.0)))


# The same quadrature: sigma_u 1.2847 a dimension with the Jacobian left out
# of the target, at the clip e^2 with it dropped everywhere; the batch mean
# averages s1's and s0's log-probs (summed entropy -0.4105 at s0); untrained,
# Q ~ 0 leaves -E[r(s0, a)]. Every cell but TD3's asserts its alpha stays
# pinned, which a free alpha (442336a) breaks.
SOFT_VALUE = Query(
    "Q(s0, a) - r(s0, a)",
    G * (1.0 + 2.0 * H),
    {
        "entropy term dropped": G,
        "entropy sign flipped": G * (1.0 - 2.0 * H),
        "log-prob averaged over dimensions (S07)": G * (1.0 + H),
        "pre-tanh log-prob in the target": G * (1.0 + 2.0 * 1.2847),
        "Jacobian dropped everywhere": 4.8595,
        "batch-mean log-prob (b7d30ab)": G * (1.0 + (2.0 * H - 0.4105) / 2.0),
        "entropy term outside gamma": G + 2.0 * H,
        "untrained": 8.958,
    },
)
# The alpha = 1 optimum at s0 per dimension, (sigma_u, tanh(mu)), and the
# spread of its actions. The untrained sigma_u e^-1 sits 0.02 from sigma_u2.
NO_BONUS, NO_JACOBIAN = "no entropy bonus in the actor", "Jacobian dropped everywhere"
P8_POLICY = (
    Query("sigma_u1(s0)", 0.2076, {NO_BONUS: 0.0, "untrained": math.exp(-1.0)}),
    Query("sigma_u2(s0)", 0.3886, {NO_BONUS: 0.0, NO_JACOBIAN: 7.389}),
    Query("tanh mu1(s0)", 0.5106, {"untrained": 0.0}),
    Query("tanh mu2(s0)", -0.4990, {"untrained": 0.0, NO_JACOBIAN: -1.0}),
)
P8_SPREAD = tuple(
    Query(f"action std {i} at s0", s, {"collector acts with the mean": 0.0})
    for i, s in ((1, 0.1532), (2, 0.2843))
)
_T05 = {"no exploration noise (T05)": 0.0, "exploration noise not forwarded (0.1)": 0.1}
P8_TD3 = (
    Query(
        "Q(s0)",
        td3_q(2.0, 0.8),
        {
            "inner noise clip missing (T02)": td3_q(2.0, 1.0),
            "no target smoothing": G,
            "noise settings not forwarded (0.2 / 0.5)": td3_q(0.2, 0.5),
            "only the noise clip forwarded": td3_q(0.2, 0.8),
            "only the noise scale forwarded": td3_q(2.0, 0.5),
            "noise and clip swapped": td3_q(0.8, 2.0),
            "untrained": 0.0,  # rejected by the NaN spread of an empty buffer
        },
    ),
    Query("action std at s1", math.sqrt(oracles.clipped_square_mean(0.4, 1.0)), _T05),
)
# A zero learning rate pins alpha (Adam's step scales by it). REDQ: 5 critic
# updates a step, not 20, keep its cost near SAC's. AVG never updates alpha
# (train_AVG.update_agent); at its own learning rates its policy still wanders
# by 0.09 at 40,000 steps.
_LR0 = {"alpha_learning_rate": 0.0, "alpha_init": 1.0}
_SMOOTH = {"target_policy_noise": 2.0, "target_noise_clip": 0.8}
P8_AGENTS: dict[str, dict[str, Any]] = {  # a 50,000-row buffer but for AVG
    "SAC": {"fixed_alpha": True, "alpha_init": 1.0},
    "REDQ": _LR0 | {"num_critic_updates": 5},
    "AVG": {
        "alpha_init": 1.0,
        "actor_learning_rate": 3e-4,
        "critic_learning_rate": 3e-4,
    },
    "TD3": _SMOOTH | {"exploration_noise": 0.4},
}


def _p8_read(name: str, n: R.Nets) -> dict:
    """One seed; Q through the target critic (the Polyak average the agent
    bootstraps from, steadier than the online one), ensemble mean."""

    def q(a: jax.Array) -> jax.Array:
        x = jnp.concatenate([jnp.broadcast_to(R.inp(n, 0.0), (len(a), 1)), a], -1)
        q = predict_value(n.critic, n.critic.target_params, x)
        return q.reshape(-1, len(a)).mean(0)

    def spread(i: int, at_s1: bool) -> jax.Array:  # over the replay window
        obs, act = n.extra
        mask = (obs[:, 0] > 0.5 if at_s1 else obs[:, 0] < 0.5).astype(jnp.float32)
        mean = (act[:, i] * mask).sum() / mask.sum()
        return jnp.sqrt((((act[:, i] - mean) * mask) ** 2).sum() / mask.sum())

    p = R.pi(n, 0.0)
    if name == "TD3":
        a = p.mean().reshape(()) + 0.4 * jax.random.normal(R.KEY, (512, 1))
        q0 = q(jnp.clip(a, -1.0, 1.0)).mean()
        return {"Q(s0)": q0, "action std at s1": spread(0, True)}
    sigma, mean = p.distribution.scale.reshape(-1), p.mean().reshape(-1)
    out = {f"sigma_u{i + 1}(s0)": sigma[i] for i in range(2)}
    out |= {f"tanh mu{i + 1}(s0)": mean[i] for i in range(2)}
    out["log_alpha"] = n.alpha.params["log_alpha"]
    if name == "AVG":  # its online critic misses Q(s0) by up to 0.2: unread
        return out
    a = p.sample(seed=R.KEY, sample_shape=(512,)).reshape(512, 2)
    out["Q(s0, a) - r(s0, a)"] = (q(a) - _soft_reward(0, a)).mean()
    return out | {f"action std {i + 1} at s0": spread(i, False) for i in range(2)}


def _p8_readings(name: str) -> Callable:
    def build() -> Any:
        kw = P8_AGENTS[name] | ({} if name == "AVG" else {"buffer_size": 50_000})
        return agents.make(name, *(SOFT_T if name == "TD3" else SOFT_M).make(), **kw)

    def read(run: runs.Run) -> dict:
        window = None  # the last 2000 rows of env 0, newest first
        if name != "AVG":
            rows = R.replay_rows(run.state, ("obs", "action"))
            window = tuple(rows[k][:, 0, ::-1][:, :2000] for k in ("obs", "action"))
        n = R.nets(run.state, window, R.env_stats(run))
        out = R.per_seed(functools.partial(_p8_read, name), n)
        pinned = name == "TD3" or (out["log_alpha"] == 0.0).all()
        assert pinned, f"alpha moved off its pin: log alpha {out['log_alpha']}"
        return out

    return runs.readings(build, read)


P8_SOFT = (SOFT_VALUE, *P8_POLICY, *P8_SPREAD)
_SAC8 = (0.065, 0.034, 0.04, 0.051, 0.094, 0.023, 0.035)
P8_CAL = {  # queries, budget, tolerances, note
    "SAC": (P8_SOFT, 5000, _SAC8, "at its reference init; 2500 not laddered"),
    "REDQ": (P8_SOFT, 2500, (0.02, 0.026, 0.045, 0.058, 0.076, 0.02, 0.04), ""),
    "AVG": (P8_POLICY, 80_000, (0.03, 0.067, 0.072, 0.088), "40,000 failed: 0.132"),
    "TD3": (P8_TD3, 2500, (0.03, 0.051), ""),
}
for name, (p8_queries, steps, p8_tols, note) in P8_CAL.items():
    reads, slow = _p8_readings(name), name != "SAC"
    case = Case(f"p8-{name}", p8_queries, reads, steps, p8_tols, slow=slow, note=note)
    CASES[case.id] = case


# --- Q6: the fixed entropy bonus (ent_coef) of PPO and APO -------------------
# One-step bandits at the constant observation 1 (at 0, PPO's then-default
# LayerNorm amplified the first updates): the policy settles where E[r] + c H peaks.
# a: Discrete(2) paying 1 for action 0, c = 1: pi(0) = sigmoid(1 / c). b: r =
# -(a - 0.5)^2, unclipped, c = 2: mu 0.5, sigma sqrt(c / 2) (b2: per dimension
# of the joint action). c: r = 0, c = 0.1, squashed: sigma_u 0.8744, the
# max-entropy tanh-Gaussian (PPO starts at e^0.5, where a dropped bonus leaves
# it). Off: advantage normalisation and gradient clipping (both move the
# stationary point); APO's gae_lambda 0 (advantage r - rho). 8 envs; learning
# rates set the spread, not the answer. PPO takes 4 full-batch Adam steps a
# 256-step rollout, each moving a weight by about the rate: PPO-a's plain MLP
# needs four times the updates its LayerNorm one did at 1e-5 (pi(best) 0.668
# after 160,000 steps), hence 4e-5. PPO's Gaussian has one log-std parameter,
# unclipped, which moves at most the rate a step: at 4e-5 b's sigma reads 9.06
# after 160,000 steps (seeds 0-7). Its cells take STD_LR, 1e-3, the one rate
# of 5e-4, 1e-3 and 2e-3 that serves all three: c needs it to calibrate within
# its 80,000 steps (5e-4: 1.055, seeds 0-7), and above it b's mean spreads
# past its cap (2e-3: twice its worst error 0.33-0.38 at 160,000-320,000
# steps). APO's continuous cell is b: its reference head is a Gaussian around
# a tanh-bounded mean, not squashed, whose entropy bonus on c's flat reward
# would grow sigma without bound; it takes STD_LR too, its Adam taking PPO's
# 4 steps a rollout. Measured wrong answers: medians, 1000-1031.


def _bandit(
    reward: Callable, actions: int = 0, dim: int = 1, bound: float = 1.0
) -> envs.Spec:
    def step(st: envs.State, a: jax.Array, key: Any) -> tuple:
        return st.replace(s=st.s + 1), reward(a), True

    one, box = (lambda st: jnp.ones(1)), (-bound, bound, dim)
    return envs.Spec("bandit", step, one, obs_box=(0.0, 2.0), actions=actions, box=box)


def _quadratic(a: jax.Array) -> jax.Array:
    return -jnp.sum((a.reshape(-1) - 0.5) ** 2)


# The quadratic bandits' answers (sigma 1, mu 0.5) are for the Gaussian the
# env executes: the agent's action maps onto the box (WIDE a), clipped at its
# edges, so the box is wide enough (9.5 sigmas from mu) that the clip does
# not bind near the answer. The bonus is the agent-unit Gaussian's entropy,
# the env-unit one's minus log WIDE: the same stationary point. sigma starts
# at WIDE (log-std 0), so the clip binds early on.
WIDE = 10.0
BANDITS = {
    "a": _bandit(lambda a: jnp.where(a == 0, 1.0, 0.0), actions=2),
    "b": _bandit(_quadratic, bound=WIDE),
    "b2": _bandit(_quadratic, dim=2, bound=WIDE),
    "c": _bandit(lambda a: jnp.float32(0.0)),
}


def _q6_agent(agent: str, bandit: str, c: float, lr: float, **kw: Any) -> Any:
    kw |= {"gae_lambda": 0.0} if agent == "APO" else {}
    kw |= {"normalize_advantage": False, "max_grad_norm": None, "ent_coef": c}
    kw |= {"n_envs": 8, "actor_learning_rate": lr, "critic_learning_rate": lr}
    return agents.make(agent, *BANDITS[bandit].make(), **kw)


def _executed(p: Any, env_args: Any) -> tuple[jax.Array, jax.Array]:
    """The Gaussian ``p`` (agent units) as the env executes it, mean and std:
    agent_action_to_env's centre + half-range x a, its clip unbound."""
    bounds = action_centre_and_half_range(env_args.env, env_args.env_params)
    assert bounds is not None
    centre, half = bounds
    return centre + half * p.mean().reshape(-1), half * p.stddev().reshape(-1)


def _q6_read(env_args: Any, n: R.Nets) -> dict:
    """The policy at the constant observation."""
    p = R.pi(n, 1.0)
    if isinstance(p, distrax.Categorical):
        return {"pi(best)": p.probs.reshape(-1)[0]}
    if isinstance(p, Squash):  # the tanh-Gaussian's latent
        mu_u, sigma_u = p.distribution.mean(), p.distribution.stddev()
        return {"mu_u": mu_u.reshape(()), "sigma_u": sigma_u.reshape(())}
    mu, sigma = _executed(p, env_args)
    if mu.shape[0] == 1:
        return {"mu": mu[0], "sigma": sigma[0]}
    return {"mu_1": mu[0], "mu_2": mu[1], "sigma_1": sigma[0], "sigma_2": sigma[1]}


def latent_sigma(budget: int, lr: float, start: float = 0.0, top: float = 2.0) -> float:
    """sigma_u under the latent Gaussian's entropy bonus: on the flat bandit
    the advantage is about 0, so Adam raises the log-std from ``start`` by
    the learning rate at each of 4 steps per 8 x 32 rollout until its clip at
    ``top``."""
    return math.exp(min(top, start + lr * 4 * (budget // (8 * 32) + 1)))


STD_LR = 1e-3  # PPO's continuous cells' learning rate
DROPPED, P07 = "bonus dropped or ent_coef not forwarded", "bonus sign flipped (P07)"
PI_BEST, SIGMA_C = oracles.softmax_optimum(1.0), oracles.max_entropy_sigma()
# Untrained: equal logits; at obs 1 they are not, one update reads 0.10-0.96.
_PI_A = {"untrained": 0.5, DROPPED: 0.976, f"{P07}, better arm": 1.0}
_PI_A[f"{P07}, worse arm"] = 0.0  # a flipped bonus collapses each seed on an arm
_APO_A = {"untrained": 0.5, DROPPED: 0.9834, "bonus sign flipped": 0.9945}
_AVERAGED = {"entropy averaged over the dimensions": 0.7414}  # sqrt(1/2) at rest
# P07 saturates the tanh (mu_u reads -31,800 to 34,400), then shrinks sigma_u.
_LATENT = latent_sigma(80_000, STD_LR, start=0.5, top=math.inf)  # unclipped
_PPO_C = {DROPPED: math.exp(0.5), P07: 0.6575, "latent-Gaussian entropy": _LATENT}
_APO_B = {"untrained": WIDE, DROPPED: 0.4694, "bonus sign flipped": 0.1677}
Q6_QUERIES = {  # a dropped bonus keeps PPO-a climbing to 1 (0.959-0.997)
    "PPO-a": (Query("pi(best)", PI_BEST, _PI_A),),
    "APO-a": (Query("pi(best)", PI_BEST, _APO_A),),
    # Both faults still shrink sigma at 480,000 steps; mu is a sanity check.
    "PPO-b": (
        Query("sigma", 1.0, {"untrained": WIDE, DROPPED: 0.4714, P07: 0.171}),
        Query("mu", 0.5, {"untrained": 0.0}),
    ),
    "PPO-b2": tuple(
        Query(f"sigma_{i}", 1.0, _AVERAGED | {"untrained": WIDE}) for i in (1, 2)
    ),
    "PPO-c": (Query("sigma_u", SIGMA_C, _PPO_C),),
    "APO-b": (Query("sigma", 1.0, _APO_B), Query("mu", 0.5, {"untrained": 0.0})),
}
Q6_CELLS: dict[str, tuple[str, str, float, float, int, tuple, dict]] = {
    # agent, bandit, c, learning rate, budget, tolerances (32/32 of 3000-3031),
    # overrides
    "PPO-a": ("PPO", "a", 1.0, 4e-5, 80_000, (0.02,), {}),  # 40,000: 0.116; cert 32/32
    "APO-a": ("APO", "a", 1.0, 3e-4, 10_000, (0.03,), {}),
    "PPO-b": ("PPO", "b", 2.0, STD_LR, 480_000, (0.05, 0.209), {}),  # 400,000: 0.107
    # 400,000: 0.096, over half the gap to the averaged entropy's 0.834 there
    "PPO-b2": ("PPO", "b2", 2.0, STD_LR, 480_000, (0.053, 0.045), {}),
    "PPO-c": (  # 60,000 failed: 0.164
        "PPO",
        "c",
        0.1,
        STD_LR,
        80_000,
        (0.066,),
        {"squash": True, "log_std_init": 0.5},
    ),
    "APO-b": ("APO", "b", 2.0, STD_LR, 480_000, (0.043, 0.196), {}),
}
# PPO-b's mu, a sanity check, is WIDE times the agent-unit mean's jitter:
# twice its pooled worst error is 0.21-0.26 on every rung from 320,000 to
# 640,000 steps, so its ceiling is half its gap. The ceiling is the case's,
# so b's budget is the first rung where sigma's tolerance also stays within
# CEILING: 480,000 (0.050; 400,000: 0.107). APO-b's mu likewise, 0.20-0.28
# from 400,000 to 560,000; its 480,000 is the first rung with both within
# (400,000: mu 0.276).
Q6_CEILING = {"PPO-b": 0.25, "APO-b": 0.25}
for cell, (agent, bandit, c, lr, steps, q6_tols, kw) in Q6_CELLS.items():
    build = functools.partial(_q6_agent, agent, bandit, c, lr, **kw)
    reads = runs.readings(
        build,
        lambda run: R.per_seed(
            functools.partial(_q6_read, run.agent.env_args), R.nets(run.state)
        ),
    )
    cid, slow, ceiling = f"q6-{cell}", cell != "PPO-a", Q6_CEILING.get(cell, CEILING)
    case = Case(
        cid, Q6_QUERIES[cell], reads, steps, q6_tols, slow=slow, ceiling=ceiling
    )
    CASES[case.id] = case


# --- the shared encoder: the shipped PPO on images ----------------------------
# With an image PPO reads its policy and its value through one CNN
# (share_encoder, ppo2's Atari choice), which the critic owns and the actor
# copies after each update. The smallest image its reference network takes, 3
# x 3 with one channel: a lit corner names the context c, drawn at reset, and
# the one step pays 1 + c + clip(a) (2c - 1). The mean action takes the sign
# of 2c - 1 and the value is 1 + c + E[clip(a)] (2c - 1) under the policy as
# it ended, read in the env's units: times sigma, the reward normaliser's
# divisor at the end of the run. A value blind to the image reads the two
# contexts' mean, 1/2 off each. Continuous actions: a categorical policy ends
# deterministic, where the advantages vanish and PPO's normalisation of them
# per minibatch amplifies the value's residual. Paying 1 + c for a = c, 21 of
# 32 seeds held pi(c | c) within 0.1 of 1 at 32,768 steps (20 with separate
# encoders, 28 on an MLP), 32 with normalize_advantage off.


def _corner(st: envs.State, a: jax.Array, key: Any) -> tuple:
    paid = 1.0 + st.c + jnp.clip(a.reshape(()), -1.0, 1.0) * (2.0 * st.c - 1.0)
    return st.replace(s=st.s + 1), paid, True


CORNER = envs.Spec(
    "corner",
    _corner,
    lambda st: envs.one_hot(8 * st.c.astype(jnp.int32), 9),
    lambda key, params: (0, jax.random.bernoulli(key)),
    obs_dim=9,
    limit=2,
)


def _corner_read(run: runs.Run) -> dict:
    stats = reward_statistics(run.state.collector_state.env_state)
    if stats is None or not run.agent.network_args.share_encoder:
        raise RuntimeError("the image PPO shares no encoder or normalises no reward")
    sigma = jnp.sqrt(stats.mean_2 / stats.count + 1e-8).reshape(len(run.seeds), -1)

    def read(n: R.Nets) -> dict:
        out = {}
        for c in (0, 1):
            x = envs.one_hot(8 * c, 9)
            a = R.pi(n, x).sample(seed=R.KEY, sample_shape=(4096,)).reshape(-1)
            oracle = 1.0 + c + jnp.mean(jnp.clip(a, -1.0, 1.0)) * (2 * c - 1)
            out[f"a(c={c})"] = R.action(n, x)
            out[f"V(c={c}) - oracle"] = R.critic(n, x) * n.extra[0] - oracle
        return out

    return R.per_seed(read, R.nets(run.state, sigma, R.env_stats(run)))


_SIGNS = {"image ignored": 0.0, "reversed": 1.0}
CASES["encoder-PPO-image"] = Case(
    "encoder-PPO-image",
    tuple(
        q
        for c in (0, 1)
        for q in (
            Query(
                f"a(c={c})",
                2.0 * c - 1.0,
                {k: v * (1 - 2 * c) for k, v in _SIGNS.items()},
                True,
            ),
            Query(f"V(c={c}) - oracle", 0.0, {"image ignored": 0.5 - c}),
        )
    ),
    runs.readings(
        functools.partial(
            agents.make, "PPO", *CORNER.make(), preset=None, cnn_image_shape=(3, 3, 1)
        ),
        _corner_read,
    ),
    32_768,
    (0.5, 0.084, 0.5, 0.183),
    ceiling=0.25,  # half the gap to a value blind to the image
    note="ladder 16384-131072 on 1000-1031, 32768-65536 on 2000-2031: 32768"
    " (16384: the value 0.29-1.07 short); the value's worst errors 0.042, 0.091",
)


# --- every judged case --------------------------------------------------------


@pytest.mark.parametrize("case", params(CASES))
def test_learns(case: Case) -> None:
    check(case)

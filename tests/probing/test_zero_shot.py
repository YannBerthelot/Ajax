"""Zero-shot RL on a known answer: one reward-free training, then a task vector inferred per reward
(ajax.zero_shot), and the policy at each.

ShiftEnv's one step moves s in [-1, 1] to s' = clip(s + a), observed as (1, s): a constant feature
keeps the linear state encoder off zero, where the sphere's projection has no gradient. Its rows are
logged on a grid of states and actions, so the encoders see the states the steps reach. The reward
r = s' asks for a = 1 from s = 0, and r = -s' for a = -1: their task vectors, regressed on ψ(s') over
the rows (infer_task_from_rewards), are opposite, and the policy at each must act on its own side.
Training never reads the rows' rewards. Every row ends its episode, so the targets encode the
terminal observations the replay keeps (keeps_terminal_obs). The task vectors are two-dimensional
(ψ ends on a circle), so the policy generalises over a circle of tasks within the probe's budget.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ajax.buffers.dataset import TransitionDataset
from ajax.zero_shot import infer_task_from_rewards

from . import agents, runs
from .envs import Spec
from .verdict import Case, Query, check, params

GRID = np.linspace(-1.0, 1.0, 11, dtype=np.float32)


def observe(x: Any) -> jax.Array:
    return jnp.stack([jnp.ones_like(x), x], axis=-1)


def shift_env() -> tuple[Any, Any]:
    """One step from s to s' = clip(s + a), the reward s'."""

    def step(state: Any, action: Any, key: Any) -> tuple[Any, Any, Any]:
        moved = jnp.clip(state.c + jnp.reshape(action, ()), -1.0, 1.0)
        return state.replace(c=moved), moved, True

    return Spec(
        "shift", step, obs=lambda st: observe(st.c), obs_dim=2, obs_box=(-1.0, 1.0)
    ).make()


def grid_rows() -> TransitionDataset:
    states, actions = (a.ravel() for a in np.meshgrid(GRID, GRID, indexing="ij"))
    moved = np.clip(states + actions, -1.0, 1.0)
    n = len(states)
    return TransitionDataset(
        obs=np.asarray(observe(jnp.asarray(states))),
        action=actions[:, None],
        reward=moved,
        terminated=np.ones(n, bool),
        truncated=np.zeros(n, bool),
        next_obs=np.asarray(observe(jnp.asarray(moved))),
    )


def zero_shot_readings() -> Any:
    env, rows = shift_env(), grid_rows()

    def build() -> Any:
        return agents.make("TDJEPA", *env)

    def read(run: runs.Run) -> dict:
        def at(state: Any) -> dict:
            features = run.agent.task_features(state, jnp.asarray(rows.next_obs))
            actor = state.actor_state
            out = {}
            for sign, name in ((1.0, "a(+s')"), (-1.0, "a(-s')")):
                task = infer_task_from_rewards(
                    features, sign * jnp.asarray(rows.reward)
                )
                obs_task = jnp.concatenate(
                    [observe(jnp.zeros((1,))), task[None]], axis=-1
                )
                out[name] = actor.apply(actor.params, obs_task).mean().reshape(())
            return out

        return {k: np.asarray(v) for k, v in jax.vmap(at)(run.state).items()}

    return runs.readings(build, read, offline_data=rows)


_WRONG = {"the task's sign flipped": -1.0, "the task vector ignored": 0.0}
CASES: dict[str, Case] = {
    "zero-shot-two-rewards-TDJEPA": Case(
        "zero-shot-two-rewards-TDJEPA",
        (
            Query("a(+s')", 1.0, _WRONG, margin=True),
            Query("a(-s')", -1.0, {k: -v for k, v in _WRONG.items()}, margin=True),
        ),
        zero_shot_readings(),
        500,
        (0.498, 0.496),
        note="ladder 500-4000 on 1000-1031, 2000-2031: 500; cert 32/32",
    ),
}
ANSWER_DIGEST = "c8957d41259c"


@pytest.mark.parametrize("case", params(CASES))
def test_learns(case: Case) -> None:
    check(case)

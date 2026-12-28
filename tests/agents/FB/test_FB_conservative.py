"""FB's conservative_budget: VC-FB's penalty on values off the data.

Contract (Jeen, Bewley and Cullen, Zero-Shot Reinforcement Learning from Low
Quality Data, NeurIPS 2024, Eq. 11, in the form of the authors' code,
enjeeneer/zero-shot-rl agents/cfb):

- the penalty is, for each member of F, the batch's mean of the logsumexp
  of F_k(s, a_j, z)^T z over 12 actions (6 uniform, 2 of the policy at s, 2
  at s', 2 copies of the data's action), less the mean of the data action's
  value; summed over the members, not their minimum;
- F and B minimise the measure loss plus alpha times the penalty, so
  training raises the data action's value against the other actions';
- alpha starts at 1 and is a Lagrange multiplier: Adam at
  forward_learning_rate on -alpha (penalty - budget) / 2, so alpha rises
  while the penalty exceeds the budget and falls below it;
- the multiplier lives in the state and survives a resume;
- None, the default, adds nothing: no multiplier in the state, the penalty
  and alpha logged as 0. That the default leaves FB as it was is held by
  test_FB.py, the conformance test and the zero-shot probe.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ajax import FB
from ajax.latent.normalisation import sphere
from tests.agents.FB.test_FB import SMALL
from tests.agents.FB.test_FB_ensemble_options import valued_1_2_6
from tests.agents.TDJEPA.test_TDJEPA import rows
from tests.conformance import kit
from tests.probing import readouts


def fresh(**options: Any) -> tuple[Any, Any]:
    """The agent's update step and a fresh state of one seed."""
    agent = FB("Pendulum-v1", **{**SMALL, **options})
    step = kit.capture_step(agent, 10, offline_data=rows())
    return step, step.fresh(jax.random.PRNGKey(0))


def test_the_penalty_sums_each_members_logsumexp_over_twelve_actions_less_the_datas_value():
    """Catches the data's copies left out of the logsumexp (3 log 10), the
    members' minimum or mean in place of their sum (log 12), the data's
    value not subtracted (3 log 12 + 9), or another number of actions. The
    three members value every action and task 1, 2 and 6, so each member's
    logsumexp over 12 equal values is its value plus log 12."""
    step, state = fresh(n_forward=3, conservative_budget=50.0)

    logs = step.update(valued_1_2_6(state), None)[1]

    np.testing.assert_allclose(
        logs.measure.conservative_penalty, 3 * np.log(12), rtol=1e-5
    )
    np.testing.assert_allclose(logs.measure.conservative_alpha, 1.0)


@pytest.mark.parametrize("budget, sign", [(0.0, 1.0), (1e6, -1.0)])
def test_the_multiplier_rises_above_the_budget_and_falls_below(budget, sign):
    """Catches a dual step of the wrong sign, the budget ignored, a step at
    another rate, or no step. The penalty is at least 2 log 2 > 0 (the data's
    two copies are in each logsumexp), so a budget of 0 is exceeded and one
    of 1e6 is not; Adam's first step moves log alpha by its rate, 1e-4,
    against the gradient's sign."""
    step, state = fresh(conservative_budget=budget)

    after = step.update(state, None)[0]

    log_alpha = after.conservative_alpha.params["log_alpha"]
    np.testing.assert_allclose(log_alpha, sign * 1e-4, rtol=1e-3)


def test_training_raises_the_datas_action_value_against_other_actions():
    """Catches the penalty logged but left out of F's loss, or entering with
    the wrong sign. Every data action is 0.5; after 40 updates, at the data's
    states and fresh task vectors, the conservative run values 0.5 above the
    mean of 21 actions across [-1, 1] by more than the plain run does: by
    about 0.005 here, so the test asks 1e-3, where runs of the same
    arithmetic differ by float32 noise, orders of magnitude less."""
    data = rows()
    data = dataclasses.replace(data, action=np.full_like(data.action, 0.5))
    obs = jnp.asarray(data.obs[:32])
    tasks = sphere(jax.random.normal(jax.random.PRNGKey(3), (32, 4)))
    grid = jnp.linspace(-1.0, 1.0, 21)

    def margin(**options: Any) -> float:
        agent = FB("Pendulum-v1", **{**SMALL, "forward_learning_rate": 1e-3, **options})
        trained, _ = agent.train(seed=0, n_timesteps=40, offline_data=data)
        state = jax.tree.map(lambda x: x[0], trained)

        def value(action: jax.Array | float) -> jax.Array:
            actions = jnp.full((32, 1), action)
            forward = agent.forward(state, obs, actions, tasks)
            return jnp.mean(jnp.sum(forward * tasks, axis=-1))

        return float(value(0.5) - jnp.mean(jax.vmap(value)(grid)))

    assert margin(conservative_budget=0.0) - margin() > 1e-3


def test_with_the_penalty_a_resumed_run_computes_the_uninterrupted_run():
    """Catches the multiplier re-initialised or dropped on a resume: 3
    updates, then 3 more, against 6."""
    agent, data = FB("Pendulum-v1", **{**SMALL, "conservative_budget": 0.0}), rows()
    full, _ = agent.train(seed=0, n_timesteps=6, offline_data=data)
    first, _ = agent.train(seed=0, n_timesteps=3, offline_data=data)
    resumed, _ = agent.train(
        seed=0, n_timesteps=3, offline_data=data, initial_state=first
    )

    assert not readouts.differing_leaves(jax.device_get(full), jax.device_get(resumed))
    assert np.all(np.asarray(full.conservative_alpha.params["log_alpha"]) > 0)


def test_without_a_budget_the_state_holds_no_multiplier_and_logs_zeros():
    """Catches the penalty on by default, or its metrics missing from the
    default run's logs."""
    step, state = fresh()

    logs = step.update(state, None)[1]

    assert not hasattr(state, "conservative_alpha")
    np.testing.assert_array_equal(logs.measure.conservative_penalty, 0.0)
    np.testing.assert_array_equal(logs.measure.conservative_alpha, 0.0)


@pytest.mark.parametrize("budget", [float("inf"), float("nan")])
def test_a_budget_that_is_not_a_finite_number_is_refused(budget):
    with pytest.raises(ValueError, match="conservative_budget"):
        FB("Pendulum-v1", conservative_budget=budget)

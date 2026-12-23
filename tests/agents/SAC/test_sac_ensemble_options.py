"""SAC's ensemble options: randomized prior critics, the ensemble's target,
and SUNRISE's upper-confidence action choice.

Contract (the ensemble-diversity study's request of 2026-12-22, from the
papers):

- critic_prior_scale (Osband, Aslanides and Cassirer, NeurIPS 2018): each
  member's value is its trained network's plus the scale times a fixed
  network of the same architecture, online and in the target alike; the
  prior is never trained (no gradient, no optimiser state, no Polyak
  average), and each member's prior is its own initialisation;
- ensemble_target: "min" bootstraps every critic on the members' minimum
  (SAC's), "mean" on their mean, "own" each critic on its own target
  network; the actor maximises the minimum under "min", the mean otherwise;
- SUNRISEExploration (Lee, Laskin, Srinivas and Abbeel, ICML 2021): after
  the warm-up, executes the candidate with the largest members' mean plus
  ucb_lambda times their standard deviation (ddof 1); the warm-up's steps
  are unchanged.

That the defaults ("min", no prior) leave results bit-identical is checked
with tests/exact_pins.py's SAC cases, recorded before the options existed.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ajax import SAC
from ajax.controller import ActingState
from ajax.environments.action_stage import apply_action_extensions
from ajax.environments.interaction import ActionPipelineResult
from ajax.extensions.base import Extension
from ajax.extensions.exploration import SUNRISEExploration, upper_confidence_choice
from ajax.networks.memory import MemoryConfig
from ajax.networks.values import predict_value
from ajax.state import Transition

KEY = jax.random.PRNGKey(0)
TINY: dict[str, Any] = {
    "actor_architecture": ("8", "relu"),
    "critic_architecture": ("8", "relu"),
}
#: The hand-made ensemble's members' values, wherever they are read.
MEMBERS = jnp.array([1.0, 2.0, 6.0])


def tiny_sac(**options: Any) -> SAC:
    return SAC("Pendulum-v1", **TINY, buffer_size=64, batch_size=8, **options)


def initialised(agent: SAC) -> tuple[Any, Any]:
    _, context = agent.make_context(1)
    return agent.init(KEY, context), context


def batch_of(rows: int = 8, reward: float = 0.0) -> Transition:
    obs, column = jnp.zeros((rows, 3)), jnp.zeros((rows, 1))
    return Transition(obs, column, column + reward, column, column, obs)


def with_constant_members(state: Any) -> Any:
    """state with critics valued MEMBERS everywhere, at any params."""

    def members(variables: Any, x: jax.Array) -> jax.Array:
        return jnp.broadcast_to(MEMBERS[:, None, None], (3, x.shape[0], 1))

    return state.replace(critic_state=state.critic_state.replace(apply_fn=members))


# -- Randomized priors --------------------------------------------------------
def test_the_prior_adds_its_scaled_values_at_the_online_and_the_target_params():
    """Catches a prior read on one side only (the target bootstrapping
    without it), or unscaled. A linear critic w * sum(x): online w = 1,
    target w = 0.5, prior w = 2 at scale 3, so sum(x) = 6 gives
    6 + 3 * 12 = 42 online and 3 + 36 = 39 in the target."""
    critic = SimpleNamespace(
        apply_fn=lambda variables, x: variables["w"] * x.sum(-1, keepdims=True),
        prior_variables={"w": 2.0},
        prior_scale=3.0,
    )
    x = jnp.array([[1.0, 2.0, 3.0]])
    np.testing.assert_allclose(predict_value(critic, {"w": 1.0}, x), [[42.0]])
    np.testing.assert_allclose(predict_value(critic, {"w": 0.5}, x), [[39.0]])


def test_without_a_prior_the_critic_holds_none():
    """Catches a prior built at scale 0, the default: an extra network and
    draw in every run."""
    state, _ = initialised(tiny_sac(num_critics=3))
    assert state.critic_state.prior_variables is None


def test_the_prior_stays_fixed_while_the_critics_train_and_differs_per_member():
    """Catches a prior the optimiser steps or the Polyak average moves, one
    holding optimiser state, and members sharing one prior. Trains SAC with
    every option the study runs, on a replay in host memory."""
    options = {
        "num_critics": 3,
        "critic_prior_scale": 3.0,
        "ensemble_target": "own",
        "learning_starts": 50,
        "replay_on_host": True,
        "extensions": (SUNRISEExploration(ucb_lambda=1.0, num_candidates=4),),
    }
    agent = SAC("Pendulum-v1", **TINY, **options)

    def critics_after(n_timesteps: int) -> Any:
        state, _ = agent.train(seed=0, n_timesteps=n_timesteps, logging_config=None)
        return state.critic_state

    before, trained = critics_after(10), critics_after(150)  # no update, then 100

    for a, b in zip(
        jax.tree.leaves(before.prior_variables),
        jax.tree.leaves(trained.prior_variables),
        strict=False,
    ):
        np.testing.assert_array_equal(a, b)
    moved = [
        not np.array_equal(a, b)
        for a, b in zip(
            jax.tree.leaves(before.params),
            jax.tree.leaves(trained.params),
            strict=False,
        )
    ]
    assert all(moved)  # the critics did train
    with_prior = initialised(agent)[0].critic_state
    plain = initialised(tiny_sac(num_critics=3))[0].critic_state
    assert jax.tree.structure(with_prior.opt_state) == jax.tree.structure(
        plain.opt_state
    )

    x = jax.random.normal(KEY, (16, 4))
    prior_values = with_prior.apply_fn(with_prior.prior_variables, x)  # (3, 16, 1)
    for i, j in ((0, 1), (0, 2), (1, 2)):
        assert not np.allclose(prior_values[i], prior_values[j])
    assert not np.allclose(prior_values, with_prior.apply_fn(with_prior.params, x))


def test_a_prior_is_refused_with_memory():
    """Catches a prior silently dropped by the recurrent critics' pass,
    which does not add it."""
    with pytest.raises(ValueError, match="critic_prior_scale"):
        SAC(
            "Pendulum-v1",
            critic_prior_scale=1.0,
            memory=MemoryConfig(kind="gru", hidden_size=8),
        )


# -- The ensemble's target ----------------------------------------------------
@pytest.mark.parametrize(
    "ensemble_target, loss",
    [
        # gamma 0.5, reward 0, alpha ~0: y = 0.5 * reduce(1, 2, 6).
        # min: y = 0.5, loss = mean(0.5^2, 1.5^2, 5.5^2) = 32.75 / 3.
        ("min", 32.75 / 3),
        # mean: y = 1.5, loss = mean(0.5^2, 0.5^2, 4.5^2) = 20.75 / 3.
        ("mean", 20.75 / 3),
        # own: y_i = 0.5 Q_i = (0.5, 1, 3), loss = mean(0.5^2, 1^2, 3^2).
        ("own", 10.25 / 3),
    ],
)
def test_each_target_regresses_the_critics_on_its_hand_computed_value(
    ensemble_target: str, loss: float
):
    """Catches a target reducing the members the wrong way, or "own"
    collapsing to one shared value."""
    agent = tiny_sac(
        num_critics=3, gamma=0.5, alpha_init=1e-30, ensemble_target=ensemble_target
    )
    state, context = initialised(agent)
    _, aux, _ = agent.update_critic(
        with_constant_members(state), batch_of(), None, context
    )
    np.testing.assert_allclose(aux.critic_loss, loss, rtol=1e-5)


@pytest.mark.parametrize(
    "ensemble_target, value", [("min", 1.0), ("mean", 3.0), ("own", 3.0)]
)
def test_the_actor_maximises_the_minimum_or_the_members_mean(
    ensemble_target: str, value: float
):
    """Catches an actor still reading the minimum under a mean or own
    target. The members value every action 1, 2 and 6."""
    agent = tiny_sac(num_critics=3, ensemble_target=ensemble_target)
    state, context = initialised(agent)
    _, aux, _, _ = agent.update_actor(
        with_constant_members(state), batch_of(), None, context
    )
    np.testing.assert_allclose(aux.q_min, value, rtol=1e-6)


class ShiftsTheTarget(Extension):
    """An extension reading the target as one value per row."""

    name = "shifts_the_target"

    def on_target(self, agent_state, ext_state, batch, target, context):
        return target + 1.0, {}


def test_the_own_target_refuses_extensions_reading_one_target_per_row():
    """Catches an on_target extension handed one target per critic, which
    it would read as rows."""
    with pytest.raises(ValueError, match="ensemble_target"):
        tiny_sac(num_critics=3, ensemble_target="own", extensions=(ShiftsTheTarget(),))
    with pytest.raises(ValueError, match="ensemble_target"):
        SAC("Pendulum-v1", ensemble_target="max")


# -- SUNRISE's action choice --------------------------------------------------
def test_the_choice_is_the_largest_mean_plus_lambda_sd_per_env():
    """Catches a choice by the mean alone, the sd's ddof, or one env's
    choice applied to all. Three candidates, members' values:
    a: (1, 1, 1) mean 1, sd 0; b: (0, 1, 2) mean 1, sd 1;
    c: (2, 2, 2) mean 2, sd 0. lambda 0.5: 1, 1.5, 2 -> c; lambda 1.1: 1,
    2.1, 2 -> b (with ddof 0, b's sd 0.82 would score 1.9 -> c). The second
    env's candidates are the first's, their values in reverse order: a and c
    swap places."""
    candidates = jnp.array([[[10.0], [10.0]], [[20.0], [20.0]], [[30.0], [30.0]]])
    first = jnp.array([[1.0, 1.0, 1.0], [0.0, 1.0, 2.0], [2.0, 2.0, 2.0]])
    values = jnp.stack([first, first[::-1]], axis=-1)[..., None]  # (3, 3, 2, 1)
    np.testing.assert_array_equal(
        upper_confidence_choice(candidates, values, 0.5), [[30.0], [10.0]]
    )
    np.testing.assert_array_equal(
        upper_confidence_choice(candidates, values, 1.1), [[20.0], [20.0]]
    )


def stage_step(sign: float, uniform: bool) -> jax.Array:
    """One collection step through the action stage with SUNRISE, the
    critics valuing an action sign * a; the pipeline's own action 0."""
    agent = tiny_sac(num_critics=3)
    state, _ = initialised(agent)

    def by_action(variables: Any, x: jax.Array) -> jax.Array:
        return jnp.broadcast_to(sign * x[None, :, -1:], (3, x.shape[0], 1))

    state = state.replace(critic_state=state.critic_state.replace(apply_fn=by_action))
    state = state.replace(ext_state=((),))

    def pipeline(agent_state, acting, raw_obs, rng, uniform, mix_key, action_key):
        zero = jnp.zeros((2, 1))
        return ActionPipelineResult(env_action=zero, policy_action=zero)

    sunrise = SUNRISEExploration(ucb_lambda=0.0, num_candidates=64)
    staged = apply_action_extensions(pipeline, (sunrise,), 2, 100)
    acting = ActingState(jnp.zeros((2, 3)), jnp.zeros(2, bool), jnp.asarray(0))
    result = staged(state, acting, None, KEY, jnp.asarray(uniform), KEY, KEY)
    return result.env_action


def test_after_the_warmup_it_executes_the_best_scored_policy_sample():
    """Catches candidates not drawn from the policy, a critic read at the
    wrong action, or the argmin. The policy at init spreads its squashed
    samples over (-1, 1); the best of 64 by a or by -a lies near 1 or -1."""
    assert np.all(stage_step(1.0, uniform=False) > 0.8)
    assert np.all(stage_step(-1.0, uniform=False) < -0.8)


def test_the_warmups_steps_are_left_as_they_are():
    np.testing.assert_array_equal(stage_step(1.0, uniform=True), 0.0)


def test_it_refuses_a_residual_policy_beside_it():
    from ajax.extensions.expert import ResidualPolicy

    with pytest.raises(ValueError, match="SUNRISEExploration"):
        SUNRISEExploration().check_stack((SUNRISEExploration(), ResidualPolicy()))

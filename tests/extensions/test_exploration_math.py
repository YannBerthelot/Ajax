"""The EDGE gates' and the value box's maths."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ajax.extensions.base import ExtensionContext
from ajax.extensions.exploration import (
    EDGEExploration,
    edge_argmax_gate,
    edge_boltzmann_gate,
    edge_compute_decay,
    edge_compute_value_gap,
    edge_fixed_gate,
)
from ajax.extensions.target_mods import (
    box_action_override,
    box_compute_state,
    box_compute_threshold,
    box_entered,
)

# ---------------------------------------------------------------------------
# EDGE: value gap
# ---------------------------------------------------------------------------


def test_edge_value_gap_positive_when_expert_is_better(critic_stub):
    # Action concatenated after obs in last 2 dims. If action > 0, return
    # +1 (pretend expert preferred); otherwise return -1.
    critic_state = critic_stub(
        lambda x: jnp.where(x[..., -2:].sum(-1, keepdims=True) > 0, 1.0, -1.0)
    )
    obs = jnp.zeros((3, 4))
    policy_action = -jnp.ones((3, 2))
    expert_action = jnp.ones((3, 2))
    gap, q_policy = edge_compute_value_gap(
        obs, policy_action, expert_action, critic_state, critic_state.params
    )
    assert jnp.all(gap > 0)
    assert q_policy.shape == (3, 1)


# ---------------------------------------------------------------------------
# EDGE: decay schedule
# ---------------------------------------------------------------------------


def test_edge_decay_zero_frac_is_always_one():
    decay = edge_compute_decay(jnp.asarray(100), total_timesteps=1000, decay_frac=0.0)
    assert float(decay) == pytest.approx(1.0)


def test_edge_decay_linear_reaches_zero_at_decay_frac():
    decay_frac = 0.5
    decay_at_start = edge_compute_decay(jnp.asarray(0), 1000, decay_frac)
    decay_at_mid = edge_compute_decay(jnp.asarray(250), 1000, decay_frac)
    decay_at_end = edge_compute_decay(jnp.asarray(500), 1000, decay_frac)
    decay_past = edge_compute_decay(jnp.asarray(800), 1000, decay_frac)
    assert float(decay_at_start) == pytest.approx(1.0)
    assert float(decay_at_mid) == pytest.approx(0.5)
    assert float(decay_at_end) == pytest.approx(0.0)
    assert float(decay_past) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# EDGE: gates
# ---------------------------------------------------------------------------


def test_edge_argmax_gate_strictly_positive_gap_and_decay():
    gap = jnp.array([-1.0, 0.0, 0.5, 1.0])
    mask = edge_argmax_gate(gap, jnp.asarray(0.5))
    assert jnp.array_equal(mask, jnp.array([False, False, True, True]))


def test_edge_argmax_gate_disabled_when_decay_zero():
    mask = edge_argmax_gate(jnp.array([2.0, 3.0]), jnp.asarray(0.0))
    assert jnp.array_equal(mask, jnp.array([False, False]))


def test_edge_boltzmann_gate_draws_a_bool_mask_on_its_key():
    rng = jax.random.PRNGKey(0)
    gap = jnp.array([[2.0], [2.0], [2.0]])
    decay = jnp.asarray(1.0)
    q_policy = jnp.ones_like(gap)
    mask = edge_boltzmann_gate(gap, decay, rng, q_policy, tau=1.0)
    assert mask.dtype == jnp.bool_
    assert mask.shape == gap.shape
    p_expert = jax.nn.sigmoid(gap / (jnp.abs(q_policy).mean() + 1e-6))
    assert jnp.array_equal(mask, jax.random.uniform(rng, gap.shape) < p_expert)


@pytest.mark.parametrize("fixed_prob, fires", [(0.0, False), (1.0, True)])
def test_edge_fixed_gate_follows_its_probability_at_the_extremes(fixed_prob, fires):
    mask = edge_fixed_gate(
        jnp.ones((3, 1)), jax.random.PRNGKey(0), fixed_prob=fixed_prob, shape=(3, 1)
    )
    assert jnp.all(mask == fires)


def test_edges_fixed_gate_hands_each_env_its_own_draw():
    """Bug caught: the default fixed gate drew once per step for all envs,
    so with p = 0.5 either every env followed the expert or none did.
    Contract (EDGE paper, the other gates): each env draws apart, so about
    half of 512 envs take the expert's action. Binomial(512, 0.5) has
    standard deviation 0.022 in share; the band is about 4.5 of them."""
    n_envs = 512
    edge = EDGEExploration(gate="fixed", decay_frac=0.0, fixed_prob=0.5)
    obs = {
        "expert_action": jnp.ones((n_envs, 2)),
        "post_warmup_action": jnp.zeros((n_envs, 2)),
        "observations": jnp.zeros((n_envs, 3)),
    }
    agent_state = SimpleNamespace(collector_state=SimpleNamespace(timestep=0))
    context = ExtensionContext(
        step=jnp.asarray(0), rng=jax.random.PRNGKey(1), total_steps=1_000
    )
    action = edge.action(agent_state, None, obs, jax.random.PRNGKey(0), context)
    expert_share = float(jnp.mean(action[:, 0]))
    assert 0.4 < expert_share < 0.6
    assert obs["expert_mask"].shape == (n_envs, 1)


# ---------------------------------------------------------------------------
# Box: threshold curriculum
# ---------------------------------------------------------------------------


def test_box_compute_threshold_interpolates_linearly():
    v_min = jnp.asarray(0.0)
    v_max = jnp.asarray(10.0)
    assert float(box_compute_threshold(v_min, v_max, jnp.asarray(0.0))) == 0.0
    assert float(box_compute_threshold(v_min, v_max, jnp.asarray(0.5))) == 5.0
    assert float(box_compute_threshold(v_min, v_max, jnp.asarray(1.0))) == 10.0


# ---------------------------------------------------------------------------
# Box: state, override, reward/done
# ---------------------------------------------------------------------------


def test_box_compute_state_initializes_last_in_box_when_none(critic_stub):
    critic_state = critic_stub(lambda x: jnp.full((x.shape[0], 1), 5.0))

    in_box, entry_bonus, v_box = box_compute_state(
        obs=jnp.zeros((3, 4)),
        a_exp=jnp.zeros((3, 2)),
        critic_state=critic_state,
        expert_critic_params={"e": 1.0},
        threshold=jnp.asarray(1.0),
        last_in_box=None,
    )
    # All samples above threshold (v_box=5 > 1) → all in_box, and since
    # last_in_box starts at zero, every sample is a fresh entry → bonus = v_box.
    assert jnp.all(in_box)
    assert jnp.allclose(entry_bonus, v_box)


def test_box_compute_state_no_bonus_when_already_inside(critic_stub):
    critic_state = critic_stub(lambda x: jnp.full((x.shape[0], 1), 5.0))

    _, entry_bonus, _ = box_compute_state(
        obs=jnp.zeros((2, 4)),
        a_exp=jnp.zeros((2, 2)),
        critic_state=critic_state,
        expert_critic_params={"e": 1.0},
        threshold=jnp.asarray(1.0),
        last_in_box=jnp.ones((2, 1)),  # already inside
    )
    assert jnp.allclose(entry_bonus, 0.0)


@pytest.mark.parametrize(
    "in_box, expected", [(True, [[0.9, -0.9]]), (False, [[0.1, 0.2]])]
)
def test_box_action_override_takes_the_expert_only_inside_the_box(in_box, expected):
    action = jnp.array([[0.1, 0.2]])
    expert = jnp.array([[0.9, -0.9]])
    out = box_action_override(action, expert, in_box=jnp.asarray(in_box))
    assert jnp.allclose(out, jnp.array(expected))


def test_box_entry_is_flagged_whatever_the_sign_of_the_expert_value(critic_stub):
    """A cost task's expert value is negative: entering the box is still an
    entry, flagged apart from the (negative) bonus it pays."""
    critic_state = critic_stub(lambda x: jnp.full((x.shape[0], 1), -5.0))
    in_box, entry_bonus, v_box = box_compute_state(
        obs=jnp.zeros((2, 4)),
        a_exp=jnp.zeros((2, 2)),
        critic_state=critic_state,
        expert_critic_params={"e": 1.0},
        threshold=jnp.asarray(-10.0),
        last_in_box=jnp.array([[0.0], [1.0]]),
    )
    entered = box_entered(in_box, jnp.array([[0.0], [1.0]]))
    np.testing.assert_array_equal(entered[:, 0], [True, False])
    np.testing.assert_allclose(entry_bonus[:, 0], [-5.0, 0.0])
    assert bool(jnp.all(box_entered(in_box, None)))

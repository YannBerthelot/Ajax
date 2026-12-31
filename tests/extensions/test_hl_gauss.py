"""HL-Gauss: the transform (ajax.distributional.HLGauss) and the critic head
the HLGaussCritic extension gives SAC, TD3 and REDQ.

Contract, from Farebrother et al. (ICML 2024, Sec. 3.1 and the transform's
listing), not from the code:

* the target of y is a histogram over the bins of [v_min, v_max]: no
  negative mass, total mass 1; a critic whose softmax is that histogram reads
  back y to within half a bin (its centres' expectation) away from the edges;
* y off the support is clipped to its edge: the edge's histogram, most of its
  mass in the edge bin;
* the cross-entropy is least at logits whose softmax is the histogram
  (Gibbs' inequality);
* every reader of Q reads the expected bin centre, and the critics train on
  the cross-entropy in place of their mean squared error, each agent keeping
  its own factor around it (SAC's mean over its critics, TD3's and REDQ's sum);
* nothing else may replace the critics' loss in the same stack.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import ajax
from ajax.agents.critics import compute_mean_critic_loss, compute_summed_critic_loss
from ajax.agents.REDQ.REDQ import compute_critic_loss as redq_critic_loss
from ajax.distributional import HLGauss
from ajax.extensions.base import ExtensionStack
from ajax.extensions.classification import HLGaussCritic
from ajax.extensions.evarest import EVarEst
from ajax.networks.values import predict_value

#: 20 bins of width 0.5 on [0, 10]; sigma = 0.375.
HEAD = HLGauss(v_min=0.0, v_max=10.0, num_bins=20)
WIDTH = 0.5
#: float32 sums of 20 terms of order 1.
ROUNDING = 1e-5


def test_the_target_is_a_histogram() -> None:
    """Catches the mass outside the support left out of the normalisation
    (totals below 1 near the edges) or the edges' differences reversed
    (negative mass)."""
    histogram = np.asarray(HEAD.encode(jnp.linspace(-5.0, 15.0, 401)))
    assert (histogram >= 0).all()
    np.testing.assert_allclose(histogram.sum(-1), 1.0, atol=ROUNDING)


def test_a_critic_at_the_target_histogram_reads_its_target_back() -> None:
    """Catches the edges read as centres (a half-bin shift) or sigma not
    scaled by the bin width. Four sigmas inside the support the truncation
    is negligible, and by Poisson summation the bins' expectation is off by
    about w exp(-2 pi^2 (sigma / w)^2) = 2e-5 w: w / 4 still catches the
    half-bin shift, and the spec's bound w / 2 holds."""
    y = jnp.linspace(4 * 0.375, 10.0 - 4 * 0.375, 101)
    read = HEAD.decode(jnp.log(HEAD.encode(y)))
    assert np.abs(np.asarray(read - y)).max() < WIDTH / 4


@pytest.mark.parametrize("edge, off, bin_index", [(10.0, 13.0, -1), (0.0, -7.0, 0)])
def test_a_target_off_the_support_takes_its_edges_histogram(
    edge: float, off: float, bin_index: int
) -> None:
    """Catches a target not clipped: its mass lies outside the support and
    the renormalisation divides by zero (NaN)."""
    clipped, at_edge = HEAD.encode(jnp.array(off)), HEAD.encode(jnp.array(edge))
    np.testing.assert_array_equal(clipped, at_edge)
    assert int(jnp.argmax(clipped)) == range(HEAD.num_bins)[bin_index]


def test_the_cross_entropy_is_least_at_the_target_histogram() -> None:
    """Catches a loss with log_softmax unnormalised (a constant added to every
    logit then lowers it) or with the target and the prediction swapped."""
    y = jnp.array([0.3, 2.0, 6.1, 9.9])
    # Bins of no mass get a finite logit, so 0 * log p stays 0.
    best = jnp.log(jnp.maximum(HEAD.encode(y), 1e-30))
    shifts = jax.random.normal(jax.random.PRNGKey(0), (32, 4, HEAD.num_bins))
    least = HEAD.loss(best, y)
    assert (HEAD.loss(best + shifts, y) >= least - ROUNDING).all()


def test_a_stack_holds_no_other_loss_beside_the_head() -> None:
    """Catches the head and an objective both kept, one silently winning."""
    with pytest.raises(ValueError, match="critic_head"):
        ExtensionStack((HLGaussCritic(v_min=-1.0, v_max=1.0), EVarEst()))


def test_sac_refuses_the_head_with_a_critic_prior() -> None:
    """Catches a prior added to the logits, which would not add to Q."""
    with pytest.raises(ValueError, match="critic_prior_scale"):
        ajax.SAC(
            "Pendulum-v1",
            critic_prior_scale=1.0,
            extensions=(HLGaussCritic(v_min=-1.0, v_max=1.0),),
        )


def _initial_critic(name: str) -> Any:
    """name's critics as initialised with an 11-bin head on [-3, 3]."""
    extension = HLGaussCritic(v_min=-3.0, v_max=3.0, num_bins=11)
    agent = getattr(ajax, name)("Pendulum-v1", extensions=(extension,))
    _, context = agent.make_context(1)
    return agent.init(jax.random.PRNGKey(0), context=context).critic_state


def _rows() -> tuple[jax.Array, jax.Array, jax.Array]:
    """Eight Pendulum observations, actions in [-1, 1], targets in the support."""
    keys = jax.random.split(jax.random.PRNGKey(1), 3)
    obs, actions = (
        jax.random.normal(keys[0], (8, 3)),
        jax.random.normal(keys[1], (8, 1)),
    )
    targets = jax.random.uniform(keys[2], (8, 1), minval=-2.0, maxval=2.0)
    return obs, jnp.tanh(actions), targets


def test_every_reader_of_q_reads_the_expected_bin_centre() -> None:
    """Catches the critics' values read off one logit or their mean, which the
    actor's loss, the target and the evaluation would then read
    (all through predict_value)."""
    critic = _initial_critic("SAC")
    obs, actions, _ = _rows()
    x = jnp.concatenate([obs, actions], -1)
    logits = predict_value(critic, critic.params, x, quantiles=True)
    probs = np.asarray(jax.nn.softmax(logits, -1))
    centres = np.linspace(-3.0 + 3.0 / 11, 3.0 - 3.0 / 11, 11)
    expected = (probs * centres).sum(-1, keepdims=True)
    values = predict_value(critic, critic.params, x)
    np.testing.assert_allclose(values, expected, atol=ROUNDING)


def _sac_loss(critic: Any, obs: jax.Array, actions: jax.Array, y: jax.Array) -> Any:
    return compute_mean_critic_loss(critic.params, critic, obs, actions, y)[0]


def _td3_loss(critic: Any, obs: jax.Array, actions: jax.Array, y: jax.Array) -> Any:
    return compute_summed_critic_loss(critic.params, critic, obs, actions, y, 2)[0]


def _redq_loss(critic: Any, obs: jax.Array, actions: jax.Array, y: jax.Array) -> Any:
    no_entropy = jnp.zeros_like(y)
    return redq_critic_loss(critic.params, critic, obs, actions, y, no_entropy)[0]


#: name: its loss, and the factor around the critics' mean loss.
LOSSES = {"SAC": (_sac_loss, 1), "TD3": (_td3_loss, 2), "REDQ": (_redq_loss, 10)}


@pytest.mark.parametrize("name", LOSSES)
def test_the_critics_train_on_the_cross_entropy(name: str) -> None:
    """Catches an agent regressing the decoded Q by its mean squared error,
    the head's loss dropped, or its factor around the critics lost."""
    critic = _initial_critic(name)
    obs, actions, y = _rows()
    loss_of, factor = LOSSES[name]
    x = jnp.concatenate([obs, actions], -1)
    logits = predict_value(critic, critic.params, x, quantiles=True)
    log_probs = np.asarray(jax.nn.log_softmax(logits, -1))
    target = np.asarray(HLGauss(-3.0, 3.0, 11).encode(y[:, 0]))
    expected = factor * -(target * log_probs).sum(-1).mean()
    np.testing.assert_allclose(
        loss_of(critic, obs, actions, y), expected, rtol=ROUNDING
    )


@pytest.mark.slow
def test_sac_with_classified_critics_learns_pendulum() -> None:
    """Catches a head that trains but does not learn (the target's bins
    misread, the actor reading logits): two seeds' last training episodes
    return above -400 on average after 15,000 steps, against about -1,200 for
    a random policy and -150 to -200 for a trained SAC. A step's reward lies
    in [-16.3, 0], so the values at gamma 0.99 in [-1,630, 0]: the support
    [-1,600, 0] holds those a learning run meets."""
    extension = HLGaussCritic(v_min=-1600.0, v_max=0.0)
    agent = ajax.SAC("Pendulum-v1", learning_starts=1000, extensions=(extension,))
    state, _ = agent.train(seed=[0, 1], n_timesteps=15_000, logging_config=None)
    returns = np.asarray(state.collector_state.episodic_mean_return)
    assert (returns > -400).all(), returns

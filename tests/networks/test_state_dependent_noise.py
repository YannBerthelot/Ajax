"""gSDE's policy, StateDependentNormal, against stable-baselines3 2.9.2's
StateDependentNoiseDistribution (common/distributions.py:429-610), read as
the spec:

- given the state, an action is N(mean, latent**2 @ std**2 + 1e-6)
  (proba_distribution, :560-562): its log-probability and entropy;
- a sample is mean + latent @ W, W one (features, actions) matrix per batch
  row with entries N(0, std**2) (sample_weights :514-519, get_noise
  :603-610); here W is drawn from the seed, so one seed keeps W;
- the features enter the variance without their gradient
  (learn_features=False, :560); the std matrix gets one;
- the deterministic action is the mean (mode, :594-598).

The Actor's gSDE head reads the std matrix off its last hidden layer, every
entry starting at exp(log_std_init) (proba_distribution_net, :539-543).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ajax.networks.distributions import StateDependentNormal
from ajax.networks.networks import Actor

LATENT = jnp.array([[0.5, -1.0, 2.0], [0.0, 0.3, -0.4]])  # 2 rows, 3 features
STD = jnp.array([[1.0, 0.5], [2.0, 0.1], [0.3, 1.5]])  # 3 features, 2 actions
MEAN = jnp.array([[0.1, -0.2], [1.0, 0.0]])
KEY = jax.random.PRNGKey(3)


def variance_by_hand() -> np.ndarray:
    # Row 0, action 0: 0.25 * 1 + 1 * 4 + 4 * 0.09 = 4.61; action 1:
    # 0.25 * 0.25 + 1 * 0.01 + 4 * 2.25 = 9.0725. Row 1: 0.09 * 4 + 0.16 *
    # 0.09 = 0.3744 and 0.09 * 0.01 + 0.16 * 2.25 = 0.3609. Plus SB3's 1e-6.
    return np.array([[4.61, 9.0725], [0.3744, 0.3609]]) + 1e-6


def test_log_prob_and_entropy_are_the_state_dependent_gaussians() -> None:
    """A variance off the latent's square (or one missing the 1e-6 floor,
    or summing the wrong axis) moves the ratio PPO clips."""
    pi = StateDependentNormal(MEAN, LATENT, STD)
    action = jnp.array([[0.7, 1.0], [-0.5, 0.2]])
    var = variance_by_hand()
    expected = -0.5 * ((np.asarray(action - MEAN)) ** 2 / var + np.log(2 * np.pi * var))
    np.testing.assert_allclose(pi.log_prob(action), expected, rtol=1e-5)
    np.testing.assert_allclose(
        pi.entropy(), 0.5 * np.log(2 * np.pi * np.e * var), rtol=1e-5
    )
    np.testing.assert_allclose(pi.mode(), MEAN)


def test_one_seed_keeps_one_exploration_matrix_per_row() -> None:
    """The noise is linear in the latent for a fixed W: with one seed,
    noise(l1 + l2) = noise(l1) + noise(l2). A W redrawn per call, or drawn
    per action rather than per (feature, action), breaks it."""
    other = jnp.array([[1.0, 0.0, -1.0], [2.0, 2.0, 0.5]])

    def noise(latent):
        return StateDependentNormal(MEAN, latent, STD).sample(seed=KEY) - MEAN

    np.testing.assert_allclose(
        noise(LATENT + other), noise(LATENT) + noise(other), rtol=1e-5, atol=1e-6
    )
    # Each row draws its own W (SB3's per-env matrices): equal latents in
    # two rows give different noise.
    same = jnp.tile(LATENT[:1], (2, 1))
    rows = noise(same)
    assert not np.allclose(rows[0], rows[1])
    # Another seed, another W.
    other_seed = StateDependentNormal(MEAN, LATENT, STD).sample(seed=KEY + 1) - MEAN
    assert not np.allclose(noise(LATENT), other_seed)


def test_noise_over_matrices_has_the_policys_variance() -> None:
    """Over draws of W, latent @ W has variance latent**2 @ std**2: a W
    scaled by the variance instead of the std fails it. 20,000 draws give
    the variance estimate a relative standard error sqrt(2 / n) = 1%: 5%
    is 5 of them."""
    pi = StateDependentNormal(MEAN, LATENT, STD)
    samples, log_probs = pi.sample_and_log_prob(seed=KEY, sample_shape=20_000)
    np.testing.assert_allclose(
        samples.var(axis=0), variance_by_hand() - 1e-6, rtol=0.05
    )
    np.testing.assert_allclose(log_probs, pi.log_prob(samples), rtol=1e-5)


def test_the_variance_trains_the_std_matrix_not_the_features() -> None:
    """SB3 detaches the features from the variance: a gradient reaching
    them would let the policy shrink its noise through its hidden layers."""
    action = jnp.array([[0.7, 1.0], [-0.5, 0.2]])

    def log_prob(latent, std):
        return StateDependentNormal(MEAN, latent, std).log_prob(action).sum()

    by_latent, by_std = jax.grad(log_prob, argnums=(0, 1))(LATENT, STD)
    np.testing.assert_array_equal(by_latent, np.zeros_like(LATENT))
    assert np.all(np.abs(by_std) > 0)


@pytest.mark.parametrize("log_std_init", [0.0, -1.0])
def test_the_actors_std_matrix_spans_its_last_hidden_layer(log_std_init) -> None:
    """Every entry of the matrix starts at exp(log_std_init), so the
    variance at init is exp(2 log_std_init) * sum(latent**2) over the 5
    hidden units, for each action: a matrix over the observation, or one
    log-std per action, gives another."""
    actor = Actor(
        input_architecture=("5", "tanh"),
        action_dim=2,
        continuous=True,
        log_std_init=log_std_init,
        log_std_bounds=None,
        state_dependent_noise=True,
    )
    obs = jax.random.normal(KEY, (4, 3))
    pi = actor.apply(actor.init(KEY, obs), obs)
    assert isinstance(pi, StateDependentNormal)
    assert pi.latent.shape == (4, 5)
    expected = np.exp(2 * log_std_init) * (np.asarray(pi.latent) ** 2).sum(-1)
    np.testing.assert_allclose(
        pi.variance() - 1e-6, np.stack([expected, expected], -1), rtol=1e-5
    )


def test_the_gsde_head_refuses_the_log_std_heads_settings() -> None:
    """log_variance_head shapes a head gSDE replaces: silently ignoring it
    would train another policy than the one asked for."""
    actor = Actor(
        input_architecture=("5", "tanh"),
        action_dim=2,
        continuous=True,
        log_variance_head=True,
        state_dependent_noise=True,
    )
    with pytest.raises(ValueError, match="log_variance_head"):
        actor.init(KEY, jnp.zeros((1, 3)))

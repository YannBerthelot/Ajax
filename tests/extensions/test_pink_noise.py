"""PinkNoise: colored action noise in place of SAC's white noise.

Contract (Eberhard, Hollenstein, Pinneri and Martius, ICLR 2023, their
pink package; the noise as Timmer and Koenig, A&A 1995, draw it):

- colored_noise's sequences have colorednoise's variance and a power
  spectrum falling as 1 / f^exponent (0 white, 1 pink, 2 red);
- after the warm-up, an env's action is mu + sigma epsilon_t, squashed by
  tanh where the policy squashes its Gaussian, mu and sigma the policy's
  Gaussian at the observation, epsilon_t the step of the env's sequence
  its episode has reached;
- each step moves every env one step further in its sequence; an env
  starts a fresh sequence when its episode ends, or when the episode
  outlasts the sequence (horizon steps), and the other envs keep theirs.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import distrax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ajax import SAC
from ajax.extensions.base import ExtensionContext
from ajax.extensions.exploration import PinkNoise, PinkNoiseState, colored_noise
from ajax.networks.distributions import Squash

KEY = jax.random.PRNGKey(0)
TINY: dict[str, Any] = {
    "actor_architecture": ("8", "relu"),
    "critic_architecture": ("8", "relu"),
    "buffer_size": 64,
    "batch_size": 8,
}


#: The variance of colorednoise's sequences of 1,024 steps, by exponent. Its
#: normalisation, sigma^2 = (4 sum_{k=1}^{511} s_k^2 + s_512^2) / N^2 with
#: s_k = (k / N)^(-exponent / 2), leaves out the constant term s_0 = s_1,
#: which irfft keeps: the variance is
#: (2 s_0^2 + 4 sum_{k=1}^{511} s_k^2 + 2 s_512^2) / (N^2 sigma^2).
VARIANCE = {0.0: 1.0015, 1.0: 1.0734, 2.0: 1.3043}


@pytest.mark.parametrize("exponent", sorted(VARIANCE))
def test_the_noise_has_colorednoises_variance_and_a_one_over_f_spectrum(
    exponent: float,
):
    """Catches a spectrum of the wrong exponent (white for pink, the
    exponent applied to the amplitude rather than the power) and another
    normalisation than the reference's. 4,096 sequences of 1,024 steps:
    their mean square is VARIANCE's within 0.05 (4 sd of the red noise's,
    which its few low frequencies leave the widest), and the log-log slope
    of their mean periodogram is -exponent within 0.1."""
    sequences = np.asarray(colored_noise(KEY, exponent, 1024, 4096))
    assert sequences.shape == (1024, 4096)
    assert abs(np.mean(sequences**2) - VARIANCE[exponent]) < 0.05
    power = np.mean(np.abs(np.fft.rfft(sequences, axis=0)) ** 2, axis=1)
    frequencies = np.fft.rfftfreq(1024)
    slope = np.polyfit(np.log(frequencies[1:]), np.log(power[1:]), 1)[0]
    assert abs(slope + exponent) < 0.1


def bound(n_envs: int = 2, horizon: int = 8) -> tuple[Any, Any]:
    agent = SAC(
        "Pendulum-v1",
        n_envs=n_envs,
        **TINY,
        extensions=(PinkNoise(horizon=horizon),),
    )
    loop, context = agent.make_context(1)
    (extension,) = loop.extensions.extensions
    state = agent.init(KEY, context)
    return extension, state.replace(ext_state=(extension.init_state(state, KEY),))


@pytest.mark.parametrize(
    "squash, expected",
    [(Squash, np.tanh(0.3 + 0.5 * np.array([0.2, 1.3]))), (None, [0.4, 0.95])],
    ids=["squashed (SAC)", "unsquashed (IQL)"],
)
def test_the_action_is_the_gaussian_at_the_sequences_step(
    squash: Any, expected: Any
) -> None:
    """Catches white noise drawn in place of the sequence's, one env's step
    read for another, the noise added after the squashing, sigma left out,
    or an unsquashed policy squashed (or refused). The policy is
    N(0.3, 0.5^2) at any observation; env 0 has reached step 2 of its
    sequence, env 1 step 5: 0.3 + 0.5 x 0.2 = 0.4, 0.3 + 0.5 x 1.3 = 0.95."""
    extension, state = bound()

    def policy(variables: Any, obs: jax.Array) -> Any:
        gaussian = distrax.Normal(jnp.full((obs.shape[0], 1), 0.3), 0.5)
        return gaussian if squash is None else squash(gaussian)

    actor = state.actor_state.replace(apply_fn=policy)
    state = state.replace(actor_state=actor)
    noise = jnp.arange(16.0).reshape(2, 8, 1) / 10.0
    ext_state = PinkNoiseState(noise, jnp.array([2, 5]))
    obs = {"observations": jnp.zeros((2, 3))}
    context = ExtensionContext(step=jnp.asarray(0), rng=KEY)
    actions = extension.action(state, ext_state, obs, KEY, context)
    # epsilon: noise[0, 2] = 0.2, noise[1, 5] = 1.3.
    np.testing.assert_allclose(actions[:, 0], expected, rtol=1e-6)


def steps(*ended: bool) -> SimpleNamespace:
    column = jnp.asarray(ended, jnp.float32)[:, None]
    return SimpleNamespace(terminated=column, truncated=jnp.zeros_like(column))


def test_an_env_starts_a_fresh_sequence_when_its_episode_ends():
    """Catches every env's sequence renewed at one env's end, or none: env
    0's episode ends, env 1's goes on, one step further in its sequence."""
    extension, state = bound()
    ext_state = PinkNoiseState(state.ext_state[0].noise, jnp.array([3, 3]))
    context = ExtensionContext(step=jnp.asarray(4), rng=jax.random.fold_in(KEY, 1))
    after = extension.after_collect(state, ext_state, steps(True, False), context)
    np.testing.assert_array_equal(after.step, [0, 4])
    assert not np.allclose(after.noise[0], ext_state.noise[0])
    np.testing.assert_array_equal(after.noise[1], ext_state.noise[1])


def test_an_episode_outlasting_its_sequence_starts_a_fresh_one():
    """Catches a sequence read past its end (an out-of-bounds index clamps
    to its last step, a constant action noise): with horizon 8, the step
    after step 7 starts a fresh sequence at 0."""
    extension, state = bound(horizon=8)
    ext_state = PinkNoiseState(state.ext_state[0].noise, jnp.array([7, 6]))
    context = ExtensionContext(step=jnp.asarray(8), rng=jax.random.fold_in(KEY, 2))
    after = extension.after_collect(state, ext_state, steps(False, False), context)
    np.testing.assert_array_equal(after.step, [0, 7])
    assert not np.allclose(after.noise[0], ext_state.noise[0])
    np.testing.assert_array_equal(after.noise[1], ext_state.noise[1])

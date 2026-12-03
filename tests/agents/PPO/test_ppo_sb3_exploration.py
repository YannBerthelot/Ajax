"""Two stable-baselines3 behaviours PPO opts into, checked on the rollout it
collects (SB3 2.9.2 as the spec):

- GSDE(sample_freq=n): each env's exploration matrix W is drawn at every
  rollout's start and again whenever the rollout's step count is a multiple
  of n (common/on_policy_algorithm.py:189-197), and kept in between;
- action_units="env": the Gaussian's sample reaches the env only clipped to
  its box (:213-216), not mapped from [-1, 1] onto it.

The env shows one constant observation and pays the action it received, so
a rollout's rewards are the executed actions, and under gSDE a period's
actions repeat (the same state, the same W: the same mean + latent @ W).
"""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ajax.agents.PPO.PPO import PPO
from ajax.extensions.base import ExtensionContext
from ajax.extensions.exploration import GSDE
from tests.probing import envs

LOW, HIGH = -2.0, 3.0


def paid_action() -> envs.Spec:
    """Box(-2, 3) actions; every step pays the action the env received."""

    def transition(st, a, key):
        return st.replace(s=st.s + 1), jnp.asarray(a, jnp.float32).reshape(-1)[0], False

    def obs(st):
        return jnp.ones(1, jnp.float32)

    return envs.Spec("paid_action", transition, obs, box=(LOW, HIGH, 1), limit=100)


def rollout(n_steps: int, **ppo_args):
    """The one rollout (n_steps, n_envs=2) a PPO run of that length collects."""
    env, params = paid_action().make()
    agent = PPO(
        env,
        env_params=params,
        n_envs=2,
        n_steps=n_steps,
        batch_size=n_steps,
        n_epochs=1,
        normalize_observations=False,
        normalize_rewards=False,
        expose_recent_rollout=True,
        **ppo_args,
    )
    state, *_ = agent.train(seed=0, n_timesteps=2 * n_steps, logging_config=None)
    taken = jax.tree.map(lambda x: np.asarray(x)[0], state.last_rollout)
    return taken.action[..., 0], taken.reward[..., 0], taken.log_prob[..., 0]


def test_gsde_keeps_each_envs_noise_for_sample_freq_steps() -> None:
    """Periods of 4 in a rollout of 8: two runs of 4 equal actions per env,
    the runs and the envs different. Noise redrawn every step, or one W for
    every env, fails it."""
    actions, _, log_probs = rollout(8, extensions=(GSDE(sample_freq=4),))
    for env in range(2):
        for period in (slice(0, 4), slice(4, 8)):
            np.testing.assert_allclose(actions[period, env], actions[period, env][0])
            np.testing.assert_allclose(
                log_probs[period, env], log_probs[period, env][0]
            )
        assert actions[0, env] != actions[4, env]
    assert actions[0, 0] != actions[0, 1]


def test_gsde_without_a_sample_freq_keeps_one_noise_per_rollout() -> None:
    """SB3's default sde_sample_freq=-1: W drawn once, at the rollout's start."""
    actions, _, _ = rollout(6, extensions=(GSDE(),))
    np.testing.assert_allclose(actions, np.broadcast_to(actions[:1], actions.shape))


def test_a_new_rollout_restarts_the_periods_on_a_new_key() -> None:
    """After an update at timestep 12 (2 envs, a rollout of 6), steps 0-3
    of the next rollout share a key unseen before and step 4 starts another:
    the periods count from the rollout's start, as SB3's n_steps does, not
    from the run's (which would put step 0 of the rollout mid-period)."""
    gsde = GSDE(sample_freq=4).bind_to_agent(env_args=SimpleNamespace(n_envs=2))
    state = gsde.init_state(
        SimpleNamespace(collector_state=SimpleNamespace(timestep=jnp.int32(0))),
        jax.random.PRNGKey(0),
    )

    def keys(state, start: int, steps: int) -> list:
        return [
            tuple(
                np.asarray(
                    gsde.action_noise_key(
                        state, jax.random.PRNGKey(99), context(start + 2 * k)
                    )
                ).tolist()
            )
            for k in range(steps)
        ]

    def context(step: int) -> ExtensionContext:
        return ExtensionContext(step=jnp.int32(step), rng=jax.random.PRNGKey(7))

    first = keys(state, 0, 6)
    assert len(set(first[:4])) == 1 and len(set(first[4:])) == 1
    assert first[0] != first[4]
    _, state = gsde.post_update(None, state, context(12))
    second = keys(state, 12, 6)
    assert len(set(second[:4])) == 1 and second[3] != second[4]
    assert not set(second) & set(first)


@pytest.mark.parametrize(
    "units, to_env",
    [
        ("env", lambda a: np.clip(a, LOW, HIGH)),
        # The default maps [-1, 1] onto the box: centre 0.5, half-range 2.5.
        ("unit", lambda a: 0.5 + 2.5 * np.clip(a, -1.0, 1.0)),
    ],
)
def test_the_env_receives_the_action_in_the_agents_units(units, to_env) -> None:
    """log_std_init 1 (std e) puts many samples beyond the box: in env units
    they reach it clipped and otherwise unchanged."""
    actions, rewards, _ = rollout(16, action_units=units, log_std_init=1.0)
    assert np.any(actions > HIGH) and np.any(actions < LOW)
    np.testing.assert_allclose(rewards, to_env(actions), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    "args, reason",
    [
        ({"squash": True}, "squash"),
        ({"env_id": "CartPole-v1"}, "discrete"),
        ({"action_units": "box"}, "one of"),
    ],
)
def test_env_units_are_refused_where_an_action_stays_in_unit_units(args, reason):
    """A squashed policy's tanh never leaves [-1, 1]: in env units it could
    not reach most of Pendulum's torque."""
    kwargs = {"env_id": "Pendulum-v1", "action_units": "env", **args}
    with pytest.raises(ValueError, match=reason):
        PPO(**kwargs)

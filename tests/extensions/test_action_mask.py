"""ActionMask: invalid-action masking for discrete policies.

Contract (Huang and Ontanon, "A Closer Look at Invalid Action Masking in
Policy Gradient Algorithms", FLAIRS 2022; ajax.extensions.masking):

- The logits of the actions the mask marks illegal are replaced by a large
  negative number before the softmax, so an illegal action has probability
  zero, the legal ones keep their relative weights (they renormalise), and
  the entropy is over the legal actions alone. Sampling, the greedy action,
  log-probabilities and entropy all read that one masked distribution.
- The mask is a function of the environment's own observation, given to the
  extension. It joins the observation as raw columns, so every stored row
  carries the mask it was collected under, and the update's log-probabilities
  read that same mask, not one recomputed from another state.
- It runs on discrete agents with a stochastic policy over the observation
  (PPO, APO, REINFORCE, UDRL); continuous actions and value-based agents
  (DQN) are refused with MissingCapability.

Oracles: hand-computed probabilities and entropies, the task's own
legal-action rule (tests/environments/masked_choice.py), and its best legal
return, worked out by hand.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ajax import DQN, PPO
from ajax.extensions.capabilities import MissingCapability
from ajax.extensions.masking import ActionMask
from ajax.logging.wandb_logging import LoggingConfig
from ajax.networks.distributions import masked_categorical
from tests.environments import masked_choice

NET = ("16", "relu")


# -- The masked distribution ----------------------------------------------------


def test_an_illegal_action_gets_probability_zero_and_the_rest_renormalise():
    """Weights 1, 2, 3, 4 with action 1 illegal: 1/8, 0, 3/8, 4/8. A bug
    that zeroes the illegal probability without renormalising leaves the
    legal ones summing to 8/10."""
    logits = jnp.log(jnp.array([1.0, 2.0, 3.0, 4.0]))
    pi = masked_categorical(logits, jnp.array([True, False, True, True]))
    np.testing.assert_allclose(pi.probs, [1 / 8, 0.0, 3 / 8, 4 / 8], atol=1e-7)


def test_the_entropy_is_over_the_legal_actions_alone():
    """Equal logits over four actions, two of them legal: a uniform choice
    of two, entropy ln 2, not ln 4 (the unmasked one)."""
    pi = masked_categorical(jnp.zeros(4), jnp.array([False, True, False, True]))
    np.testing.assert_allclose(pi.entropy(), math.log(2), rtol=1e-6)


def test_the_greedy_action_skips_an_illegal_action_with_the_largest_logit():
    pi = masked_categorical(jnp.array([5.0, 9.0, 1.0]), jnp.array([True, False, True]))
    assert int(pi.mode()) == 0


def test_an_illegal_action_is_never_sampled():
    """10,000 draws with the illegal action's logit far above the others':
    unmasked it would be drawn almost every time."""
    pi = masked_categorical(jnp.array([0.0, 10.0, 0.0]), jnp.array([True, False, True]))
    draws = pi.sample(seed=jax.random.PRNGKey(0), sample_shape=(10_000,))
    assert not (draws == 1).any()
    assert pi.log_prob(1) < -1e6


# -- On an agent ------------------------------------------------------------------


def _ppo(**kwargs):
    env, params = masked_choice.make()
    setting = {
        "env_id": env,
        "env_params": params,
        "n_envs": 2,
        "n_steps": 16,
        "actor_architecture": NET,
        "critic_architecture": NET,
        "extensions": (ActionMask(masked_choice.legal_actions),),
    }
    setting.update(kwargs)
    return PPO(**setting)


@pytest.mark.parametrize("normalised", [False, True])
def test_collection_never_takes_an_illegal_action_and_stores_its_mask(normalised):
    """Every collected row's action is legal under the task's rule at its own
    observation, and the row's observation carries that mask in its last
    columns (the stored mask the update reads), raw where the agent stores
    its observations normalised. A mask applied only at evaluation, read from
    the wrong columns, or normalised with the observation, fails."""
    agent = _ppo(expose_recent_rollout=True, normalize_observations=normalised)
    state, _ = agent.train(seed=0, n_timesteps=64, logging_config=None)
    rollout = state.last_rollout
    raw = np.asarray(rollout.raw_obs)
    legal = np.asarray(masked_choice.legal_actions(raw))
    actions = np.asarray(rollout.action).astype(int).reshape(legal.shape[:-1])
    taken = np.take_along_axis(legal, actions[..., None], axis=-1)
    assert taken.all()
    stored = np.asarray(rollout.obs)[..., -masked_choice.N_ACTIONS :]
    np.testing.assert_array_equal(stored, legal.astype(np.float32))


@pytest.mark.parametrize("share_encoder", [False, True])
def test_the_update_reads_the_mask_the_rollout_was_collected_under(share_encoder):
    """With the actor's learning rate at 0 the update's policy is the one that
    acted, so it recomputes each stored log-probability exactly and nothing
    clips at clip_range 1e-4 (tests/agents/PPO/test_ppo_metrics.py's frozen
    actor). An update that ignores the mask, or rebuilds it from another
    state, computes other log-probabilities and clips; a shared encoder's
    update reads the policy off the features alone, the path most likely to
    drop the mask."""
    agent = _ppo(
        share_encoder=share_encoder,
        n_epochs=2,
        batch_size=32,
        actor_learning_rate=0.0,
        clip_range=1e-4,
    )
    logging = LoggingConfig(log_frequency=32, backends=())
    _, out = agent.train(seed=[0], n_timesteps=128, logging_config=logging)
    clip = np.asarray(out["policy/clip_fraction"])
    assert clip.size >= 4 and (clip == 0).all(), clip


def test_ppo_learns_the_best_legal_policy_where_the_illegal_action_pays_most():
    """The illegal action pays 100, the most: an agent ignoring the mask
    learns to take it. Masked, PPO's greedy evaluation takes action 0 on
    every even step and the forced action 1 on the odd ones, a return of 2
    (masked_choice.BEST_LEGAL_RETURN), never more."""
    agent = _ppo(
        n_envs=4, n_epochs=1, num_minibatches=1, ent_coef=0.0, actor_learning_rate=3e-3
    )
    logging = LoggingConfig(log_frequency=4096, backends=())
    _, out = agent.train(seed=[0], n_timesteps=4096, logging_config=logging)
    returns = np.asarray(out["Eval/episodic mean reward"])
    np.testing.assert_allclose(returns[..., -1], masked_choice.BEST_LEGAL_RETURN)


# -- Refusals -----------------------------------------------------------------------


def test_a_continuous_action_agent_is_refused():
    with pytest.raises(MissingCapability, match="discrete_actions"):
        PPO(
            "Pendulum-v1",
            n_envs=1,
            extensions=(ActionMask(lambda obs: obs > 0),),
        )


def test_a_value_based_agent_is_refused():
    """DQN's epsilon and warm-up draws are uniform over every action, which
    the mask does not reach yet: refused, rather than half masked."""
    env, params = masked_choice.make()
    with pytest.raises(MissingCapability, match="policy_density"):
        DQN(
            env,
            env_params=params,
            extensions=(ActionMask(masked_choice.legal_actions),),
        )


def test_a_mask_of_the_wrong_width_is_refused():
    """A mask over two of the task's three actions would silently mask the
    wrong columns."""
    with pytest.raises(ValueError, match="3 actions"):
        agent = _ppo(extensions=(ActionMask(lambda obs: obs[..., :2] > 0.5),))
        agent.train(seed=0, n_timesteps=16, logging_config=None)

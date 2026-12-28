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
  (PPO, APO, REINFORCE, UDRL) and on the greedy Q-network agents (DQN, PQN);
  continuous actions are refused with MissingCapability.
- On a Q-network agent the mask reaches every action choice and the target:
  the greedy action is the argmax over the legal actions' values, the
  epsilon and warm-up draws are uniform over the legal actions, and the
  bootstrap's max over next actions reads the legal next actions alone,
  under the mask the next observation carries in its stored columns.

Oracles: hand-computed probabilities and entropies, the task's own
legal-action rule (tests/environments/masked_choice.py), a hand-set Q table,
binomial bounds on uniform draws, and the task's best legal return, worked
out by hand.
"""

from __future__ import annotations

import math

import flax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ajax import DQN, PPO, PQN
from ajax.agents.DQN.DQN import compute_dqn_td_target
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


def test_a_mask_of_the_wrong_width_is_refused():
    """A mask over two of the task's three actions would silently mask the
    wrong columns."""
    with pytest.raises(ValueError, match="3 actions"):
        agent = _ppo(extensions=(ActionMask(lambda obs: obs[..., :2] > 0.5),))
        agent.train(seed=0, n_timesteps=16, logging_config=None)


# -- On a Q-network agent (DQN, PQN) ---------------------------------------------


def _value_agent(cls, **kwargs):
    env, params = masked_choice.make()
    setting = {
        "env_id": env,
        "env_params": params,
        "n_envs": 4,
        "architecture": NET,
        "extensions": (ActionMask(masked_choice.legal_actions),),
    }
    if cls is PQN:
        setting.update({"n_steps": 16, "num_minibatches": 2, "n_epochs": 1})
    setting.update(kwargs)
    return cls(**setting)


def _collected(cls, n_timesteps, **kwargs):
    """The (observations, actions) of every row the agent collected: DQN's
    replay, twice the run's size so it never wraps, and PQN's one rollout."""
    if cls is PQN:
        n_steps = n_timesteps // 4  # the one rollout of 4 envs
        agent = _value_agent(cls, expose_recent_rollout=True, n_steps=n_steps, **kwargs)
        state, _ = agent.train(seed=0, n_timesteps=n_timesteps, logging_config=None)
        rollout = state.last_rollout
        return np.asarray(rollout.obs), np.asarray(rollout.action)
    agent = _value_agent(cls, buffer_size=2 * n_timesteps, **kwargs)
    state, _ = agent.train(seed=0, n_timesteps=n_timesteps, logging_config=None)
    rows = jax.tree.map(lambda x: np.asarray(x[0]), state.collector_state.buffer_state)
    written = int(rows.current_index)
    experience = rows.experience
    return experience["obs"][:, :written], experience["action"][:, :written]


def _assert_legal_and_uniform(observations, actions):
    """Every action legal under the mask its row stores (the observation's
    last columns), and on even steps, where actions 0 and 1 are legal, action
    0 drawn half the time. n even-step draws: the fraction's standard
    deviation is sqrt(1/4 / n); 5 of them bound a fair draw's fraction (one
    failure in about two million runs). A draw over all three actions that
    then moves an illegal one to a legal one gives action 0 a third of the
    time, more than 5 deviations off for n of a few hundred."""
    legal = observations[..., -masked_choice.N_ACTIONS :] > 0.5
    actions = actions.astype(int).reshape(legal.shape[:-1])
    assert np.take_along_axis(legal, actions[..., None], axis=-1).all()
    even = legal[..., 0]
    n = int(even.sum())
    assert n >= 400, n
    share = float((actions[even] == 0).mean())
    assert abs(share - 0.5) < 5 * math.sqrt(0.25 / n), (share, n)


def test_dqn_warm_up_draws_are_uniform_over_the_legal_actions():
    """Every step before learning_starts is a warm-up draw. A draw over every
    action takes the illegal action a third of the time."""
    _assert_legal_and_uniform(*_collected(DQN, 1024, learning_starts=4096))


@pytest.mark.parametrize("cls", [DQN, PQN])
def test_epsilon_draws_are_uniform_over_the_legal_actions(cls):
    """Epsilon held at 1, every step is an epsilon draw (no warm-up: DQN
    learns from step 0)."""
    exploring = {"epsilon_start": 1.0, "epsilon_end": 1.0}
    if cls is DQN:
        exploring.update({"learning_starts": 0, "batch_size": 8})
    _assert_legal_and_uniform(*_collected(cls, 1024, **exploring))


def _q_state_with_values(cls, values):
    """The agent's Q-network at init with its output layer, the one layer
    with a bias per action (the hidden ones have 16), set to give the values
    whatever the observation (kernel 0, bias values), online and target
    alike: a hand-set Q table."""
    agent = _value_agent(cls)
    state = agent.init(jax.random.PRNGKey(0), agent.make_context(1)[1])
    q_state = state.actor_state
    params = flax.core.unfreeze(q_state.params)
    heads = [
        layer
        for layer in params["params"].values()
        if "bias" in layer and layer["bias"].shape == (masked_choice.N_ACTIONS,)
    ]
    assert len(heads) == 1
    heads[0]["kernel"] = jnp.zeros_like(heads[0]["kernel"])
    heads[0]["bias"] = jnp.asarray(values, jnp.float32)
    return q_state.replace(params=params, target_params=params)


def _network_inputs(steps):
    """The task's observations at the given steps as the agent's networks
    read them: the mask joined as the last columns."""
    obs = jnp.stack([masked_choice.observation_at(t) for t in steps])
    legal = masked_choice.legal_actions(obs).astype(jnp.float32)
    return jnp.concatenate([obs, legal], axis=-1)


@pytest.mark.parametrize("cls", [DQN, PQN])
def test_the_greedy_action_is_the_best_legal_one(cls):
    """Q = (3, 2, 50) everywhere: the illegal action 2 has the largest value.
    Greedy picks action 0 on even steps (0 and 1 legal) and the forced
    action 1 on odd ones, never 2."""
    q_state = _q_state_with_values(cls, [3.0, 2.0, 50.0])
    observations = _network_inputs(range(4))
    pi = q_state.apply_fn(q_state.params, observations)
    np.testing.assert_array_equal(np.asarray(pi.mode()), [0, 1, 0, 1])


def test_the_bootstrap_maxes_over_the_legal_next_actions():
    """Q_target = (3, 2, 50) everywhere, gamma 0.5, reward 1, scale 1: an
    even next observation (0 and 1 legal) bootstraps on 3, y = 1 + 0.5 x 3 =
    2.5; an odd one (1 alone) on 2, y = 2; a terminated row on nothing, y =
    1. A max over every next action gives 1 + 0.5 x 50 = 26."""
    q_state = _q_state_with_values(DQN, [3.0, 2.0, 50.0])
    next_observations = _network_inputs((2, 1, 3))
    dones = jnp.array([[0.0], [0.0], [1.0]])
    rewards = jnp.ones((3, 1))
    target, next_actions, next_values = compute_dqn_td_target(
        q_state, next_observations, dones, rewards, gamma=0.5, reward_scale=1.0
    )
    np.testing.assert_allclose(np.asarray(target), [[2.5], [2.0], [1.0]])
    np.testing.assert_array_equal(np.asarray(next_actions), [[0], [1], [1]])
    np.testing.assert_allclose(np.asarray(next_values), [[3.0], [2.0], [2.0]])


def test_dqn_learns_the_best_legal_policy_where_the_illegal_action_pays_most():
    """The illegal action pays 100: a DQN whose greedy action or target
    reads it learns to want it, and its evaluation takes it. Masked, the
    greedy evaluation takes action 0 on every even step and action 1 on the
    odd ones: a return of 2 (masked_choice.BEST_LEGAL_RETURN)."""
    agent = _value_agent(
        DQN,
        n_envs=8,
        learning_starts=64,
        batch_size=32,
        train_frequency=1,
        target_update_interval=8,
        learning_rate=1e-2,
    )
    logging = LoggingConfig(log_frequency=1024, backends=())
    _, out = agent.train(seed=[0], n_timesteps=1024, logging_config=logging)
    returns = np.asarray(out["Eval/episodic mean reward"])
    np.testing.assert_allclose(returns[..., -1], masked_choice.BEST_LEGAL_RETURN)

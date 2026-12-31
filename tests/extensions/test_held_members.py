"""HeldMembers: member actors held for whole episodes beside SAC.

Contract (the ensemble-diversity study's committed-exploration draft,
"What Ajax needs", approved 2026-12-28; bootstrapped DQN's acting, Osband et
al., NeurIPS 2016; randomized priors, Osband, Aslanides and Cassirer,
NeurIPS 2018):

- each env's training episode runs one actor from its first step to its
  end: the agent's own with probability scored_share, else a member drawn
  uniformly; it is drawn again only when the episode ends, and the records
  name the actor each ended episode ran;
- after the warm-up an env executes its actor's sample (the step's own
  action for the agent's actor); the warm-up's steps are unchanged;
- member k regresses Q_k = f_k + beta p_k, its prior p_k fixed and its own,
  on its own target r + gamma (1 - d)(Qbar_k(s', a') - alpha_k log pi_k),
  a' ~ pi_k(s'), Qbar_k with the same prior;
- each member steps its own temperature towards SAC's target entropy;
- without member critics, each member's actor ascends the agent's critics;
- a run saved and restored trains on as one uninterrupted run.
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from typing import Any

import distrax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ajax import SAC
from ajax.agents.recurrent import actor_dist
from ajax.checkpoint import restore_into, save_checkpoint
from ajax.controller import ActingState
from ajax.environments.action_stage import apply_action_extensions
from ajax.environments.interaction import ActionPipelineResult
from ajax.extensions.base import ExtensionContext
from ajax.extensions.classification import HLGaussCritic
from ajax.extensions.held_members import HeldMembers
from ajax.networks.distributions import Deterministic, Squash, latent

KEY = jax.random.PRNGKey(0)
TINY: dict[str, Any] = {
    "actor_architecture": ("8", "relu"),
    "critic_architecture": ("8", "relu"),
    "buffer_size": 256,
    "batch_size": 8,
    "num_critics": 3,
    "ensemble_target": "mean",
}


def held(n_envs: int = 1, alpha_init: float = 1.0, **options: Any) -> tuple[Any, Any]:
    """The bound extension and a fresh SAC state holding its state."""
    extension = HeldMembers(num_members=3, capacity=4, **options)
    agent = SAC(
        "Pendulum-v1",
        n_envs=n_envs,
        alpha_init=alpha_init,
        **TINY,
        extensions=(extension,),
    )
    loop, context = agent.make_context(1)
    state = agent.init(KEY, context)
    (bound,) = loop.extensions.extensions
    return bound, state.replace(ext_state=(bound.init_state(state, KEY),))


def ended(*flags: bool) -> SimpleNamespace:
    """A step's transition: the envs whose episode it ended."""
    column = jnp.asarray(flags, jnp.float32)[:, None]
    return SimpleNamespace(terminated=column, truncated=jnp.zeros_like(column))


def at(step: int) -> ExtensionContext:
    return ExtensionContext(step=jnp.asarray(step), rng=jax.random.fold_in(KEY, step))


# -- Held acting ----------------------------------------------------------------
def test_each_episode_keeps_the_actor_drawn_at_its_start():
    """Catches an actor drawn afresh at every step (the per-step choice the
    study compares against) or at another env's end. Env 0's episodes end at
    every step, the others' never: their actors stay, env 0's vary, and each
    record names the actor its episode ran."""
    extension, state = held(n_envs=3)
    ext_state = state.ext_state[0]
    first = np.asarray(ext_state.acting)
    seen = []
    for step in range(1, 41):
        ran = int(ext_state.acting[0])
        ext_state = extension.after_collect(
            state, ext_state, ended(True, False, False), at(step)
        )
        slot = (step - 1) % extension.capacity
        assert int(ext_state.records.columns["actor"][slot]) == ran
        assert int(ext_state.records.columns["end_step"][slot]) == step
        seen.append(int(ext_state.acting[0]))
        np.testing.assert_array_equal(ext_state.acting[1:], first[1:])
    assert len(set(seen)) > 1
    assert int(ext_state.records.count) == 40


def test_the_draw_runs_the_agent_at_its_share_and_the_members_uniformly():
    """Catches the share inverted, or a member never drawn (an exclusive
    bound off by one). 40,000 draws at a share of 0.3: the agent's actor
    (index 10) 0.3 +- 4 sd (0.0092), each member 0.07 +- 4 sd (0.0051)."""
    extension = dataclasses.replace(
        HeldMembers(num_members=10, scored_share=0.3),
        env_args=SimpleNamespace(n_envs=40_000),
    )
    shares = np.bincount(np.asarray(extension.draw(KEY)), minlength=11) / 40_000
    assert shares.size == 11
    assert abs(shares[10] - 0.3) < 0.0092
    np.testing.assert_allclose(shares[:10], 0.07, atol=0.0051)


def marked_members(state: Any, extension: HeldMembers) -> Any:
    """state with member k's actor acting k + 1 at any observation."""
    members = state.ext_state[0].members
    actor = members.actor.replace(
        apply_fn=lambda variables, obs: Deterministic(
            jnp.broadcast_to(variables["marker"], (obs.shape[0], 1))
        ),
        params={"marker": jnp.arange(1.0, extension.num_members + 1)},
    )
    return members.replace(actor=actor)


def stage_step(acting: list[int], uniform: bool) -> jax.Array:
    """One collection step through the action stage, each env's episode run
    by acting's actor; the step's own action 0."""
    extension, state = held(n_envs=len(acting))
    ext_state = state.ext_state[0]
    ext_state = ext_state.replace(
        members=marked_members(state, extension),
        acting=jnp.asarray(acting, jnp.int32),
    )
    state = state.replace(ext_state=(ext_state,))

    def pipeline(agent_state, acting, raw_obs, rng, uniform, mix_key, action_key):
        zero = jnp.zeros((len(acting.obs), 1))
        return ActionPipelineResult(env_action=zero, policy_action=zero)

    staged = apply_action_extensions(pipeline, (extension,), len(acting), 100)
    obs = jnp.zeros((len(acting), 3))
    acting_state = ActingState(obs, jnp.zeros(len(acting), bool), jnp.asarray(0))
    result = staged(state, acting_state, None, KEY, jnp.asarray(uniform), KEY, KEY)
    return result.env_action[:, 0]


def test_after_the_warmup_each_env_executes_its_episodes_actor():
    """Catches the agent's action executed for a member's episode, members
    swapped, or one env's actor applied to all: members 0 to 2 act 1 to 3,
    index 3 is the agent's own action (0)."""
    np.testing.assert_array_equal(stage_step([3, 1, 0, 2], False), [0, 2, 1, 3])


def test_the_warmups_steps_are_left_as_they_are():
    np.testing.assert_array_equal(stage_step([1, 2], True), [0, 0])


# -- The members' learning --------------------------------------------------------
#: The hand-made members' critic and prior weights, beta, gamma, the reward.
W, P = jnp.array([1.0, 2.0, 3.0]), jnp.array([0.5, -1.0, 2.0])
BETA, GAMMA, REWARD = 3.0, 0.5, 1.0
#: The agent's own target, which the members pass on as it is.
TARGET = jnp.zeros(())


def linear_member_critics(state: Any) -> Any:
    """Member critics f_k(s, a) = w_k sum(s), priors p_k(s, a) = p_k sum(s),
    whatever the action."""
    members = state.ext_state[0].members

    def linear(variables: Any, x: jax.Array) -> jax.Array:
        return (variables["w"] * x[:, :3].sum(-1, keepdims=True))[None]

    params = {"w": W}
    opt_state = jax.vmap(members.critic.tx.init)(params)
    critic = members.critic.replace(
        apply_fn=linear, params=params, target_params=params, opt_state=opt_state
    )
    return members.replace(critic=critic, prior={"w": P})


def batch_dict(rows: int = 4) -> dict:
    obs, column = jnp.ones((rows, 3)), jnp.zeros((rows, 1))
    return {
        "observations": obs,
        "actions": column,
        "next_observations": obs,
        "rewards": column + REWARD,
        "dones": column,
        "gamma": GAMMA,
        "reward_scale": 1.0,
    }


def test_each_member_regresses_on_its_own_target_with_its_prior():
    """Catches the prior left out online or in the target, an unscaled
    prior, and one shared target. sum(s) = sum(s') = 3, alpha ~ 0, the target
    params the online ones: Q_k = 3 (w_k + beta p_k) = 7.5, -3, 27, and
    y_k = 1 + 0.5 Q_k, so the members' mean squared error is
    mean((0.5 Q_k - 1)^2) = mean(2.75^2, 2.5^2, 12.5^2)."""
    extension, state = held(alpha_init=1e-30, critic_prior_scale=BETA)
    ext_state = state.ext_state[0].replace(members=linear_member_critics(state))
    context = at(1)
    _, metrics, _ = extension.on_target(state, ext_state, batch_dict(), TARGET, context)
    expected = np.mean(np.square([2.75, 2.5, 12.5]))
    np.testing.assert_allclose(metrics["held_members/critic_loss"], expected, rtol=1e-5)


def test_each_members_prior_is_its_own_and_stays_fixed():
    """Catches a prior the optimiser steps or the Polyak average moves, and
    members sharing one prior (one key for all)."""
    extension, state = held()
    before = state.ext_state[0]
    _, _, after = extension.on_target(state, before, batch_dict(8), TARGET, at(1))
    for old, new in zip(
        jax.tree.leaves(before.members.prior),
        jax.tree.leaves(after.members.prior),
        strict=True,
    ):
        np.testing.assert_array_equal(old, new)
    kernel = next(
        leaf
        for path, leaf in jax.tree_util.tree_leaves_with_path(before.members.prior)
        if "kernel" in jax.tree_util.keystr(path)
    )
    assert not np.allclose(kernel[0], kernel[1])


def test_each_member_steps_its_own_temperature_towards_sacs_target_entropy():
    """Catches one temperature for all members, a temperature stepped the
    wrong way or not at all. Member 0's policy, tanh N(0, e^-5), has entropy
    about 1.42 - 5 < -1, SAC's target for Pendulum's one action, so its
    temperature rises from 1; the others', tanh N(0, 1) (entropy about
    0.7), fall."""
    extension, state = held()
    members = state.ext_state[0].members

    def normal(variables: Any, obs: jax.Array) -> Squash:
        scale = jnp.exp(variables["log_std"]) * jnp.ones((obs.shape[0], 1))
        return Squash(distrax.Normal(jnp.zeros_like(scale), scale))

    params = {"log_std": jnp.array([-5.0, 0.0, 0.0])}
    actor = members.actor.replace(
        apply_fn=normal,
        params=params,
        opt_state=jax.vmap(members.actor.tx.init)(params),
    )
    before = state.ext_state[0].replace(members=members.replace(actor=actor))
    _, _, after = extension.on_target(state, before, batch_dict(64), TARGET, at(1))
    alphas = np.exp(np.asarray(after.members.temperature.params["log_alpha"]))
    assert alphas[0] > 1.0
    assert np.all(alphas[1:] < 1.0)


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_without_member_critics_the_members_ascend_the_agents_critics(sign: float):
    """Catches members ascending nothing, or critics of their own, under HS's
    variant: the agent's critics value an action sign * a, so one step moves
    every member's mean action that way."""
    extension, state = held(alpha_init=1e-6, member_critics=False)
    critic = state.critic_state.replace(
        apply_fn=lambda variables, x: jnp.broadcast_to(
            sign * x[None, :, -1:], (3, x.shape[0], 1)
        )
    )
    state = state.replace(critic_state=critic)
    before = state.ext_state[0]
    assert before.members.critic is None
    _, _, after = extension.on_target(state, before, batch_dict(64), TARGET, at(1))

    def means(members: Any) -> np.ndarray:
        def mean(actor: Any) -> jax.Array:
            return latent(actor_dist(actor, actor.params, jnp.ones((1, 3)))).mean()

        return np.asarray(jax.vmap(mean)(members.actor)).ravel()

    assert np.all(sign * (means(after.members) - means(before.members)) > 0)


def test_member_critics_beside_a_critic_head_are_refused():
    """Catches member critics built with HL-Gauss's logits as the agent's yet
    regressing by the squared error of their decoded values, the loss the
    head replaces. Without member critics the members score by the agent's."""
    head = HLGaussCritic(v_min=-10.0, v_max=10.0, num_bins=11)
    agent = SAC("Pendulum-v1", **TINY, extensions=(HeldMembers(num_members=2), head))
    with pytest.raises(ValueError, match="member_critics=False"):
        agent.make_context(1)
    members = HeldMembers(num_members=2, member_critics=False)
    SAC("Pendulum-v1", **TINY, extensions=(members, head)).make_context(1)


# -- Resuming -------------------------------------------------------------------
def test_a_saved_and_restored_run_trains_on_as_one_run(tmp_path: Any):
    """Catches a member state, an episode's actor or the records dropped by
    the checkpoint (the study saves and restores every 50,000 steps)."""
    agent = SAC(
        "Pendulum-v1",
        **TINY,
        learning_starts=32,
        replay_on_host=True,
        extensions=(HeldMembers(num_members=2, capacity=4),),
    )
    run: dict[str, Any] = {"seed": 0, "total_timesteps": 80, "logging_config": None}
    whole, _ = agent.train(n_timesteps=80, seed=0, logging_config=None)
    first, _ = agent.train(n_timesteps=40, **run)
    path = str(tmp_path / "held.ckpt")
    save_checkpoint(first, path)
    skeleton, _ = agent.train(n_timesteps=0, **run)
    resumed, _ = agent.train(
        n_timesteps=40, initial_state=restore_into(skeleton, path), **run
    )
    for a, b in zip(
        jax.tree.leaves(whole.ext_state),
        jax.tree.leaves(resumed.ext_state),
        strict=True,
    ):
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6)

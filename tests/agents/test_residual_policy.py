"""Residual RL (ResidualPolicy) on the agents whose critics score executed
actions: collection executes ``clip(a_expert + scale·a_pi)`` and stores it,
the critics and the actor score it (that the agents learn the residual is
tests/probing's)."""

from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ajax import APG, SAC, UDRL
from ajax.agents.recurrent import q_values
from ajax.agents.SAC.SAC import compute_soft_policy_loss, sample_next_actions
from ajax.agents.TD3.TD3 import compute_td3_td_target
from ajax.controller import executed_action_maps
from ajax.extensions.capabilities import MissingCapability
from ajax.extensions.expert import ImitationLoss, JSRLCurriculum, ResidualPolicy
from ajax.extensions.pretrain import ExpertPrefill
from tests.agents.test_agent_contract import CASES
from tests.environments import paid_action

#: The replay agents a residual policy runs on (AVG keeps no replay).
REPLAY = ("SAC", "TD3", "REDQ", "TQC", "CrossQ", "ASAC")


def _one(obs: jax.Array) -> jax.Array:
    """1 in Pendulum's units, half its bound: 0.5 in the agent's."""
    return jnp.ones(obs.shape[:-1] + (1,))


def _agent(name: str, residual: ResidualPolicy, **extra: Any) -> Any:
    case = CASES[name]
    cls: Any = case.cls  # each agent's own keywords
    return cls(
        env_id="Pendulum-v1",
        n_envs=2,
        expert_policy=_one,
        extensions=(residual,),
        **{**case.kwargs, **extra},
    )


def _residual_run(name: str, n_timesteps: int, **extra: Any) -> tuple:
    agent = _agent(name, ResidualPolicy(scale=0.0), **extra)
    return agent.train(seed=0, n_timesteps=n_timesteps, logging_config=None)[0], CASES[
        name
    ]


@pytest.mark.parametrize("name", REPLAY)
def test_at_scale_zero_the_replay_stores_the_experts_executed_action(name):
    """With scale 0 the executed action is the expert's: every row, the
    warm-up's too (the expert stays under the residual), stores it, as its
    a_expert."""
    steps = CASES[name].n_timesteps
    state, _ = _residual_run(name, steps)
    rows = state.collector_state.buffer_state.experience
    stop = steps // 2  # rows per env
    action = np.asarray(rows["action"])[..., :stop, 0]
    np.testing.assert_allclose(action, 0.5, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(rows["a_expert"])[..., :stop, 0], 0.5)


@pytest.mark.parametrize("name", ["SAC", "TD3", "REDQ", "CrossQ", "ASAC"])
def test_the_warm_up_explores_around_the_expert(name):
    """Residual RL acts through the base at every step (Johannink et al.
    2019; Silver et al. 2018): uniform warm-up actions without it restart
    from nothing and trip what the controller holds. Warm-up residuals in
    [-1, 1] at scale 0.25 execute within 0.25 of the expert's 0.5. A bug
    dropping the expert executes uniform actions, far outside that band."""
    steps = CASES[name].kwargs["learning_starts"]
    state = _agent(name, ResidualPolicy(scale=0.25)).train(
        seed=0, n_timesteps=steps, logging_config=None
    )[0]
    rows = state.collector_state.buffer_state.experience
    action = np.asarray(rows["action"])[..., : steps // 2, 0]
    assert np.abs(action - 0.5).max() <= 0.25 + 1e-6
    assert action.std() > 0.05  # the residuals' spread, 0.25 / sqrt(3)


def _untrained_actions(name: str, residual: ResidualPolicy) -> np.ndarray:
    """The untrained policy's actions on four observations, in Pendulum's
    units."""
    agent = _agent(name, residual)
    policy = agent.policy(agent.train(seed=0, n_timesteps=0, logging_config=None))
    obs = jax.random.normal(jax.random.PRNGKey(0), (4, 3))
    return np.asarray(policy.act(obs, policy.reset(4))[0])


@pytest.mark.parametrize("name", [*REPLAY, "IQL", "AVG"])
def test_a_zero_start_acts_as_the_expert(name):
    """Silver et al. 2018: an untrained residual of exactly 0, so learning
    starts from the expert's behaviour. A bug leaving the head random acts
    the expert plus an arbitrary offset."""
    np.testing.assert_allclose(
        _untrained_actions(name, ResidualPolicy(zero_start=True)), 1.0, rtol=1e-5
    )  # the expert's torque


def test_a_zero_start_leaves_tds_target_actor_equal_to_its_actor():
    """TD3 bootstraps on its target actor: left random, the first targets
    read another policy than the one acting."""
    agent = _agent("TD3", ResidualPolicy(zero_start=True))
    actor = agent.train(seed=0, n_timesteps=0, logging_config=None)[0].actor_state
    jax.tree.map(np.testing.assert_array_equal, actor.params, actor.target_params)


def test_without_a_zero_start_the_residual_stays_the_agents_own():
    """The default keeps the agent's reference initialisation."""
    assert not np.allclose(_untrained_actions("SAC", ResidualPolicy()), 1.0)


def test_td3s_actor_scores_the_executed_action():
    """With scale 0 the executed action is the expert's whatever the actor's:
    TD3's actor loss, -Q1(s, executed), has no gradient, and Adam leaves the
    actor where it started."""
    trained, case = _residual_run("TD3", CASES["TD3"].n_timesteps)
    untrained, _ = _residual_run("TD3", 0)
    assert int(np.asarray(trained.actor_state.step).max()) > 0  # it stepped
    jax.tree.map(
        np.testing.assert_array_equal,
        trained.actor_state.params,
        untrained.actor_state.params,
    )


READS_RESIDUAL = ResidualPolicy(scale=0.0, critic_reads_residual=True)


@pytest.mark.parametrize("name", [*REPLAY, "IQL"])
def test_the_replay_can_store_the_residual_for_the_critics(name):
    """Johannink et al. 2019, Algorithm 1, execute ``u_t + pi_H(s_t)`` and store
    ``(s_t, u_t, s_t+1)``; Silver et al. 2018 put the base in the MDP's
    transitions. At scale 0 Pendulum still receives the expert's torque,
    while the rows hold the residuals, none of them the expert's action."""
    steps = CASES[name].n_timesteps
    state = _agent(name, READS_RESIDUAL).train(
        seed=0, n_timesteps=steps, logging_config=None
    )[0]
    np.testing.assert_allclose(
        np.asarray(state.collector_state.env_state.last_u), 1.0, rtol=1e-6
    )
    rows = state.collector_state.buffer_state.experience
    action = np.asarray(rows["action"])[..., : steps // 2, 0]
    assert not np.isclose(action, 0.5).any()


def test_the_critics_read_the_residual_and_the_actor_learns_through_it():
    """Scoring the executed action at scale 0 leaves TD3's actor without a
    gradient (test_td3s_actor_scores_the_executed_action). Reading the
    residual, Q(s, pi(s)) depends on the actor whatever the scale, so it
    moves. A bug mapping the critics' input back to the executed action would
    freeze it."""
    steps = CASES["TD3"].n_timesteps
    trained = _agent("TD3", READS_RESIDUAL).train(
        seed=0, n_timesteps=steps, logging_config=None
    )[0]
    untrained = _agent("TD3", READS_RESIDUAL).train(
        seed=0, n_timesteps=0, logging_config=None
    )[0]
    moved = jax.tree.map(
        lambda a, b: not np.array_equal(a, b),
        trained.actor_state.params,
        untrained.actor_state.params,
    )
    assert any(jax.tree.leaves(moved))


@pytest.mark.parametrize(
    "extension",
    [
        ImitationLoss(_one),
        ExpertPrefill(n_steps=4),
        JSRLCurriculum(schedule="random"),
    ],
    ids=["clones-the-expert", "fills-the-replay", "hands-the-expert-steps"],
)
def test_expert_actions_cannot_meet_critics_reading_residuals(extension):
    """An expert's action is no residual: as the critics' input or the actor's
    target it would mix two spaces, as gain mode's refusal says for gains."""
    with pytest.raises(ValueError, match="critic_reads_residual"):
        SAC(
            env_id="Pendulum-v1",
            n_envs=2,
            expert_policy=_one,
            extensions=(READS_RESIDUAL, extension),
            **CASES["SAC"].kwargs,
        ).train(seed=0, n_timesteps=8, logging_config=None)


@pytest.mark.parametrize("name", ["PPO", "APO"])
def test_a_state_value_critic_has_no_action_to_read(name):
    with pytest.raises(MissingCapability, match="q_critic"):
        _agent(name, READS_RESIDUAL).train(seed=0, n_timesteps=8, logging_config=None)


@pytest.mark.parametrize("name", ["PPO", "APO"])
def test_an_on_policy_agent_executes_the_residual_and_keeps_its_own_sample(name):
    """With scale 0 Pendulum receives the expert's torque (1, its last_u),
    while the rollout keeps the policy's own samples, which the ratio reads,
    and the expert's actions beside them."""
    steps = CASES[name].n_timesteps
    state, _ = _residual_run(name, steps, expose_recent_rollout=True)
    last_u = np.asarray(state.collector_state.env_state.last_u)
    np.testing.assert_allclose(last_u, 1.0, rtol=1e-6)
    rollout = state.last_rollout
    np.testing.assert_allclose(np.asarray(rollout.a_expert), 0.5, rtol=1e-6)
    assert not np.allclose(np.asarray(rollout.action), 0.5)


def test_iql_stores_the_executed_action_and_the_residual_it_fits():
    """IQL's actor fits the actions it chose: its replay keeps them
    (policy_action, uniform residuals during the warm-up) beside the
    executed ones the critics score, the expert's at scale 0."""
    steps = CASES["IQL"].n_timesteps
    state, _ = _residual_run("IQL", steps)
    rows = state.collector_state.buffer_state.experience
    filled = slice(0, steps // 2)
    np.testing.assert_allclose(np.asarray(rows["action"])[..., filled, 0], 0.5)
    assert not np.allclose(np.asarray(rows["policy_action"])[..., filled, 0], 0.5)


def test_udrl_executes_the_residual_and_keeps_its_own_action():
    """UDRL acts through the residual in its own collector: with scale 0
    Pendulum receives the expert's torque, its replay keeps the policy's
    actions, which its actor fits."""
    agent = UDRL(
        "Pendulum-v1",
        n_envs=2,
        n_steps=8,
        batch_size=8,
        n_updates_per_iter=1,
        replay_size=8,
        n_warm_up_episodes=0,
        n_episodes_per_iter=1,
        actor_architecture=("16", "relu"),
        expert_policy=_one,
        extensions=(ResidualPolicy(scale=0.0),),
    )
    state, _ = agent.train(
        seed=0, n_timesteps=32, num_episode_test=1, logging_config=None
    )
    last_u = np.asarray(state.collector_state.env_state.last_u)
    np.testing.assert_allclose(last_u, 1.0, rtol=1e-6)
    replay = jax.tree.map(lambda x: np.asarray(x[0]), state.replay)
    written = [replay.actions[s, : replay.length[s]] for s in replay.writing_slot]
    actions = np.concatenate(written)
    assert actions.size and not np.allclose(actions, 0.5)


def test_apg_differentiates_through_the_residual():
    """APG's rollout runs through the residual: at scale 0 the executed
    action is the expert's whatever the controller's, so the return has no
    gradient and the controller stays where it started; at scale 1 it
    learns."""
    env, params = paid_action.make()

    def half(obs: jax.Array) -> jax.Array:
        return jnp.full(obs.shape[:-1] + (1,), 0.5)

    def run(scale: float, n_timesteps: int) -> Any:
        agent = APG(
            env,
            env_params=params,
            n_envs=2,
            horizon=4,
            actor_architecture=("8", "tanh"),
            pid=None,
            expert_policy=half,
            extensions=(ResidualPolicy(scale=scale),),
        )
        return agent.train(seed=0, n_timesteps=n_timesteps, logging_config=None)[
            0
        ].actor_state.params

    # Two runs build their first parameters in two compiled programs, which
    # can differ in float32's last digits (seen: 2.8e-7 relative, about two
    # steps of float32, on the newest dependencies). "Stays" allows 1e-6;
    # "learns" asks for a move ten times beyond it.
    start = run(0.0, 0)
    jax.tree.map(
        lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-8),
        run(0.0, 32),
        start,
    )
    moved = jax.tree.map(
        lambda a, b: not np.allclose(a, b, rtol=1e-5, atol=1e-7), run(1.0, 32), start
    )
    assert any(jax.tree.leaves(moved))


def _initial(name: str) -> Any:
    """The agent's untrained state on Pendulum, its seed axis dropped."""
    case = CASES[name]
    agent = case.cls(env_id="Pendulum-v1", n_envs=2, **case.kwargs)
    return jax.tree.map(
        lambda x: x[0], agent.train(seed=0, n_timesteps=0, logging_config=None)[0]
    )


def _put(a: jax.Array, a_expert: Any) -> jax.Array:
    """An executed-action function ignoring the policy: a_expert alone."""
    return jnp.zeros_like(a) + a_expert


def test_the_soft_core_scores_executed_actions():
    """SAC's equations (REDQ, TQC, ASAC, CrossQ, AVG read them): the
    bootstrap's next actions and the actor's objective, at the scored
    actions executed_action_maps gives, are the executed ones."""
    state = _initial("REDQ")
    obs, key = jnp.ones((4, 3)), jax.random.PRNGKey(0)
    a_expert = jnp.full((4, 1), 0.25)
    to_executed = executed_action_maps(
        _put, SimpleNamespace(a_expert=a_expert, next_a_expert=-a_expert)
    )
    next_actions, _ = sample_next_actions(
        state.actor_state, obs, key, map_next_actions=to_executed.at_next_obs
    )
    np.testing.assert_array_equal(next_actions, -0.25)
    actor, critic = state.actor_state, state.critic_state
    alpha = jnp.asarray(1.0)
    _, (_, q, _) = compute_soft_policy_loss(
        actor.params, actor, critic, obs, alpha, key, None, jnp.min, to_executed.at_obs
    )
    at_expert = jnp.min(q_values(critic, critic.params, obs, a_expert), axis=0)
    np.testing.assert_allclose(q, at_expert, rtol=1e-6)


def test_td3s_target_scores_the_executed_next_action():
    state = _initial("TD3")
    obs, zeros = jnp.ones((4, 3)), jnp.zeros((4, 1))
    rows = SimpleNamespace(a_expert=zeros, next_a_expert=jnp.full((4, 1), 0.25))
    _, _, next_actions, _ = compute_td3_td_target(
        state.actor_state,
        state.critic_state,
        jax.random.PRNGKey(0),
        obs,
        zeros,
        zeros,
        0.99,
        0.2,
        0.5,
        1.0,
        map_next_actions=executed_action_maps(_put, rows).at_next_obs,
    )
    np.testing.assert_array_equal(next_actions, 0.25)

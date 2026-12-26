"""AVG-specific training tests.

Tests the unique AVG mechanics: the running-average value updates that
AVG uses instead of a target network (update_step_statistics), the order
of its actor and critic steps, the episode ends its target cuts and the
action its actor loss takes. Shared behaviors (loss shapes, updates,
training loop, make_train) are covered by the probing suite and the tiny
runs of ``tests/agents/test_agent_contract.py``.
"""

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import ajax.agents.AVG.AVG as avg_module
from ajax.agents.AVG.AVG import AVG
from ajax.agents.recurrent import q_values
from ajax.environments.interaction import Transition
from ajax.environments.utils import get_state_action_shapes
from ajax.extensions.base import ExtensionStack
from tests.environments import paid_action


def _avg(gymnax_env_config: Any) -> AVG:
    return AVG(
        gymnax_env_config.env,
        env_params=gymnax_env_config.env_params,
        actor_architecture=("64", "relu", "64"),
        critic_architecture=("64", "relu", "64"),
        alpha_init=1.0,
    )


@pytest.fixture
def avg_state(gymnax_env_config):
    agent = _avg(gymnax_env_config)
    return agent.init(jax.random.PRNGKey(0), agent.make_context(1)[1])


@pytest.mark.parametrize(
    "terminated, return_folds, gamma_mean",
    [(0.0, False, 0.99), (1.0, True, 0.0)],
    ids=["running", "terminal"],
)
def test_the_step_statistics_add_each_step(
    gymnax_env_config, avg_state, terminated, return_folds, gamma_mean
):
    """Every step folds its entropy-regularised reward and its discount (0 at
    a termination) into their statistics; only an episode end folds the
    return."""
    observation_shape, action_shape = get_state_action_shapes(gymnax_env_config.env)
    rollout = Transition(
        obs=jnp.ones((gymnax_env_config.n_envs, *observation_shape)),
        action=jnp.ones((gymnax_env_config.n_envs, *action_shape)),
        next_obs=jnp.ones((gymnax_env_config.n_envs, *observation_shape)),
        reward=jnp.array([[1.0]]),
        terminated=jnp.array([[terminated]]),
        truncated=jnp.array([[0.0]]),
        log_prob=jnp.array([[-1.0]]),
    )
    agent = _avg(gymnax_env_config)
    updated_state = agent.update_step_statistics(avg_state, rollout, None)
    alpha = jnp.exp(updated_state.alpha.params["log_alpha"])

    assert updated_state.reward.count[0] > avg_state.reward.count[0]
    assert updated_state.gamma.count[0] > avg_state.gamma.count[0]
    folded = updated_state.G_return.count[0] > avg_state.G_return.count[0]
    assert bool(folded) == return_folds
    assert jnp.allclose(updated_state.reward.mean, jnp.array([[1.0 - alpha * -1]]))
    assert jnp.allclose(updated_state.gamma.mean, jnp.array([[gamma_mean]]))


def _one_step() -> tuple[AVG, Any, Transition]:
    """A small AVG, its initial state and one running transition."""
    agent = AVG("Pendulum-v1", actor_architecture=("8", "relu"))
    state = agent.init(jax.random.PRNGKey(0), agent.make_context(1_000)[1])
    obs_shape, action_shape = get_state_action_shapes(agent.env_args.env)
    keys = jax.random.split(jax.random.PRNGKey(1), 3)
    column = jnp.zeros((1, 1))
    raw = jax.random.normal(keys[1], (1, *action_shape))
    transition = Transition(
        obs=jax.random.normal(keys[0], (1, *obs_shape)),
        action=jnp.tanh(raw),
        reward=jnp.ones((1, 1)),
        terminated=column,
        truncated=column,
        next_obs=jax.random.normal(keys[2], (1, *obs_shape)),
        raw_action=raw,
        executed_action=jnp.tanh(raw),  # the policy's own action executed
    )
    return agent, state, transition


def _context(agent: AVG) -> Any:
    """The agent's context on a horizon of 1000 steps, without extensions."""
    context = agent.make_context(1_000)[1]
    return dataclasses.replace(context, extensions=ExtensionStack(()))


def test_actor_and_critic_step_from_the_same_parameters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The official AVG code (``gauthamvasan/avg``, ``AVG.update``) builds
    both losses before either optimizer step: the actor's loss reads the
    critic before its step, the critic's TD target the actor before its."""
    agent, state, transition = _one_step()
    read: dict[str, Any] = {}
    policy_loss, td_target = (
        avg_module.compute_policy_loss,
        avg_module.compute_avg_td_target,
    )

    def spy_policy_loss(actor_params: Any, actor_state: Any, critic: Any, *a: Any):
        read["critic"] = critic.params
        return policy_loss(actor_params, actor_state, critic, *a)

    def spy_td_target(actor_state: Any, *a: Any):
        read["actor"] = actor_state.params
        return td_target(actor_state, *a)

    monkeypatch.setattr(avg_module, "compute_policy_loss", spy_policy_loss)
    monkeypatch.setattr(avg_module, "compute_avg_td_target", spy_td_target)
    new_state, _ = agent.update(state, transition, _context(agent))

    for name, before, after in (
        ("critic", state.critic_state.params, new_state.critic_state.params),
        ("actor", state.actor_state.params, new_state.actor_state.params),
    ):
        assert jax.tree.all(jax.tree.map(np.array_equal, read[name], before)), name
        assert not jax.tree.all(jax.tree.map(np.array_equal, before, after)), name


def test_a_truncated_step_bootstraps_and_a_terminated_one_does_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The official AVG code passes only ``terminated`` as the update's done
    (``gauthamvasan/avg``, ``avg.py``): at a time limit the critic's target
    still bootstraps on the final observation; only a termination cuts it."""
    agent, state, transition = _one_step()
    targets: list[jax.Array] = []
    td_target = avg_module.compute_avg_td_target

    def spy_td_target(*a: Any):
        target, next_log_probs, next_actions, next_values = td_target(*a)
        targets.append(target)
        return target, next_log_probs, next_actions, next_values

    monkeypatch.setattr(avg_module, "compute_avg_td_target", spy_td_target)
    one, zero = jnp.ones((1, 1)), jnp.zeros((1, 1))
    for terminated, truncated in ((zero, zero), (zero, one), (one, zero)):
        step = transition.replace(terminated=terminated, truncated=truncated)
        agent.update_critic(state, step, _context(agent))

    running, truncated, terminated = targets
    reward = transition.reward * agent.reward_scale
    np.testing.assert_array_equal(truncated, running)
    assert not np.allclose(running, reward)
    np.testing.assert_allclose(terminated, reward)


def test_the_actor_loss_takes_the_executed_action(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AVG's actor gradient flows through the action actually taken (Vasan
    et al., 2024, Algorithm 1): the actor loss's Q is the critic's (before
    its step) at the action the env was stepped with, which paid_action
    pays back (2a on Box(-2, 2)). The loss once resampled that action with
    split(rng, 4)[1], equal to the collection's split(rng, 3)[1] only under
    partitionable threefry; it now reparameterises the stored raw action,
    and any key that is not the collection's fails here."""
    seen: list[tuple] = []
    update_agent = AVG.update

    def spy(agent: Any, agent_state: Any, transition: Any, *a: Any, **kw: Any) -> Any:
        updated, aux = update_agent(agent, agent_state, transition, *a, **kw)
        record = lambda *x: seen.append(x)  # noqa: E731
        critic = agent_state.critic_state
        jax.debug.callback(record, critic, transition, aux.policy.q_min)
        return updated, aux

    monkeypatch.setattr(AVG, "update", spy)
    env, params = paid_action.make()
    AVG(env, env_params=params, n_envs=1, actor_architecture=("8", "relu")).train(
        seed=0, n_timesteps=8, logging_config=None
    )
    jax.effects_barrier()
    assert len(seen) == 8
    for critic, transition, q_min in seen:
        executed = transition.reward / paid_action.HIGH
        q = q_values(critic, critic.params, transition.obs, executed).min(0)
        # q_min comes from the compiled training step and q from a separate
        # host computation, so float32 rounding may differ: about 1e-7 absolute
        # (the critic sums 256 products of size ~0.1 per layer; 8e-8 seen on
        # Linux CI). A Q near zero makes that relative gap large, hence the
        # absolute floor. A wrong action moves Q by 1e-4 or more (1e-4 for an
        # action off by 0.01; 1e-3 to 1 for a resampled one), far above it.
        np.testing.assert_allclose(q_min, q.mean(), rtol=1e-5, atol=1e-6)


def test_the_critic_scores_the_action_its_step_executed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The critic regresses at the step's executed action (the expert's,
    where an action extension handed it the step), not at the policy's."""
    agent, state, transition = _one_step()
    executed = jnp.full_like(transition.action, -0.5)
    seen: dict[str, Any] = {}
    critic_loss = avg_module.compute_critic_loss

    def spy(params: Any, critics: Any, observations: Any, actions: Any, *rest: Any):
        seen["actions"] = actions
        return critic_loss(params, critics, observations, actions, *rest)

    monkeypatch.setattr(avg_module, "compute_critic_loss", spy)
    step = transition.replace(executed_action=executed)
    agent.update_critic(state, step, _context(agent))
    np.testing.assert_array_equal(seen["actions"], executed)


def _critic_batch(num_critics: int) -> tuple[Any, jax.Array, jax.Array]:
    """A fresh AVG critic ensemble and a two-sample batch of states and actions."""
    agent = AVG("Pendulum-v1", num_critics=num_critics, critic_architecture=("8",))
    critic = agent.init(
        jax.random.PRNGKey(0), agent.make_context(1_000)[1]
    ).critic_state
    keys = jax.random.split(jax.random.PRNGKey(1), 2)
    return (
        critic,
        jax.random.normal(keys[0], (2, 3)),
        jnp.tanh(jax.random.normal(keys[1], (2, 1))),
    )


def test_every_critic_regresses_on_the_target_not_only_the_lower_one() -> None:
    """With two critics, regressing only min_i Q_i leaves the upper critic
    without a gradient; one gradient step must bring each critic closer to
    the target. One sample, so exactly one critic is the minimum whatever
    the initialisation."""
    critic, obs, actions = _critic_batch(num_critics=2)
    obs, actions = obs[:1], actions[:1]
    target = jnp.full((1, 1), 5.0)

    def loss(params: Any) -> jax.Array:
        return avg_module.compute_critic_loss(
            params, critic, obs, actions, target, jnp.zeros((1, 1)), jnp.ones((1, 1))
        )[0]

    gradient = jax.grad(loss)(critic.params)
    stepped = jax.tree.map(lambda p, g: p - 1e-3 * g, critic.params, gradient)
    error_before = jnp.abs(q_values(critic, critic.params, obs, actions) - target)
    error_after = jnp.abs(q_values(critic, stepped, obs, actions) - target)
    assert bool(jnp.all(error_after.mean(axis=(1, 2)) < error_before.mean(axis=(1, 2))))


def test_one_critic_loss_is_the_mean_squared_scaled_td_error() -> None:
    """AVG's critic loss with its single default critic is the authors'
    mean of ((Q(s, a) - y) / scale) squared, unchanged by the ensemble option."""
    critic, obs, actions = _critic_batch(num_critics=1)
    target, scale = jnp.array([[1.0], [-2.0]]), jnp.full((1, 1), 2.0)
    loss, _ = avg_module.compute_critic_loss(
        critic.params, critic, obs, actions, target, jnp.zeros((2, 1)), scale
    )
    q = q_values(critic, critic.params, obs, actions)[0]
    by_hand = ((q[0, 0] - 1.0) / 2.0) ** 2 / 2 + ((q[1, 0] + 2.0) / 2.0) ** 2 / 2
    np.testing.assert_allclose(loss, by_hand, rtol=1e-6)

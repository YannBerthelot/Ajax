"""The forward-backward agent's contracts, from the papers' definitions (Touati and Ollivier,
NeurIPS 2021; Touati, Rapin and Ollivier, ICLR 2023, Eqs. 8, 41 and 43) and the module's docstrings: the
measure loss is Eq. 41 (Eq. 8's sample form) with B's orthonormality term; the target measure is the target
networks' members' minimum; the actor climbs its value; it trains offline only; one update steps
every network and moves the targets by EMA; the replay keeps the state each termination reached;
a resumed run is the uninterrupted one; an evaluation infers its task from the replay's rewards
and acts; a trained state's networks are read on any batch. Expected values by hand. Tiny networks
on Pendulum, logged random rows (TD-JEPA's tests' rows)."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ajax import FB
from ajax.agents.FB.FB import (
    compute_actor_loss,
    compute_measure_loss,
    compute_target_measure,
)
from ajax.buffers import dataset as ds
from ajax.latent.normalisation import sphere
from ajax.logging import LoggingConfig
from ajax.networks.utils import TORCH_LAYER_NORM
from ajax.state import Transition
from tests.agents.TDJEPA.test_TDJEPA import rows
from tests.conformance import kit
from tests.probing import readouts

SMALL = {
    "backward_architecture": ("8", TORCH_LAYER_NORM, "tanh", "4", "sphere"),
    "embedding_architecture": ("8", TORCH_LAYER_NORM, "tanh", "4", "relu"),
    "forward_architecture": ("8", "relu"),
    "actor_architecture": ("8", "relu"),
    "batch_size": 16,
    "inference_samples": 64,
    "tau": 0.3,
}


class Tabled:
    """A network whose F and B are given arrays: F(params) per member, B
    per parameter set, so a loss can be read off by hand."""

    def __init__(self, forward: dict, backward: dict) -> None:
        self.forward, self.backward = forward, backward

    def apply_fn(self, params: str, *args: Any, method: str) -> jax.Array:
        return {"forward": self.forward, "backward": self.backward}[method][params]


def test_the_measure_loss_is_eq_41_with_bs_orthonormality():
    """Catches the diagonal inside the squared error, the discount of the
    wrong row (column j's), members averaged where they are summed, or
    the orthonormality term at half the paper's |E[B B^T] - I|^2.

    Two rows, d = 1, members F1 = [1, 2], F2 = [0, 1], B(s') = [3, 1],
    target M- = [[0, 1], [2, 0]], discounts [0.5, 1] by row:
      M1 = [[3, 1], [6, 2]]: off-diagonal errors 1 - 0.5 = 0.5 and
        6 - 2 = 4, half their mean square 0.5 (0.25 + 16) / 2 = 4.0625;
        its diagonal's mean 2.5;
      M2 = [[0, 0], [3, 1]]: errors -0.5 and 1, 0.5 (0.25 + 1) / 2 =
        0.3125; diagonal mean 0.5;
      measure loss 4.0625 + 0.3125 - 2.5 - 0.5 = 1.375;
      B B^T = [[9, 3], [3, 1]]: mean off-diagonal square 9, less twice
        the mean diagonal 5: -1, weighted 0.5: total 1.375 - 0.5 = 0.875.
    """
    forward = jnp.array([[[1.0], [2.0]], [[0.0], [1.0]]])
    network = Tabled({"online": forward}, {"online": jnp.array([[3.0], [1.0]])})
    batch = SimpleNamespace(obs=None, action=None, next_obs=None)
    target = jnp.array([[0.0, 1.0], [2.0, 0.0]])
    discount = jnp.array([[0.5], [1.0]])

    loss, aux = compute_measure_loss(
        network, batch, jnp.zeros((2, 1)), target, discount, 0.5, "online"
    )

    np.testing.assert_allclose(aux.fb_loss, 1.375, rtol=1e-6)
    np.testing.assert_allclose(aux.orthonormality, -1.0, rtol=1e-6)
    np.testing.assert_allclose(loss, 0.875, rtol=1e-6)


def test_the_target_measure_is_the_target_networks_members_minimum():
    """Catches the online networks read for the target, or the members'
    mean where the paper takes their minimum. Target F1 = [1, -1],
    F2 = [2, 1], B-(s') = [1, 2]: F1 B^T = [[1, 2], [-1, -2]],
    F2 B^T = [[2, 4], [1, 2]], their minimum [[1, 2], [-1, -2]]."""
    network = Tabled(
        {
            "online": jnp.zeros((2, 2, 1)),
            "target": jnp.array([[[1.0], [-1.0]], [[2.0], [1.0]]]),
        },
        {"online": jnp.zeros((2, 1)), "target": jnp.array([[1.0], [2.0]])},
    )
    network.target_params = "target"  # type: ignore[attr-defined]
    batch = SimpleNamespace(next_obs=None)

    target = compute_target_measure(network, batch, None, None)

    np.testing.assert_allclose(target, [[1.0, 2.0], [-1.0, -2.0]])


def test_online_training_is_refused():
    """Catches online collection with a policy that has no task vector to
    act on."""
    with pytest.raises(ValueError, match="train_offline"):
        FB("Pendulum-v1", **SMALL).train(seed=0, n_timesteps=10)


def test_an_update_steps_every_network_and_moves_the_targets_by_tau():
    """Catches F, B or the policy left out of the update, or a target not
    at (1 - tau) target + tau online (tau 0.3 here)."""
    step = kit.capture_step(FB("Pendulum-v1", **SMALL), 10, offline_data=rows())
    before = step.fresh(jax.random.PRNGKey(0))

    after = jax.jit(lambda s: step.update(s, None)[0])(before)

    old, new = before.critic_state, after.critic_state
    for part in ("forward_map", "backward_map"):
        pairs = zip(
            jax.tree.leaves(new.params["params"][part]),
            jax.tree.leaves(old.params["params"][part]),
            strict=True,
        )
        assert not all(np.allclose(a, b) for a, b in pairs), part
    expected = jax.tree.map(
        lambda t, o: 0.7 * t + 0.3 * o, old.target_params, new.params
    )
    for got, want in zip(
        jax.tree.leaves(new.target_params), jax.tree.leaves(expected), strict=True
    ):
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-7)
    actor_pairs = zip(
        jax.tree.leaves(after.actor_state.params),
        jax.tree.leaves(before.actor_state.params),
        strict=True,
    )
    assert not all(np.allclose(a, b) for a, b in actor_pairs)


def test_the_actor_climbs_its_value():
    """Catches the actor's loss with the wrong sign: a small step down it
    must raise min_k F_k(s, pi(s, z), z)^T z, the policy's value for its
    task (no action noise here, so the value is deterministic)."""
    agent = FB("Pendulum-v1", **SMALL)
    step = kit.capture_step(agent, 10, offline_data=rows())
    state = step.fresh(jax.random.PRNGKey(0))
    obs = jax.random.normal(jax.random.PRNGKey(1), (16, 3))
    zeros = jnp.zeros((16, 1))
    batch = Transition(obs, zeros, zeros, zeros, zeros, obs)
    tasks = sphere(jax.random.normal(jax.random.PRNGKey(2), (16, 4)))

    def loss(params: Any) -> jax.Array:
        return compute_actor_loss(
            state, batch, tasks, jax.random.PRNGKey(3), 0.0, 0.3, params
        )[0]

    def value(params: Any) -> jax.Array:
        """The policy's value, read without the loss under test."""
        moved = state.replace(actor_state=state.actor_state.replace(params=params))
        actions = agent.task_actions(moved, obs, tasks)
        forward = agent.forward(state, obs, actions, tasks)
        return jnp.mean(jnp.min(jnp.sum(forward * tasks, axis=-1), axis=0))

    params = state.actor_state.params
    stepped = jax.tree.map(lambda p, g: p - 1e-2 * g, params, jax.grad(loss)(params))

    assert value(stepped) > value(params)


def test_the_replay_keeps_the_state_each_termination_reached():
    """Catches FB's replay keeping the reset observation after a
    termination, as other agents' do: B(s') would count the next episode's
    first state as the one the step reached."""
    episodes = rows()
    ended = {
        "terminated": episodes.truncated,
        "truncated": np.zeros_like(episodes.truncated),
    }
    data = dataclasses.replace(episodes, **ended)
    state, _ = FB("Pendulum-v1", **SMALL).train_offline(data, n_updates=1, seed=0)

    replay = ds.export(state, gamma=0.98, seed_index=0)
    np.testing.assert_array_equal(replay.next_obs, data.next_obs)


def test_a_resumed_offline_run_computes_the_uninterrupted_run():
    """Catches a resume that restarts what an offline run carries: the
    optimisers' moments, the targets, the key stream or the replay (3
    updates, then 3 more, against 6 at once)."""
    agent, data = FB("Pendulum-v1", **SMALL), rows()
    full, _ = agent.train(seed=0, n_timesteps=6, offline_data=data)
    first, _ = agent.train(seed=0, n_timesteps=3, offline_data=data)
    resumed, _ = agent.train(
        seed=0, n_timesteps=3, offline_data=data, initial_state=first
    )

    assert not readouts.differing_leaves(jax.device_get(full), jax.device_get(resumed))


def test_an_evaluation_infers_its_task_and_acts():
    """Catches an evaluation that cannot build its task vector from the
    replay (the actor reads the observation with it appended)."""
    logging = LoggingConfig(log_frequency=10, backends=())
    _, out = FB("Pendulum-v1", **SMALL).train_offline(
        rows(), n_updates=20, seed=0, num_episode_test=2, logging_config=logging
    )

    returns = np.asarray(out["Eval/episodic mean reward"])
    assert returns.size >= 2 and np.all(np.isfinite(returns))
    assert np.all(returns < 0.0)  # Pendulum's rewards are never positive


def test_an_evaluation_infers_its_task_by_the_measure_not_least_squares():
    """Catches the evaluation's command left on TD-JEPA's least squares,
    whose task differs from E[r B] when B is not orthonormal. Features
    [2, 0] and [0, 1] with rewards 2 and 1: E[r B] = [2, 0.5], on the
    root-2 sphere sqrt(2) [2, 0.5] / sqrt(4.25); least squares gives
    [1, 1]."""
    command = FB("Pendulum-v1", **SMALL).evaluation_options()["command"]

    task = command.infer(jnp.array([[2.0, 0.0], [0.0, 1.0]]), jnp.array([2.0, 1.0]))

    np.testing.assert_allclose(
        task, np.sqrt(2.0) * np.array([2.0, 0.5]) / np.sqrt(4.25), rtol=1e-6
    )


def test_a_trained_states_networks_are_read_on_any_batch():
    """Catches the readers off the trained networks: the policy must be the
    evaluation's actor on the observation with z appended, B the features
    a reward's task vector averages, and the inferred task that vector on
    the root-d sphere."""
    agent = FB("Pendulum-v1", **SMALL)
    trained, _ = agent.train_offline(rows(), n_updates=5, seed=0)
    state = jax.tree.map(lambda x: x[0], trained)
    obs = jnp.asarray(rows().next_obs[:10])
    rewards = jnp.arange(10.0)
    tasks = jnp.broadcast_to(agent.infer_task(state, obs, rewards), (10, 4))

    backward = agent.backward(state, obs)
    forward = agent.forward(state, obs, jnp.zeros((10, 1)), tasks)
    actions = agent.task_actions(state, obs, tasks)

    assert backward.shape == (10, 4) and forward.shape == (2, 10, 4)
    actor = state.actor_state
    acted = actor.apply_fn(actor.params, jnp.concatenate([obs, tasks], -1)).mean()
    np.testing.assert_allclose(actions, acted, rtol=1e-6)
    vector = agent.reward_vector(state, obs, rewards)
    np.testing.assert_allclose(
        vector, jnp.mean(rewards[:, None] * backward, 0), rtol=1e-5
    )
    np.testing.assert_allclose(tasks[0], sphere(vector), rtol=1e-5)


def test_a_backward_map_not_ending_on_the_sphere_is_refused():
    """Bug caught: FB took a B without the sphere its task inference assumes
    (TD-JEPA refuses one), and trained on unnormalised embeddings."""
    with pytest.raises(ValueError, match="sphere"):
        FB("Pendulum-v1", backward_architecture=("32", "relu", "8"))

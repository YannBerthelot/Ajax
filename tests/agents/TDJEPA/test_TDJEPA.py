"""TD-JEPA's contracts beyond the update's maths, which the conformance check holds to the authors'
code (tests/conformance/test_td_jepa_original.py): it trains offline only; its encoders end on the
sphere; one update steps every network and moves each target by its own EMA rate; the policy acts
with the state encoder's current weights; a resumed offline run is the uninterrupted one; the
symmetric variant has one encoder; an evaluation infers its task from the replay's rewards and acts. Tiny networks on Pendulum, logged random rows."""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ajax import TDJEPA
from ajax.agents.TDJEPA.TDJEPA import TORCH_LAYER_NORM
from ajax.buffers import dataset as ds
from ajax.buffers.dataset import TransitionDataset
from ajax.logging import LoggingConfig
from tests.conformance import kit
from tests.probing import readouts

SMALL = {
    "phi_architecture": ("8", "sphere"),
    "psi_architecture": ("8", TORCH_LAYER_NORM, "tanh", "4", "sphere"),
    "embedding_architecture": ("8", TORCH_LAYER_NORM, "tanh", "4", "relu"),
    "predictor_architecture": ("8", "relu"),
    "actor_architecture": ("8", "relu"),
    "batch_size": 16,
    "inference_samples": 64,
    "encoder_tau": 0.1,
    "predictor_tau": 0.3,
}


def rows(n: int = 200, episode: int = 20) -> TransitionDataset:
    rng = np.random.default_rng(0)
    obs = rng.normal(size=(n, 3)).astype(np.float32)
    truncated = np.zeros(n, bool)
    truncated[episode - 1 :: episode] = True
    return TransitionDataset(
        obs=obs,
        action=rng.uniform(-1, 1, (n, 1)).astype(np.float32),
        reward=obs[:, 0],
        terminated=np.zeros(n, bool),
        truncated=truncated,
        next_obs=obs + 0.1 * rng.normal(size=(n, 3)).astype(np.float32),
    )


def test_online_training_is_refused():
    """Catches online collection with a policy that has no task vector to
    act on."""
    with pytest.raises(ValueError, match="train_offline"):
        TDJEPA("Pendulum-v1", **SMALL).train(seed=0, n_timesteps=10)


def test_encoders_must_end_on_the_sphere():
    """Catches an encoder whose scale floats, against which the
    orthonormality term and the task vectors' sphere are calibrated."""
    with pytest.raises(ValueError, match="sphere"):
        TDJEPA("Pendulum-v1", **{**SMALL, "phi_architecture": ("8", "relu")})


def test_an_update_steps_every_network_and_moves_targets_at_their_rates():
    """Catches a network left out of the update, or the encoders' and the
    predictors' EMA rates swapped (0.1 and 0.3 here)."""
    step = kit.capture_step(TDJEPA("Pendulum-v1", **SMALL), 10, offline_data=rows())
    before = step.fresh(jax.random.PRNGKey(0))

    after = jax.jit(lambda s: step.update(s, None)[0])(before)

    for name in ("critic_state", "task_state"):
        old, new = getattr(before, name), getattr(after, name)
        for part, tau in (("encoder", 0.1), ("predictor", 0.3)):
            online = new.params["params"][part]
            assert not all(
                np.allclose(a, b)
                for a, b in zip(
                    jax.tree.leaves(online),
                    jax.tree.leaves(old.params["params"][part]),
                    strict=True,
                )
            ), (name, part)
            expected = jax.tree.map(
                lambda t, o, rate=tau: (1 - rate) * t + rate * o,
                old.target_params["params"][part],
                online,
            )
            for got, want in zip(
                jax.tree.leaves(new.target_params["params"][part]),
                jax.tree.leaves(expected),
                strict=True,
            ):
                np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-7)
    actor_before = jax.tree.leaves(before.actor_state.params)
    actor_after = jax.tree.leaves(after.actor_state.params)
    assert not all(
        np.allclose(a, b) for a, b in zip(actor_before, actor_after, strict=True)
    )


def test_the_policy_acts_with_the_state_encoders_current_weights():
    """Catches the policy's copy of phi left at its initial weights, which
    evaluation would then act on."""
    state, _ = TDJEPA("Pendulum-v1", **SMALL).train_offline(rows(), n_updates=5, seed=0)

    copied = state.actor_state.shared_params["encoder"]
    trained = state.critic_state.params["params"]["encoder"]
    for a, b in zip(jax.tree.leaves(copied), jax.tree.leaves(trained), strict=True):
        np.testing.assert_array_equal(a, b)


def test_the_replay_keeps_the_state_each_termination_reached():
    """Catches TD-JEPA's replay keeping the reset observation after a
    termination, as other agents' do: its target psi-(s') would encode the
    next episode's first state instead of the one the step reached."""
    episodes = rows()
    ended = {
        "terminated": episodes.truncated,
        "truncated": np.zeros_like(episodes.truncated),
    }
    data = dataclasses.replace(episodes, **ended)
    state, _ = TDJEPA("Pendulum-v1", **SMALL).train_offline(data, n_updates=1, seed=0)

    replay = ds.export(state, gamma=0.98, seed_index=0)
    np.testing.assert_array_equal(replay.next_obs, data.next_obs)


def test_a_resumed_offline_run_computes_the_uninterrupted_run():
    """Catches a resume that restarts what an offline run carries: the
    optimisers' moments, the targets, the task covariance, the key stream
    or the replay (3 updates, then 3 more, against 6 at once)."""
    agent, data = TDJEPA("Pendulum-v1", **SMALL), rows()
    full, _ = agent.train(seed=0, n_timesteps=6, offline_data=data)
    first, _ = agent.train(seed=0, n_timesteps=3, offline_data=data)
    resumed, _ = agent.train(
        seed=0, n_timesteps=3, offline_data=data, initial_state=first
    )

    assert not readouts.differing_leaves(jax.device_get(full), jax.device_get(resumed))


def test_the_symmetric_variant_has_one_encoder():
    """Catches a task encoder built, or task vectors of the wrong width, when
    phi is both encoders (the paper's symmetric TD-JEPA)."""
    state, _ = TDJEPA(
        "Pendulum-v1", **{**SMALL, "psi_architecture": None}
    ).train_offline(rows(), n_updates=3, seed=0)

    assert state.task_state is None
    assert state.task_covariance.shape[-2:] == (8, 8)


def test_an_evaluation_infers_its_task_and_acts():
    """Catches an evaluation that cannot build its task vector from the
    replay (the actor reads the observation with it appended)."""
    logging = LoggingConfig(log_frequency=10, backends=())
    _, out = TDJEPA("Pendulum-v1", **SMALL).train_offline(
        rows(), n_updates=20, seed=0, num_episode_test=2, logging_config=logging
    )

    returns = np.asarray(out["Eval/episodic mean reward"])
    assert returns.size >= 2 and np.all(np.isfinite(returns))
    assert np.all(jnp.asarray(returns) < 0.0)  # Pendulum's rewards are never positive


def test_the_actor_climbs_its_value():
    """Catches the actor's loss with the wrong sign: a small step down it
    must raise T_phi(phi(s), pi(phi(s), z), z)^T z, the policy's value for
    its task (no action noise here, so the value is deterministic)."""
    from ajax.agents.TDJEPA.TDJEPA import compute_actor_loss
    from ajax.latent.normalisation import sphere
    from ajax.state import Transition

    step = kit.capture_step(TDJEPA("Pendulum-v1", **SMALL), 10, offline_data=rows())
    state = jax.tree.map(lambda x: x, step.fresh(jax.random.PRNGKey(0)))
    obs = jax.random.normal(jax.random.PRNGKey(1), (16, 3))
    batch = Transition(
        obs,
        jnp.zeros((16, 1)),
        jnp.zeros((16, 1)),
        jnp.zeros((16, 1)),
        jnp.zeros((16, 1)),
        obs,
    )
    tasks = sphere(jax.random.normal(jax.random.PRNGKey(2), (16, 4)))

    def loss(params):
        return compute_actor_loss(
            state, batch, tasks, jax.random.PRNGKey(3), 0.0, 0.3, 0.0, params
        )[0]

    def value(params):
        """The policy's value, read without the loss under test."""
        phi = state.critic_state
        latents = phi.apply_fn(phi.params, batch.obs, method="encode")
        actor = state.actor_state
        actions = actor.apply(params, latents, tasks, method="from_latent").mean()
        predictions = phi.apply_fn(
            phi.params, latents, actions, tasks, method="predict"
        )
        return jnp.mean(jnp.sum(predictions * tasks, axis=-1))

    params = state.actor_state.params
    stepped = jax.tree.map(lambda p, g: p - 1e-2 * g, params, jax.grad(loss)(params))

    assert value(stepped) > value(params)


def test_the_predictors_optimisers_are_laid_out_for_the_members_one_program_trains():
    """With two members (seeds) trained at once, each predictor ensemble's
    arrays of 2^17 elements or more keep moments of their own
    (networks.utils.moments_by_size): the trunk kernels (2 predictors x 512
    x 256), and psi's head (2 x 256 x 256); the rest of each ensemble stays
    in one vector, as do the encoders and the policy, one network each,
    whatever their size (phi's and the policy's 512 x 256), and everything
    at one member.
    Catches the members never reaching the predictors' optimisers (no
    speed-up), or a single network or a one-member program laid out apart
    (both measured slower: T8, T10)."""
    wide = {
        **SMALL,
        "phi_architecture": ("512", "relu", "256", "sphere"),
        "embedding_architecture": ("8", TORCH_LAYER_NORM, "tanh", "256", "relu"),
        "predictor_architecture": ("256", "relu"),
        "actor_architecture": ("256", "relu"),
    }
    agent = TDJEPA("Pendulum-v1", **wide)

    def held_alone(members):
        """Each network's moment shapes of two or more axes, for members."""
        _, context = agent.make_context(1, offline_data=rows(), members_at_once=members)
        state = agent.init(jax.random.PRNGKey(0), context)
        return {
            name: {
                np.shape(leaf)
                for leaf in jax.tree.leaves(getattr(state, name).opt_state)
                if np.ndim(leaf) >= 2
            }
            for name in ("critic_state", "task_state", "actor_state")
        }

    assert held_alone(2) == {
        "critic_state": {(2, 512, 256)},
        "task_state": {(2, 512, 256), (2, 256, 256)},
        "actor_state": set(),
    }
    assert held_alone(1) == {
        "critic_state": set(),
        "task_state": set(),
        "actor_state": set(),
    }

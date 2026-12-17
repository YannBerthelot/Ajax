"""FB's successor measure against its exact value on a tiny MDP, and its members' minimum at a tie.

The measure (Touati and Ollivier, NeurIPS 2021, Eq. 2; Touati, Rapin and Ollivier, ICLR 2023,
Eq. 7) counts the discounted visits from the next state on: M^pi(s, a, s') = sum_t gamma^t
Pr(s_{t+1} = s' | s, a, pi), and F(s, a, z)^T B(s') rho(s') models it, rho the distribution of the
states B reads (the data's next states). In an MDP whose transitions ignore the action every policy
has the same measure, so the exact answer needs no seam to fix pi: M = P (I - gamma P)^{-1}. Here
P is doubly stochastic on 4 one-hot states, so the data's next states are uniform (rho = 1/4) and
B, on the sphere of radius 2 = sqrt(d) with d = 4, can be exactly orthonormal under rho: F^T B / 4
must reach M. The data hold every state with every action of a grid, each followed by each next
state in proportion to P: in the data too the next state does not depend on the action (with one
random action a row, F can learn which next state each action led to, and the measure at another
action is not P's).

The tolerance: on seeds 0-15 at 3,000 updates the worst entry was 0.096 from M (2026-12-17,
flanders, CPU). The nearest wrong answer, the measure with gamma squared, is 0.247 from M; the
tolerance is half that gap, 0.12, and seeds 100-115 were then all within it (worst 0.112). The
test runs seeds 100-103.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ajax import FB
from ajax.agents.FB.FB import compute_actor_loss
from ajax.buffers.dataset import TransitionDataset
from ajax.latent.normalisation import sphere
from ajax.networks.utils import TORCH_LAYER_NORM
from ajax.state import Transition
from tests.agents.FB.test_FB import SMALL
from tests.agents.TDJEPA.test_TDJEPA import rows as random_rows
from tests.conformance import kit
from tests.probing.envs import Spec

STATES, GAMMA = 4, 0.5
P = np.array(
    [
        [0.5, 0.5, 0.0, 0.0],
        [0.0, 0.5, 0.5, 0.0],
        [0.0, 0.0, 0.5, 0.5],
        [0.5, 0.0, 0.0, 0.5],
    ]
)
#: sum_t gamma^t P^{t+1}: the visits from the next state on.
MEASURE = P @ np.linalg.inv(np.eye(STATES) - GAMMA * P)
#: The answers of plausible faults, each at least 0.24 from MEASURE.
WRONG = {
    "visits from the current state": np.linalg.inv(np.eye(STATES) - GAMMA * P),
    "no bootstrap": P,
    "gamma squared": P @ np.linalg.inv(np.eye(STATES) - GAMMA**2 * P),
}
TOLERANCE = 0.12


def environment() -> tuple[Any, Any]:
    """A task of the MDP's sizes (one-hot observations of 4, one action): only its spaces are
    read, the data being given."""

    def step(state: Any, action: Any, key: Any) -> tuple[Any, float, bool]:
        return state, 0.0, True

    return Spec(
        "fb-measure",
        step,
        obs=lambda s: jnp.zeros(STATES),
        obs_dim=STATES,
        box=(-1.0, 1.0, 1),
    ).make()


def mdp_rows(actions: int = 8) -> TransitionDataset:
    """Every state with every action of a grid, each followed by each next state s' twice
    P(s'|s) times; every row its own episode, truncated, so that its next state bootstraps."""
    one_hot = np.eye(STATES, dtype=np.float32)
    obs, act, nxt = [], [], []
    for s in range(STATES):
        for a in np.linspace(-1, 1, actions, dtype=np.float32):
            for s_next in range(STATES):
                for _ in range(round(2 * P[s, s_next])):
                    obs.append(one_hot[s])
                    act.append([a])
                    nxt.append(one_hot[s_next])
    n = len(obs)
    return TransitionDataset(
        obs=np.array(obs),
        action=np.array(act),
        reward=np.zeros(n, np.float32),
        terminated=np.zeros(n, bool),
        truncated=np.ones(n, bool),
        next_obs=np.array(nxt),
    )


def measure_agent() -> FB:
    env, params = environment()
    return FB(
        env,
        env_params=params,
        backward_architecture=(
            *("32", TORCH_LAYER_NORM, "tanh", "32", "relu"),
            *(str(STATES), "sphere"),
        ),
        embedding_architecture=("32", TORCH_LAYER_NORM, "tanh", "16", "relu"),
        forward_architecture=("32", "relu"),
        actor_architecture=("16", "relu"),
        forward_learning_rate=1e-3,
        backward_learning_rate=1e-3,
        actor_learning_rate=1e-3,
        gamma=GAMMA,
        batch_size=64,
        buffer_size=1000,
        inference_samples=64,
    )


@pytest.mark.slow
def test_the_learned_measure_is_the_exact_successor_measure():
    """Catches the measure counted from the current state, the target's bootstrap dropped or
    discounted twice, or B read at the wrong states: min_k F_k(s, a, z)^T B(s') / 4 must be
    within 0.12 of P (I - gamma P)^{-1} at every s, s', for two task vectors, on each of 4
    seeds after 3,000 updates."""
    agent = measure_agent()
    states, _ = agent.train_offline(
        mdp_rows(), n_updates=3_000, seed=[100, 101, 102, 103], logging_config=None
    )

    one_hot = jnp.eye(STATES)
    for i in range(4):
        state = jax.tree.map(lambda x, i=i: x[i], states)
        backward = agent.backward(state, one_hot)
        for z in (2.0 * one_hot[0], -2.0 * one_hot[0]):
            tasks = jnp.broadcast_to(z, (STATES, STATES))
            forward = agent.forward(state, one_hot, jnp.zeros((STATES, 1)), tasks)
            learned = np.asarray(jnp.min(forward @ backward.T, axis=0)) / STATES

            assert np.abs(learned - MEASURE).max() <= TOLERANCE, (i, learned)
            for name, wrong in WRONG.items():
                assert np.abs(learned - wrong).max() > TOLERANCE, (i, name)


def test_the_members_minimum_at_a_tie_is_the_member():
    """Catches a members' minimum that sums or drops the tied members' gradients: with F's two
    members equal, the actor's loss and its gradient must be one member's, whichever way the tie
    is broken (random weights never tie, so the conformance check cannot see it)."""
    two = kit.capture_step(FB("Pendulum-v1", **SMALL), 10, offline_data=random_rows())
    one = kit.capture_step(
        FB("Pendulum-v1", **{**SMALL, "n_forward": 1}), 10, offline_data=random_rows()
    )
    state = two.fresh(jax.random.PRNGKey(0))
    single = one.fresh(jax.random.PRNGKey(0))

    head = state.critic_state.params["params"]["forward_map"]["head"]
    tied = jax.tree.map(lambda w: jnp.stack([w[0], w[0]]), head)
    alone = jax.tree.map(lambda w: w[:1], head)

    def with_head(s: Any, new_head: Any) -> Any:
        params = state.critic_state.params["params"]
        forward = {**params["forward_map"], "head": new_head}
        critic = s.critic_state.replace(
            params={"params": {**params, "forward_map": forward}}
        )
        return s.replace(critic_state=critic, actor_state=state.actor_state)

    obs = jax.random.normal(jax.random.PRNGKey(1), (16, 3))
    zeros = jnp.zeros((16, 1))
    batch = Transition(obs, zeros, zeros, zeros, zeros, obs)
    tasks = sphere(jax.random.normal(jax.random.PRNGKey(2), (16, 4)))

    def loss_and_grad(s: Any) -> tuple[jax.Array, Any]:
        def loss(params: Any) -> jax.Array:
            key = jax.random.PRNGKey(3)
            return compute_actor_loss(s, batch, tasks, key, 0.0, 0.3, params)[0]

        return jax.value_and_grad(loss)(s.actor_state.params)

    tie_loss, tie_grad = loss_and_grad(with_head(state, tied))
    one_loss, one_grad = loss_and_grad(with_head(single, alone))

    np.testing.assert_allclose(tie_loss, one_loss, rtol=1e-6)
    for a, b in zip(jax.tree.leaves(tie_grad), jax.tree.leaves(one_grad), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-7)

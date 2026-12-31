"""FB's options that train the forward members apart (separate networks, the
ensemble's target and randomized priors) and the one that leaves members out
of the policy's objective.

Contract (the ensemble-diversity study's request, from the
papers and FB's docstrings):

- share_forward_embeddings False: each member of F is a whole network of its
  own, initialised apart; B stays one;
- ensemble_target: "min" regresses every member on the target members'
  minimum measure (the paper's), "mean" on their mean, "own" member k on its
  own target network's measure; the policy maximises the members' minimum
  under "min", their mean otherwise;
- forward_prior_scale (Osband, Aslanides and Cassirer, NeurIPS 2018): each
  member's output is its trained network's plus the scale times a fixed
  network of F's architecture, online, in the target and in the readers;
  the prior is never trained and each member's is its own;
- actor_members (the double estimator's decoupling, van Hasselt, NeurIPS
  2010, applied to the policy): the policy maximises the minimum or mean of
  the first actor_members members only, every member if 0; the others still
  train;
- under every option the forward reader gives each member's F, [n_forward,
  N, d].

That the defaults leave FB as it was is held by test_FB.py, the conformance
test against the reference (test_fb_original.py) and the zero-shot probe.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax.core import FrozenDict

from ajax import FB
from ajax.agents.FB.FB import compute_measure_loss, compute_target_measure
from ajax.latent.normalisation import sphere
from tests.agents.FB.test_FB import SMALL, Tabled
from tests.agents.TDJEPA.test_TDJEPA import rows
from tests.conformance import kit
from tests.probing import readouts

APART = {"n_forward": 3, "share_forward_embeddings": False}


def fresh(**options: Any) -> tuple[FB, Any, Any]:
    """The agent, its update step and a fresh state of one seed."""
    agent = FB("Pendulum-v1", **{**SMALL, **options})
    step = kit.capture_step(agent, 10, offline_data=rows())
    return agent, step, step.fresh(jax.random.PRNGKey(0))


def queries(n: int = 16) -> tuple[jax.Array, jax.Array, jax.Array]:
    obs = jax.random.normal(jax.random.PRNGKey(1), (n, 3))
    actions = jax.random.uniform(jax.random.PRNGKey(2), (n, 1), minval=-1, maxval=1)
    return obs, actions, sphere(jax.random.normal(jax.random.PRNGKey(3), (n, 4)))


def on_members(params: Any, keep: int, change: Any) -> Any:
    """params with change applied to F's three members but keep, on F's
    leaves with a member axis (members first; no other axis of SMALL's F
    is 3)."""
    others = (jnp.arange(3) != keep)[:, None, None]

    def leaf(x: jax.Array) -> jax.Array:
        if x.shape[0] != 3:
            return x
        return jnp.where(others.reshape((3,) + (1,) * (x.ndim - 1)), change(x), x)

    forward_map = jax.tree.map(leaf, params["params"]["forward_map"])
    return FrozenDict(
        {**params, "params": {**params["params"], "forward_map": forward_map}}
    )


# -- Separate networks --------------------------------------------------------
def test_separate_members_are_whole_networks_initialised_apart():
    """Catches members still sharing F's embeddings (a change to the others
    moving member 0), members drawn from one key (equal kernels), or B made
    one per member."""
    agent, _, state = fresh(**APART)
    forward_map = state.critic_state.params["params"]["forward_map"]
    leaves = jax.tree.leaves(forward_map)
    assert all(x.shape[0] == 3 for x in leaves)
    for kernel in (x for x in leaves if x.ndim == 3):
        for i, j in ((0, 1), (0, 2), (1, 2)):
            assert not np.allclose(kernel[i], kernel[j])

    obs, actions, tasks = queries()
    moved = state.critic_state.replace(
        params=on_members(state.critic_state.params, 0, lambda x: x + 0.5)
    )
    before = agent.forward(state, obs, actions, tasks)
    after = agent.forward(state.replace(critic_state=moved), obs, actions, tasks)
    np.testing.assert_array_equal(after[0], before[0])
    assert not np.allclose(after[1:], before[1:])

    shared = fresh()[2].critic_state.params["params"]["backward_map"]
    backward_map = state.critic_state.params["params"]["backward_map"]
    assert jax.tree.map(jnp.shape, backward_map) == jax.tree.map(jnp.shape, shared)


def test_fs_optimiser_is_laid_out_for_the_members_one_program_trains_when_apart():
    """With two members (seeds) trained at once, F's members apart lead
    every array of F, so its arrays of 2^17 elements or more keep moments of
    their own (networks.utils.moments_by_size): the embeddings' second
    kernels (3 members x 512 x 256). With shared embeddings, one network's,
    F keeps one vector, as B, the policy, and every network at one member
    do. Catches the members never reaching F's optimiser (no speed-up), or a
    shared embedding or a one-member program laid out apart (both measured
    slower: T8, T10)."""
    wide = {**SMALL, "embedding_architecture": ("512", "relu", "256", "relu")}

    def held_alone(members, **options):
        """Each network's moment shapes of two or more axes, for members."""
        agent = FB("Pendulum-v1", **{**wide, **options})
        _, context = agent.make_context(1, offline_data=rows(), members_at_once=members)
        state = agent.init(jax.random.PRNGKey(0), context)
        return {
            name: {
                np.shape(leaf)
                for leaf in jax.tree.leaves(getattr(state, name).opt_state)
                if np.ndim(leaf) >= 2
            }
            for name in ("critic_state", "actor_state")
        }

    nothing = {"critic_state": set(), "actor_state": set()}
    assert held_alone(2, **APART) == {
        "critic_state": {(3, 512, 256)},
        "actor_state": set(),
    }
    assert held_alone(2) == nothing
    assert held_alone(1, **APART) == nothing


# -- The ensemble's target ----------------------------------------------------
def test_the_target_measure_is_the_members_mean_or_each_members_own():
    """Catches "mean" or "own" reduced as the minimum, or "own" collapsed to
    one shared target. Target F1 = [1, -1], F2 = [2, 1], B-(s') = [1, 2]:
    F1 B^T = [[1, 2], [-1, -2]], F2 B^T = [[2, 4], [1, 2]], their mean
    [[1.5, 3], [0, 0]]."""
    network = Tabled(
        {"target": jnp.array([[[1.0], [-1.0]], [[2.0], [1.0]]])},
        {"target": jnp.array([[1.0], [2.0]])},
    )
    network.target_params = "target"  # type: ignore[attr-defined]
    batch = SimpleNamespace(next_obs=None)

    mean = compute_target_measure(network, batch, None, None, "mean")
    own = compute_target_measure(network, batch, None, None, "own")

    np.testing.assert_allclose(mean, [[1.5, 3.0], [0.0, 0.0]])
    np.testing.assert_allclose(own, [[[1, 2], [-1, -2]], [[2, 4], [1, 2]]])


def test_under_own_each_member_regresses_on_its_own_target():
    """Catches one member's target read for another (a broadcast over the
    wrong axis). test_FB's Eq. 41 example with member 2's target all 0:
    member 1 as there, 4.0625 - 2.5; member 2's M2 = [[0, 0], [3, 1]], its
    errors 0 and 3: 0.5 (0 + 9) / 2 = 2.25, less its diagonal's mean 0.5;
    measure loss 1.5625 + 1.75 = 3.3125."""
    forward = jnp.array([[[1.0], [2.0]], [[0.0], [1.0]]])
    network = Tabled({"online": forward}, {"online": jnp.array([[3.0], [1.0]])})
    batch = SimpleNamespace(obs=None, action=None, next_obs=None)
    target = jnp.array([[[0.0, 1.0], [2.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]]])
    discount = jnp.array([[0.5], [1.0]])

    _, aux = compute_measure_loss(
        network, batch, jnp.zeros((2, 1)), target, discount, 0.0, "online"
    )

    np.testing.assert_allclose(aux.fb_loss, 3.3125, rtol=1e-6)


@pytest.mark.parametrize("share", [True, False])
def test_under_own_a_members_target_reads_no_other_members_target_network(share):
    """Catches "own" targets still reduced over the members, which a change
    to the other members' target networks would move. Under the minimum the
    same change does move the target."""
    options = {**APART, "share_forward_embeddings": share, "forward_prior_scale": 1.0}
    _, _, state = fresh(**options)
    obs, actions, tasks = queries()
    batch = SimpleNamespace(next_obs=obs)
    fb = state.critic_state
    moved = fb.replace(target_params=on_members(fb.target_params, 0, jnp.negative))

    def target(fb: Any, ensemble_target: str) -> jax.Array:
        return compute_target_measure(fb, batch, tasks, actions, ensemble_target)

    own, own_moved = target(fb, "own"), target(moved, "own")
    np.testing.assert_array_equal(own_moved[0], own[0])
    assert not np.allclose(own_moved[1:], own[1:])
    assert not np.allclose(target(moved, "min"), target(fb, "min"))


def valued_1_2_6(state: Any) -> Any:
    """state with F's three members valuing every action and task 1, 2 and 6."""

    def members(variables: Any, obs: jax.Array, *rest: jax.Array, method: str) -> Any:
        if method == "backward":
            return jnp.ones((obs.shape[0], 4))
        task = rest[-1]
        unit = task / jnp.sum(task * task, axis=-1, keepdims=True)
        return jnp.array([1.0, 2.0, 6.0])[:, None, None] * unit

    return state.replace(critic_state=state.critic_state.replace(apply_fn=members))


@pytest.mark.parametrize(
    "ensemble_target, value", [("min", 1), ("mean", 3), ("own", 3)]
)
def test_the_policy_maximises_the_minimum_or_the_members_mean(ensemble_target, value):
    """Catches the policy left on the minimum under "mean" or "own", or the
    option not reaching the update. The members value every action and task
    1, 2 and 6."""
    _, step, state = fresh(n_forward=3, ensemble_target=ensemble_target)

    logs = step.update(valued_1_2_6(state), None)[1]

    np.testing.assert_allclose(logs.policy.value, value, rtol=1e-5)


@pytest.mark.parametrize(
    "ensemble_target, actor_members, value", [("mean", 2, 1.5), ("own", 1, 1.0)]
)
def test_the_policy_maximises_only_the_first_actor_members(
    ensemble_target, actor_members, value
):
    """Catches the option not reaching the policy's loss (every member's
    mean, 3) or the last members read in place of the first (2 and 6, mean
    4; 6). The members value every action and task 1, 2 and 6: the first
    two's mean is 1.5, the first one's 1."""
    _, step, state = fresh(
        n_forward=3, ensemble_target=ensemble_target, actor_members=actor_members
    )

    logs = step.update(valued_1_2_6(state), None)[1]

    np.testing.assert_allclose(logs.policy.value, value, rtol=1e-5)


def test_a_member_held_out_of_the_policy_still_learns():
    """Catches the held-out member left out of F's update along with the
    policy's loss: member 2 of 3, its own target, moves in one update."""
    _, step, state = fresh(**APART, ensemble_target="own", actor_members=2)
    before = jax.device_get(state.critic_state.params["params"]["forward_map"])

    after = step.update(state, None)[0].critic_state.params["params"]["forward_map"]

    kernels = [
        (a, b)
        for a, b in zip(jax.tree.leaves(before), jax.tree.leaves(after), strict=True)
        if a.ndim == 3
    ]
    assert kernels
    for a, b in kernels:
        assert not np.allclose(a[2], b[2])


# -- Randomized priors --------------------------------------------------------
def test_the_prior_adds_its_scaled_output_online_and_in_the_target():
    """Catches a prior read on one side only (the target or the readers
    without it), or unscaled: F_k = trained_k + 3 prior_k, at the online
    params in the forward reader and at the target params in the target
    measure, each member's with its own prior."""
    agent, _, state = fresh(**APART, ensemble_target="own", forward_prior_scale=3.0)
    fb = state.critic_state
    obs, actions, tasks = queries()

    def network(variables: Any) -> jax.Array:
        return fb.apply_fn(variables, obs, actions, tasks, method="forward")

    target_params = jax.tree.map(lambda x: 0.5 * x, fb.target_params)
    fb = fb.replace(target_params=target_params)
    prior = network(fb.prior_variables)
    backward = fb.apply_fn(target_params, obs, method="backward")

    online = agent.forward(state, obs, actions, tasks)
    target = compute_target_measure(
        fb, SimpleNamespace(next_obs=obs), tasks, actions, "own"
    )

    np.testing.assert_allclose(online, network(fb.params) + 3.0 * prior, rtol=1e-5)
    expected = (network(target_params) + 3.0 * prior) @ backward.T
    np.testing.assert_allclose(target, expected, rtol=1e-5, atol=1e-5)


def test_the_prior_gets_no_gradient_and_is_each_members_own():
    """Catches a gradient reaching the prior, members sharing one prior, a
    prior equal to the trained F's start, a prior holding optimiser state,
    or one built at scale 0, the default."""
    _, _, state = fresh(**APART, forward_prior_scale=3.0)
    fb = state.critic_state
    obs, actions, tasks = queries()
    batch = SimpleNamespace(obs=obs, action=actions, next_obs=obs)
    target = compute_target_measure(fb, batch, tasks, actions, "own")

    def loss(prior: Any) -> jax.Array:
        with_prior = fb.replace(prior_variables=prior)
        discount = jnp.ones((16, 1))
        return compute_measure_loss(
            with_prior, batch, tasks, target, discount, 1.0, fb.params
        )[0]

    for gradient in jax.tree.leaves(jax.grad(loss)(fb.prior_variables)):
        np.testing.assert_array_equal(gradient, 0.0)
    prior = fb.apply_fn(fb.prior_variables, obs, actions, tasks, method="forward")
    for i, j in ((0, 1), (0, 2), (1, 2)):
        assert not np.allclose(prior[i], prior[j])
    trained = fb.apply_fn(fb.params, obs, actions, tasks, method="forward")
    assert not np.allclose(prior, trained)
    plain = fresh(**APART)[2].critic_state
    assert plain.prior_variables is None
    assert jax.tree.structure(fb.opt_state) == jax.tree.structure(plain.opt_state)


# -- Every option at once -----------------------------------------------------
def test_with_every_option_a_resumed_run_computes_the_uninterrupted_run():
    """Catches a prior redrawn or trained across updates or a resume, and
    readers that fold the members (the study reads each member's F). The
    study's arm OP5, at SMALL's size: 3 updates, then 3 more, against 6."""
    options = {**APART, "ensemble_target": "own", "forward_prior_scale": 1.0}
    agent, data = FB("Pendulum-v1", **{**SMALL, **options}), rows()
    full, _ = agent.train(seed=0, n_timesteps=6, offline_data=data)
    first, _ = agent.train(seed=0, n_timesteps=3, offline_data=data)
    prior = jax.device_get(first.critic_state.prior_variables)  # first is donated
    resumed, _ = agent.train(
        seed=0, n_timesteps=3, offline_data=data, initial_state=first
    )

    assert not readouts.differing_leaves(jax.device_get(full), jax.device_get(resumed))
    for a, b in zip(
        jax.tree.leaves(prior),
        jax.tree.leaves(full.critic_state.prior_variables),
        strict=True,
    ):
        np.testing.assert_array_equal(a, b)
    state = jax.tree.map(lambda x: x[0], full)
    obs, actions, tasks = queries(10)
    assert agent.forward(state, obs, actions, tasks).shape == (3, 10, 4)
    assert agent.backward(state, obs).shape == (10, 4)
    assert agent.task_actions(state, obs, tasks).shape == (10, 1)
    assert agent.reward_vector(state, obs, jnp.arange(10.0)).shape == (4,)


def test_unknown_targets_negative_prior_scales_and_too_many_actor_members_are_refused():
    with pytest.raises(ValueError, match="ensemble_target"):
        FB("Pendulum-v1", ensemble_target="max")
    with pytest.raises(ValueError, match="forward_prior_scale"):
        FB("Pendulum-v1", forward_prior_scale=-1.0)
    with pytest.raises(ValueError, match="actor_members"):
        FB("Pendulum-v1", n_forward=2, actor_members=3)
    with pytest.raises(ValueError, match="actor_members"):
        FB("Pendulum-v1", actor_members=-1)

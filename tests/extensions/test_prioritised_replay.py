"""Proportional prioritised replay (PrioritisedReplay) on SAC and TD3.

Contract, from Schaul et al. 2016 (eq. 1 and 2, sec. 3.4, Algorithm 1) and
the feature's request: row i is drawn with probability p_i^alpha / sum_k
p_k^alpha and a new row takes the largest priority so far (line 6); each
row's squared error weighs (N P(i))^-beta / max_j (N P(j))^-beta, beta
annealed linearly from beta0 to 1 (line 10); a critic step gives the rows it
drew the priority |delta| + eps of their error (line 12), the largest over
twin critics (Fujimoto et al. 2020's PER_TD3), or an extension's
(replay_priority). alpha 0 draws uniformly. Every seed and sweep member keeps
its own priorities, in a host or device ring, with each observation stored
once or not, and a checkpoint keeps them. On the identity task
(tests/environments/identity_env.py) a row's observation [t, c] names it.
"""

from dataclasses import dataclass
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ajax import DQN, SAC, TD3
from ajax.buffers.priorities import leaves_of
from ajax.buffers.utils import (
    REPLAY_PROBABILITY,
    empty_ring_like,
    get_buffer,
    with_priorities,
    with_row_priorities,
)
from ajax.checkpoint import load_checkpoint, save_checkpoint
from ajax.extensions.base import Extension, ExtensionContext, largest_td_error
from ajax.extensions.capabilities import NotWired
from ajax.extensions.classification import HLGaussCritic
from ajax.extensions.evarest import EVarEst
from ajax.extensions.prioritised import PrioritisedReplay
from ajax.extensions.retained import RLPD
from ajax.networks.memory import MemoryConfig
from tests.environments.identity_env import IdentityEnv

KWARGS: dict[str, Any] = {
    "n_envs": 2,
    "batch_size": 8,
    "learning_starts": 16,
    "buffer_size": 64,
    "actor_architecture": ("8", "relu"),
    "critic_architecture": ("8", "relu"),
}
EPS, ALPHA = 1e-6, 0.6


def trained(*extensions: Extension, agent: Any = SAC, n_timesteps: int = 48, **kw):
    """Seed 0's state after n_timesteps: 16 critic steps by default."""
    run = agent(IdentityEnv(keep_raw=True), extensions=extensions, **{**KWARGS, **kw})
    state = run.train(seed=[0], n_timesteps=n_timesteps, logging_config=None)[0]
    return jax.tree.map(lambda x: x[0], state)


def row_leaves(replay: Any) -> np.ndarray:
    """Each row's leaf, [n_envs, held] as the ring holds the rows: a row's
    leaf is slot * n_envs + env (REPLAY_SLOT)."""
    n_envs, held = replay.experience["obs"].shape[:2]
    leaves = np.asarray(leaves_of(replay.priorities, n_envs * held))
    return leaves.reshape(held, n_envs).T


def replay_of(state: Any) -> Any:
    return state.collector_state.buffer_state


def own_priority(obs: jax.Array) -> jax.Array:
    """A priority each row's observation sets, below 1, so the largest
    priority stays the first, 1, and only a drawn row's leaf moves off it."""
    return (obs[..., 0] + jnp.abs(obs[..., 1])) / 10


@dataclass(frozen=True)
class OwnPriority(Extension):
    """Each drawn row's priority from its own observation (replay_priority)."""

    name: str = "own-priority"
    batch_keys: ClassVar[dict[str, frozenset[str]]] = {
        "replay_priority": frozenset({"observations"})
    }

    def replay_priority(self, agent_state, ext_state, batch, context):
        return own_priority(batch["observations"])


@pytest.mark.parametrize(
    ("step", "expected"),
    [
        # w = (p / min p)^-beta for p = 0.1, 0.2, 0.4: [1, 2^-beta, 4^-beta].
        (0, [1.0, 0.757858, 0.574349]),  # beta0 = 0.4
        (50, [1.0, 0.615572, 0.378929]),  # halfway: 0.4 + 0.6 / 2 = 0.7
        (100, [1.0, 0.5, 0.25]),  # the end: beta = 1
        (150, [1.0, 0.5, 0.25]),  # past it, beta stays 1
    ],
)
def test_importance_weights_follow_the_formula(step: int, expected: list) -> None:
    """A beta not annealed, or weights normalised by their sum, would bias
    every batch's loss."""
    context = ExtensionContext(
        step=jnp.asarray(step), rng=jax.random.PRNGKey(0), total_steps=100
    )
    batch = {"replay_probabilities": jnp.asarray([[0.1], [0.2], [0.4]])}
    weights = PrioritisedReplay().importance_weights(None, None, batch, context)
    np.testing.assert_allclose(weights[:, 0], expected, rtol=1e-5)


def test_equal_probabilities_weigh_one() -> None:
    """alpha 0 draws every row with the same probability: each weighs 1, so
    the agent's loss is its uniform replay's."""
    context = ExtensionContext(step=jnp.asarray(0), rng=jax.random.PRNGKey(0))
    batch = {"replay_probabilities": jnp.full((4, 1), 0.25)}
    weights = PrioritisedReplay().importance_weights(None, None, batch, context)
    np.testing.assert_array_equal(weights, np.ones((4, 1)))


def test_twin_critics_give_a_row_their_larger_error() -> None:
    """Fujimoto et al.'s PER_TD3 takes the larger |delta| of the two: a mean
    or a signed max would under-prioritise a row one critic gets wrong."""
    td_errors = jnp.asarray([[[-3.0], [1.0]], [[2.0], [-4.0]]])
    np.testing.assert_array_equal(largest_td_error(td_errors), [3.0, 4.0])


def test_a_new_row_takes_the_largest_priority_so_far() -> None:
    """Algorithm 1, line 6, and the probability each row is drawn with: a
    row given another's leaf (env-major for slot-major) would be drawn by a
    stranger's priority."""
    schema = {k: jnp.zeros(1) for k in ("obs", "action", "reward", "next_obs")}
    schema |= {k: jnp.zeros(1) for k in ("terminated", "truncated")}
    buffer = get_buffer(64, 32, n_envs=2)
    state = with_priorities(empty_ring_like(buffer.init(schema), 8))

    def add(state: Any, ids: list) -> Any:
        rows = {k: jnp.asarray(ids)[:, None] for k in schema}
        return buffer.add(state, rows)

    state = add(state, [1.0, 2.0])  # slot 0: leaves 0 and 1
    state = with_row_priorities(state, jnp.asarray([0, 1]), jnp.asarray([3.0, 0.5]))
    state = add(state, [3.0, 4.0])  # slot 1: leaves 2 and 3
    leaves = np.asarray(leaves_of(state.priorities, 16))
    np.testing.assert_array_equal(leaves[:4], [3.0, 0.5, 3.0, 3.0])
    assert not leaves[4:].any()
    drawn = buffer.sample(state, jax.random.PRNGKey(0)).experience
    ids = np.asarray(drawn["reward"]).reshape(-1).astype(int)
    by_id = np.asarray([0.0, 3.0, 0.5, 3.0, 3.0]) / 9.5
    np.testing.assert_allclose(
        np.asarray(drawn[REPLAY_PROBABILITY]).reshape(-1), by_id[ids], rtol=1e-6
    )


@pytest.mark.parametrize(
    ("agent", "layout"),
    [
        (SAC, {}),
        (SAC, {"replay_on_host": True}),
        (SAC, {"replay_final_share": None}),
        (TD3, {}),
    ],
    ids=["SAC", "SAC-host", "SAC-next-obs-whole", "TD3"],
)
def test_a_critic_step_reprioritises_the_rows_it_drew(agent: Any, layout: dict) -> None:
    """Line 12: priorities never written back, or written at another row's
    leaf, leave PER drawing by stale or foreign errors with no error raised.
    Every leaf a step set holds its own row's (priority + eps)^alpha."""
    replay = trained(
        PrioritisedReplay(), OwnPriority(), agent=agent, **layout
    ).collector_state.buffer_state
    leaves = row_leaves(replay)
    obs = jnp.asarray(replay.experience["obs"])
    own = (np.asarray(own_priority(obs)) + EPS) ** ALPHA
    stepped = (leaves > 0) & (leaves != 1.0)
    assert (leaves > 0).sum() == 48
    assert stepped.sum() >= 8
    np.testing.assert_allclose(leaves[stepped], own[stepped], rtol=1e-5)


def test_alpha_zero_draws_uniformly() -> None:
    """p^0 = 1 for every row written: the draws are uniform."""
    leaves = row_leaves(
        trained(PrioritisedReplay(alpha=0.0)).collector_state.buffer_state
    )
    assert (leaves > 0).sum() == 48
    np.testing.assert_array_equal(leaves[leaves > 0], 1.0)


def test_each_member_keeps_its_own_priorities() -> None:
    """A sweep over alpha (configuration-major members) with two seeds: a
    tree shared across members, or an alpha compiled in from the agent,
    would give members 0 and 1 leaves other than 1, or members 2 and 3 the
    same leaves."""
    run = SAC(IdentityEnv(keep_raw=True), extensions=(PrioritisedReplay(),), **KWARGS)
    state = run.train(
        seed=[0, 1],
        n_timesteps=48,
        sweep={"PrioritisedReplay.alpha": [0.0, 0.6]},
        logging_config=None,
    )[0]
    replay: Any = state.collector_state.buffer_state
    leaves = [row_leaves(jax.tree.map(lambda x, m=m: x[m], replay)) for m in range(4)]
    for uniform in leaves[:2]:
        np.testing.assert_array_equal(uniform[uniform > 0], 1.0)
    assert not np.array_equal(leaves[2], leaves[3])
    assert (leaves[2] != 1.0).sum() > (leaves[2] == 0).sum()
    tops = np.asarray(replay.priorities.levels[-1][:, 0])
    np.testing.assert_allclose(tops, [m.sum() for m in leaves], rtol=1e-5)


@pytest.mark.parametrize("saved", ["prioritised", "uniform"])
def test_a_resumed_run_keeps_its_priorities(saved: str, tmp_path) -> None:
    """A checkpoint without the tree would resume drawing from no rows (a
    zero total) or uniformly with no error. A uniform run resumed with PER
    gives every row it wrote the first priority, 1."""
    first = (PrioritisedReplay(),) if saved == "prioritised" else ()
    path = str(tmp_path / "run.pkl")
    env = IdentityEnv(keep_raw=True)
    done = SAC(env, extensions=first, **KWARGS).train(
        seed=[0], n_timesteps=40, logging_config=None
    )[0]
    save_checkpoint(done, path)
    agent = SAC(env, extensions=(PrioritisedReplay(),), **KWARGS)
    state = load_checkpoint(agent, path)
    restored = replay_of(state).priorities
    if saved == "prioritised":
        saved_tree = replay_of(done).priorities
        np.testing.assert_array_equal(restored.levels[0], saved_tree.levels[0])
    else:
        leaves = row_leaves(
            jax.tree.map(lambda x: x[0], state.collector_state.buffer_state)
        )
        assert (leaves > 0).sum() == 40
        np.testing.assert_array_equal(leaves[leaves > 0], 1.0)
    resumed = agent.train(  # 8 steps more
        seed=[0], n_timesteps=8, initial_state=state, logging_config=None
    )[0]
    leaves = row_leaves(
        jax.tree.map(lambda x: x[0], resumed.collector_state.buffer_state)
    )
    assert (leaves > 0).sum() == 48


@dataclass(frozen=True)
class Unweighted(PrioritisedReplay):
    """Weighs every row 0, so a loss that applies the weights moves no critic."""

    def importance_weights(self, agent_state, ext_state, batch, context):
        return jnp.zeros_like(batch["replay_probabilities"])


@dataclass(frozen=True)
class WeighedObjective(Extension):
    """The critics' squared error, weighed by the context's weights."""

    name: str = "weighed-objective"
    applies_importance_weights: ClassVar[bool] = True

    def critic_objective(self, predictions, targets, ext_state, context):
        return jnp.mean(context.importance_weights * (predictions - targets) ** 2)


@pytest.mark.parametrize("objective", [(), (WeighedObjective(),)], ids=["own", "ext"])
def test_the_critics_loss_weighs_each_row(objective: tuple) -> None:
    """Weights computed but dropped from the loss would leave PER's
    sampling bias uncorrected: with every weight 0 the critics do not move,
    through the agent's own loss or an extension's objective, while they
    move with the weights PER gives."""
    start = trained(Unweighted(), *objective, n_timesteps=0).critic_state.params
    still = trained(Unweighted(), *objective).critic_state.params
    moved = trained(PrioritisedReplay(), *objective).critic_state.params
    jax.tree.map(np.testing.assert_array_equal, still, start)
    assert not all(jax.tree.leaves(jax.tree.map(np.array_equal, moved, start)))


@pytest.mark.parametrize(
    ("make", "error"),
    [
        (
            lambda: DQN(IdentityEnv(discrete=True), extensions=(PrioritisedReplay(),)),
            NotWired,
        ),
        (
            lambda: SAC(IdentityEnv(), n_step=2, extensions=(PrioritisedReplay(),)),
            ValueError,
        ),
        (
            lambda: SAC(
                IdentityEnv(),
                memory=MemoryConfig(kind="gru", hidden_size=8),
                extensions=(PrioritisedReplay(),),
            ),
            ValueError,
        ),
        (
            lambda: SAC(
                IdentityEnv(),
                expert_policy=lambda obs: obs[..., 1:],
                extensions=(PrioritisedReplay(), RLPD(n_steps=8)),
            ),
            ValueError,
        ),
        (
            lambda: SAC(IdentityEnv(), extensions=(PrioritisedReplay(), EVarEst())),
            ValueError,
        ),
        (
            lambda: SAC(
                IdentityEnv(),
                extensions=(PrioritisedReplay(), HLGaussCritic(v_min=-1, v_max=1)),
            ),
            ValueError,
        ),
        (lambda: SAC(IdentityEnv(), extensions=(OwnPriority(),)), ValueError),
    ],
    ids=[
        "DQN",
        "n-step",
        "memory",
        "RLPD",
        "objective-without-weights",
        "head-without-weights",
        "priority-alone",
    ],
)
def test_what_it_cannot_prioritise_is_refused(make: Any, error: type) -> None:
    """Each would run with PER silently off or wrong: an agent whose critic
    step does not reprioritise, windows of rows with no defined priority, a
    kept ring with no priorities, an objective or a critic head dropping
    the weights, a priority with no prioritised replay to set."""
    with pytest.raises(error):
        make().make_context(16)

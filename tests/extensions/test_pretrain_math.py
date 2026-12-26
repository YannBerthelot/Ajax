"""The pretraining helpers and extensions of :mod:`ajax.extensions.pretrain`.

These are integration-style tests: they build real (tiny) flax TrainStates
and drive the pretrain helpers end-to-end. The helpers that need real env
rollouts or buffers with expert flags (``pretrain_critic_mc``,
``refresh_phi_star``) run inside SAC: the MCPretrain and PhiRefresh goldens
of test_sac_extensions_equivalence.py, test_expert_observations.py,
test_expert_extensions_raw_units.py and the probing tests.
"""

from types import SimpleNamespace
from typing import Any, Optional

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import struct

from ajax.agents.REDQ.REDQ import REDQ
from ajax.agents.SAC.SAC import SAC
from ajax.agents.TD3.TD3 import TD3
from ajax.agents.TQC.TQC import TQC
from ajax.extensions.base import ExtensionContext
from ajax.extensions.capabilities import MissingCapability
from ajax.extensions.observe import (
    ExpertActionInput,
    ExpertStateInput,
    TrainingProgressInput,
)
from ajax.extensions.pretrain import (
    BellmanPretrain,
    CloningPretrain,
    ExpertPrefill,
    MCPretrain,
    PhiRefresh,
    pretrain_critic_mc,
    pretrain_critic_online_light,
)
from ajax.networks.memory import MemoryConfig
from ajax.networks.networks import phi_star_critic_state, predict_value
from ajax.state import LoadedTrainState
from tests.environments import paid_action

OBS_DIM = 4
ACTION_DIM = 2
BATCH_SIZE = 8
N_BATCHES = 3


class TinyCritic(nn.Module):
    @nn.compact
    def __call__(self, x):
        h = nn.Dense(16)(x)
        h = nn.relu(h)
        q = nn.Dense(1)(h)
        # Ensemble dimension expected by ``predict_value``.
        return q[None, ...]


@struct.dataclass
class FakePretrainState:
    critic_state: LoadedTrainState
    expert_critic_params: Optional[Any] = None


def _make_critic_state(rng):
    critic = TinyCritic()
    dummy_in = jnp.zeros((1, OBS_DIM + ACTION_DIM))
    params = critic.init(rng, dummy_in)
    return LoadedTrainState.create(
        apply_fn=critic.apply,
        params=params,
        tx=optax.sgd(1e-2),
        target_params=params,
    )


@pytest.fixture
def rng():
    return jax.random.PRNGKey(0)


@pytest.fixture
def pretrain_batches(rng):
    obs_key, act_key = jax.random.split(rng)
    obs = jax.random.normal(obs_key, (N_BATCHES, BATCH_SIZE, OBS_DIM))
    actions = jax.random.normal(act_key, (N_BATCHES, BATCH_SIZE, ACTION_DIM))
    return obs, actions


# ---------------------------------------------------------------------------
# pretrain_critic_online_light
# ---------------------------------------------------------------------------


def test_pretrain_critic_online_light_changes_params(rng, pretrain_batches):
    critic_state = _make_critic_state(rng)
    expert_params = _make_critic_state(jax.random.fold_in(rng, 1)).params
    state = FakePretrainState(
        critic_state=critic_state,
        expert_critic_params=expert_params,
    )
    obs, actions = pretrain_batches
    out = pretrain_critic_online_light(state, obs, actions, n_steps=2, lr_scale=1.0)
    assert isinstance(out, FakePretrainState)
    # At least one leaf in the critic params should change after updates.
    orig_leaves = jax.tree_util.tree_leaves(critic_state.params)
    new_leaves = jax.tree_util.tree_leaves(out.critic_state.params)
    diffs = [
        float(jnp.abs(a - b).sum())
        for a, b in zip(orig_leaves, new_leaves, strict=False)
    ]
    assert max(diffs) > 0.0


def test_pretrain_critic_online_light_zero_lr_is_no_op(rng, pretrain_batches):
    critic_state = _make_critic_state(rng)
    # A different expert, so the loss is not zero and only lr_scale stops the step.
    expert_params = _make_critic_state(jax.random.fold_in(rng, 1)).params
    state = FakePretrainState(
        critic_state=critic_state,
        expert_critic_params=expert_params,
    )
    obs, actions = pretrain_batches
    out = pretrain_critic_online_light(state, obs, actions, n_steps=2, lr_scale=0.0)
    for a, b in zip(
        jax.tree_util.tree_leaves(critic_state.params),
        jax.tree_util.tree_leaves(out.critic_state.params),
        strict=False,
    ):
        assert jnp.allclose(a, b)


def test_bellman_pretrain_binds_the_agent_context():
    """SAC's binding hands BellmanPretrain its buffer, discount, reward scale
    and critic updates; an extension that is already bound keeps its own."""
    ext = BellmanPretrain(n_steps=3)
    context = {
        "buffer": "buffer",
        "gamma": 0.9,
        "reward_scale": 2.0,
        "recurrent": False,
        "update_value_fn": len,
        "update_target_fn": abs,
        "expert_policy": abs,
    }
    bound = ext.bind_to_agent(**context)
    assert (bound.buffer, bound.gamma, bound.reward_scale) == ("buffer", 0.9, 2.0)
    assert (bound.update_value_fn, bound.update_target_fn) == (len, abs)
    assert bound.bind_to_agent(**{**context, "gamma": 0.5}) is bound
    assert ext.bind_to_agent(env_args=None) is ext


def test_mc_pretrain_binds_the_agents_discount_and_reward_scale():
    ext, env = MCPretrain(expert_policy=abs), SimpleNamespace(observers=())
    context = {"env_args": env, "network_args": "net", "gamma": 0.9}
    context.update({"critic_optimizer_args": "opt", "reward_scale": 2.0})
    bound = ext.bind_to_agent(**context, expert_policy=abs)
    assert (bound.env_args, bound.gamma, bound.reward_scale) == (env, 0.9, 2.0)


def test_sac_hands_mc_pretrain_its_own_discount_and_reward_scale():
    """The context SAC binds its extensions to (make_context)."""
    ext = MCPretrain(expert_policy=abs)
    agent = SAC("Pendulum-v1", gamma=0.9, reward_scale=2.0, extensions=(ext,))
    (bound,) = agent.make_context(64)[0].extensions.extensions
    assert (bound.gamma, bound.reward_scale) == (0.9, 2.0)


def test_mc_returns_carry_the_reward_scale():
    """phi* fits G_t = sum_k gamma^k c r_{t+k}, the rewards scaled by the
    agent's reward_scale c as its critic's targets are. On one-step episodes
    paying the expert's 0.5, from a critic at 0 everywhere, the first loss
    is the mean of G^2 = (0.5 c)^2."""
    env, params = paid_action.make()
    net = ("8", "relu")
    agent = SAC(env, env_params=params, actor_architecture=net, critic_architecture=net)
    state = jax.tree.map(
        lambda x: x[0], agent.train(seed=0, n_timesteps=0, logging_config=None)[0]
    )
    zero = jax.tree.map(jnp.zeros_like, state.critic_state.params)
    critic = state.critic_state.replace(params=zero)

    def first_loss(reward_scale: float) -> float:
        out = pretrain_critic_mc(
            state,
            critic,
            lambda obs: jnp.full(obs.shape[:-1] + (1,), 0.5),
            agent.env_args.mode,
            agent.env_args,
            gamma=0.9,
            reward_scale=reward_scale,
            n_mc_steps=8,
            n_mc_episodes=1,
            n_steps=1,
            batch_size=4,
        )
        return float(out[4].initial_loss)

    np.testing.assert_allclose(
        [first_loss(1.0), first_loss(2.0)], [0.25, 1.0], rtol=1e-5
    )


def test_mc_regression_draws_a_fresh_order_of_its_rows_on_each_pass():
    """Bug caught: the regression stepped through time-ordered slices of
    the rollout, in the same order on every pass, so each batch held
    consecutive, correlated steps. Contract: each pass is a permutation of
    the rollout's rows (every row once), in its own order. 16 rows in
    batches of 4 over 8 steps make 2 passes of 4 batches."""
    agent = SAC("Pendulum-v1", actor_architecture=("8",), critic_architecture=("8",))
    state = jax.tree.map(
        lambda x: x[0], agent.train(seed=0, n_timesteps=0, logging_config=None)[0]
    )
    seen = []

    def recording_apply(variables, x, *args, **kwargs):
        jax.debug.callback(lambda rows: seen.append(np.asarray(rows)), x, ordered=True)
        return state.critic_state.apply_fn(variables, x, *args, **kwargs)

    pretrain_critic_mc(
        state,
        state.critic_state.replace(apply_fn=recording_apply),
        lambda obs: jnp.zeros(obs.shape[:-1] + (1,)),
        agent.env_args.mode,
        agent.env_args,
        gamma=0.9,
        reward_scale=1.0,
        n_mc_steps=8,
        n_mc_episodes=2,
        n_steps=8,
        batch_size=4,
    )
    jax.effects_barrier()
    # The first call is the initial loss on the rollout's first slice, the
    # last the diagnostics over every row in the rollout's order.
    time_ordered = seen[-1].reshape(16, -1)
    passes = np.stack(seen[1:-1]).reshape(2, 16, -1)
    for rows in passes:
        np.testing.assert_array_equal(
            np.sort(rows, axis=0), np.sort(time_ordered, axis=0)
        )
    assert not np.array_equal(passes[0], time_ordered)
    assert not np.array_equal(passes[0], passes[1])


def test_bellman_pretrain_needs_the_agent_context_and_a_seeded_replay():
    """Unbound, its pretrain phase raises; without a seeder (ExpertPrefill
    or PriorData) the replay is empty when it runs, so SAC refuses it when
    built, with an expert or without one."""
    context = ExtensionContext(step=jnp.asarray(0), rng=jax.random.PRNGKey(0))
    with pytest.raises(ValueError, match="did not bind"):
        BellmanPretrain().pretrain(None, (), context)
    bellman = (BellmanPretrain(n_steps=1),)
    with pytest.raises(MissingCapability, match="add ExpertPrefill or PriorData"):
        SAC("Pendulum-v1", extensions=bellman)
    with pytest.raises(MissingCapability, match="add ExpertPrefill or PriorData"):
        SAC(
            "Pendulum-v1",
            expert_policy=lambda obs: obs[..., :1],
            extensions=bellman,
        )


@pytest.mark.parametrize("cls", [SAC, TD3, TQC, REDQ], ids=lambda c: c.__name__)
def test_bellman_pretrain_steps_a_discounted_q_critic_with_targets(cls: Any):
    """A replay agent with a discounted Q critic and target critics gives
    BellmanPretrain its critic step (ReplayAgent.extension_values): trained
    for no step, the run is init and pretraining alone, and the pretraining
    moves the critics, not the actor."""
    net = ("8", "relu")
    kw = {"actor_architecture": net, "critic_architecture": net, "batch_size": 8}
    kw.update({"buffer_size": 64, "learning_starts": 8})
    kw.update({"expert_policy": lambda obs: obs[..., :1]})

    def pretrained(*extensions: Any) -> Any:
        agent = cls(
            "Pendulum-v1", extensions=(ExpertPrefill(n_steps=8), *extensions), **kw
        )
        return agent.train(seed=0, n_timesteps=0, logging_config=None)[0]

    plain, stepped = pretrained(), pretrained(BellmanPretrain(n_steps=4))
    same = jax.tree.map(
        np.array_equal, plain.actor_state.params, stepped.actor_state.params
    )
    moved = jax.tree.map(
        np.array_equal, plain.critic_state.params, stepped.critic_state.params
    )
    assert all(jax.tree.leaves(same)) and not any(jax.tree.leaves(moved))


def test_cloning_pretrain_binds_the_agent_context():
    """An agent hands CloningPretrain its env (its observation features
    with it) and actor optimizer; an extension already bound keeps its own,
    and an agent without an actor optimizer leaves it unbound."""
    ext = CloningPretrain(expert_policy=abs, n_steps=8)
    env = SimpleNamespace(observers=(TrainingProgressInput(),))
    context = {"env_args": env, "actor_optimizer_args": "adam", "expert_policy": abs}
    bound = ext.bind_to_agent(**context)
    assert (bound.env_args, bound.actor_optimizer_args) == (env, "adam")
    assert bound.bind_to_agent(**{**context, "env_args": "other"}) is bound
    assert ext.bind_to_agent(env_args=env) is ext


@pytest.mark.parametrize(
    "feature", [ExpertActionInput(), ExpertStateInput(width=1)], ids=["action", "state"]
)
def test_cloning_pretrain_clones_the_expert_the_observations_carry(feature):
    """Observations whose features read the agent's expert would hold another
    expert's in the cloning dataset: binding raises."""
    ext, env = CloningPretrain(expert_policy=abs), SimpleNamespace(observers=(feature,))
    context = {"env_args": env, "actor_optimizer_args": "adam"}
    with pytest.raises(ValueError, match="agent's expert_policy"):
        ext.bind_to_agent(**context, expert_policy=len)
    assert ext.bind_to_agent(**context, expert_policy=abs).env_args is env


def test_cloning_pretrain_comes_before_the_other_pretraining():
    """Cloning seeds the statistics the critic reads: a critic pretrained
    before it would be queried on other inputs, so binding raises."""
    ext, other = CloningPretrain(expert_policy=abs), BellmanPretrain()
    env = SimpleNamespace(observers=())
    context = {"env_args": env, "actor_optimizer_args": "adam"}
    assert ext.bind_to_agent(**context, extensions=(ext, other)).env_args is env
    with pytest.raises(ValueError, match="before the other pretraining"):
        ext.bind_to_agent(**context, extensions=(other, ext))


def test_cloning_pretrain_needs_the_agent_context():
    context = ExtensionContext(step=jnp.asarray(0), rng=jax.random.PRNGKey(0))
    with pytest.raises(ValueError, match="did not bind"):
        CloningPretrain(expert_policy=abs).pretrain(None, (), context)


def test_mc_pretrain_needs_the_agent_context():
    """Unbound (only SAC binds it), its pretrain phase raises rather than
    building phi* from no env, network or optimiser."""
    context = ExtensionContext(step=jnp.asarray(0), rng=jax.random.PRNGKey(0))
    with pytest.raises(ValueError, match="did not bind"):
        MCPretrain(expert_policy=abs).pretrain(None, (), context)


def test_phi_refresh_needs_the_agent_context():
    """Unbound (no agent handed it its buffer), its post_update raises
    rather than never refreshing phi*."""
    context = ExtensionContext(step=jnp.asarray(0), rng=jax.random.PRNGKey(0))
    with pytest.raises(ValueError, match="did not bind"):
        PhiRefresh(expert_policy=abs).post_update(None, (), context)


# ---------------------------------------------------------------------------
# phi* read through the online critic
# ---------------------------------------------------------------------------
TINY_SAC = {"actor_architecture": ("8", "relu"), "critic_architecture": ("8", "relu")}


def test_phi_star_values_leave_out_the_online_critics_prior():
    """Catches phi* read with the online critic's randomized prior
    (critic_prior_scale): phi* is fitted with no prior, so its values are
    its own network's output at its parameters, nothing added."""
    with_prior = SAC("Pendulum-v1", **TINY_SAC, critic_prior_scale=3.0)
    online = with_prior.init(jax.random.PRNGKey(0), with_prior.make_context(1)[1])
    phi_star = SAC("Pendulum-v1", **TINY_SAC)
    phi_star_state = phi_star.init(jax.random.PRNGKey(1), phi_star.make_context(1)[1])
    phi_star_params = phi_star_state.critic_state.params
    observations = jax.random.normal(jax.random.PRNGKey(2), (5, 4))
    values = predict_value(
        phi_star_critic_state(online.critic_state), phi_star_params, observations
    )
    np.testing.assert_allclose(
        values,
        phi_star_state.critic_state.apply_fn(phi_star_params, observations),
        rtol=1e-6,
    )


@pytest.mark.parametrize(
    "setting, value",
    [
        ("share_encoder", True),
        ("critics_share_encoder", True),
        ("critic_quantiles", 5),
        ("memory", MemoryConfig(kind="gru", hidden_size=8)),
    ],
)
def test_mc_pretrain_refuses_a_critic_phi_star_cannot_be_read_through(setting, value):
    """Catches phi* built as a plain feedforward ensemble and then read
    with an online critic whose parameters are laid out otherwise (a shared
    encoder, quantile heads, a memory block): refused when bound, naming
    the setting, before any training. Bound as SAC binds it, with the
    agent's own configs (a recurrent SAC refuses extensions before that)."""
    agent = SAC("Pendulum-v1", **TINY_SAC)
    network_args = agent.network_args.replace(**{setting: value})
    with pytest.raises(ValueError, match=setting):
        MCPretrain(expert_policy=abs).bind_to_agent(
            env_args=agent.env_args, network_args=network_args, expert_policy=abs
        )


@pytest.mark.parametrize("n_mc_steps, n_mc_episodes", [(25, 10), (255, 1)])
def test_mc_pretraining_with_fewer_transitions_than_one_batch_is_refused(
    n_mc_steps: int, n_mc_episodes: int
) -> None:
    """Bug caught: a rollout of fewer than 256 transitions (one batch of its
    regression) built, then divided by zero batches while it was traced."""
    with pytest.raises(ValueError, match="n_mc_steps"):
        MCPretrain(
            lambda obs: obs[..., :1], n_mc_steps=n_mc_steps, n_mc_episodes=n_mc_episodes
        )

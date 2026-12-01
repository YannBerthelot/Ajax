import jax
import jax.numpy as jnp
import numpy as np

from ajax.agents.TD3.TD3 import TD3, make_default_action_pipeline
from ajax.controller import acting_state
from ajax.environments.interaction import get_pi
from ajax.networks.deterministic import get_initialized_td3_actor_critic
from tests.agents.TD3.test_td3_metrics import KEY, NET, _batch, make_context


def test_td3_networks_are_plain_mlps():
    """Fujimoto's actor and critic are plain MLPs (sfujim/TD3, TD3.py): only
    Dense kernels and biases, no LayerNorm on the critic's encoder output."""
    agent = TD3(env_id="Pendulum-v1")
    nets = get_initialized_td3_actor_critic(
        jax.random.PRNGKey(0),
        agent.env_args,
        agent.actor_optimizer_args,
        agent.critic_optimizer_args,
        agent.network_args,
    )
    for net in nets:
        paths = [
            [getattr(k, "key", k) for k in path]
            for path, _ in jax.tree_util.tree_flatten_with_path(net.params)[0]
        ]
        assert {path[-1] for path in paths} == {"kernel", "bias"}, paths
        assert not any("norm" in str(k).lower() for p in paths for k in p), paths


def test_adam_eps_is_the_references():
    """The reference's torch.optim.Adam keeps torch's eps, 1e-8 (sfujim/TD3
    @34770cc TD3.py:83, :87), not Ajax's shared 1e-5."""
    agent = TD3(env_id="Pendulum-v1")
    assert agent.actor_optimizer_args.eps == agent.critic_optimizer_args.eps == 1e-8


def test_td3_starts_every_layer_as_torch_nn_linear():
    """sfujim/TD3 (camera-ready bc98e62, as at 34770cc) never re-initialises
    its nn.Linear layers: torch's default, every kernel and bias uniform in
    +-1/sqrt(fan_in), the actor's last layer included."""
    agent = TD3(env_id="Pendulum-v1")
    actor_state, critic_state = get_initialized_td3_actor_critic(
        jax.random.PRNGKey(0),
        agent.env_args,
        agent.actor_optimizer_args,
        agent.critic_optimizer_args,
        agent.network_args,
    )
    actor = actor_state.params["params"]
    critic = jax.tree.map(lambda x: x[0], critic_state.params["params"]["ensemble"])
    obs_dim, act_dim = 3, 1  # Pendulum
    layers = {  # name: (params, fan_in); TD3's 256-256 hidden layers
        "actor hidden 0": (actor["hidden"]["layers_0"], obs_dim),
        "actor hidden 1": (actor["hidden"]["layers_2"], 256),
        "actor head": (actor["head"], 256),
        "critic hidden 0": (
            critic["encoder"]["network"]["layers_0"],
            obs_dim + act_dim,
        ),
        "critic hidden 1": (critic["encoder"]["network"]["layers_2"], 256),
        "Q": (critic["model"], 256),
    }
    for name, (layer, fan_in) in layers.items():
        bound = 1 / np.sqrt(fan_in)
        kernel, bias = np.asarray(layer["kernel"]), np.asarray(layer["bias"])
        assert np.abs(kernel).max() <= bound and np.abs(bias).max() <= bound, name
        assert np.abs(kernel).max() > 0.5 * bound and np.any(bias), name
        if kernel.size >= 256:  # a uniform's variance, bound**2 / 3
            np.testing.assert_allclose(kernel.var(), bound**2 / 3, rtol=0.3)


def test_the_behaviour_policy_adds_its_exploration_noise():
    """clip(mu(s) + N(0, sigma^2), -1, 1) after the warm-up (Fujimoto et al.,
    2018): at sigma = 0.3 the executed action is off the actor's mean by
    about sigma, and at sigma = 0 it is the mean."""
    agent = TD3(env_id="Pendulum-v1", n_envs=64)
    state = jax.tree.map(
        lambda x: x[0], agent.train(seed=0, n_timesteps=0, logging_config=None)[0]
    )
    keys = jax.random.split(jax.random.PRNGKey(1), 3)
    actor = state.actor_state
    mean = get_pi(actor, actor.params, state.collector_state.last_obs)[0].mean()

    def act(sigma: float):
        pipeline = make_default_action_pipeline(False, sigma)
        acting = acting_state(state)
        return pipeline(
            state, acting, None, keys[0], False, keys[1], keys[2]
        ).env_action

    np.testing.assert_allclose(act(0.0), np.clip(mean, -1.0, 1.0), atol=1e-6)
    spread = np.std(np.asarray(act(0.3) - mean))
    assert 0.2 < spread < 0.4, spread


def test_a_given_pipeline_replaces_the_default_one():
    new = make_default_action_pipeline(False, 0.1)
    agent = TD3(env_id="Pendulum-v1", action_pipeline=new)
    assert agent.choose_behaviour(make_context(agent)) is new


def test_the_target_noise_clip_reaches_the_update():
    """The critics' target clips its noise at the agent's
    ``target_noise_clip``: the share of the draws it clips is theirs beyond
    0.2, not beyond the default 0.5."""
    agent = TD3(
        env_id="Pendulum-v1",
        actor_architecture=NET,
        critic_architecture=NET,
        target_policy_noise=1.0,
        target_noise_clip=0.2,
    )
    context = make_context(agent)
    state = agent.init(KEY, context)
    batch = jax.tree.map(lambda x: jnp.tile(x, (16, 1)), _batch(agent))
    _, aux, _ = agent.update_critic(state, batch, None, context)
    noise = jax.random.normal(state.get_keys_and_new_state()[0], batch.action.shape)
    assert float(aux.target_noise_clip_frac) == float((jnp.abs(noise) > 0.2).mean())
    assert float(aux.target_noise_clip_frac) != float((jnp.abs(noise) > 0.5).mean())


# -- With memory: Ni et al.'s recurrent TD3 (pomdp-baselines e7c19c3) --------


def test_recurrent_td3_steps_its_actor_at_every_update():
    """policy_rnn.py:180-206 steps the actor and both targets at every
    update; sfujim/TD3 every second (the delay without memory)."""
    from ajax.networks.memory import MemoryConfig

    assert TD3("Pendulum-v1").policy_delay == 2
    assert TD3("Pendulum-v1", memory=MemoryConfig("gru")).policy_delay == 1


def _recurrent_loss(state, batch, carries, *, shift: float, minimum: bool):
    """The actor's loss with critic 0's output moved up by shift."""
    from ajax.agents.TD3.TD3 import compute_policy_loss

    critic = state.critic_state
    params = jax.tree_util.tree_map_with_path(
        lambda path, w: (
            w.at[0].add(shift)
            if "['model']['bias']" in jax.tree_util.keystr(path)
            else w
        ),
        critic.params,
    )
    loss, _ = compute_policy_loss(
        state.actor_state.params,
        state.actor_state,
        critic.replace(params=params),
        batch.obs,
        carries,
        critics_minimum=minimum,
    )
    return float(loss)


def _shift_critic(critic, member: int, shift: float):
    """critic with member's output layer bias moved up by shift: that
    critic's every value read shift higher, the others' unchanged."""
    params = jax.tree_util.tree_map_with_path(
        lambda path, w: (
            w.at[member].add(shift)
            if "['model']['bias']" in jax.tree_util.keystr(path)
            else w
        ),
        critic.params,
    )
    return critic.replace(params=params)


def test_td3s_actor_loss_reads_critic_one_alone():
    """sfujim/TD3 TD3.py:140: actor_loss = -Q1(s, mu(s)).mean(). Critic 0
    read 100 higher lowers the loss by exactly 100 and leaves its gradient;
    critic 1 read 100 higher, or 100 lower so that it is the minimum,
    changes neither. Catches an actor loss reading the critics' minimum or
    mean, or the wrong member once the loss applies critic 0 alone."""
    from ajax.agents.TD3.TD3 import compute_policy_loss

    agent = TD3("Pendulum-v1", actor_architecture=NET, critic_architecture=NET)
    state = agent.init(KEY, make_context(agent))
    obs = _batch(agent).obs
    actor = state.actor_state

    def loss_and_grad(critic):
        def loss(params):
            return compute_policy_loss(params, actor, critic, obs)[0]

        return jax.value_and_grad(loss)(actor.params)

    base, base_grad = loss_and_grad(state.critic_state)
    for member, shift, moves in ((0, 100.0, -100.0), (1, 100.0, 0.0), (1, -100.0, 0.0)):
        shifted, grad = loss_and_grad(_shift_critic(state.critic_state, member, shift))
        # float32 losses of order 1 to 100: 1e-4 absolute covers rounding.
        np.testing.assert_allclose(float(shifted), float(base) + moves, atol=1e-4)
        # A constant added to Q leaves dQ/da, so the actor's gradient; the
        # tolerance covers float32 rounding of the same products.
        for leaf, base_leaf in zip(
            jax.tree.leaves(grad), jax.tree.leaves(base_grad), strict=True
        ):
            np.testing.assert_allclose(leaf, base_leaf, rtol=1e-5, atol=1e-7)


def test_recurrent_td3s_actor_maximises_the_critics_minimum():
    """td3.py:155-157: policy_loss = -min(q1, q2). Critic 0 read 100 higher
    leaves the minimum, critic 1's, as it was; sfujim's -Q1 drops by 100."""
    from ajax.agents.recurrent import sample_replay
    from ajax.networks.memory import MemoryConfig

    agent = TD3(
        "Pendulum-v1",
        memory=MemoryConfig("gru", 8),
        learning_starts=96,
        batch_size=4,
        sequence_length=8,
    )
    state, _ = agent.train(seed=0, n_timesteps=96, logging_config=None)
    state = jax.tree.map(lambda leaf: leaf[0], state)
    batch, carries = sample_replay(state, agent.buffer, KEY, True, burn_in=0)

    ni = [
        _recurrent_loss(state, batch, carries, shift=s, minimum=True) for s in (0, 100)
    ]
    first = [
        _recurrent_loss(state, batch, carries, shift=s, minimum=False) for s in (0, 100)
    ]

    np.testing.assert_allclose(ni[1], ni[0], rtol=1e-6)
    np.testing.assert_allclose(first[1], first[0] - 100.0, rtol=1e-5)

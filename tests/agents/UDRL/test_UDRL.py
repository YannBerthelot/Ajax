"""End-to-end tests for the UDRL agent. The runs here are tiny: a warm-up of
one episode and a training phase after each episode (PHASES), so that a few
dozen steps train."""

from typing import Any, cast

import distrax
import gymnax
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import struct

from ajax.agents.UDRL import UDRL as udrl_file
from ajax.agents.UDRL.UDRL import UDRL, UDRLState
from ajax.environments.interaction import get_pi
from ajax.environments.utils import get_state_action_shapes
from ajax.extensions.observe import PreviousReward
from ajax.networks.networks import CNNSpec
from tests.environments.identity_env import IdentityEnv

PHASES: dict[str, Any] = {
    "n_warm_up_episodes": 1,
    "n_episodes_per_iter": 1,
    "replay_size": 8,
}


def test_UDRL_train_updates_actor_params():
    """A run past its first episode (Pendulum's 200 steps) moves the actor's
    parameters from the run's own initial ones (gradients flow), and the
    actor's observation carries the (d_r, d_h) command after the env's own
    columns."""
    agent = UDRL(
        env_id="Pendulum-v1",
        n_envs=1,
        n_steps=8,
        batch_size=8,
        n_updates_per_iter=4,
        **PHASES,
    )
    state, _ = agent.train(seed=42, n_timesteps=208, logging_config=None)
    assert np.asarray(state.training_phases).item() == 1
    # The run initialises on the first half of its seed's key (TrainLoop's
    # fresh_state); train(n_timesteps=0) would still run one iteration.
    key = jax.random.split(jax.random.PRNGKey(42))[0]
    initial = agent.init(key, agent.make_context(208)[1])

    def any_diff(a, b):
        leaves_a = jax.tree_util.tree_leaves(a)
        leaves_b = jax.tree_util.tree_leaves(b)
        return any(
            not jnp.allclose(la, lb) for la, lb in zip(leaves_a, leaves_b, strict=False)
        )

    assert any_diff(state.actor_state.params, initial.actor_state.params)
    obs_shape, _ = get_state_action_shapes(agent.env_args.env)
    assert state.collector_state.last_obs.shape[-1] == obs_shape[0] + 2


@pytest.mark.parametrize("return_max", [None, 2.0])
def test_the_actor_sees_the_command_scaled_once_when_acting_and_training(
    monkeypatch: pytest.MonkeyPatch, return_max: Any
) -> None:
    """The replay keeps the raw command; the actor reads it scaled by
    (command_scale_r, command_scale_h) = (0.04, 0.01) at both of its sites,
    once (paper, appendix): acting on the first step, where the command is
    the warm-up's (0, 100), and fitting a batch whose realised command is
    (3, 8), its return at most command_return_max (2 when given, the
    notebook's clip)."""
    seen, get_pi = [], udrl_file.get_pi
    cartpole = np.array([1.0, 0.5, -0.5, 0.25], np.float32)

    def recording(actor_state, actor_params, obs, **kw):
        jax.debug.callback(lambda o: seen.append(np.asarray(o)), obs)
        return get_pi(actor_state, actor_params, obs, **kw)

    def batch(replay, key, size):
        observations = jnp.tile(jnp.asarray(cartpole), (size, 1))
        actions = jnp.zeros((size, 1), jnp.int32)
        return observations, actions, jnp.full((size,), 3.0), jnp.full((size,), 8.0)

    monkeypatch.setattr(udrl_file, "get_pi", recording)
    monkeypatch.setattr(udrl_file, "sample_trailing_segments", batch)
    agent = UDRL(
        env_id="CartPole-v1",
        n_envs=1,
        n_steps=1,
        batch_size=2,
        n_updates_per_iter=1,
        command_scale_r=0.04,
        command_scale_h=0.01,
        command_return_max=return_max,
        **PHASES,
    )
    state, _ = agent.train(seed=0, n_timesteps=64, logging_config=None)
    jax.effects_barrier()
    phases = cast(UDRLState, state).training_phases
    assert np.asarray(phases).item() >= 1  # the premise: a batch was fitted
    acting = [x.reshape(-1, 6)[0] for x in seen if x.shape[-2] == 1]
    training = np.concatenate([x.reshape(-1, 6) for x in seen if x.shape[-2] == 2])
    np.testing.assert_allclose(acting[0][-2:], [0.0, 100.0 * 0.01], rtol=1e-6)
    realised = 3.0 if return_max is None else return_max
    np.testing.assert_allclose(
        training[:, -2:], [[realised * 0.04, 8.0 * 0.01]] * len(training), rtol=1e-6
    )


def test_the_actor_reads_its_return_at_most_its_maximum_and_its_horizon_at_least_one():
    """The notebook's ScaledIntent, before scaling: a desired return of 500
    is read as the maximum 300, a horizon of 0 as 1."""
    raw = jnp.array([[7.0, 500.0, 0.0], [7.0, 20.0, 5.0]])
    read = udrl_file.scale_command(raw, 0.1, 0.01, return_max=300.0)
    np.testing.assert_allclose(read, [[7.0, 30.0, 0.01], [7.0, 2.0, 0.05]], rtol=1e-6)
    unclipped = udrl_file.scale_command(raw, 0.1, 0.01)
    np.testing.assert_allclose(unclipped[0], [7.0, 50.0, 0.01], rtol=1e-6)


def test_UDRL_evaluates_its_discrete_actions_sampled():
    """Catches UDRL's evaluation taking the most probable action (the paper
    evaluates with Algorithm 2, which samples; the notebook's _eval acts
    on_policy): an actor whose every parameter is 0 but its output bias,
    log 0.3 and log 0.7, on the discrete identity task (each step pays its
    action) earns 0.7 a step (512 episodes of 3 or 5 steps: about 2,000
    steps, standard error 0.01; 0.05 is five)."""
    env = IdentityEnv(discrete=True)
    agent = UDRL(env_id=env, env_params=env.default_params, replay_size=2)
    context = agent.make_context(64)[1]
    state = agent.init(jax.random.PRNGKey(0), context)

    def fixed(leaf: jax.Array) -> jax.Array:
        if leaf.shape == (2,):  # the output layer's bias, the only one of 2
            return jnp.log(jnp.array([0.3, 0.7]))
        return jnp.zeros_like(leaf)

    actor = state.actor_state
    state = state.replace(
        actor_state=actor.replace(params=jax.tree.map(fixed, actor.params))
    )
    metrics = agent.evaluation_metrics(state, jax.random.PRNGKey(1), context, 512)
    per_step = (
        metrics["Eval/episodic mean reward"] / metrics["Eval/mean episodic length"]
    )
    np.testing.assert_allclose(per_step, 0.7, atol=0.05)


def test_each_env_draws_its_own_exploratory_return_once_the_returns_spread(monkeypatch):
    """Sec. 2.2.4 restarts an env's command at d_r ~ U(R, R + std), a draw
    per env: once the top episodes' returns differ (std > 0), the envs'
    fresh returns differ too. Catches a draw collapsed to its upper end, which
    gives every env the command R + std and no exploration."""
    drawn, update_command = [], udrl_file.update_command

    def recording(last_return, last_horizon, reward, done, initial_return, horizon):
        jax.debug.callback(lambda r: drawn.append(np.asarray(r)), initial_return)
        return update_command(
            last_return, last_horizon, reward, done, initial_return, horizon
        )

    monkeypatch.setattr(udrl_file, "update_command", recording)
    agent = UDRL(
        env_id="CartPole-v1",
        n_envs=8,
        n_steps=16,
        batch_size=8,
        n_updates_per_iter=1,
        n_warm_up_episodes=8,
        n_episodes_per_iter=8,
        replay_size=32,
        command_topk=16,
    )
    state, _ = agent.train(seed=0, n_timesteps=8 * 16 * 6, logging_config=None)
    jax.effects_barrier()
    assert np.all(np.asarray(state.command_target_return_std) > 0)  # the premise
    assert np.ptp(drawn[-1]) > 0


def test_UDRL_logs_its_training_metrics_and_evaluation_without_a_backend():
    """With a logging config and no backend, ``train`` returns a row per
    log (every 64 env steps: 8 ticks of 8) of the training metrics, the last
    training phase's loss among them, and the shared evaluation of its
    policy, with the command it starts from (the last evaluation's: the
    final state's targets); without one, nothing."""
    from ajax.logging.wandb_logging import LoggingConfig

    agent = UDRL(
        env_id="CartPole-v1",
        n_envs=1,
        n_steps=8,
        batch_size=8,
        n_updates_per_iter=4,
        **PHASES,
    )
    config = LoggingConfig(log_frequency=64, backends=())
    state, rows = agent.train(seed=[0, 1], n_timesteps=128, logging_config=config)
    assert rows["timestep"].tolist() == [[64, 128], [64, 128]]
    for key, target in (
        ("Eval/commanded return", state.command_target_return),
        ("Eval/commanded horizon", state.command_target_horizon),
    ):
        np.testing.assert_array_equal(rows[key][:, -1], target)
    finite = ("Train/actor_loss", "Eval/episodic mean reward")
    other = ("Train/episodic mean reward", "Eval/mean episodic length")
    assert set(finite + other) <= set(rows)
    for key in finite:
        assert jnp.isfinite(rows[key]).all(), key
    assert agent.train(seed=0, n_timesteps=64, logging_config=None)[1] is None


def test_UDRL_logs_the_returns_of_whole_episodes():
    """CartPole pays 1 a step, so an episode returns its length; with 4-step
    ticks its episodes span several. The logged training return is the
    house one (the env's mean of its last 10 whole episodes), read here from
    the replay, which keeps every episode of the run, in the order they
    ended."""
    from ajax.logging.wandb_logging import LoggingConfig

    # The returns are logged, not learned: one update a phase.
    agent = UDRL(
        env_id="CartPole-v1",
        n_envs=1,
        n_steps=4,
        batch_size=8,
        n_updates_per_iter=1,
        n_warm_up_episodes=4,
        n_episodes_per_iter=4,
        replay_size=64,
    )
    config = LoggingConfig(log_frequency=256, backends=())
    state, rows = agent.train(seed=[0], n_timesteps=256, logging_config=config)
    replay = jax.tree.map(lambda x: np.asarray(x[0]), state.replay)
    assert replay.kept.sum() == replay.n_ended  # the premise: all kept
    kept = np.flatnonzero(replay.kept)
    lengths = replay.length[kept[np.argsort(replay.end_order[kept])]]
    assert lengths.min() > 4  # every episode spans ticks
    np.testing.assert_allclose(
        rows["Train/episodic mean reward"][0, -1], lengths[-10:].mean()
    )


def test_UDRL_refuses_n_epochs():
    """UDRL takes ``n_updates_per_iter`` gradient steps per training phase;
    the ``n_epochs`` it once accepted and ignored is gone."""
    with pytest.raises(TypeError, match="n_epochs"):
        UDRL(env_id="Pendulum-v1", n_epochs=2)


@pytest.mark.parametrize(
    ("argument", "replacement"),
    [("buffer_capacity", "replay_size"), ("command_target_tau", "phase")],
)
def test_UDRL_names_what_replaces_an_argument_0_8_0_removed(argument, replacement):
    """Catches a removed argument refused as unknown, with no pointer to what
    replaces it (the 0.8.0 upgrade notes)."""
    with pytest.raises(TypeError, match=replacement):
        UDRL(env_id="Pendulum-v1", **{argument: 8})


def test_UDRL_gamma_discounts_only_its_diagnostic():
    """As udrl.md says: commands, top-K statistics and training targets sum
    rewards undiscounted, as in the paper, so gamma leaves training as it
    is and changes only the logged returns-to-go (Train/mean_rtg)."""
    from ajax.logging.wandb_logging import LoggingConfig

    logging = LoggingConfig(log_frequency=32, backends=())
    runs = {}
    for gamma in (1.0, 0.5):
        agent = UDRL(
            env_id="CartPole-v1",
            n_envs=1,
            n_steps=8,
            batch_size=8,
            gamma=gamma,
            n_updates_per_iter=4,
            **PHASES,
        )
        runs[gamma] = agent.train(seed=0, n_timesteps=128, logging_config=logging)
    (plain, plain_logs), (discounted, discounted_logs) = runs[1.0], runs[0.5]
    assert np.asarray(plain.training_phases).item() >= 1  # the premise: training
    for a, b in zip(
        jax.tree.leaves(plain.actor_state.params),
        jax.tree.leaves(discounted.actor_state.params),
        strict=True,
    ):
        np.testing.assert_array_equal(a, b)
    rtg = (
        np.asarray(plain_logs["Train/mean_rtg"]),
        np.asarray(discounted_logs["Train/mean_rtg"]),
    )
    assert np.isfinite(rtg[0]).any() and (rtg[1] < rtg[0])[np.isfinite(rtg[0])].all()


def test_on_images_the_command_moves_each_states_action_scores_its_own_way():
    """On MinAtar's images (the network the id declares), changing the
    command moves the action scores of two images by different amounts: its
    bilinear output layer reads the command as the weights of the image's
    features. Catches the command joined at a plain output layer, where it
    moves every image's scores by the same amount up to rounding (UDRL's
    MinAtar runs of earlier versions)."""
    agent = UDRL(env_id="Breakout-MinAtar", replay_size=2)
    state = agent.init(jax.random.PRNGKey(0), agent.make_context(64)[1])
    images = jax.random.bernoulli(jax.random.PRNGKey(1), 0.2, (2, 400))

    def scores(command: list[float]) -> jax.Array:
        commands = jnp.tile(jnp.asarray(command, jnp.float32), (2, 1))
        raw = jnp.concatenate([images.astype(jnp.float32), commands], axis=-1)
        obs = udrl_file.scale_command(raw, agent.command_scale_r, agent.command_scale_h)
        pi, _ = get_pi(state.actor_state, state.actor_state.params, obs)
        # Centred: distrax's logits are log-probabilities, each state's
        # shifted by its own normaliser.
        return pi.logits - pi.logits.mean(-1, keepdims=True)

    moved = np.asarray(scores([20.0, 50.0]) - scores([1.0, 100.0]))
    assert np.abs(moved).max() > 0
    assert np.abs(moved[0] - moved[1]).max() > 0.01 * np.abs(moved).max()


def test_UDRL_reads_an_image_and_its_features_beside_the_command():
    """A flat image (CartPole's first three observations as a 1 x 1 x 3
    image), one feature after it (cnn_extra_obs_dim) and the (d_r, d_h)
    command UDRL appends: the CNN reads the image, the feature and the
    command join its embedding."""
    spec = CNNSpec(channels=(4,), kernel_sizes=(1,), strides=(1,), feature_dim=8)
    agent = UDRL(
        env_id="CartPole-v1",
        cnn_image_shape=(1, 1, 3),
        cnn_extra_obs_dim=1,
        cnn_spec=spec,
        n_steps=4,
        batch_size=4,
        n_updates_per_iter=1,
        replay_size=2,
    )
    state, _ = agent.train(seed=0, n_timesteps=8, logging_config=None)
    shapes = [leaf.shape[1:] for leaf in jax.tree.leaves(state.actor_state.params)]
    assert (1, 1, 3, 4) in shapes  # the convolution reads the image's channels
    assert state.collector_state.last_obs.shape[-1] == 4 + 2


def test_UDRL_refuses_a_dataset():
    """Its replay holds its own episodes: no offline training."""
    with pytest.raises(ValueError, match="cannot train offline"):
        UDRL(env_id="Pendulum-v1").train_offline(dataset=None, n_updates=1)


def push(obs):
    return jnp.full(obs.shape[:-1] + (1,), 0.5)


def test_UDRL_logs_the_return_of_its_eval_expert_policy():
    """Each evaluation logs eval_expert_policy's return on its episodes,
    which takes no other part in the run: the one the same expert logs as
    the run's expert_policy (without a transform it only rides along), NaN
    without either."""
    from ajax.logging.wandb_logging import LoggingConfig

    logging = LoggingConfig(log_frequency=16, backends=())
    key = "Eval/episodic mean expert reward"
    kwargs = {"n_steps": 8, "batch_size": 8, "n_updates_per_iter": 2}

    def logged(**expert: Any) -> np.ndarray:
        agent = UDRL(env_id="Pendulum-v1", **kwargs, **expert)
        return np.asarray(agent.train(0, 32, logging_config=logging)[1][key])

    watched = logged(eval_expert_policy=push)
    assert np.isfinite(watched).all()
    np.testing.assert_array_equal(watched, logged(expert_policy=push))
    assert np.isnan(logged()).all()


def test_UDRL_reads_its_command_through_the_notebooks_network():
    """The authors' notebook's network and optimiser (ProductNetwork,
    UpsideDownAgent): a bilinear first layer, whose weights the command sets
    (at a zero command they start at zero, so every state gets the same
    policy; joined to the observation it would not), hidden kernels
    orthogonal with gain sqrt 2, torch's default output layer (each weight
    within 1 / sqrt(128)), and Adam's eps at torch's 1e-8."""
    states = jax.random.normal(jax.random.PRNGKey(1), (4, 4))

    def first_policies(command_layer: str) -> tuple[np.ndarray, Any, UDRL]:
        agent = UDRL(env_id="CartPole-v1", command_layer=command_layer, replay_size=2)
        state = agent.init(jax.random.PRNGKey(0), agent.make_context(64)[1])
        obs = jnp.concatenate([states, jnp.zeros((4, 2))], axis=-1)
        pi, _ = get_pi(state.actor_state, state.actor_state.params, obs)
        return np.asarray(pi.logits), state.actor_state.params, agent

    bilinear, params, agent = first_policies("bilinear")
    np.testing.assert_allclose(
        bilinear, np.broadcast_to(bilinear[0], (4, 2)), atol=1e-6
    )
    joined, _, _ = first_policies("concat")
    assert np.abs(joined - joined[0]).max() > 1e-4
    kernels = {
        jax.tree_util.keystr(path): np.asarray(leaf)
        for path, leaf in jax.tree_util.tree_leaves_with_path(params)
        if jax.tree_util.keystr(path).endswith("['kernel']")
    }
    hidden = [k for name, k in kernels.items() if k.shape == (64, 128)]
    assert len(hidden) == 1
    np.testing.assert_allclose(hidden[0] @ hidden[0].T, 2.0 * np.eye(64), atol=1e-4)
    output = [k for name, k in kernels.items() if k.shape == (128, 2)]
    assert len(output) == 1 and np.abs(output[0]).max() <= 1 / np.sqrt(128)
    assert agent.actor_optimizer_args.eps == 1e-8


def test_UDRL_refuses_an_unknown_command_layer():
    with pytest.raises(ValueError, match="command_layer"):
        UDRL(env_id="CartPole-v1", command_layer="film")


def test_UDRL_acts_continuously_through_the_papers_normal_and_keeps_its_box():
    """App. C.1: a continuous UDRL policy is a Normal per action, its mean
    through tanh and its log std within [-6, 2], not a squashed one; its
    samples are clipped into [-1, 1]. Widened to its largest std, e^2
    (log-std bias 10), the policy draws far outside the box, yet every
    action it stores lies in it, some on its bounds."""
    params = gymnax.make("Pendulum-v1")[1].replace(max_steps_in_episode=16)
    agent = UDRL(
        env_id="Pendulum-v1",
        env_params=params,
        n_steps=8,
        batch_size=8,
        n_updates_per_iter=1,
        **{**PHASES, "n_warm_up_episodes": 0},
    )
    context = agent.make_context(64)[1]
    state = agent.init(jax.random.PRNGKey(0), context)

    def widened(path: Any, leaf: jax.Array) -> jax.Array:
        name = jax.tree_util.keystr(path)
        return (
            jnp.full_like(leaf, 10.0) if "log_std" in name and "bias" in name else leaf
        )

    actor = state.actor_state
    params_wide = jax.tree_util.tree_map_with_path(widened, actor.params)
    state = state.replace(actor_state=actor.replace(params=params_wide))
    obs = jax.random.normal(jax.random.PRNGKey(2), (16, 5))
    pi, _ = get_pi(state.actor_state, state.actor_state.params, obs)
    assert type(pi) is distrax.Normal
    assert (np.abs(np.asarray(pi.loc)) <= 1.0).all()
    np.testing.assert_allclose(np.log(np.asarray(pi.scale)), 2.0, atol=1e-3)
    iterate = jax.jit(lambda s: agent.iterate(s, context)[0])
    for _ in range(4):  # 4 ticks of 8 steps
        state = iterate(state)
    replay = state.replay
    written = np.arange(replay.rewards.shape[-1]) < np.asarray(replay.length)[:, None]
    actions = np.asarray(replay.actions)[written]
    assert actions.size == 32 and (np.abs(actions) <= 1.0).all()
    assert (np.abs(actions) == 1.0).any()


@pytest.mark.parametrize(
    ("ended", "warm_up", "per_phase", "due"),
    [
        (49, 50, 20, 0),
        (50, 50, 20, 1),
        (69, 50, 20, 1),
        (70, 50, 20, 2),
        (0, 0, 20, 0),
        (1, 0, 20, 1),
        (20, 0, 20, 1),
        (21, 0, 20, 2),
        (1, 0, 1, 1),
        (2, 0, 1, 2),
    ],
)
def test_training_phases_fall_due_after_the_warm_up_then_every_n_episodes(
    ended, warm_up, per_phase, due
):
    """Algorithm 1: training starts once the warm-up's episodes have ended
    (at least one), then follows every n_episodes_per_iter more. Catches a
    phase per episode, one before the warm-up ends, or, with no warm-up, a
    second phase one episode early (counted from episode 0, not 1)."""
    assert (
        int(udrl_file.count_due_phases(jnp.asarray(ended), warm_up, per_phase)) == due
    )


def test_the_warm_up_acts_at_random_whatever_the_policy():
    """Algorithm 1, line 1: the warm-up's episodes act at random. An actor
    choosing action 1 with probability 0.99 stores about half ones during
    its warm-up on the discrete identity task (512 actions: standard error
    0.022; 0.15 is over six of them), not 0.99."""
    env = IdentityEnv(discrete=True)
    agent = UDRL(
        env_id=env,
        env_params=env.default_params,
        n_envs=4,
        replay_size=256,
        n_warm_up_episodes=1000,
    )
    context = agent.make_context(512)[1]
    state = agent.init(jax.random.PRNGKey(0), context)

    def choosing_one(leaf: jax.Array) -> jax.Array:
        if leaf.shape == (2,):  # the output layer's bias, the only one of 2
            return jnp.log(jnp.array([0.01, 0.99]))
        return jnp.zeros_like(leaf)

    actor = state.actor_state
    params = jax.tree.map(choosing_one, actor.params)
    state = state.replace(actor_state=actor.replace(params=params))
    iterate = jax.jit(lambda s: agent.iterate(s, context)[0])
    for _ in range(8):  # 8 ticks of 16 steps in 4 envs
        state = iterate(state)
    replay = state.replay
    written = np.arange(replay.rewards.shape[-1]) < np.asarray(replay.length)[:, None]
    actions = np.asarray(replay.actions)[written][:, 0]
    assert actions.size == 512
    assert abs(actions.mean() - 0.5) < 0.15


def test_the_commands_targets_are_the_best_episodes_statistics():
    """Sec. 2.2.4, as the notebook's train_step reads them: after a phase,
    the target return is the mean of the best command_topk episodes'
    returns, its spread their population standard deviation (np.std), and
    the target horizon the floor of their mean length. Read back from the
    replay by hand, among the 12 episodes it held at the one phase (one
    step a tick: the phase follows the 12th episode at once): catches the
    statistics of all kept episodes, a sample standard deviation, or a
    fractional horizon."""
    agent = UDRL(
        env_id="CartPole-v1",
        n_steps=1,
        batch_size=8,
        n_updates_per_iter=1,
        n_warm_up_episodes=12,
        n_episodes_per_iter=100,
        replay_size=64,
        command_topk=5,
    )
    state, _ = agent.train(seed=0, n_timesteps=512, logging_config=None)
    seed = jax.tree.map(lambda x: np.asarray(x[0]), state)
    assert seed.training_phases == 1
    kept = np.flatnonzero(seed.replay.kept & (seed.replay.end_order < 12))
    ranked = sorted(
        kept, key=lambda s: (seed.replay.episode_return[s], seed.replay.end_order[s])
    )
    best = ranked[-5:]
    returns, lengths = seed.replay.episode_return[best], seed.replay.length[best]
    np.testing.assert_allclose(seed.command_target_return, returns.mean(), rtol=1e-6)
    np.testing.assert_allclose(seed.command_target_return_std, returns.std(), rtol=1e-5)
    assert seed.command_target_horizon == np.floor(lengths.mean())


def test_evaluation_starts_from_the_lower_end_of_the_exploratory_draw():
    """Sec. 2.2.6: an evaluated episode starts at d_r = M, the draw's lower
    bound, and the exploratory horizon H, without the spread S."""

    @struct.dataclass
    class Targets:
        command_target_return: Any = 3.0
        command_target_return_std: Any = 2.0
        command_target_horizon: Any = 8.0

    command = udrl_file.EvalCommand(0.1, 0.01).initial(Targets(), 2)
    np.testing.assert_array_equal(command, [[3.0, 8.0], [3.0, 8.0]])


def test_reward_features_read_the_raw_reward_under_reward_normalisation():
    """Catches UDRL's collector feeding its features the normalised reward
    while evaluation and deployment feed the raw one: on the discrete
    identity task each step pays its action (0 or 1), so within an episode
    the PreviousReward column of each stored observation is the action
    stored a row before, raw, whatever normalize_rewards does to the
    training reward."""
    env = IdentityEnv(discrete=True)
    agent = UDRL(
        env_id=env,
        env_params=env.default_params,
        n_envs=2,
        replay_size=8,
        n_warm_up_episodes=1000,
        normalize_rewards=True,
        extensions=(PreviousReward(),),
    )
    context = agent.make_context(64)[1]
    state = agent.init(jax.random.PRNGKey(0), context)
    iterate = jax.jit(lambda s: agent.iterate(s, context)[0])
    for _ in range(4):
        state = iterate(state)
    replay = state.replay
    previous_reward_column = 2  # after the env's [t, c]
    kept = np.asarray(replay.kept)
    lengths = np.asarray(replay.length)[kept]
    features = np.asarray(replay.observations)[kept][..., previous_reward_column]
    actions = np.asarray(replay.actions)[kept][..., 0]
    paid = [actions[i, : n - 1] for i, n in enumerate(lengths)]
    read = [features[i, 1:n] for i, n in enumerate(lengths)]
    np.testing.assert_array_equal(np.concatenate(read), np.concatenate(paid))
    assert np.concatenate(paid).min() == 0 and np.concatenate(paid).max() == 1

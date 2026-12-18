from dataclasses import dataclass
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ajax.agents.critics import compute_huber_1_td_loss, make_huber_td_loss
from ajax.agents.DQN.DQN import DQN, compute_double_dqn_td_target
from ajax.buffers.utils import get_batch_from_buffer
from ajax.extensions.base import Extension, ExtensionContext
from ajax.extensions.expert import ExpertValueMetrics, ExpertWarmup
from ajax.extensions.pretrain import ExpertPrefill
from ajax.logging.wandb_logging import LoggingConfig
from ajax.networks.networks import MINATAR_CNN, MNIH_CNN, CNNEncoder, CNNSpec
from ajax.networks.q_networks import (
    DuelingQNetwork,
    GreedyQPolicy,
    QNetwork,
    get_initialized_q_network,
    predict_q,
)
from ajax.networks.utils import TORCH_LINEAR
from tests.agents.init_checks import assert_torch_linear


def test_dqn_variants_smoke():
    """Double DQN + Dueling network + Huber loss compose and run end-to-end."""
    agent = DQN(
        env_id="CartPole-v1",
        learning_starts=32,
        n_envs=1,
        architecture=("16", "relu"),
        batch_size=8,
        buffer_size=256,
        target_update_interval=10,
        td_target_fn=compute_double_dqn_td_target,
        td_loss_fn=make_huber_td_loss(1.0),
        q_network_cls=DuelingQNetwork,
    )
    state, _ = agent.train(seed=42, n_timesteps=128, logging_config=None)
    # CleanRL's rule (the test below): an update at each step past
    # learning_starts (32) that train_frequency (10, the default) divides,
    # 40, 50, ..., 120. Catches a hook combination that skips the updates or
    # diverges at once.
    assert np.asarray(state.n_updates).tolist() == [9]
    for leaf in jax.tree.leaves(state.actor_state.params):
        assert np.isfinite(np.asarray(leaf)).all()


@dataclass(frozen=True)
class UpdateRecord(Extension):
    """After each update, at the step it came after: that it updated, and
    whether the target network is the Q-network (tau=1: just refreshed)."""

    n_steps: int = 0
    name: str = "update_record"

    def init_state(self, agent_state, rng):
        never = jnp.zeros(self.n_steps + 1, bool)
        return never, never

    def post_update(self, agent_state, ext_state, context):
        updated, refreshed = ext_state
        q_state = agent_state.actor_state
        same = jax.tree.map(jnp.array_equal, q_state.params, q_state.target_params)
        refresh = jnp.all(jnp.array(jax.tree.leaves(same)))
        updated = updated.at[context.step].set(True)
        return agent_state, (updated, refreshed.at[context.step].set(refresh))


def test_dqn_updates_and_refreshes_its_target_at_cleanrl_s_steps():
    """CleanRL's loop (dqn.py:194-215, cleanrl @fe8d8a0) updates at each
    global_step past learning_starts that train_frequency divides, then
    refreshes the target where target_network_frequency divides it. At 5 and
    20 (4 updates) from learning_starts 20, on 120 steps: updates at 25, 30,
    ..., 120 and refreshes at 40, 60, ..., 120, Ajax's step n being
    CleanRL's global_step n (the DQN docstring); Ajax also updates and
    refreshes at 20 itself. An update every tick, or a refresh counted from
    another start, fails."""
    record = UpdateRecord(n_steps=120)
    schedule = {
        "learning_starts": 20,
        "train_frequency": 5,
        "target_update_interval": 4,
    }
    agent = DQN(env_id="CartPole-v1", batch_size=16, extensions=(record,), **schedule)
    state, _ = agent.train(seed=0, n_timesteps=120, logging_config=None)
    updated, refreshed = (np.asarray(x[0]) for x in state.ext_state[0])
    np.testing.assert_array_equal(np.flatnonzero(updated), np.arange(20, 121, 5))
    np.testing.assert_array_equal(np.flatnonzero(refreshed), np.arange(20, 121, 20))


#: Updates every 5 steps from learning_starts 20, one env: 20, 25, ..., 120.
EVERY_FIVE_FROM_20 = list(range(20, 121, 5))


@pytest.mark.parametrize(
    "case, starts, n_envs, expected",
    [
        ("evaluated every 12 steps", 20, 1, EVERY_FIVE_FROM_20),
        ("resumed at step 37", 20, 1, EVERY_FIVE_FROM_20),
        ("unrolled", 20, 1, EVERY_FIVE_FROM_20),
        # 23 is no multiple of 5: the first update is at 25.
        ("from learning_starts 23", 23, 1, list(range(25, 121, 5))),
        # Ticks of 2 steps cross a multiple of 5 after 6 and 10 steps of
        # every 10, so from 20: 20, 26, 30, 36, ..., 116, 120.
        ("two envs", 20, 2, sorted([*range(20, 121, 10), *range(26, 121, 10)])),
    ],
)
def test_dqn_updates_at_the_rule_s_steps_however_its_ticks_run(
    case: str, starts: int, n_envs: int, expected: list[int]
) -> None:
    """The steps a run updates at are the gate's rule however its ticks run
    (planned before the run on accelerators, gated on a CPU:
    TrainLoop.plans_ticks): at a learning_starts no multiple of
    train_frequency, with ticks of several envs, in chunks between
    evaluations, resumed in mid-period, and with train's unroll_ticks. The
    bugs: an update a tick early or late, or one lost, on a path or at a
    boundary."""
    record = UpdateRecord(n_steps=120)
    agent = DQN(
        env_id="CartPole-v1",
        n_envs=n_envs,
        batch_size=16,
        learning_starts=starts,
        train_frequency=5,
        extensions=(record,),
    )
    options: dict = {"logging_config": None}
    if case == "evaluated every 12 steps":
        options = {
            "logging_config": LoggingConfig(log_frequency=12, backends=()),
            "num_episode_test": 1,
        }
    if case == "unrolled":
        options["unroll_ticks"] = True
    if case == "resumed at step 37":
        state, _ = agent.train(seed=0, n_timesteps=37, total_timesteps=120, **options)
        options["initial_state"] = state
        options["total_timesteps"] = 120
    steps = 120 if "initial_state" not in options else 83
    state, _ = agent.train(seed=0, n_timesteps=steps, **options)
    updated = np.asarray(state.ext_state[0][0][0])
    np.testing.assert_array_equal(np.flatnonzero(updated), expected)


def test_an_evaluation_between_updates_logs_the_last_update_s_metrics():
    """A skipped update logs the last real step, not NaN (owner, 2026-10-24).
    Updating every 10 steps from step 10, epsilon falling from 1 by 0.95/30 a
    step: the evaluations at 15 and 25 log the updates' at 10 and 20 (0.6833,
    0.3667), not their own step's (0.525, 0.2083); the one at 5, before any
    update, logs none."""
    logging = LoggingConfig(log_frequency=5, backends=())
    agent = DQN(
        env_id="CartPole-v1",
        architecture=("16", "relu"),
        learning_starts=10,
        batch_size=8,
        epsilon_decay_frac=1.0,
    )
    _, out = agent.train(
        seed=0, n_timesteps=30, num_episode_test=1, logging_config=logging
    )
    np.testing.assert_array_equal(np.ravel(out["timestep"]), [5, 10, 15, 20, 25, 30])
    expected = [np.nan, 0.683333, 0.683333, 0.366667, 0.366667, 0.05]
    np.testing.assert_allclose(np.ravel(out["policy/epsilon"]), expected, rtol=1e-5)


def test_epsilon_holds_until_its_decay_start_then_decays():
    """Catches a decay that starts at step 0 whatever epsilon_decay_start.
    Held at 1 for 10 steps, then to 0.1 over 20 (two thirds of 30): the
    updates at 10, 20 and 30 read 1, 0.1 + 0.9 * 10 / 20 = 0.55, and 0.1;
    the evaluations between log the update before them."""
    logging = LoggingConfig(log_frequency=5, backends=())
    agent = DQN(
        env_id="CartPole-v1",
        architecture=("16", "relu"),
        learning_starts=10,
        batch_size=8,
        epsilon_end=0.1,
        epsilon_decay_start=10,
        epsilon_decay_frac=20 / 30,
    )
    _, out = agent.train(
        seed=0, n_timesteps=30, num_episode_test=1, logging_config=logging
    )
    expected = [np.nan, 1.0, 1.0, 0.55, 0.55, 0.1]
    np.testing.assert_allclose(np.ravel(out["policy/epsilon"]), expected, rtol=1e-5)


def test_the_atari_preset_s_epsilon_is_mnih_et_al_s():
    """Catches a decay from step 0, or one that ends elsewhere. The
    reference (google-deepmind/dqn@9d9b1d1, NeuralQLearner.lua:369-371, with
    run_gpu's ep=1, ep_end=0.1, ep_endt=1e6, learn_start=5e4, steps=5e7):
    ep_end + max(0, 0.9 * (1e6 - max(0, step - 5e4)) / 1e6), so 1 until
    step 50,000, 0.55 at 550,000, 0.1 from 1,050,000."""
    agent = DQN.preset("Atari", "CartPole-v1")
    schedule = agent.make_epsilon_schedule(SimpleNamespace(total_timesteps=50_000_000))
    steps = np.array([0, 50_000, 550_000, 1_050_000, 2_000_000])
    np.testing.assert_allclose(schedule(steps), [1.0, 1.0, 0.55, 0.1, 0.1], rtol=1e-5)


def test_dqn_defaults_are_cleanrl_s():
    """CleanRL's dqn.py Args (lines 47-71) and QNetwork (95-99): a default
    drifting from the reference fails. Its 500-step target refresh is 50
    updates at one update every 10 steps."""
    agent = DQN(env_id="CartPole-v1")
    assert agent.architecture == ("120", "relu", "84", "relu")
    assert (agent.buffer_size, agent.batch_size) == (10_000, 128)
    assert (agent.learning_starts, agent.train_frequency) == (10_000, 10)
    assert agent.target_update_interval * agent.train_frequency == 500
    assert (agent.learning_rate, agent.gamma, agent.tau) == (2.5e-4, 0.99, 1.0)


def test_dqn_on_vector_observations_steps_as_cleanrl_s_adam():
    """CleanRL's dqn.py:148, optim.Adam(lr=2.5e-4) at torch's defaults:
    betas (0.9, 0.999), eps 1e-8."""
    agent = DQN(env_id="CartPole-v1")
    for args in (agent.actor_optimizer_args, agent.critic_optimizer_args):
        assert (args.optimizer, args.learning_rate) == ("adam", 2.5e-4)
        assert (args.beta_1, args.beta_2, args.eps) == (0.9, 0.999, 1e-8)


@pytest.mark.parametrize("batch_size", [32, 64])
def test_dqn_on_images_steps_as_its_authors_optimiser(batch_size):
    """google-deepmind/dqn @9d9b1d1 (NeuralQLearner.lua:265-277, run_gpu:25):
    centered RMSProp at lr 2.5e-4, both averages at 0.95, eps 0.01 on a
    gradient summed over the batch, so 0.01 / batch_size**2 on a mean."""
    agent = DQN(
        env_id="CartPole-v1", batch_size=batch_size, cnn_image_shape=(84, 84, 4)
    )
    for args in (agent.actor_optimizer_args, agent.critic_optimizer_args):
        assert (args.optimizer, args.learning_rate, args.beta_2) == (
            "centered_rmsprop",
            2.5e-4,
            0.95,
        )
        assert args.eps == pytest.approx(0.01 / batch_size**2)


# TD errors of 3, -0.5 and -2 on three samples: the gradient of each loss
# with respect to Q, times the batch size, worked by hand.
Q_TAKEN, TD_TARGET = jnp.array([0.0, 0.0, 0.0]), jnp.array([3.0, -0.5, -2.0])


def test_the_default_loss_on_vector_observations_is_the_squared_error():
    """CleanRL's dqn.py:201, F.mse_loss: the mean of (Q - y)^2, whose
    gradient per sample is 2 (Q - y), unclipped."""
    loss = DQN(env_id="CartPole-v1").default_td_loss()
    grad = jax.grad(loss)(Q_TAKEN, TD_TARGET) * Q_TAKEN.size
    assert jnp.allclose(grad, jnp.array([-6.0, 1.0, 4.0]))


def test_the_default_loss_on_images_clips_the_td_error_at_one():
    """Huber 1 (NeuralQLearner.lua:224-226, clip_delta=1): its gradient is
    the TD error clipped to [-1, 1]."""
    loss = DQN(env_id="CartPole-v1", cnn_image_shape=(84, 84, 4)).default_td_loss()
    assert loss is compute_huber_1_td_loss
    grad = jax.grad(loss)(Q_TAKEN, TD_TARGET) * Q_TAKEN.size
    assert jnp.allclose(grad, jnp.array([-1.0, 0.5, 1.0]))


@pytest.mark.parametrize("cls", [QNetwork, DuelingQNetwork])
def test_dqn_starts_every_layer_as_torch7_nn_linear(cls):
    """google-deepmind/dqn never re-initialises its Torch7 layers, whose
    nn.Linear default draws kernel and bias uniform in +-1/sqrt(fan_in):
    the MLP encoder and every Q head, the dueling ones too."""
    agent = DQN(env_id="CartPole-v1", architecture=("64", "relu", "64", "relu"))
    q_state = get_initialized_q_network(
        jax.random.PRNGKey(0),
        agent.env_args,
        agent.actor_optimizer_args,
        agent.network_args,
        n_actions=2,
        q_network_cls=cls,
    )
    params = q_state.params["params"]
    heads = ("value_head", "advantage_head") if cls is DuelingQNetwork else ("head",)
    layers = {  # name: (params, fan_in); CartPole's 4 observations
        "hidden 0": (params["encoder"]["network"]["layers_0"], 4),
        "hidden 1": (params["encoder"]["network"]["layers_2"], 64),
    }
    layers.update({head: (params[head], 64) for head in heads})
    for name, (layer, fan_in) in layers.items():
        assert_torch_linear(name, layer, fan_in)


def test_dqn_images_build_its_reference_network_at_torch7_s_default():
    """Images of 36 px a side and more get Mnih et al.'s network, smaller
    ones MinAtar's, both at Torch7's default; a given cnn_spec is kept."""
    want = {(84, 84, 4): MNIH_CNN, (36, 40, 1): MNIH_CNN, (35, 84, 1): MINATAR_CNN}
    for shape, spec in want.items():
        agent = DQN(env_id="CartPole-v1", cnn_image_shape=shape)
        assert agent.network_args.cnn_spec == spec._replace(kernel_init=TORCH_LINEAR)
    mine = CNNSpec(channels=(4,), kernel_sizes=(2,), strides=(1,), feature_dim=8)
    agent = DQN(env_id="CartPole-v1", cnn_image_shape=(10, 10, 4), cnn_spec=mine)
    assert agent.network_args.cnn_spec == mine
    encoder = CNNEncoder(
        (10, 10, 4), spec=MINATAR_CNN._replace(kernel_init=TORCH_LINEAR)
    )
    params = encoder.init(jax.random.PRNGKey(0), jnp.zeros((1, 400)))["params"]
    assert_torch_linear("conv", params["Conv_0"], 3 * 3 * 4)
    assert_torch_linear("projection", params["TorchLinear_0"], 8 * 8 * 16)
    assert params["TorchLinear_0"]["kernel"].shape == (8 * 8 * 16, 128)


def test_dqn_trains_minatar_s_network_on_minatar_and_refuses_tinier_images():
    """MinAtar's 10 x 10 x 4 observations train through MinAtar's network;
    an image smaller than its 3 x 3 kernel asks for a cnn_spec."""
    agent = DQN(
        env_id="Breakout-MinAtar",
        cnn_image_shape=(10, 10, 4),
        learning_starts=16,
        batch_size=4,
        buffer_size=64,
    )
    agent.train(seed=0, n_timesteps=32, logging_config=None)
    with pytest.raises(ValueError, match="pass a cnn_spec"):
        DQN(env_id="CartPole-v1", cnn_image_shape=(2, 2, 1))


def test_the_greedy_policy_takes_the_largest_q_value():
    """mode = argmax_a Q(s, a): the action DQN and PQN act and evaluate with."""
    q = jnp.array([[0.1, 0.9, 0.3], [2.0, -1.0, 1.0], [0.0, 0.0, 5.0]])
    assert GreedyQPolicy(q).mode().tolist() == [1, 0, 2]


def push_toward_lean(obs: jax.Array) -> jax.Array:
    """CartPole's expert: push toward the pole's lean, an int (n, 1) column."""
    return (obs[..., 2:3] > 0).astype(jnp.int32)


EXPERT_RUN = {"env_id": "CartPole-v1", "n_envs": 2, "buffer_size": 200}
EXPERT_RUN.update({"batch_size": 16, "learning_starts": 32})
EXPERT_RUN.update({"architecture": ("16", "relu"), "expert_policy": push_toward_lean})


def test_the_expert_fills_the_prefill_and_the_warm_up_rows_with_its_index():
    """ExpertPrefill's 16 rows per env and the warm-up's (ExpertWarmup taking
    every step) store the expert's index and are flagged as its; the
    policy's rows after learning_starts are not."""
    extensions = (ExpertPrefill(n_steps=16), ExpertWarmup(fraction=1.0))
    agent = DQN(**EXPERT_RUN, extensions=extensions)
    state, _ = agent.train(seed=0, n_timesteps=64, logging_config=None)
    rows = jax.tree.map(lambda x: np.asarray(x[0]), state.collector_state.buffer_state)
    written = int(rows.current_index)
    assert written == 16 + 32  # the prefill, then 32 steps per env
    flags = rows.experience["is_expert"][:, :written, 0]
    np.testing.assert_array_equal(flags[:, :32], 1.0)
    np.testing.assert_array_equal(flags[:, 32:], 0.0)
    index = np.asarray(push_toward_lean(rows.experience["raw_obs"]))[:, :written]
    np.testing.assert_array_equal(rows.experience["action"][:, :32], index[:, :32])
    np.testing.assert_array_equal(rows.experience["a_expert"][:, :written], index)


def test_expert_value_metrics_read_the_q_network_at_the_stored_indices():
    """On DQN, value/q_expert_mean is the Q-network's value at the expert's
    stored index and value/q_gap that minus its value at the stored action,
    each a column of the Q table, on the replay batch the extension draws."""
    agent = DQN(**EXPERT_RUN, extensions=(ExpertValueMetrics(),))
    state, _ = agent.train(seed=0, n_timesteps=64, logging_config=None)
    state = jax.tree.map(lambda x: x[0], state)
    _, context = agent.make_context(64)
    metrics = context.extensions.extensions[0]
    key = jax.random.PRNGKey(1)
    context = ExtensionContext(step=0, rng=key, total_steps=64)
    got = metrics.eval_metrics(state, None, key, context)
    batch = get_batch_from_buffer(
        metrics.buffer, state.collector_state.buffer_state, key
    )
    q = state.actor_state
    table = np.asarray(predict_q(q, q.params, batch.obs))
    rows = np.arange(len(table))
    q_expert = table[rows, np.asarray(batch.a_expert, int)[:, 0]]
    q_taken = table[rows, np.asarray(batch.action, int)[:, 0]]
    np.testing.assert_allclose(got["value/q_expert_mean"], q_expert.mean(), rtol=1e-5)
    np.testing.assert_allclose(
        got["value/q_gap"], (q_expert - q_taken).mean(), rtol=1e-5, atol=1e-6
    )


# -- An extension's critic_objective (ajax.extensions.base) ------------------
# The contract: the objective takes the place of DQN's TD loss; it receives
# the Q-network's values at the replay batch's actions, an ensemble of one
# member with its axis first, and the targets as on_target left them. With no
# extension setting one, the agent's own TD loss stays.


@dataclass(frozen=True)
class StartRecord(Extension):
    """Keeps the Q-network's parameters as training starts."""

    name: str = "start_record"

    def init_state(self, agent_state, rng):
        return agent_state.actor_state.params


@dataclass(frozen=True)
class ScaledObjective(StartRecord):
    """The Q-network's loss: its mean squared error times scale."""

    scale: float = 1.0
    name: str = "scaled_objective"

    def critic_objective(self, predictions, targets, ext_state, context):
        return self.scale * jnp.mean((predictions - targets) ** 2)


def zero_td_loss(q_taken, target_q):
    return 0.0 * jnp.mean((q_taken - target_q) ** 2)


def assert_q_network_where_it_starts(state):
    assert int(np.asarray(state.n_updates).ravel()[0]) > 0
    start = state.ext_state[0]
    for a, b in zip(
        jax.tree.leaves(start), jax.tree.leaves(state.actor_state.params), strict=True
    ):
        np.testing.assert_array_equal(a, b)


def test_an_extension_s_zero_objective_leaves_the_q_network_where_it_starts():
    """Catches the phase declared but its objective never reaching the loss:
    the Q-network would step down its own TD loss. A loss of zero has zero
    gradients, and Adam steps zero on them."""
    agent = DQN(
        env_id="CartPole-v1",
        batch_size=16,
        learning_starts=32,
        extensions=(ScaledObjective(scale=0.0),),
    )
    state, _ = agent.train(seed=0, n_timesteps=128, logging_config=None)
    assert_q_network_where_it_starts(state)


def test_the_agent_s_own_td_loss_stays_when_no_extension_sets_an_objective():
    """Catches the default objective (the extensions' mean squared error)
    put in place of the agent's TD loss when the stack sets none: a TD loss
    of zero would then no longer hold the Q-network still."""
    agent = DQN(
        env_id="CartPole-v1",
        batch_size=16,
        learning_starts=32,
        td_loss_fn=zero_td_loss,
        extensions=(StartRecord(),),
    )
    state, _ = agent.train(seed=0, n_timesteps=128, logging_config=None)
    assert_q_network_where_it_starts(state)


SEEN: dict[str, list] = {"on_target": [], "objective": []}


@dataclass(frozen=True)
class ReadsTheObjective(Extension):
    """Records the Q-network's whole table of values on the batch, the
    batch's actions and the target it shifts by one (on_target), then what
    the objective receives."""

    name: str = "reads_the_objective"

    def on_target(self, agent_state, ext_state, batch, target, context):
        q_state = agent_state.actor_state
        table = predict_q(q_state, q_state.params, batch["observations"])
        shifted = target + 1.0

        def record(table, actions, shifted):
            SEEN["on_target"].append((table, actions, shifted))

        jax.debug.callback(record, table, batch["actions"], shifted)
        return shifted

    def critic_objective(self, predictions, targets, ext_state, context):
        def record(predictions, targets):
            SEEN["objective"].append((predictions, targets))

        jax.debug.callback(record, predictions, targets)
        return jnp.mean((predictions - targets) ** 2)


def test_the_objective_reads_the_q_values_at_the_taken_actions_and_the_target():
    """Catches the objective handed the Q-values at other actions (another
    column of the table, or the greedy one), without the ensemble axis, or
    the target before on_target's shift. From learning_starts 32 at
    train_frequency 10, 40 steps make one update: one call each."""
    for calls in SEEN.values():
        calls.clear()
    agent = DQN(
        env_id="CartPole-v1",
        batch_size=16,
        learning_starts=32,
        extensions=(ReadsTheObjective(),),
    )
    agent.train(seed=0, n_timesteps=40, logging_config=None)
    jax.effects_barrier()
    assert len(SEEN["on_target"]) == len(SEEN["objective"]) == 1
    table, actions, shifted = (np.asarray(x) for x in SEEN["on_target"][0])
    predictions, targets = (np.asarray(x) for x in SEEN["objective"][0])
    table = table.reshape(16, 2)  # CartPole's two actions
    taken = actions.reshape(16)
    expected = table[np.arange(16), taken]
    assert predictions.shape[-3:] == (1, 16, 1)
    np.testing.assert_array_equal(predictions.reshape(16), expected)
    np.testing.assert_array_equal(targets.reshape(16), shifted.reshape(16))

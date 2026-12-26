"""TD-MPC2 agent: surface, acting, smoke runs, update counts, resume,
extensions, evaluation / logging and the termination guard.

Module-scoped runs train once at a tiny size and are asserted many ways
(``docs/world_models/DESIGN.md`` §10, "Agent"): gymnax Pendulum-v1 (episodes cut to T = 20,
torque bounds [-2, 2] mapped from the agent's [-1, 1]) as a first run, its
resumption from a checkpoint by a new agent (the new-process flow of
``ajax.checkpoint``) and an uninterrupted run of the same total length;
playground CartpoleBalance with a short episode and action repeat 2 (static
fresh resets) with logging captured in-process.
"""

from __future__ import annotations

import dataclasses
import importlib
import inspect
from dataclasses import dataclass
from types import SimpleNamespace

import gymnax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ajax import TDMPC2, TDMPC2MultiTask
from ajax.agents import loop
from ajax.agents.TDMPC2 import core
from ajax.agents.TDMPC2.networks import MODEL_SIZE
from ajax.agents.TDMPC2.planner import plan_for_envs
from ajax.agents.TDMPC2.state import TDMPC2Config
from ajax.agents.TDMPC2.TDMPC2 import (
    FixedLengthSchedule,
    TDMPC2State,
    refuse_terminations,
)
from ajax.checkpoint import restore_into, save_checkpoint
from ajax.extensions.base import Extension, ExtensionContext
from ajax.extensions.observe import PIDTermsInput, TrainingProgressInput
from ajax.logging.wandb_logging import LoggingConfig
from tests.agents.extension_stubs import TargetTweak

from .common import TINY_AGENT
from .toy_envs import ConstantRewardEnv, TerminatingEnv

#: The agent's module, whose names the spies replace (the package exports
#: the class under the same name).
AGENT_MODULE = importlib.import_module("ajax.agents.TDMPC2.TDMPC2")
# A tiny model and planner; everything else at the paper defaults. More
# elites than policy-prior trajectories, so that the MPPI statistics (and
# with them the warm start) shape the decisions of an untrained model.
TINY = TINY_AGENT
SEEDS = [0, 1]
N_ENVS = 2
# Pendulum with episodes cut to T = 20 agent steps, so that the longest run
# (FIRST + RESUMED) takes 120 updates, under the fast tier's line of 128.
# S = 40 puts the seed tick on per-env step 20 (the first step of the second
# episode), so the first run (26 steps per env) holds the burst and 5
# regular ticks; its ring holds the 2 rounds of its 52 steps. The resumed run
# (35 more steps per env) completes a third round, which only a ring sized
# for the whole run keeps.
PENDULUM_T = 20
PENDULUM_PARAMS = gymnax.make("Pendulum-v1")[1].replace(max_steps_in_episode=PENDULUM_T)
PENDULUM_S, FIRST, RESUMED = 40, 2 * 26, 2 * 35
# A continuation short enough that the rounding of two separately compiled
# programs has not grown (see the resume test): 10 steps per env.
SHORT = 2 * 10
SEED_STEP = 20  # FixedLengthSchedule.seed_step: max(40 // 2, T)


@dataclass(frozen=True)
class CounterExt(Extension):
    """Records what ``pretrain`` and ``post_update`` see: how often each runs,
    the ``step`` of the first and last update and the planner's warm start
    at the first update."""

    name: str = "counter"

    def init_state(self, agent_state, rng):
        return {
            "pretrain": jnp.asarray(0, jnp.int32),
            "updates": jnp.asarray(0, jnp.int32),
            "first_step": jnp.asarray(-1, jnp.int32),
            "last_step": jnp.asarray(-1, jnp.int32),
            "carry_at_first": jnp.asarray(-1.0, jnp.float32),
        }

    def pretrain(self, agent_state, ext_state, context: ExtensionContext):
        return agent_state, {**ext_state, "pretrain": ext_state["pretrain"] + 1}

    def post_update(self, agent_state, ext_state, context: ExtensionContext):
        first = ext_state["updates"] == 0
        carry = jnp.abs(agent_state.collector_state.policy_carry).sum()
        return agent_state, {
            **ext_state,
            "updates": ext_state["updates"] + 1,
            "first_step": jnp.where(first, context.step, ext_state["first_step"]),
            "last_step": jnp.asarray(context.step, jnp.int32),
            "carry_at_first": jnp.where(first, carry, ext_state["carry_at_first"]),
        }


@dataclass(frozen=True)
class MetricExt(Extension):
    name: str = "metric"

    def eval_metrics(self, agent_state, ext_state, rng, context: ExtensionContext):
        return {"ext_smoke/x": jnp.asarray(1.0)}


def _scheduled_updates(schedule: FixedLengthSchedule, n_ticks: int) -> int:
    return int(np.sum(np.asarray(schedule.n_updates(np.arange(n_ticks)))))


def _pendulum_agent(**kwargs):
    return TDMPC2(
        "Pendulum-v1",
        env_params=PENDULUM_PARAMS,
        n_envs=N_ENVS,
        seed_steps=PENDULUM_S,
        extensions=[CounterExt()],
        **TINY,
        **kwargs,
    )


@pytest.fixture(scope="module")
def pendulum(tmp_path_factory):
    agent = _pendulum_agent()
    first, first_metrics = agent.train(
        seed=SEEDS, n_timesteps=FIRST, num_episode_test=2, logging_config=None
    )
    first = jax.device_get(first)
    first_capacity = agent.replay_capacity
    # Resume in a "new process": a fresh agent restores the checkpoint into
    # its n_timesteps=0 skeleton (ajax.checkpoint's flow).
    path = str(tmp_path_factory.mktemp("tdmpc2") / "first.pkl")
    save_checkpoint(first, path)
    resumer = _pendulum_agent()
    skeleton, _ = resumer.train(seed=SEEDS, n_timesteps=0, logging_config=None)
    skeleton_slots = skeleton.buffer_state.obs.shape[1]
    resumed, resumed_metrics = resumer.train(
        seed=SEEDS,
        n_timesteps=RESUMED,
        num_episode_test=2,
        initial_state=restore_into(skeleton, path),
        logging_config=None,
    )
    full_agent = _pendulum_agent()
    full, _ = full_agent.train(
        seed=SEEDS, n_timesteps=FIRST + RESUMED, num_episode_test=2, logging_config=None
    )
    short_resumer = _pendulum_agent()
    short_skeleton, _ = short_resumer.train(
        seed=SEEDS, n_timesteps=0, logging_config=None
    )
    resumed_short, _ = short_resumer.train(
        seed=SEEDS,
        n_timesteps=SHORT,
        num_episode_test=2,
        initial_state=restore_into(short_skeleton, path),
        logging_config=None,
    )
    full_short, _ = _pendulum_agent().train(
        seed=SEEDS, n_timesteps=FIRST + SHORT, num_episode_test=2, logging_config=None
    )
    schedule = FixedLengthSchedule(
        n_envs=N_ENVS, episode_length=PENDULUM_T, seed_steps=PENDULUM_S
    )
    return SimpleNamespace(
        agent=agent,
        resumer=resumer,
        full_agent=full_agent,
        schedule=schedule,
        first=first,
        first_metrics=first_metrics,
        first_capacity=first_capacity,
        skeleton_slots=skeleton_slots,
        resumed=resumed,
        resumed_metrics=resumed_metrics,
        full=full,
        resumed_short=resumed_short,
        full_short=full_short,
    )


# ---------------------------------------------------------------------------
# Surface
# ---------------------------------------------------------------------------


def test_episode_length_derived_defaults():
    agent = TDMPC2("Pendulum-v1")
    assert agent.agent_episode_length == 200
    assert agent.resolved_gamma == pytest.approx(0.975)  # (40 - 1) / 40
    assert agent.resolved_seed_steps == 1000  # max(1000, 5 T)
    # The fields keep the caller's values: None, derived.
    assert (agent.gamma, agent.seed_steps) == (None, None)
    assert agent.model_config == TDMPC2Config.from_model_size(5)
    small = TDMPC2("Pendulum-v1", model_size=1, mlp_dim=64, gamma=0.9, seed_steps=7)
    assert (small.model_config.latent_dim, small.model_config.mlp_dim) == (128, 64)
    assert (small.resolved_gamma, small.resolved_seed_steps) == (0.9, 7)
    # The 1000 floor of the seed phase (T = 10: 5 T = 50) and the discount
    # heuristic's arguments (T / denom, clipped to [min, max]).
    short = TDMPC2(ConstantRewardEnv(length=10))
    assert short.resolved_seed_steps == 1000
    assert short.resolved_gamma == pytest.approx(0.95)  # (2 - 1) / 2 clipped up
    for name, value, gamma in (
        ("discount_denom", 10, 0.95),
        ("discount_max", 0.97, 0.97),
        ("discount_min", 0.98, 0.98),
    ):
        derived = TDMPC2("Pendulum-v1", **{name: value})
        assert derived.resolved_gamma == pytest.approx(gamma), name
    assert agent.supported_extension_phases == {
        "pretrain",
        "post_update",
        "eval_metrics",
        "observe",
    }


def test_the_config_is_built_from_the_constructor_arguments():
    """``from_arguments`` takes ``model_size`` and the fields the arguments
    name, ignoring the others; both constructors name every field, so none
    silently keeps its default (the multi-task agent has no replay and no
    episodic mode, which is single-task, T29). ``compute_dtype`` is
    ``train(precision=...)``'s, not the constructors': precision is how a run
    computes (ajax.precision)."""
    arguments = {"model_size": 1, "rho": 0.3, "enc_dim": None, "env_id": "x"}
    got = TDMPC2Config.from_arguments(arguments)
    assert got == TDMPC2Config.from_model_size(1, rho=0.3)
    fields = {f.name for f in dataclasses.fields(TDMPC2Config)} - {"compute_dtype"}
    multitask = {"buffer_size", "episodic", "termination_coef"}
    for agent, unused in ((TDMPC2, set()), (TDMPC2MultiTask, multitask)):
        parameters = set(inspect.signature(agent.__init__).parameters)
        assert fields.difference(unused) <= parameters, (
            agent,
            fields.difference(unused, parameters),
        )


def _defaults(agent: type) -> dict:
    return {name: p.default for name, p in inspect.signature(agent).parameters.items()}


def test_the_agents_and_the_config_share_their_defaults():
    """The bug: a default changed in one of TDMPC2, TDMPC2MultiTask and
    TDMPC2Config and not in the others, so the same arguments train
    different models. The spec: TDMPC2Config holds the 5M single-task
    model's defaults; the multi-task agent's other arguments are TDMPC2's of
    the same name (its docstring), but for batch_size, the multi-task
    paper's 1024; the agents leave the widths to model_size (None)."""
    config = {f.name: f.default for f in dataclasses.fields(TDMPC2Config)}
    single, multi = _defaults(TDMPC2), _defaults(TDMPC2MultiTask)
    widths = set(MODEL_SIZE[5])
    shared = set(config) - widths - {"compute_dtype"}
    assert {k: single[k] for k in shared} == {k: config[k] for k in shared}
    in_multi = shared.intersection(multi) - {"batch_size"}
    assert {k: multi[k] for k in in_multi} == {k: config[k] for k in in_multi}
    agent_only = set(single).intersection(multi) - set(config)
    assert {k: multi[k] for k in agent_only} == {k: single[k] for k in agent_only}
    assert {single[k] for k in widths} == {multi[k] for k in widths} == {None}
    assert TDMPC2Config.from_model_size(5) == TDMPC2Config()
    assert multi["batch_size"] == 1024


def test_every_hyperparameter_reaches_the_config():
    """Each static kwarg of DESIGN 4.1 lands in TDMPC2Config; the schedulable
    learning rate and the optimizer constants are the agent's fields; the
    values actually used are in the run config next to the raw arguments."""
    overrides = {
        "simnorm_dim": 4,
        "num_bins": 51,
        "vmax": 5.0,
        "dropout": 0.02,
        "horizon": 4,
        "rho": 0.4,
        "consistency_coef": 10.0,
        "reward_coef": 0.2,
        "value_coef": 0.3,
        "grad_clip_norm": 7.0,
        "tau": 0.05,
        "entropy_coef": 2e-4,
        "log_std_min": -8.0,
        "log_std_max": 1.0,
        "batch_size": 64,
        "buffer_size": 12345,
        "iterations": 3,
        "num_samples": 128,
        "num_elites": 16,
        "num_pi_trajs": 8,
        "min_std": 0.1,
        "max_std": 1.5,
        "temperature": 0.7,
        "episodic": True,
        "termination_coef": 0.5,
    }
    agent = TDMPC2("Pendulum-v1", **overrides)
    for name, value in overrides.items():
        assert getattr(agent.model_config, name) == value, name

    def lr(step):
        return 1e-3

    scheduled = TDMPC2("Pendulum-v1", learning_rate=lr, enc_lr_scale=0.5, pi_eps=1e-6)
    assert scheduled.learning_rate is lr
    assert (scheduled.enc_lr_scale, scheduled.pi_eps) == (0.5, 1e-6)
    ratio = TDMPC2("Pendulum-v1", n_envs=4, updates_per_step=0.5).schedule
    assert (ratio.updates_per_step, ratio.updates_per_tick) == (0.5, 2)

    config = TDMPC2("Pendulum-v1", model_size=1).config
    assert config["algo_name"] == "TDMPC2"
    assert (config["gamma"], config["seed_steps"], config["enc_dim"]) == (
        None,
        None,
        None,
    )
    resolved = {k: v for k, v in config.items() if k.startswith("resolved_")}
    assert resolved == {
        "resolved_gamma": pytest.approx(0.975),
        "resolved_seed_steps": 1000,
        "resolved_iterations": 6,
        "resolved_enc_dim": 256,
        "resolved_mlp_dim": 384,
        "resolved_latent_dim": 128,
        "resolved_num_enc_layers": 2,
        "resolved_num_q": 2,
    }
    assert config["agent_episode_length"] == 200


def test_playground_defaults_follow_the_paper_dmc_protocol():
    agent = TDMPC2("CartpoleBalance", episode_length=1000, action_repeat=2)
    assert agent.agent_episode_length == 500
    assert agent.resolved_gamma == pytest.approx(0.99)
    assert agent.resolved_seed_steps == 2500


def test_the_encoder_reads_the_features():
    """Each stored row holds its features after Pendulum's 3 columns (the
    progress, then a PID's e, I and D on obs[1] - obs[0]), which the encoder
    reads; the logged evaluations add them at the progress the state holds."""
    pid = PIDTermsInput(current_idx=(0,), target_idx=(1,))
    agent = TDMPC2(
        "Pendulum-v1",
        env_params=PENDULUM_PARAMS,
        seed_steps=PENDULUM_T,
        extensions=(TrainingProgressInput(), pid),
        **TINY,
    )
    logging = LoggingConfig(log_frequency=PENDULUM_T, backends=())
    state, evaluations = agent.train(seed=0, n_timesteps=40, logging_config=logging)
    encoder = state.world_model_state.params["encoder"]
    assert agent.obs_dim == encoder["trunk"]["Dense_0"]["kernel"].shape[-2] == 3 + 4
    obs = np.asarray(state.buffer_state.obs[0])
    progress, error = obs[..., 3], obs[..., 4]
    np.testing.assert_allclose(error, obs[..., 1] - obs[..., 0], rtol=1e-6, atol=1e-6)
    assert 0 < progress.max() < 1
    assert np.isfinite(evaluations["Eval/episodic mean reward"]).all()


def test_discrete_actions_are_rejected():
    with pytest.raises(ValueError, match="continuous"):
        TDMPC2("CartPole-v1")


def test_unsupported_extension_phases_are_rejected():
    with pytest.raises(ValueError, match="on_target"):
        TDMPC2("Pendulum-v1", extensions=[TargetTweak()])
    TDMPC2("Pendulum-v1", extensions=[CounterExt(), MetricExt()])


@pytest.mark.parametrize("gamma", [0.0, 1.01])
def test_a_discount_outside_zero_to_one_is_rejected(gamma):
    """A discount of 0 or above 1 makes the value targets meaningless; 1 (the
    undiscounted task) is allowed."""
    with pytest.raises(ValueError, match="gamma"):
        TDMPC2("Pendulum-v1", gamma=gamma)
    assert TDMPC2("Pendulum-v1", gamma=1.0).resolved_gamma == 1.0


def test_episodes_shorter_than_the_horizon_are_rejected():
    with pytest.raises(ValueError, match="horizon"):
        TDMPC2(TerminatingEnv(length=2), horizon=3)


def test_resume_offset_needs_equal_tick_counts():
    agent = TDMPC2("Pendulum-v1", n_envs=2)
    state = SimpleNamespace(collector_state=SimpleNamespace(rows=np.array([8, 8])))
    assert agent.resume_iteration_offset(state) == 4
    for rows in ([8, 10], [7, 7]):
        state.collector_state.rows = np.array(rows)
        with pytest.raises(ValueError, match="cannot resume"):
            agent.resume_iteration_offset(state)


# ---------------------------------------------------------------------------
# Acting: the collector's policy
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def decide():
    """A jitted plan_for_envs of an untrained tiny model (Pendulum shapes)."""
    config = TDMPC2Config.from_model_size(1, **TINY)
    learner = core.create_update_state(jax.random.PRNGKey(0), config, 3, 1)

    @jax.jit
    def run(carry, obs, is_first, key):
        return plan_for_envs(
            carry,
            obs,
            is_first,
            key,
            wm_params=learner.world_model_state.params,
            pi_params=learner.actor_state.params,
            config=config,
            gamma=0.99,
            eval_mode=False,
        )

    return config, run


def test_the_warm_start_is_reset_where_an_episode_starts(decide):
    """``t0 = is_first`` per env: a new episode plans from a zero mean, not
    the previous episode's (``5f6fade:tdmpc2/tdmpc2.py:130-133``)."""
    config, run = decide
    obs = jnp.tile(jnp.array([[0.3, -0.2, 0.5]]), (2, 1))
    stale = jnp.full((2, config.horizon, 1), 0.8)
    zero = jnp.zeros_like(stale)
    is_first = jnp.array([True, False])
    key = jax.random.PRNGKey(7)
    action_stale, mean_stale, _ = run(stale, obs, is_first, key)
    action_zero, mean_zero, _ = run(zero, obs, is_first, key)
    np.testing.assert_allclose(action_stale[0], action_zero[0], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(mean_stale[0], mean_zero[0], rtol=1e-5, atol=1e-6)
    assert not np.allclose(mean_stale[1], mean_zero[1], atol=1e-4)


def test_each_env_plans_with_its_own_draws(decide):
    config, run = decide
    obs = jnp.tile(jnp.array([[0.3, -0.2, 0.5]]), (2, 1))
    carry = jnp.zeros((2, config.horizon, 1))
    action, mean, _ = run(carry, obs, jnp.ones(2, bool), jax.random.PRNGKey(3))
    assert not np.allclose(action[0], action[1])
    assert not np.allclose(mean[0], mean[1])


# ---------------------------------------------------------------------------
# Pendulum: smoke, schedule, resume, extensions
# ---------------------------------------------------------------------------


def test_smoke_outputs_are_finite_and_shaped_per_seed(pendulum):
    state = pendulum.first
    # Without a logging config nothing is evaluated: no per-tick metrics.
    assert pendulum.first_metrics is None
    for leaf in jax.tree.leaves(state):
        assert np.shape(leaf)[0] == len(SEEDS)
    for tree in (state.world_model_state, state.actor_state, state.update_metrics):
        for leaf in jax.tree.leaves(tree):
            assert np.all(np.isfinite(leaf))
    # The ring: R = ceil(52 / (20 * 2)) + 1 = 3 rounds of 2 episodes.
    assert state.buffer_state.obs.shape == (len(SEEDS), 3 * N_ENVS, PENDULUM_T + 1, 3)
    assert pendulum.first_capacity == FIRST
    cs = state.collector_state
    np.testing.assert_array_equal(cs.timestep, FIRST)
    np.testing.assert_array_equal(cs.n_offschedule_dones, 0)
    np.testing.assert_array_equal(state.n_terminations, 0)
    assert np.all(np.isfinite(cs.episodic_mean_return))  # one episode finished
    assert np.all(cs.episodic_mean_return < 0)  # Pendulum's costs
    # The planner ran after the seed phase: its warm start is not zero.
    assert np.all(np.abs(cs.policy_carry).sum(axis=(1, 2, 3)) > 0)
    # The ring stores the agent's raw [-1, 1] actions; the env got them
    # mapped to Pendulum's [-2, 2] torque. Replay round 0 (env 0, slot 0)
    # through gymnax Pendulum's dynamics (g = 10, m = l = 1, dt = 0.05):
    # thdot' = clip(thdot + (15 sin(th) + 3 u) dt, -8, 8).
    actions = np.asarray(state.buffer_state.action)
    assert np.abs(actions).max() <= 1.0 and np.abs(actions).max() > 0.9
    obs = np.asarray(state.buffer_state.obs[0, 0])  # [T + 1, (cos, sin, thdot)]
    a = actions[0, 0, :-1, 0]

    def next_thdot(u):
        return np.clip(obs[:-1, 2] + (15 * obs[:-1, 1] + 3 * u) * 0.05, -8, 8)

    np.testing.assert_allclose(next_thdot(2 * a), obs[1:, 2], atol=1e-4)
    assert not np.allclose(next_thdot(a), obs[1:, 2], atol=1e-2)


def test_adam_steps_equal_the_scheduled_updates(pendulum):
    state, schedule = pendulum.first, pendulum.schedule
    expected = _scheduled_updates(schedule, schedule.num_ticks(FIRST))
    # The burst of S at the seed tick, then n_envs per stepping tick.
    assert expected == PENDULUM_S + N_ENVS * (26 - (SEED_STEP + 1))
    for count in (
        state.n_updates,
        state.world_model_state.step,
        state.actor_state.step,
        state.ext_state[0]["updates"],  # post_update after every update
    ):
        np.testing.assert_array_equal(count, expected)


def test_updates_per_step_sets_the_updates_of_a_run():
    """The agent's schedule drives its loop: two updates per env step after
    the burst of S = 5 (T = 10; the seed tick is per-env step 10, tick 11)."""
    agent = TDMPC2(
        ConstantRewardEnv(length=10), seed_steps=5, updates_per_step=2.0, **TINY
    )
    state, _ = agent.train(
        seed=0, n_timesteps=20, num_episode_test=1, logging_config=None
    )
    n_ticks = agent.schedule.num_ticks(20)
    assert _scheduled_updates(agent.schedule, n_ticks) == 5 + 2 * 9
    for count in (state.n_updates, state.world_model_state.step):
        np.testing.assert_array_equal(count, 5 + 2 * 9)


def test_extension_hooks_follow_the_schedule(pendulum):
    first = pendulum.first.ext_state[0]
    resumed = pendulum.resumed.ext_state[0]
    # pretrain runs once, on the fresh run only.
    np.testing.assert_array_equal(first["pretrain"], 1)
    np.testing.assert_array_equal(resumed["pretrain"], 1)
    # post_update's step is the collector's env-step count: the burst runs
    # right after the seed tick, env step SEED_STEP of every env.
    np.testing.assert_array_equal(first["first_step"], N_ENVS * (SEED_STEP + 1))
    np.testing.assert_array_equal(first["last_step"], FIRST)
    np.testing.assert_array_equal(resumed["last_step"], FIRST + RESUMED)
    # The seed tick acts randomly: the planner has never run when the burst
    # starts, so its warm start is still zero.
    np.testing.assert_array_equal(first["carry_at_first"], 0.0)


def test_a_new_agent_resumes_a_checkpoint_as_the_uninterrupted_run(pendulum):
    first, resumed, full = pendulum.first, pendulum.resumed, pendulum.full
    schedule = pendulum.schedule
    total = _scheduled_updates(schedule, schedule.num_ticks(FIRST + RESUMED))
    # No second seed phase or burst: the resumed run adds n_envs updates
    # per env step.
    assert total == int(first.n_updates[0]) + RESUMED
    for state in (resumed, full):
        np.testing.assert_array_equal(state.n_updates, total)
        np.testing.assert_array_equal(state.world_model_state.step, total)
        np.testing.assert_array_equal(state.actor_state.step, total)
        np.testing.assert_array_equal(state.ext_state[0]["updates"], total)
        np.testing.assert_array_equal(state.collector_state.timestep, FIRST + RESUMED)
    np.testing.assert_array_equal(
        resumed.collector_state.rows, full.collector_state.rows
    )
    # Every call sizes the ring for the run so far: the skeleton's is the
    # smallest (R = 2), the resumed and the uninterrupted runs' hold
    # ceil(122 / 40) + 1 = 5 rounds, of which 3 are complete.
    assert pendulum.skeleton_slots == 2 * N_ENVS
    assert pendulum.resumer.replay_capacity == FIRST + RESUMED
    assert pendulum.full_agent.replay_capacity == FIRST + RESUMED
    assert resumed.buffer_state.obs.shape == full.buffer_state.obs.shape
    assert full.buffer_state.obs.shape[1] == 5 * N_ENVS
    # The split run computes what the uninterrupted one computes: the same
    # ticks, random streams and replayed episodes, to float32 rounding. The
    # two programs are compiled separately and XLA need not round them alike
    # (under JAX 0.11 they differ by 7e-9 after one tick); training amplifies
    # that (to 5e-3 in the parameters over 700 updates), so the values are
    # compared after a short continuation. A different stream or episode
    # shows there at once.
    short, whole = pendulum.resumed_short, pendulum.full_short
    for a, b in (
        (short.world_model_state.params, whole.world_model_state.params),
        (short.world_model_state.target_params, whole.world_model_state.target_params),
        (short.actor_state.params, whole.actor_state.params),
        (short.collector_state.last_obs, whole.collector_state.last_obs),
        (short.q_scale.value, whole.q_scale.value),
    ):
        for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
            np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-6)


def test_evaluation_runs_the_planner_for_whole_episodes(pendulum):
    agent = pendulum.agent
    state = jax.tree.map(lambda x: x[0], pendulum.resumed)
    _, context = agent.make_context(FIRST)
    evaluate = jax.jit(
        lambda s, k: agent.evaluation_metrics(s, k, context=context, num_episode_test=2)
    )
    key = jax.random.PRNGKey(0)
    out = evaluate(state, key)
    assert float(out["Eval/mean episodic length"]) == PENDULUM_T
    # A step costs at most pi^2 + 0.1 * 8^2 + 0.001 * 2^2 < 17.
    assert -17 * PENDULUM_T < float(out["Eval/episodic mean reward"]) < 0
    # Deterministic per state and key; another key (the next evaluation's:
    # tests/logging/test_maybe_eval_and_log.py) starts other episodes.
    again = evaluate(state, key)
    assert float(again["Eval/episodic mean reward"]) == float(
        out["Eval/episodic mean reward"]
    )
    other = evaluate(state, jax.random.fold_in(key, 1))
    assert float(other["Eval/episodic mean reward"]) != float(
        out["Eval/episodic mean reward"]
    )


# ---------------------------------------------------------------------------
# Playground: action repeat, static resets, logging
# ---------------------------------------------------------------------------


def test_evaluation_plans_with_the_agents_discount(pendulum, monkeypatch):
    """The evaluation's planner, in eval mode, discounts with the gamma it is
    handed (the agent's, 0.95 at T = 20), not another constant of the config
    such as the planning horizon's rho (0.5)."""
    seen = []
    agent = pendulum.agent
    policy = agent.make_planner_policy

    def spy(agent_state, gamma, eval_mode):
        seen.append((gamma, eval_mode))
        return policy(agent_state, gamma, eval_mode)

    monkeypatch.setattr(agent, "make_planner_policy", spy)
    state = jax.tree.map(lambda x: x[0], pendulum.first)
    _, context = agent.make_context(FIRST)
    evaluate = jax.jit(
        lambda s, k: agent.evaluation_metrics(s, k, context=context, num_episode_test=1)
    )
    evaluate(state, jax.random.PRNGKey(0))
    assert agent.resolved_gamma != agent.model_config.rho
    assert seen == [(agent.resolved_gamma, True)]


def test_fixed_length_episodes_are_collected_in_the_static_reset_mode(monkeypatch):
    """Without ``episodic`` every episode lasts T steps and the collector
    resets on the schedule's boundaries, through the env's own reset (and any
    task wrapper's initial state): the static mode, not the dynamic one of
    the episodic mode. The spy reads the mode as the run is traced, then
    stops it."""

    class Traced(Exception):
        pass

    seen = []

    def spy(*args, reset_mode, **kwargs):
        seen.append(reset_mode)
        raise Traced

    monkeypatch.setattr(AGENT_MODULE, "collect_row", spy)
    with pytest.raises(Traced):
        _pendulum_agent().train(seed=SEEDS, n_timesteps=FIRST, logging_config=None)
    assert seen == ["static"]


def test_playground_cartpole_trains_and_logs(monkeypatch):
    logged = []

    def capture(metrics, index, run_ids):
        logged.append({k: np.asarray(v) for k, v in metrics.items()})

    monkeypatch.setattr(loop, "vmap_log", capture)

    # Trace-time record of the planner's mode and env count per call site.
    planner_calls = set()

    def planner_spy(carry, obs, is_first, key, **kwargs):
        planner_calls.add((kwargs["eval_mode"], obs.shape[0]))
        return plan_for_envs(carry, obs, is_first, key, **kwargs)

    monkeypatch.setattr(AGENT_MODULE, "plan_for_envs", planner_spy)

    # Run-time record of every update's batch and noise, per seed.
    updates: dict = {}
    update = core.update

    def record(seed_key, obs, td_eps):  # the seed's eval_rng, fixed in training
        seed = np.asarray(seed_key).tobytes()
        updates.setdefault(seed, []).append((np.array(obs), np.array(td_eps)))

    def update_spy(state, batch, noise, **kwargs):
        if isinstance(state, TDMPC2State):  # not the init's shape-only call
            jax.debug.callback(record, state.eval_rng, batch.obs, noise.td_eps)
        return update(state, batch, noise, **kwargs)

    monkeypatch.setattr(core, "update", update_spy)

    # 40 simulator steps at repeat 2: T = 20 agent steps; S = 40 puts the
    # seed tick on per-env step 20; 60 steps per env = 3 episodes.
    agent = TDMPC2(
        "CartpoleBalance",
        n_envs=N_ENVS,
        episode_length=40,
        action_repeat=2,
        seed_steps=40,
        extensions=[MetricExt()],
        **TINY,
    )
    assert agent.agent_episode_length == 20
    logging_config = LoggingConfig(log_frequency=80, backends=())
    state, metrics = agent.train(
        seed=SEEDS, n_timesteps=120, num_episode_test=3, logging_config=logging_config
    )
    jax.effects_barrier()

    schedule = FixedLengthSchedule(n_envs=N_ENVS, episode_length=20, seed_steps=40)
    expected = _scheduled_updates(schedule, schedule.num_ticks(120))
    assert expected == 40 + N_ENVS * (60 - 21)
    np.testing.assert_array_equal(state.n_updates, expected)
    np.testing.assert_array_equal(state.world_model_state.step, expected)
    np.testing.assert_array_equal(state.actor_state.step, expected)
    np.testing.assert_array_equal(state.collector_state.timestep, 120)
    np.testing.assert_array_equal(state.collector_state.n_offschedule_dones, 0)
    np.testing.assert_array_equal(state.n_terminations, 0)
    for leaf in jax.tree.leaves(state.world_model_state.params):
        assert np.all(np.isfinite(leaf))
    # Static resets: every episode starts from a fresh random state. The
    # ring has ceil(120 / (20 * 2)) + 1 = 4 rounds; rounds 0-2 are written.
    assert state.buffer_state.obs.shape[1] == 4 * N_ENVS
    first_obs = np.asarray(state.buffer_state.obs[:, : 3 * N_ENVS, 0])
    for seed_obs in first_obs:
        assert len({tuple(np.round(o, 6)) for o in seed_obs}) == len(seed_obs)
    # One summed reward per agent step: up to 2 per row on CartpoleBalance.
    assert float(np.max(state.buffer_state.reward)) > 1.0

    # Training explores (eval_mode off) on the n_envs training envs; the
    # evaluation plans in eval_mode on num_episode_test envs.
    assert planner_calls == {(False, N_ENVS), (True, 3)}
    # Every update samples a fresh batch with fresh noise: no two updates of
    # a seed share either, within the burst or across ticks.
    assert len(updates) == len(SEEDS)
    for records in updates.values():
        assert len(records) == expected
        for i, (obs, eps) in enumerate(records):
            for other_obs, other_eps in records[:i]:
                assert not np.array_equal(obs, other_obs)
                assert not np.array_equal(eps, other_eps)

    # log_frequency 80 env steps = 40 per env = 2 episodes: one log per seed,
    # on the tick of the second episode's last step.
    assert len(logged) == len(SEEDS)
    np.testing.assert_array_equal(state.n_logs, 1)
    for entry in logged:
        assert int(entry["timestep"]) == 80
        assert int(entry["env_frames"]) == 160
        assert float(entry["Eval/mean episodic length"]) == 20
        assert 0 < float(entry["Eval/episodic mean reward"]) <= 40
        assert np.isfinite(entry["Train/episodic mean reward"])
        assert float(entry["Train/total_loss"]) > 0  # the last update's, kept
        assert int(entry["Train/n_updates"]) == 40 + N_ENVS * (40 - 21)
        assert int(entry["Train/terminations"]) == 0
        assert float(entry["ext_smoke/x"]) == 1.0  # the extension's metric
    # The returned evaluations: one row per multiple of 80 the call's 120
    # env steps reach.
    np.testing.assert_array_equal(metrics["timestep"], [[80]] * len(SEEDS))
    assert set(metrics) == set(logged[0])
    np.testing.assert_array_equal(metrics["Train/n_updates"][:, 0], 40 + N_ENVS * 19)


def test_a_run_and_its_resume_evaluate_once_per_log_frequency_env_steps():
    """Contract (LoggingConfig.log_frequency, the module docstring): an
    evaluation each time the run's env steps reach a multiple of
    log_frequency, and one returned row per evaluation, also when the
    multiples fall inside an episode and when the call resumes a run. With
    log_frequency 30 (15 steps per env, inside the 20-step episodes): the
    first 52 steps reach 30; the next 70 (to 122) reach 60, 90 and 120."""
    agent = _pendulum_agent()
    logging_config = LoggingConfig(log_frequency=30, backends=())
    first, first_rows = agent.train(
        seed=SEEDS, n_timesteps=FIRST, num_episode_test=2, logging_config=logging_config
    )
    _, resumed_rows = agent.train(
        seed=SEEDS,
        n_timesteps=RESUMED,
        num_episode_test=2,
        logging_config=logging_config,
        initial_state=first,
    )
    jax.effects_barrier()
    np.testing.assert_array_equal(first_rows["timestep"], [[30]] * len(SEEDS))
    np.testing.assert_array_equal(
        resumed_rows["timestep"], [[60, 90, 120]] * len(SEEDS)
    )
    for rows in (first_rows, resumed_rows):
        assert np.all(np.isfinite(rows["Eval/episodic mean reward"]))


# ---------------------------------------------------------------------------
# Terminations
# ---------------------------------------------------------------------------


def test_terminations_are_refused_after_the_run():
    """A termination on the episode's scheduled last step (``is_terminal`` on
    the final row, which only the loop counts) is refused after the run."""
    agent = TDMPC2(TerminatingEnv(length=10, terminate_at=10), seed_steps=5, **TINY)
    with pytest.raises(ValueError, match="terminations are not supported"):
        agent.train(seed=0, n_timesteps=30, num_episode_test=1, logging_config=None)


@pytest.mark.parametrize(
    "offschedule,terminations",
    [([0, 2], [0, 0]), ([0, 0], [1, 0])],
    ids=["off-schedule", "on-the-last-step"],
)
def test_any_termination_of_any_seed_is_refused(offschedule, terminations):
    """Off the schedule (an episode ended early: the collector's count,
    tests/environments/test_row_collector.py) or on its last step, in any
    seed; a run without either passes."""

    def state(offschedule, terminations):
        return SimpleNamespace(
            collector_state=SimpleNamespace(
                n_offschedule_dones=np.asarray(offschedule)
            ),
            n_terminations=np.asarray(terminations),
        )

    with pytest.raises(ValueError, match="terminations are not supported") as error:
        refuse_terminations(state(offschedule, terminations), 10)
    assert f"schedule {offschedule} times" in str(error.value)
    assert f"last step {terminations} times" in str(error.value)
    assert "T = 10-step" in str(error.value)
    refuse_terminations(state([0, 0], [0, 0]), 10)

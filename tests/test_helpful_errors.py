"""What a newcomer's mistakes are answered with, and the observation wrapper.

Contract (docs/guide/environments.md, deploy.md, networks.md, training.md;
the CHANGELOG's "Clearer errors and checks"):
  - ``ObservationWrapper`` applies its ``observation`` to what reset and
    step return and to the finished episode's last observation in the info;
  - an unknown environment id is refused naming the closest known ids, an
    unknown prefix naming the prefixes, and an unknown agent argument
    naming the arguments it resembles;
  - an agent on the wrong kind of actions names the agents acting in them;
  - ``predict`` refuses an observation of another shape than the
    environment's, ``policy`` and ``predict`` a seed the state does not
    hold, ``evaluate`` train's evaluations, and ``policy.act`` an
    observation without a row per environment of its carry;
  - on a gymnax image environment that declares no image, an agent left
    at ``cnn_image_shape="auto"`` warns, naming the shape, one passing None
    does not, and one with another shape is refused;
  - a budget below one rollout warns that no evaluation is recorded;
  - a Gymnasium environment whose package Ajax's extra does not hold is
    not answered with that extra, a ``mujoco:`` id without MuJoCo names
    the playground extra, and an ``octax:``, ``craftax:`` or ``navix:`` id
    without its package the extra of that name;
  - (docs/guide/expert-guidance.md, "The expert", convention 3) an expert
    keeps its action's last axis: one that drops it is refused, naming the
    expert, where Ajax first calls it;
  - (docs/guide/training.md) ``record`` takes a trained agent's ``predict``;
  - ``LoggingConfig`` refuses a backend passed without its tuple, and
    ``train`` a keyword it does not take, naming the one meant;
  - a dataset whose rows do not fit the agent's environment is refused
    saying so;
  - (docs/guide/environments.md, "Episode keys") a gymnax environment with
    a step of its own is refused naming ``episode_keys=False``, and builds
    that way;
  - (docs/guide/checkpoints.md) a resumed run continues the same whatever
    seeds the resuming call names;
  - (the CHANGELOG's "after a fifth newcomer trial") ``train`` refuses a
    seed that is no integer, a negative ``n_timesteps`` and an evaluation
    of no episode; a ``total_timesteps`` below the call's steps says which
    of the two is the call's; ``LoggingConfig`` refuses a ``log_frequency``
    below 1; ``evaluate`` refuses what is no state, showing the call;
  - (docs/guide/logging.md, "Guard your script's entry point") a script
    that trains at its top level with a backend still trains, and is told
    that its logs are missing and to guard its entry point, with no
    traceback before the message;
  - (docs/getting-started/coming-from-sb3.md) Stable-Baselines3's call
    shapes are answered with Ajax's: a policy name before the environment,
    an observation where predict and save take the trained state, a
    Gymnasium environment object, a Gymnasium id without its prefix, and
    SB3's own argument names (verbose, net_arch, tensorboard_log) with where
    Ajax takes each, or the SB3 page where no Ajax argument resembles them;
  - a warning about a call names the caller's line, not Ajax's;
  - (docs/guide/training.md, "The budget") a call that ends before the
    agent's first update, at learning_starts, warns that it does not train.
"""

import importlib.util
import pathlib
import subprocess
import sys
import warnings

import gymnasium
import gymnax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import ajax
from ajax import DQN, PPO, PQN, SAC
from ajax.agents.base import SB3_PAGE
from ajax.buffers.dataset import TransitionDataset, record
from ajax.environments.create import build_env_from_id
from ajax.environments.gymnasium import PythonEnvironmentWarning
from ajax.logging import LoggingConfig
from ajax.logging.progress import Evaluations
from ajax.wrappers import ObservationWrapper

POSITIONS_ONLY = np.array([1.0, 0.0, 1.0, 0.0], np.float32)


class HideVelocities(ObservationWrapper):
    def observation(self, obs):
        return obs * jnp.asarray(POSITIONS_ONLY)


def test_an_observation_wrapper_changes_every_observation_the_agent_reads():
    """The same keys and actions drive CartPole bare and wrapped: every
    wrapped observation is the bare one with its velocities at zero, the
    finished episode's last one included. Pushing left alone drops the pole
    within the 30 steps, so an episode ends."""
    bare, params = gymnax.make("CartPole-v1")
    wrapped = HideVelocities(bare)
    key = jax.random.PRNGKey(0)
    bare_obs, bare_state = bare.reset(key, params)
    obs, state = wrapped.reset(key, params)
    np.testing.assert_array_equal(obs, np.asarray(bare_obs) * POSITIONS_ONLY)
    ended = 0
    for index in range(30):
        step_key = jax.random.fold_in(key, index)
        bare_obs, bare_state, _, bare_terminated, _, bare_info = bare.step(
            step_key, bare_state, 0, params
        )
        obs, state, _, terminated, _, info = wrapped.step(step_key, state, 0, params)
        assert bool(terminated) == bool(bare_terminated)
        ended += int(terminated)
        np.testing.assert_array_equal(obs, np.asarray(bare_obs) * POSITIONS_ONLY)
        np.testing.assert_array_equal(
            info["final_observation"],
            np.asarray(bare_info["final_observation"]) * POSITIONS_ONLY,
        )
    assert ended >= 1


def test_an_unknown_environment_id_names_the_closest():
    with pytest.raises(ValueError, match=r"Did you mean .*'CartPole-v1'"):
        PPO("CartPole-v2")


def test_an_unknown_prefix_names_the_prefixes():
    with pytest.raises(
        ValueError, match=r"'gymnasium:'.*'mujoco:'.*'octax:'.*'craftax:'.*'navix:'"
    ):
        PPO("gym:Zzz")


@pytest.mark.parametrize(
    ("argument", "meant"),
    [("learning_rate", "actor_learning_rate"), ("n_step", "n_steps")],
)
def test_an_unknown_agent_argument_names_the_ones_it_resembles(argument, meant):
    with pytest.raises(TypeError, match=f"no argument '{argument}'.*{meant}"):
        PPO("CartPole-v1", **{argument: 1})


def test_an_agent_on_the_wrong_kind_of_actions_names_those_that_fit():
    """CartPole's actions are discrete: PPO and PQN act in them, SAC and TD3
    in continuous ones only."""
    with pytest.raises(ValueError, match="only supports continuous") as refusal:
        SAC("CartPole-v1")
    fitting = str(refusal.value).split("acting in them:")[1]
    assert "PPO" in fitting and "PQN" in fitting
    assert "SAC" not in fitting and "TD3" not in fitting


@pytest.fixture(scope="module")
def trained():
    """PPO on CartPole (observations of shape (4,)), two seeds."""
    agent = PPO("CartPole-v1", n_envs=2, n_steps=16)
    state, _ = agent.train(seed=[0, 1], n_timesteps=64, logging_config=None)
    return agent, state


def test_predict_takes_one_observation_or_a_batch(trained):
    agent, state = trained
    agent.predict(state, np.zeros(4, np.float32))
    assert agent.predict(state, np.zeros((3, 4), np.float32)).shape[0] == 3


def test_predict_refuses_an_observation_of_another_shape(trained):
    agent, state = trained
    with pytest.raises(ValueError, match=r"shape \(3,\).*shape \(4,\)"):
        agent.predict(state, np.zeros(3, np.float32))


def test_a_seed_the_state_does_not_hold_is_refused(trained):
    agent, state = trained
    with pytest.raises(IndexError, match="holds 2 seed"):
        agent.predict(state, np.zeros(4, np.float32), seed_index=5)
    with pytest.raises(IndexError, match="holds 2 seed"):
        agent.policy(state, seed_index=2)


def test_a_state_trained_on_another_environment_is_refused_saying_so(trained):
    """The state is CartPole's (observations of 4 numbers); Acrobot gives 6.
    Left to flax, the error names a parameter's shape and not the state."""
    _, state = trained
    other = PPO("Acrobot-v1", n_envs=2, n_steps=16)
    with pytest.raises(ValueError, match="cannot act with this state.*trained it"):
        other.evaluate(state, episodes=1)
    with pytest.raises(ValueError, match="cannot act with this state"):
        other.predict(state, np.zeros(6, np.float32))


def test_a_budget_off_whole_rollouts_returns_only_the_evaluations_that_ran():
    """100 steps hold 3 rollouts of 2 envs x 16 steps (96). Evaluations are
    due at 50 and 100: the first runs at the rollout's end past 50, and the
    warning says the one due at 100 does not happen. The evaluations
    returned hold the one that ran and no empty column for the other."""
    agent = PPO("CartPole-v1", n_envs=2, n_steps=16)
    logging = LoggingConfig(log_frequency=50, backends=())
    with pytest.warns(UserWarning, match=r"timestep 100 does not happen\."):
        _, evaluations = agent.train(seed=0, n_timesteps=100, logging_config=logging)
    returns = np.asarray(evaluations.returns)
    assert returns.shape == (1, 1)
    assert not np.isnan(returns).any()


def test_a_log_frequency_past_the_runs_end_warns_that_nothing_is_evaluated():
    """LoggingConfig evaluates every 10,000 steps unless told otherwise; a
    64-step run then returns no evaluation. The warning says what to pass."""
    agent = PPO("CartPole-v1", n_envs=2, n_steps=16)
    with pytest.warns(UserWarning, match=r"log_frequency=10000.*at most 64"):
        _, evaluations = agent.train(
            seed=0, n_timesteps=64, logging_config=LoggingConfig(backends=())
        )
    assert np.asarray(evaluations.returns).shape == (1, 0)


def test_the_evaluations_are_refused_where_the_state_goes(trained):
    agent, _ = trained
    with pytest.raises(TypeError, match="the state"):
        agent.evaluate(Evaluations())


def test_act_refuses_an_observation_without_a_row_per_environment(trained):
    agent, state = trained
    policy = agent.policy(state)
    carry = policy.reset(1)
    with pytest.raises(ValueError, match=r"obs\[None\]"):
        policy.act(np.zeros(4, np.float32), carry)
    actions, _ = policy.act(np.zeros((1, 4), np.float32), carry)
    assert actions.shape[0] == 1


def test_images_read_by_an_mlp_warn_naming_the_shape_to_pass():
    """gymnax's Pong-misc observes 30 x 40 images of 3 channels and declares
    no network (MinAtar's games declare theirs)."""
    with pytest.warns(UserWarning, match=r"cnn_image_shape=\(30, 40, 3\)"):
        PQN("Pong-misc")


def test_an_image_shape_in_another_order_is_refused():
    with pytest.raises(ValueError, match=r"pass cnn_image_shape=\(10, 10, 4\)"):
        PQN("Breakout-MinAtar", cnn_image_shape=(4, 10, 10))


def test_the_environments_image_shape_and_plain_vectors_do_not_warn():
    """Nor does a declared image, nor an MLP the caller chooses (None)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        PQN("Breakout-MinAtar", cnn_image_shape=(10, 10, 4))
        PQN("Breakout-MinAtar")
        PQN("Pong-misc", cnn_image_shape=None)
        PQN("CartPole-v1")


def test_a_budget_below_one_rollout_warns_that_no_evaluation_comes():
    """One rollout is 2 x 64 = 128 steps, more than the 100 asked."""
    agent = PPO("CartPole-v1", n_envs=2, n_steps=64)
    with pytest.warns(UserWarning, match="no evaluation is recorded"):
        _, evaluations = agent.train(seed=0, n_timesteps=100)
    assert evaluations.returns.shape[1] == 0


def test_a_gymnasium_environment_outside_the_extra_is_not_answered_with_it():
    """LunarLander needs Box2D, which Ajax's gymnasium extra does not hold."""
    pytest.importorskip("gymnasium")
    if importlib.util.find_spec("Box2D") is not None:
        pytest.skip("Box2D is installed")
    from ajax.environments.gymnasium import GymnasiumEnv

    with pytest.raises(ImportError, match="does not install") as refusal:
        GymnasiumEnv("LunarLander-v3")
    assert "pip install 'ajax-rl[gymnasium]'" not in str(refusal.value)


def test_a_mujoco_id_without_its_package_names_the_gymnasium_mjx_extra(monkeypatch):
    # None in sys.modules makes the import fail as a missing package does.
    monkeypatch.setitem(sys.modules, "gymnasium_mjx", None)
    with pytest.raises(ImportError, match=r"ajax-rl\[gymnasium-mjx\]"):
        build_env_from_id("mujoco:Reacher-v5")


def test_an_octax_id_without_its_package_names_the_octax_extra(monkeypatch):
    # None in sys.modules makes the import fail as a missing package does.
    monkeypatch.setitem(sys.modules, "octax", None)
    monkeypatch.setitem(sys.modules, "octax.environments", None)
    with pytest.raises(ImportError, match=r"ajax-rl\[octax\]"):
        build_env_from_id("octax:brix")


@pytest.mark.parametrize(
    ("module", "env_id", "extra"),
    [
        ("craftax.craftax_env", "craftax:Craftax-Symbolic-v1", "craftax"),
        ("navix", "navix:Navix-Empty-5x5-v0", "navix"),
    ],
)
def test_a_craftax_or_navix_id_without_its_package_names_its_extra(
    monkeypatch, module, env_id, extra
):
    """Catches a bare ModuleNotFoundError, which does not say which extra
    holds the package."""
    # None in sys.modules makes the import fail as a missing package does.
    monkeypatch.setitem(sys.modules, module.partition(".")[0], None)
    monkeypatch.setitem(sys.modules, module, None)
    with pytest.raises(ImportError, match=rf"ajax-rl\[{extra}\]"):
        build_env_from_id(env_id)


def torque_of_one(obs):
    """An expert on Pendulum: a torque of 1 whatever the observation."""
    return jnp.ones_like(obs[..., :1])


def torque_without_its_axis(obs):
    return jnp.ones_like(obs[..., 0])


@pytest.mark.parametrize("n_envs", [1, 4])
def test_an_expert_dropping_the_actions_axis_is_refused_by_name(n_envs):
    agent = SAC("Pendulum-v1", n_envs=n_envs)
    with pytest.raises(ValueError, match="expert policy returned") as refusal:
        record(torque_without_its_axis, agent.env_args, jax.random.PRNGKey(0), 200)
    assert "[..., None]" in str(refusal.value)


def test_an_expert_keeping_the_actions_axis_is_recorded_in_agent_units():
    """Pendulum's torque spans [-2, 2], so a torque of 1 is 0.5 in agent
    units; its time limit of 200 steps makes 200 steps one whole episode."""
    agent = SAC("Pendulum-v1", n_envs=1)
    data = record(torque_of_one, agent.env_args, jax.random.PRNGKey(0), 200)
    np.testing.assert_array_equal(data.action, np.full((200, 1), 0.5, np.float32))


def test_record_takes_a_trained_agents_predict():
    """The recorded actions are predict's at the recorded observations:
    predict returns env units, the dataset holds agent units, half of them
    on Pendulum's [-2, 2]."""
    agent = SAC("Pendulum-v1", n_envs=1, learning_starts=10)
    state, _ = agent.train(seed=[0], n_timesteps=20, logging_config=None)
    data = record(
        lambda obs: agent.predict(state, obs),
        agent.env_args,
        jax.random.PRNGKey(0),
        200,
    )
    assert data.action.shape == (200, 1)
    # float32: one affine map apart, a few ulp.
    np.testing.assert_allclose(
        2.0 * data.action, agent.predict(state, data.obs), rtol=1e-5, atol=1e-6
    )


class ListBackend:
    """A logging backend by its three methods (LoggingBackend)."""

    def open(self, run):
        pass

    def log(self, metrics, step):
        pass

    def close(self):
        pass


def test_a_backend_without_its_tuple_is_refused_showing_the_tuple():
    with pytest.raises(TypeError, match=r"backends=\(ListBackend\(\.\.\.\),\)"):
        LoggingConfig(backends=ListBackend())
    assert LoggingConfig(backends=(ListBackend(),)).backends is not None


@pytest.mark.parametrize("agent", [PPO("CartPole-v1"), SAC("Pendulum-v1")])
def test_train_refuses_a_keyword_it_does_not_take_naming_the_one_meant(agent):
    with pytest.raises(
        TypeError, match=r"\.train has no argument 'logging'"
    ) as refusal:
        agent.train(seed=0, n_timesteps=64, logging=None)
    assert "logging_config" in str(refusal.value)


# render and train_offline name the agent, not the class that defines the
# method, and say which arguments they take. Both refuse before using what
# they were given, so None stands for the state and the dataset.
def test_render_refuses_a_keyword_it_does_not_take_naming_the_one_meant():
    agent = PPO("CartPole-v1")
    with pytest.raises(
        TypeError, match=r"PPO\.render has no argument 'max_step'"
    ) as refusal:
        agent.render(None, "episode.gif", max_step=10)
    assert "max_steps" in str(refusal.value)


def test_render_without_a_state_says_what_it_needs():
    agent = PPO("CartPole-v1")
    with pytest.raises(TypeError, match=r"PPO\.render needs agent_state, path"):
        agent.render()
    with pytest.raises(TypeError, match=r"PPO\.render needs agent_state:"):
        agent.render(path="episode.gif")


def test_evaluate_refuses_a_keyword_it_does_not_take_naming_the_one_meant():
    """SB3's evaluate_policy takes n_eval_episodes; Ajax's evaluate, episodes."""
    agent = PPO("CartPole-v1")
    with pytest.raises(
        TypeError, match=r"PPO\.evaluate has no argument 'n_eval_episodes'"
    ) as refusal:
        agent.evaluate(None, n_eval_episodes=5)
    assert "episodes" in str(refusal.value)
    with pytest.raises(TypeError, match=r"PPO\.evaluate needs agent_state"):
        agent.evaluate(episodes=5)


# An architecture names an activation after each width. Widths alone (SB3's
# net_arch=[64, 64]) build layers that compose to one linear map, so the
# agent warns and shows the tuple to write.
@pytest.mark.parametrize("widths", [[64, 64], ("64", "64")])
def test_widths_without_activations_warn_showing_the_tuple_to_write(widths):
    with pytest.warns(UserWarning, match="no activation") as caught:
        PPO("CartPole-v1", actor_architecture=widths)
    assert 'actor_architecture=("64", "tanh", "64", "tanh")' in str(caught[0].message)


def test_an_architecture_with_activations_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        PPO("CartPole-v1", actor_architecture=("32", "relu", "32", "relu"))
        PPO("CartPole-v1", actor_architecture=("32",))  # one layer: nothing between


def test_train_offline_refuses_a_keyword_it_does_not_take_naming_the_one_meant():
    agent = SAC("Pendulum-v1")
    with pytest.raises(
        TypeError, match=r"SAC\.train_offline has no argument 'n_update'"
    ) as refusal:
        agent.train_offline(None, n_update=5)
    assert "n_updates" in str(refusal.value)


def test_a_dataset_from_another_environment_is_refused_saying_so():
    """Four rows of two-column observations, for Pendulum's three."""
    two_columns = np.zeros((4, 2), np.float32)
    data = TransitionDataset(
        obs=two_columns,
        action=np.zeros((4, 1), np.float32),
        reward=np.zeros(4, np.float32),
        terminated=np.zeros(4, bool),
        truncated=np.array([False, False, False, True]),
        next_obs=two_columns,
    )
    with pytest.raises(ValueError, match="another one"):
        SAC("Pendulum-v1").train_offline(data, n_updates=4, seed=[0])


def test_an_environment_with_its_own_step_names_the_way_to_build_it():
    with pytest.raises(ValueError, match="episode_keys=False"):
        PPO("DeepSea-bsuite")
    env, env_params = build_env_from_id("DeepSea-bsuite", n_envs=2, episode_keys=False)
    agent = PPO(env, env_params=env_params, n_envs=2)
    assert agent.env_args.n_envs == 2


def test_a_resumed_run_continues_the_same_whatever_seeds_the_call_names():
    """Two identical runs, each resumed for one more rollout, one under
    other seeds: the same parameters, bit for bit (the same program on the
    same inputs)."""

    def resumed(seeds):
        agent = PPO("CartPole-v1", n_envs=2, n_steps=16)
        state, _ = agent.train(seed=[0, 1], n_timesteps=32, logging_config=None)
        state, _ = agent.train(
            seed=seeds, n_timesteps=32, initial_state=state, logging_config=None
        )
        return jax.tree.leaves(state.actor_state.params)

    same, others = resumed([0, 1]), resumed([5, 6])
    assert len(same) == len(others)
    for kept, renamed in zip(same, others, strict=True):
        np.testing.assert_array_equal(kept, renamed)


@pytest.mark.parametrize("seed", [1.5, "0", [0, 1.0], True])
def test_train_refuses_a_seed_that_is_no_integer_showing_what_to_pass(seed):
    with pytest.raises(TypeError, match=r"seed=0 or seed=\[0, 1, 2\]"):
        PPO("CartPole-v1").train(seed=seed, n_timesteps=64, logging_config=None)


@pytest.mark.parametrize("agent", [PPO("CartPole-v1"), SAC("Pendulum-v1")])
def test_train_refuses_a_negative_budget(agent):
    with pytest.raises(ValueError, match="n_timesteps=-5"):
        agent.train(seed=0, n_timesteps=-5, logging_config=None)


def test_a_total_below_the_calls_steps_says_which_one_the_call_trains():
    with pytest.raises(ValueError, match="n_timesteps is what this call trains"):
        PPO("CartPole-v1").train(seed=0, total_timesteps=4_096)


def test_train_refuses_an_evaluation_of_no_episode():
    with pytest.raises(ValueError, match="num_episode_test=0"):
        PPO("CartPole-v1").train(seed=0, n_timesteps=64, num_episode_test=0)


@pytest.mark.parametrize("log_frequency", [0, -10])
def test_a_log_frequency_below_one_is_refused(log_frequency):
    with pytest.raises(ValueError, match="log_frequency"):
        LoggingConfig(log_frequency=log_frequency, backends=())
    assert LoggingConfig(log_frequency=1, backends=()).log_frequency == 1


@pytest.mark.parametrize("not_a_state", [5, None, "state"])
def test_evaluate_refuses_what_is_no_state_showing_the_call(not_a_state):
    with pytest.raises(TypeError, match=r"agent\.evaluate\(state, episodes=5\)"):
        PPO("CartPole-v1").evaluate(not_a_state)


UNGUARDED = """
from ajax import PPO
from ajax.logging import LoggingConfig, TensorBoardBackend

logging = LoggingConfig(log_frequency=32, backends=(TensorBoardBackend(r"{folder}"),))
agent = PPO("CartPole-v1", n_envs=2, n_steps=16)
state, evaluations = agent.train(seed=0, n_timesteps=64, logging_config=logging)
print("trained", evaluations.returns.shape)
"""


@pytest.mark.slow
def test_an_unguarded_script_trains_and_is_told_its_logs_are_missing(tmp_path):
    script = tmp_path / "unguarded.py"
    script.write_text(UNGUARDED.format(folder=tmp_path / "logs"))
    run = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, timeout=600
    )
    assert run.returncode == 0, run.stderr
    assert "trained (1, 2)" in run.stdout
    assert "logs are missing" in run.stderr
    assert 'if __name__ == "__main__":' in run.stderr
    assert "Traceback" not in run.stderr


def test_a_policy_name_before_the_environment_names_the_one_positional_argument():
    """Stable-Baselines3 takes PPO("MlpPolicy", env); Ajax the environment alone."""
    with pytest.raises(TypeError, match=r"1 positional argument \(env_id\).*no policy"):
        PPO("MlpPolicy", "CartPole-v1")


def test_an_extra_positional_argument_shows_the_keyword_form():
    with pytest.raises(TypeError, match=r"Pass the others by name"):
        PPO("CartPole-v1", 8)


@pytest.mark.parametrize(
    ("call", "form"),
    [
        (
            lambda agent: agent.predict(np.zeros(4, np.float32)),
            "predict(state, observation)",
        ),
        (lambda agent: agent.save("ppo_cartpole"), "save(state, path)"),
    ],
    ids=["predict", "save"],
)
def test_a_call_without_the_trained_state_says_it_comes_first(trained, call, form):
    agent, _ = trained
    with pytest.raises(
        TypeError, match="first argument is the trained state"
    ) as refusal:
        call(agent)
    assert f"agent.{form}" in str(refusal.value)


def test_a_gymnasium_environment_object_names_its_prefixed_id():
    with pytest.raises(ValueError, match=r"'gymnasium:CartPole-v1'"):
        PPO(gymnasium.make("CartPole-v1"))


@pytest.mark.parametrize("env_id", ["HalfCheetah-v4", "ALE/Pong-v5"])
def test_a_gymnasium_id_without_its_prefix_names_the_prefixed_form(env_id):
    with pytest.raises(ValueError, match=f"'gymnasium:{env_id}'"):
        PPO(env_id)


@pytest.mark.parametrize(
    ("argument", "where"),
    [
        ("verbose", "logging_config=None runs silently"),
        ("net_arch", "actor_architecture and critic_architecture"),
        ("tensorboard_log", "TensorBoardBackend"),
    ],
)
def test_a_stable_baselines3_argument_says_where_ajax_takes_it(argument, where):
    with pytest.raises(TypeError, match=f"Stable-Baselines3's {argument}: .*{where}"):
        PPO("CartPole-v1", **{argument: 1})


def test_a_stable_baselines3_name_like_no_ajax_one_points_to_the_sb3_page():
    """PPO's gradient_steps resembles n_steps (the rollout's length), which it
    is not (the replay agents take gradient_steps itself)."""
    with pytest.raises(TypeError) as refusal:
        PPO("CartPole-v1", gradient_steps=1)
    assert SB3_PAGE in str(refusal.value)
    assert "n_steps" not in str(refusal.value)


@pytest.mark.parametrize(
    ("call", "category", "text"),
    [
        (lambda: PPO("gymnasium:CartPole-v1"), PythonEnvironmentWarning, "Python"),
        (
            lambda: PPO("CartPole-v1", n_envs=2, n_steps=64).train(
                seed=0, n_timesteps=200, logging_config=None
            ),
            UserWarning,
            "not a multiple",
        ),
    ],
    ids=["gymnasium-environment", "budget-off-whole-rollouts"],
)
def test_a_warning_about_a_call_names_the_callers_line(call, category, text):
    """The caller's line is outside the ajax package and is no generated code
    (a dataclass's __init__ is "<string>"). Under pytest it can be
    conftest.py's, whose fixture wraps train to count its updates."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    about_the_call = [
        warning
        for warning in caught
        if issubclass(warning.category, category) and text in str(warning.message)
    ]
    assert about_the_call
    package = pathlib.Path(ajax.__file__).resolve().parent
    for warning in about_the_call:
        assert not warning.filename.startswith("<"), warning.filename
        assert not pathlib.Path(warning.filename).resolve().is_relative_to(package)


def test_a_call_ending_before_the_first_update_warns_that_it_does_not_train():
    """DQN's first update waits for learning_starts=10,000 steps collected."""
    with pytest.warns(
        UserWarning, match="before the first update at learning_starts=10000"
    ):
        DQN("CartPole-v1").train(seed=0, n_timesteps=64, logging_config=None)


def test_a_call_reaching_the_first_update_does_not_warn_of_it():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        DQN("CartPole-v1", learning_starts=32).train(
            seed=0, n_timesteps=64, logging_config=None
        )
    assert not [w for w in caught if "first update" in str(w.message)]


def test_checkpoint_path_on_a_saved_agent_names_load_and_initial_state(
    trained, tmp_path
):
    """Catches a raw KeyError when checkpoint_path names a file agent.save
    wrote: such a file holds a state, not an interrupted train call."""
    agent, state = trained
    path = str(tmp_path / "agent.pkl")
    agent.save(state, path)
    with pytest.raises(ValueError, match="no interrupted train call") as refused:
        agent.train(seed=[0, 1], n_timesteps=64, checkpoint_path=path)
    assert "ajax.load" in str(refused.value)
    assert "initial_state" in str(refused.value)


def push(obs):
    return jnp.zeros(obs.shape[:-1] + (1,))


@pytest.mark.parametrize(
    "name, settings",
    [
        ("REDQ", {"subset_size": 0}),
        ("REDQ", {"subset_size": 11}),  # of REDQ's 10 critics
        ("REDQ", {"num_critic_updates": 0}),
        ("SAC", {"num_critic_updates": 0}),
        ("CrossQ", {"policy_delay": 0}),
        ("TD3", {"policy_delay": 0}),
        ("TD3", {"num_critics": 0}),
        ("AVG", {"num_critics": 0}),
        ("DAgger", {"iteration_steps": 0, "expert_policy": push}),
        ("UDRL", {"n_episodes_per_iter": 0}),
        ("UDRL", {"n_updates_per_iter": 0}),
        ("UDRL", {"batch_size": 0}),
        ("UDRL", {"replay_size": 0}),
        ("UDRL", {"command_topk": 0}),
        ("UDRL", {"n_warm_up_episodes": -1}),
    ],
)
def test_a_count_out_of_range_is_refused_by_name(name, settings):
    """Bug caught: a count of 0 reached a jitted modulo or division, where
    XLA raises nothing, so the actor or the target never (or always)
    stepped; REDQ's subset beyond its critics failed while tracing, naming
    no field."""
    field = next(iter(settings))
    with pytest.raises(ValueError, match=f"{field} is "):
        getattr(ajax, name)("Pendulum-v1", **settings)


def test_dqns_target_refreshing_every_zero_updates_is_refused():
    """Bug caught: DQN's n_updates % 0 refreshed its target never or always."""
    with pytest.raises(ValueError, match="target_update_interval is "):
        DQN("CartPole-v1", target_update_interval=0)


@pytest.mark.parametrize(
    "seed, shown", [([], r"seed=\[\]"), ([1, 1], r"seed=\[1, 1\] repeats 1")]
)
def test_train_refuses_no_seed_or_a_repeated_one(seed, shown):
    """Bug caught: seed=[] built zero members and failed deep in the run's
    setup; a repeated seed trained identical runs, inflating a comparison's
    count of runs."""
    with pytest.raises(ValueError, match=shown):
        PPO("CartPole-v1").train(seed=seed, n_timesteps=64, logging_config=None)


@pytest.mark.parametrize("values", [3e-4, "3e-4"])
def test_a_sweep_field_given_one_value_is_refused_showing_the_list(values):
    """Bug caught: a scalar failed inside itertools naming no field, and a
    string swept its characters."""
    with pytest.raises(ValueError, match=r"learning_rate.*\[1e-4, 3e-4\]"):
        SAC("Pendulum-v1").train(
            seed=0, n_timesteps=64, sweep={"learning_rate": values}, logging_config=None
        )

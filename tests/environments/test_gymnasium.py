"""Gymnasium environments, stepped in Python (ajax.environments.gymnasium).

Contract (the owner's request of 2026-10-29, the approved plan, Gymnasium's
``Env`` API and GymnasiumEnv's docstrings):

- ``"gymnasium:<id>"`` builds the Gymnasium environment ``<id>``; an id
  without the prefix never does (no fallback) and raises no warning.
- Through Ajax's reset and step, each copy behaves as
  ``gymnasium.make(id)`` reset with ``seed=jax.random.bits(key, uint32)`` of
  its reset key: the same observations, rewards, terminated and truncated
  flags; at an episode end the final observation is in
  ``info["final_observation"]`` and the observation returned is the next
  episode's first (Gymnasium's own reset, unseeded).
- Evaluation's environment (``evaluate.setup_environment``) steps copies of its
  own: the training copies' episodes go on where they were.
- Building one warns (``PythonEnvironmentWarning``) and names the closest
  JAX tasks of the comparison table, which are registered in their backends.
- Refused, each with an inherent reason: gradients through the env (APG),
  action repeat, spaces Ajax's networks cannot take, an env without a time
  limit.
- A run cut, saved and resumed (in the same process, or through a checkpoint
  into a new agent whose copies were never stepped) computes the uncut run
  exactly: the same evaluations and the same final state. The owner's request
  of 2026-12-14: save what a resumed step reads, the simulator's state
  (MuJoCo's integration state), each copy's generator and its wrappers'
  counters (TimeLimit's elapsed steps); and (2026-12-15, a reviewer of the
  metaworld-mjx comparison) the MuJoCo model's numbers a reset changed, as
  Meta-World's resets move bodies and sites in the model.
- Agents train on it end to end, the seeds one after another, each seed the
  run it would be alone (slow tier).
"""

import warnings
from typing import Any

import brax.envs
import gymnasium
import gymnax
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gymnasium.envs.mujoco.mujoco_env import MujocoEnv
from gymnasium_mjx import TASKS as MUJOCO_TASKS
from mujoco_playground import registry as playground_registry

from ajax import APG, PPO, SAC
from ajax.checkpoint import load_checkpoint, save_checkpoint
from ajax.environments.create import build_env_from_id
from ajax.environments.gymnasium import (
    COUNTERPARTS,
    GymnasiumEnv,
    PythonEnvironmentWarning,
    restore_copies,
    with_copies_saved,
)
from ajax.environments.interaction import reset, step
from ajax.evaluate import setup_environment
from ajax.logging.wandb_logging import LoggingConfig

# CartPole pushed one way terminates within a dozen steps; alternating
# actions keeps it up past a 12-step limit, which then truncates.
LIMIT = 12
ACTIONS = {
    "always right": [1] * 40,
    "alternating": [0, 1] * 20,
    "always left": [0] * 40,
}


class _Toy(gymnasium.Env):
    """A one-step task whose spaces the tests choose."""

    def __init__(self, observation_space=None, action_space=None):
        self.observation_space = observation_space or gymnasium.spaces.Box(-1, 1, (2,))
        self.action_space = action_space or gymnasium.spaces.Discrete(2)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return self.observation_space.sample(), {}

    def step(self, action):
        return self.observation_space.sample(), 0.0, True, False, {}


def _make_toy(**spaces) -> gymnasium.Env:
    return _Toy(**spaces)


gymnasium.register("AjaxTest/Toy-v0", entry_point=_make_toy, max_episode_steps=5)
gymnasium.register("AjaxTest/NoTimeLimit-v0", entry_point=_make_toy)


def _gymnasium_rollout(seed: int, actions: list) -> dict:
    """The reference: Gymnasium's own CartPole under the same actions."""
    env = gymnasium.make("CartPole-v1", max_episode_steps=LIMIT)
    obs, _ = env.reset(seed=seed)
    out: dict[str, list] = {
        "obs": [],
        "reward": [],
        "terminated": [],
        "truncated": [],
        "final": [],
    }
    for action in actions:
        final, reward, terminated, truncated, _ = env.step(action)
        obs = env.reset()[0] if terminated or truncated else final
        for key, value in zip(
            out, (obs, reward, terminated, truncated, final), strict=True
        ):
            out[key].append(value)
    return {key: np.asarray(value) for key, value in out.items()}


def _ajax_rollout(env, keys, steps: int, first: int = 0, state=None) -> tuple:
    """Ajax's reset (unless given a state) then ``steps`` steps of ACTIONS
    from ``first``, through the functions every agent collects with."""
    params = env.default_params
    if state is None:
        _, state = reset(keys, env, "gymnax", params)
    actions = jnp.asarray(list(ACTIONS.values()), jnp.float32)
    out: dict[str, list] = {
        "obs": [],
        "reward": [],
        "terminated": [],
        "truncated": [],
        "final": [],
    }
    for t in range(first, first + steps):
        obs, state, reward, terminated, truncated, info = step(
            keys, state, actions[:, t], env, "gymnax", params
        )
        values = (obs, reward, terminated, truncated, info["final_observation"])
        for key, value in zip(out, values, strict=True):
            out[key].append(np.asarray(value))
    return state, {key: np.stack(value, axis=1) for key, value in out.items()}


def _seeds(keys) -> list:
    return [int(jax.random.bits(key, dtype=jnp.uint32)) for key in keys]


def _assert_copies_follow_gymnasium(ajax_out: dict, keys, first: int = 0) -> None:
    for i, (seed, actions) in enumerate(
        zip(_seeds(keys), ACTIONS.values(), strict=True)
    ):
        expected = _gymnasium_rollout(seed, actions)
        steps = ajax_out["obs"].shape[1]
        for key, value in ajax_out.items():
            # Gymnasium's CartPole computes in float64 and returns float32
            # observations; Ajax keeps float32 throughout, so they are equal.
            np.testing.assert_array_equal(
                value[i],
                expected[key][first : first + steps],
                err_msg=f"copy {i}: {key}",
            )


def test_copies_reproduce_gymnasium_transitions_across_episode_ends():
    env = GymnasiumEnv("CartPole-v1", max_episode_steps=LIMIT)
    keys = jax.random.split(jax.random.PRNGKey(0), len(ACTIONS))

    _, out = _ajax_rollout(env, keys, steps=30)

    # The rollout crosses both kinds of episode end.
    assert out["terminated"].any() and out["truncated"].any()
    _assert_copies_follow_gymnasium(out, keys)


def test_evaluation_steps_copies_of_its_own():
    env = GymnasiumEnv("CartPole-v1", max_episode_steps=LIMIT)
    keys = jax.random.split(jax.random.PRNGKey(1), len(ACTIONS))
    state, before = _ajax_rollout(env, keys, steps=4)

    eval_env, mode, _ = setup_environment(env, env.default_params, 3, None)
    eval_keys = jax.random.split(jax.random.PRNGKey(2), 3)
    _ajax_rollout(eval_env, eval_keys, steps=6)
    _, after = _ajax_rollout(env, keys, steps=20, first=4, state=state)

    assert mode == "gymnax"
    _assert_copies_follow_gymnasium(before, keys)
    _assert_copies_follow_gymnasium(after, keys, first=4)


def test_the_prefix_is_the_only_way_in():
    with pytest.warns(PythonEnvironmentWarning):
        env, params = build_env_from_id("gymnasium:CartPole-v1")
    assert isinstance(env, GymnasiumEnv)
    assert params.max_steps_in_episode == 500  # CartPole-v1's registered limit

    with warnings.catch_warnings():
        warnings.simplefilter("error", PythonEnvironmentWarning)
        env, _ = build_env_from_id("CartPole-v1")
    assert not isinstance(env, GymnasiumEnv)


def test_the_warning_names_the_closest_jax_tasks():
    with pytest.warns(PythonEnvironmentWarning) as caught:
        GymnasiumEnv("Hopper-v5")
    message = str(caught[0].message)
    for env_id in ('"hopper"', '"HopperHop"', '"HopperStand"'):
        assert env_id in message
    assert "Hopper-v5" in message


def test_an_env_without_a_counterpart_gets_no_suggestion():
    with pytest.warns(PythonEnvironmentWarning) as caught:
        GymnasiumEnv("AjaxTest/Toy-v0")
    message = str(caught[0].message)
    for backend in ("gymnax", "Brax", "Playground"):
        assert backend not in message


@pytest.mark.parametrize(
    "name,backend,env_id",
    [
        (name, counterpart.backend, env_id)
        for name, (_, counterparts) in COUNTERPARTS.items()
        for counterpart in counterparts
        for env_id in counterpart.env_ids
    ],
)
def test_every_suggested_task_is_registered(name, backend, env_id):
    registered = {
        "gymnax": gymnax.registered_envs,
        # brax lists its environments only in this private registry.
        "Brax": brax.envs._envs,
        "MuJoCo Playground": playground_registry.ALL_ENVS,
        "Ajax": [f"mujoco:{task_id}" for task_id in MUJOCO_TASKS],
    }
    assert env_id in registered[backend], f"{name}: {backend} {env_id}"


@pytest.mark.parametrize("compared_with", [entry[0] for entry in COUNTERPARTS.values()])
def test_every_compared_task_is_registered_in_gymnasium(compared_with):
    assert compared_with in gymnasium.registry


def test_gradients_through_the_env_are_refused():
    with (
        pytest.warns(PythonEnvironmentWarning),
        pytest.raises(ValueError, match="transition gradients"),
    ):
        APG("gymnasium:Pendulum-v1")


# SAC, two seeds of two copies, episodes truncated at 40 steps so that
# TimeLimit's counter matters. Hopper terminates, so its copies reset from
# their generators; Ant's reward reads its torso position before the step,
# which MuJoCo derived from the state before the last one. The cut, at 336 env steps (168 a copy),
# falls after learning_starts (128), between evaluations (every 128) and, on a
# 40-step limit, inside an episode of every copy that has not terminated.
SAC_KW: dict[str, Any] = {
    "n_envs": 2,
    "actor_architecture": ("32", "relu"),
    "critic_architecture": ("32", "relu"),
    "buffer_size": 1000,
    "batch_size": 32,
    "learning_starts": 128,
}
TOTAL, CUT = 512, 336


def _sac(task: str) -> SAC:
    with pytest.warns(PythonEnvironmentWarning):
        return SAC(GymnasiumEnv(task, max_episode_steps=40), **SAC_KW)


def _leg(agent: SAC, n_timesteps: int, **kwargs) -> tuple:
    logging = LoggingConfig(log_frequency=128, backends=())
    return agent.train(
        seed=[0, 1],
        n_timesteps=n_timesteps,
        total_timesteps=TOTAL,
        logging_config=logging,
        num_episode_test=2,
        **kwargs,
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    "task,through_checkpoint",
    [("Hopper-v5", False), ("Hopper-v5", True), ("Ant-v5", True)],
)
def test_a_cut_run_resumes_as_the_uncut_run(tmp_path, task, through_checkpoint):
    agent = _sac(task)
    cut_state, first_out = _leg(agent, CUT)
    path = str(tmp_path / "cut.pkl")
    save_checkpoint(cut_state, path)
    # The uncut run steps the agent's copies on past where the cut left them.
    uncut_state, uncut_out = _leg(agent, TOTAL)
    if through_checkpoint:
        agent = _sac(task)  # copies never stepped, as in a new process
        cut_state = load_checkpoint(agent, path, total_timesteps=TOTAL)
    resumed_state, second_out = _leg(agent, TOTAL - CUT, initial_state=cut_state)

    np.testing.assert_array_equal(
        np.concatenate([first_out.timesteps, second_out.timesteps]),
        uncut_out.timesteps,
    )
    np.testing.assert_array_equal(
        np.concatenate([first_out.returns, second_out.returns], axis=1),
        uncut_out.returns,
    )
    leaves = zip(
        jax.tree.leaves(resumed_state), jax.tree.leaves(uncut_state), strict=True
    )
    for resumed, uncut in leaves:
        np.testing.assert_array_equal(np.asarray(resumed), np.asarray(uncut))


_MOVING_GOAL = """
<mujoco>
  <option timestep="0.01" gravity="0 0 0"/>
  <worldbody>
    <body name="goal"><geom size="0.05" contype="0" conaffinity="0"/></body>
    <body name="ball">
      <joint name="x" type="slide" axis="1 0 0"/>
      <joint name="y" type="slide" axis="0 1 0"/>
      <geom size="0.05" mass="1"/>
    </body>
  </worldbody>
  <actuator>
    <motor joint="x" ctrlrange="-1 1"/>
    <motor joint="y" ctrlrange="-1 1"/>
  </actuator>
</mujoco>
"""


class _MovingGoal(MujocoEnv):
    """A ball pushed toward a goal that each reset moves in the model, not in
    the simulator's state, as Meta-World's tasks move theirs (drawer-open:
    ``self.model.body("drawer").pos = self.obj_init_pos``)."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}  # 1 / (0.01 * 2)

    def __init__(self, model_path: str):
        space = gymnasium.spaces.Box(-np.inf, np.inf, (6,), np.float64)
        super().__init__(model_path, frame_skip=2, observation_space=space)

    def _observation(self) -> np.ndarray:
        goal = self.data.body("goal").xpos[:2]
        return np.concatenate([self.data.qpos, self.data.qvel, goal])

    def reset_model(self) -> np.ndarray:
        self.model.body("goal").pos[:2] = self.np_random.uniform(-1, 1, 2)
        self.set_state(self.init_qpos, self.init_qvel)  # its mj_forward moves xpos
        return self._observation()

    def step(self, action):
        self.do_simulation(action, self.frame_skip)
        gap = self.data.body("ball").xpos - self.data.body("goal").xpos
        return self._observation(), -float(np.linalg.norm(gap)), False, False, {}


def _make_moving_goal(**kwargs: Any) -> gymnasium.Env:
    return _MovingGoal(**kwargs)


gymnasium.register(
    "AjaxTest/MovingGoal-v0", entry_point=_make_moving_goal, max_episode_steps=8
)


def _rewards_and_observations(env, keys, state, actions) -> tuple:
    rewards, observations = [], []
    for action in actions:
        obs, state, reward, *_ = step(
            keys, state, action, env, "gymnax", env.default_params
        )
        rewards.append(np.asarray(reward))
        observations.append(np.asarray(obs))
    return state, np.stack(rewards), np.stack(observations)


def test_a_copy_resumed_in_a_new_process_keeps_the_model_its_resets_moved(tmp_path):
    """Caught: a copy saved its simulator's state but not its model, so one
    restored into a fresh pool kept the goal its own reset drew (Meta-World's
    drawer-open resumed with its drawer 4.6 cm off, its rewards up to 0.28 off
    a step)."""
    path = tmp_path / "moving_goal.xml"
    path.write_text(_MOVING_GOAL)
    env = GymnasiumEnv("AjaxTest/MovingGoal-v0", model_path=str(path))
    keys = jax.random.split(jax.random.PRNGKey(3), 2)
    actions = jax.random.uniform(jax.random.PRNGKey(4), (24, 2, 2), minval=-1)
    _, state = reset(keys, env, "gymnax", env.default_params)
    # The cut falls in the second episodes, whose goals the unseeded resets drew.
    state, _, _ = _rewards_and_observations(env, keys, state, actions[:12])
    state = with_copies_saved(env, state)
    _, *uncut = _rewards_and_observations(env, keys, state, actions[12:])

    # Copies never stepped, as in a new process.
    fresh = GymnasiumEnv("AjaxTest/MovingGoal-v0", model_path=str(path))
    restore_copies(fresh, state)
    _, *resumed = _rewards_and_observations(fresh, keys, state, actions[12:])

    for name, got, want in zip(("reward", "obs"), resumed, uncut, strict=True):
        np.testing.assert_array_equal(got, want, err_msg=name)


def test_action_repeat_is_refused():
    with pytest.raises(NotImplementedError, match="action_repeat"):
        build_env_from_id("gymnasium:Pendulum-v1", action_repeat=2)


@pytest.mark.parametrize(
    "kwargs,match",
    [
        (
            {
                "observation_space": gymnasium.spaces.Dict(
                    {"x": gymnasium.spaces.Box(0, 1)}
                )
            },
            "observations",
        ),
        ({"action_space": gymnasium.spaces.MultiDiscrete([2, 3])}, "actions"),
        ({"action_space": gymnasium.spaces.Box(-1, 1, (2, 2))}, "actions"),
    ],
)
def test_spaces_the_networks_cannot_take_are_refused(kwargs, match):
    with pytest.raises(ValueError, match=match):
        GymnasiumEnv("AjaxTest/Toy-v0", **kwargs)


def test_an_env_without_a_time_limit_is_refused():
    with pytest.raises(ValueError, match="time limit"):
        GymnasiumEnv("AjaxTest/NoTimeLimit-v0")


def _train(agent_class, env_id: str, seeds: list, **kwargs) -> tuple:
    with pytest.warns(PythonEnvironmentWarning):
        agent = agent_class(env_id, n_envs=2, **kwargs)
    logging = LoggingConfig(log_frequency=256, backends=())
    return agent.train(
        seed=seeds, n_timesteps=512, logging_config=logging, num_episode_test=2
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    "agent_class,env_id,kwargs",
    [
        # 2 x 64-step rollouts, so that 512 steps reach the evaluations.
        (PPO, "gymnasium:CartPole-v1", {"n_steps": 64, "batch_size": 64}),
        (SAC, "gymnasium:Pendulum-v1", {"learning_starts": 128}),
    ],
)
def test_agents_train_seed_by_seed_as_alone(agent_class, env_id, kwargs):
    both, both_out = _train(agent_class, env_id, [0, 1], **kwargs)
    alone = [_train(agent_class, env_id, [seed], **kwargs)[0] for seed in (0, 1)]

    assert np.isfinite(np.asarray(both_out["Eval/episodic mean reward"])).all()
    # The states' arrays: their static parts hold each agent's own optimiser
    # functions.
    for i, single in enumerate(alone):
        leaves = zip(jax.tree.leaves(both), jax.tree.leaves(single), strict=True)
        for leaf_of_both, leaf_alone in leaves:
            np.testing.assert_array_equal(leaf_of_both[i], leaf_alone[0])


@pytest.mark.slow
def test_sac_trains_on_a_mujoco_task():
    _, out = _train(SAC, "gymnasium:HalfCheetah-v5", [0], learning_starts=128)
    assert np.isfinite(np.asarray(out["Eval/episodic mean reward"])).all()

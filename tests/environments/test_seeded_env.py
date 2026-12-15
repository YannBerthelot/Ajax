"""An env whose task varies with the run's seed, trained under the seed vmap.

Contract (ajax.environments.create.with_seed, ActorCritic.train):

- a task env defining ``for_seed(seed)`` trains and evaluates each member on
  ``task.for_seed(s)``, ``s`` the seed it trains with: the integer given to
  train, not the member's index, so the seeds of one call, of a sweep's
  configurations or of a call's groups (runs_at_once) each see their own;
- a resumed run binds each seed's env again;
- a brax / playground stack's evaluation, which builds the env again, gets
  the member's seed too, and the env given to the agent is left as it was;
- what would run a seed on another's env (an evaluation device scoring every
  seed in one thread) is refused before training.

The task here pays its seed at every step and shows it as its observation,
so an evaluation's return and the collector's last observation read back
the seed the member's env was given.
"""

import copy

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import struct
from gymnax.environments import environment, spaces

from ajax import PPO
from ajax.environments.create import prepare_env, takes_seed, with_seed
from ajax.environments.utils import get_raw_env
from ajax.evaluate import setup_environment
from ajax.logging.wandb_logging import LoggingConfig

LIMIT = 4
UNSEEDED = -1.0


@struct.dataclass
class State(environment.EnvState):
    pass


@struct.dataclass
class Params(environment.EnvParams):
    max_steps_in_episode: int = LIMIT


class PaysItsSeed(environment.Environment):
    """Observation [seed], reward seed at each of LIMIT steps; UNSEEDED until
    for_seed gives it a seed."""

    def __init__(self):
        self.seed = jnp.asarray(UNSEEDED)

    def for_seed(self, seed):
        seeded = copy.copy(self)
        seeded.seed = jnp.asarray(seed, jnp.float32)
        return seeded

    @property
    def default_params(self) -> Params:
        return Params()

    def reset_env(self, key, params):
        state = State(time=0)
        return self.get_obs(state), state

    def step_env(self, key, state, action, params):
        state = State(time=state.time + 1)
        return self.get_obs(state), state, self.seed, jnp.asarray(False), {}

    def get_obs(self, state, params=None, key=None):
        return jnp.reshape(self.seed, (1,)).astype(jnp.float32)

    def observation_space(self, params=None) -> spaces.Box:
        return spaces.Box(-10.0, 10.0, (1,), jnp.float32)

    def action_space(self, params=None):
        return spaces.Discrete(2)


def tiny_ppo(env=None) -> PPO:
    return PPO(
        PaysItsSeed() if env is None else env,
        n_envs=2,
        n_steps=8,
        batch_size=8,
        n_epochs=1,
        normalize_observations=False,
        normalize_rewards=False,
        actor_architecture=("8", "tanh"),
        critic_architecture=("8", "tanh"),
    )


def seen_seeds(state, out):
    """Each member's last evaluation return per step, and the seed its
    training env last showed (each env's observation)."""
    observed = np.asarray(state.collector_state.last_obs)[..., 0]
    return np.asarray(out.returns)[:, -1] / LIMIT, observed.reshape(len(observed), -1)


EVALUATIONS = LoggingConfig(log_frequency=16, backends=())


def test_each_member_of_a_sweep_trains_and_evaluates_on_its_own_seeds_env():
    """Members [(a, 3), (a, 7), (b, 3), (b, 7)]: an env bound to the member's
    index would show 0, 1, 2, 3; one shared by the members, a single value;
    an env left unbound, -1. Two configurations on one seed share its env."""
    sweep = {"actor_learning_rate": [1e-3, 3e-4]}

    state, out = tiny_ppo().train(
        seed=[3, 7], n_timesteps=32, logging_config=EVALUATIONS, sweep=sweep
    )

    evaluated, trained = seen_seeds(state, out)
    np.testing.assert_array_equal(evaluated, [3, 7, 3, 7])
    np.testing.assert_array_equal(trained, [[3, 3], [7, 7], [3, 3], [7, 7]])


def test_seeds_trained_in_groups_each_keep_their_own_env():
    """runs_at_once=1 trains [3] then [7]: a group binding its envs to the
    group's position, or to the call's first seed, shows 3 twice."""
    state, out = tiny_ppo().train(
        seed=[3, 7], n_timesteps=32, logging_config=EVALUATIONS, runs_at_once=1
    )

    evaluated, trained = seen_seeds(state, out)
    np.testing.assert_array_equal(evaluated, [3, 7])
    np.testing.assert_array_equal(trained, [[3, 3], [7, 7]])


def test_a_resumed_run_keeps_each_seeds_env():
    """The resume binds its members again: an env left unbound shows -1, one
    bound to the member's index 0 and 1."""
    agent = tiny_ppo()
    first = agent.train(seed=[3, 7], n_timesteps=16, logging_config=EVALUATIONS)

    state, out = agent.train(
        seed=[3, 7], n_timesteps=16, logging_config=EVALUATIONS, initial_state=first
    )

    evaluated, trained = seen_seeds(state, out)
    np.testing.assert_array_equal(evaluated, [3, 7])
    np.testing.assert_array_equal(trained, [[3, 3], [7, 7]])


def test_an_evaluation_device_is_refused_for_an_env_varying_with_the_seed():
    """Its thread scores every seed on the env as given: it would evaluate
    each seed on the unseeded task."""
    config = LoggingConfig(
        log_frequency=16, backends=(), evaluation_device=jax.devices("cpu")[0]
    )

    with pytest.raises(ValueError, match="evaluation_device"):
        tiny_ppo().train(seed=[3, 7], n_timesteps=32, logging_config=config)


def test_a_playground_evaluation_rebuilt_from_the_stack_keeps_the_seed():
    """The evaluation wraps the task object again from the stack's build
    record: a record without the seed evaluates on the unseeded task."""
    gymnasium_mjx = pytest.importorskip("gymnasium_mjx")
    playground = pytest.importorskip("gymnasium_mjx.playground")

    class SeededReacher(playground.PlaygroundTask):
        seed = None

        def for_seed(self, seed):
            seeded = copy.copy(self)
            seeded.seed = seed
            return seeded

    raw = SeededReacher(gymnasium_mjx.make("Reacher-v5"))
    env, env_params, *_ = prepare_env(raw, n_envs=2)

    seeded = with_seed(env, 4)
    evaluation_env, _, _ = setup_environment(
        seeded, env_params, num_episodes=3, norm_info=None
    )

    assert takes_seed(env)
    assert get_raw_env(seeded).seed == 4
    assert get_raw_env(evaluation_env).seed == 4
    assert get_raw_env(env).seed is None  # the agent's env is left as given

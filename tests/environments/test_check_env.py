"""ajax.environments.check_env on a toy environment and one broken copy per check.

Contract (the function's docstring and the Writing one section of
docs/guide/environments.md): a gymnax-style environment that Ajax can train
on passes silently; otherwise one EnvCheckError lists each problem, and an
issue Ajax works around (here an observation dtype other than the space's)
is a warning.
"""

import warnings

import jax
import jax.numpy as jnp
import pytest
from flax import struct
from gymnax.environments import environment, spaces

from ajax.environments import EnvCheckError, check_env


@struct.dataclass
class State(environment.EnvState):
    x: jax.Array


@struct.dataclass
class Params(environment.EnvParams):
    max_steps_in_episode: int = 5


class Line(environment.Environment):
    """A point moved by its action; episodes end only at the time limit."""

    @property
    def default_params(self):
        return Params()

    def reset_env(self, key, params):
        state = State(time=0, x=jax.random.uniform(key))
        return self.get_obs(state), state

    def step_env(self, key, state, action, params):
        state = state.replace(x=state.x + action[0], time=state.time + 1)
        return self.get_obs(state), state, -jnp.abs(state.x), jnp.bool_(False), {}

    def get_obs(self, state, params=None, key=None):
        return jnp.stack([state.x, state.x])

    def observation_space(self, params):
        return spaces.Box(-jnp.inf, jnp.inf, (2,))

    def action_space(self, params):
        return spaces.Box(-1.0, 1.0, (1,))


class NoActionSpace(Line):
    action_space = None  # type: ignore[assignment]  # the missing interface under test


class PythonIf(Line):
    def step_env(self, key, state, action, params):
        if state.x > 0:  # a Python if on a traced value
            return super().step_env(key, state, action, params)
        return super().step_env(key, state, -action, params)


class WrongObservationShape(Line):
    def observation_space(self, params):
        return spaces.Box(-jnp.inf, jnp.inf, (3,))


class FiveValues(Line):
    def step(self, key, state, action, params=None):
        return self.step_env(key, state, action, params)


class RewardPerEnv(Line):
    def step_env(self, key, state, action, params):
        obs, state, reward, terminated, info = super().step_env(
            key, state, action, params
        )
        return obs, state, reward[None], terminated, info


class TimeTurnsFloat(Line):
    def step_env(self, key, state, action, params):
        obs, state, reward, terminated, info = super().step_env(
            key, state, action, params
        )
        return obs, state.replace(time=state.time * 1.0), reward, terminated, info


class NoFinalObservation(Line):
    def step(self, key, state, action, params=None):
        *out, info = super().step(key, state, action, params)
        return (*out, {})


class NoVmap(Line):
    def get_obs(self, state, params=None, key=None):
        shape = jax.ShapeDtypeStruct(jnp.shape(state.x), jnp.float32)
        x = jax.pure_callback(lambda value: value, shape, state.x)
        return jnp.stack([x, x])


class NoTimeLimit(Line):
    def is_truncated(self, state, params):
        return jnp.bool_(False)


class MatrixActions(Line):
    def action_space(self, params):
        return spaces.Box(-1.0, 1.0, (1, 1))


class PythonIfInReset(Line):
    def reset_env(self, key, params):
        obs, state = super().reset_env(key, params)
        if state.x > 0.5:  # a Python if on a traced value
            state = state.replace(x=-state.x)
        return obs, state


class NanObservations(Line):
    def get_obs(self, state, params=None, key=None):
        return jnp.full(2, jnp.nan)


class OwnStepChangesLayout(Line):
    def step(self, key, state, action, params=None):
        *out, info = super().step(key, state, action, params)
        obs, state, reward, terminated, truncated = out
        state = state.replace(x=state.x[None])
        return obs, state, reward, terminated, truncated, info


class NoAutoReset(Line):
    def step(self, key, state, action, params=None):
        obs, state, reward, terminated, info = self.step_env(key, state, action, params)
        info = {"final_observation": obs}
        return obs, state, reward, terminated, self.is_truncated(state, params), info


def test_a_trainable_environment_passes_without_warnings():
    """Catches a check that misreads a correct gymnax environment."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_env(Line())


@pytest.mark.parametrize(
    ("env", "message"),
    [
        (NoActionSpace(), "lacks action_space"),
        (MatrixActions(), "action space has shape (1, 1)"),
        (PythonIfInReset(), "reset failed under jax.jit"),
        (NanObservations(), "NaN or infinite"),
        (OwnStepChangesLayout(), "structure, shapes or dtypes differ"),
        (PythonIf(), "failed under jax.jit"),
        (WrongObservationShape(), "observation of shape (2,)"),
        (FiveValues(), "returns 5 values"),
        (RewardPerEnv(), "reward has shape (1,)"),
        (TimeTurnsFloat(), "structure, shapes or dtypes differ"),
        (NoFinalObservation(), "lacks final_observation"),
        (NoVmap(), "failed under jax.vmap"),
        (NoTimeLimit(), "No episode ended within max_steps_in_episode = 5"),
        (NoAutoReset(), "must start a new episode"),
    ],
    ids=lambda case: type(case).__name__ if isinstance(case, Line) else "",
)
def test_each_broken_environment_is_refused_with_what_to_change(env, message):
    """Each case is the realistic bug its environment's name says, which
    otherwise fails (or trains wrongly) deep inside the compiled training."""
    with pytest.raises(EnvCheckError) as raised:
        check_env(env)
    assert message in str(raised.value)


def test_an_observation_dtype_other_than_the_space_s_is_a_warning():
    """Catches refusing what Ajax casts itself, or saying nothing about it."""

    class IntegerObservations(Line):
        def get_obs(self, state, params=None, key=None):
            return jnp.zeros(2, jnp.int32)

    with pytest.warns(UserWarning, match="casts them to float32"):
        check_env(IntegerObservations())

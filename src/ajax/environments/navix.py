"""Navix's MiniGrid tasks as gymnax environments: MiniGrid's grid worlds
reimplemented in JAX (Pignatelli et al., 2024, https://github.com/epignatelli/navix).
Ajax builds one from a "navix:ID" id; the package comes with the navix
extra."""

import difflib
import math
from typing import Any, Optional

import jax
import jax.numpy as jnp
from flax import struct
from gymnax.environments import environment, spaces


def _navix() -> Any:
    """The navix package; an ImportError naming the extra when it is
    missing."""
    try:
        import navix
    except ImportError as error:
        raise ImportError(
            'The "navix:" tasks come from the navix package. Install it with:'
            ' pip install "ajax-rl[navix]"'
        ) from error
    return navix


@struct.dataclass
class NavixState(environment.EnvState):
    """Navix's timestep, whose t is the step count gymnax's time limit
    reads."""

    timestep: Any


class NavixTask(environment.Environment):
    """One of Navix's tasks, task as Navix names it ("Navix-Empty-5x5-v0",
    "Navix-DoorKey-8x8-v0"), observed through Navix's symbolic
    observation: MiniGrid's whole grid as (object, colour, state) numbers,
    height x width x 3 flattened into one vector of floats.

    The actions are MiniGrid's 7. An episode is terminated when the task
    ends (the goal reached, lava touched) and truncated after
    episode_length steps (None: the task's own limit, 4 x height x width
    steps for most)."""

    def __init__(self, task: str, episode_length: Optional[int] = None):
        navix = _navix()
        known = sorted(navix.registry())
        if task not in known:
            close = difflib.get_close_matches(task, known, n=3)
            raise ValueError(
                f"No Navix task {task!r}."
                + (f" Did you mean {', '.join(map(repr, close))}?" if close else "")
                + f" The tasks are listed by navix.registry(), as in"
                f" 'navix:{known[0]}'."
            )
        settings = {"observation_fn": navix.observations.symbolic}
        if episode_length is not None:
            settings["max_steps"] = episode_length
        self._task = navix.make(task, **settings)
        self.task = task

    @property
    def default_params(self) -> environment.EnvParams:
        return environment.EnvParams(max_steps_in_episode=self._task.max_steps)

    # The params are gymnax's signature: a task's settings are fixed when it
    # is built, and gymnax's is_truncated reads the time limit from them.
    def reset_env(
        self,
        key: jax.Array,
        params: environment.EnvParams,  # noqa: ARG002
    ) -> tuple[jax.Array, NavixState]:
        timestep = self._task.reset(key)
        return _flat(timestep.observation), NavixState(
            time=timestep.t, timestep=timestep
        )

    def step_env(
        self,
        key: jax.Array,
        state: NavixState,
        action: jax.Array,
        params: environment.EnvParams,  # noqa: ARG002
    ) -> tuple[jax.Array, NavixState, jax.Array, jax.Array, dict]:
        # Navix's own auto-reset never runs: gymnax resets an ended episode
        # before stepping it again. Its truncation is left to gymnax too
        # (Environment.is_truncated), so only a termination ends the task.
        del key  # the task draws from the key its reset stored
        timestep = self._task.step(state.timestep, action)
        state = NavixState(time=timestep.t, timestep=timestep)
        terminated = timestep.is_termination()
        reward = jnp.asarray(timestep.reward, jnp.float32)
        return _flat(timestep.observation), state, reward, terminated, {}

    def get_obs(
        self,
        state: NavixState,
        params: Optional[environment.EnvParams] = None,  # noqa: ARG002
        key: Optional[jax.Array] = None,  # noqa: ARG002
    ) -> jax.Array:
        return _flat(state.timestep.observation)

    @property
    def name(self) -> str:
        return f"navix:{self.task}"

    @property
    def num_actions(self) -> int:
        return len(self._task.action_set)

    def action_space(
        self,
        params: Optional[environment.EnvParams] = None,  # noqa: ARG002
    ) -> spaces.Discrete:
        return spaces.Discrete(self.num_actions)

    def observation_space(
        self,
        params: environment.EnvParams,  # noqa: ARG002
    ) -> spaces.Box:
        grid = self._task.observation_space
        return spaces.Box(
            0.0, float(grid.maximum), (math.prod(grid.shape),), jnp.float32
        )


def _flat(observation: jax.Array) -> jax.Array:
    """Navix's symbolic grid, uint8, as one vector of floats."""
    return observation.reshape(-1).astype(jnp.float32)

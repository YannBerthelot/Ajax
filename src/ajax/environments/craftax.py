"""Craftax's symbolic tasks as gymnax environments: Crafter's open world
rebuilt in JAX (Matthews et al., ICML 2024, https://github.com/MichaelTMatthews/Craftax).
Ajax builds one from a "craftax:ID" id; the package comes with the craftax
extra."""

from typing import Any, Optional

import jax
import jax.numpy as jnp
from flax import struct
from gymnax.environments import environment, spaces

#: The tasks with a flat observation, which every vector agent reads. The
#: pixel tasks are images of the same worlds.
SYMBOLIC_TASKS = ("Craftax-Symbolic-v1", "Craftax-Classic-Symbolic-v1")


def _craftax_env(task: str) -> Any:
    """Craftax's environment for task, without its own auto-reset (gymnax
    resets); an ImportError naming the extra when craftax is missing."""
    try:
        from craftax.craftax_env import make_craftax_env_from_name
    except ImportError as error:
        raise ImportError(
            'The "craftax:" tasks come from the craftax package. Install it with:'
            ' pip install "ajax-rl[craftax]"'
        ) from error
    return make_craftax_env_from_name(task, auto_reset=False)


@struct.dataclass
class CraftaxState(environment.EnvState):
    """Craftax's world, and the step count gymnax's time limit reads."""

    world: Any


class CraftaxTask(environment.Environment):
    """One of Craftax's symbolic tasks with Craftax's settings: task is
    "Craftax-Symbolic-v1" (Craftax, 43 actions, an observation of 8,268
    floats in [0, 1]) or "Craftax-Classic-Symbolic-v1" (Crafter's rules, 17
    actions, 1,345 floats).

    An episode is terminated when the player dies (or, in Craftax, beats
    the final boss, or in Classic walks into lava) and truncated after
    episode_length steps (None: Craftax's own limit, 100,000 steps for
    Craftax and 10,000 for Classic). Every reset generates a new world from
    its key."""

    def __init__(self, task: str, episode_length: Optional[int] = None):
        if task not in SYMBOLIC_TASKS:
            raise ValueError(
                f"No symbolic Craftax task {task!r}. The tasks are"
                f" {', '.join(SYMBOLIC_TASKS)}, as in 'craftax:{SYMBOLIC_TASKS[0]}'."
            )
        self._craftax = _craftax_env(task)
        own_params = self._craftax.default_params
        self.episode_length = episode_length or own_params.max_timesteps
        # Craftax counts its time limit as game over; gymnax truncates at
        # max_steps_in_episode instead, so the limit is lifted from Craftax's
        # own params and a time limit is not taken for the player's death.
        self._world_params = own_params.replace(max_timesteps=jnp.iinfo(jnp.int32).max)
        self.task = task

    @property
    def default_params(self) -> environment.EnvParams:
        return environment.EnvParams(max_steps_in_episode=self.episode_length)

    # The params are gymnax's signature: Craftax's settings are fixed when
    # the task is built, and gymnax's is_truncated reads the time limit.
    def reset_env(
        self,
        key: jax.Array,
        params: environment.EnvParams,  # noqa: ARG002
    ) -> tuple[jax.Array, CraftaxState]:
        obs, world = self._craftax.reset_env(key, self._world_params)
        return obs, CraftaxState(time=world.timestep, world=world)

    def step_env(
        self,
        key: jax.Array,
        state: CraftaxState,
        action: jax.Array,
        params: environment.EnvParams,  # noqa: ARG002
    ) -> tuple[jax.Array, CraftaxState, jax.Array, jax.Array, dict]:
        obs, world, reward, done, info = self._craftax.step_env(
            key, state.world, action, self._world_params
        )
        state = CraftaxState(time=world.timestep, world=world)
        return obs, state, jnp.asarray(reward, jnp.float32), done, info

    def get_obs(
        self,
        state: CraftaxState,
        params: Optional[environment.EnvParams] = None,  # noqa: ARG002
        key: Optional[jax.Array] = None,  # noqa: ARG002
    ) -> jax.Array:
        return self._craftax.get_obs(state.world)

    @property
    def name(self) -> str:
        return f"craftax:{self.task}"

    @property
    def num_actions(self) -> int:
        return self._craftax.num_actions

    def action_space(
        self,
        params: Optional[environment.EnvParams] = None,  # noqa: ARG002
    ) -> spaces.Discrete:
        return spaces.Discrete(self._craftax.num_actions)

    def observation_space(
        self,
        params: environment.EnvParams,  # noqa: ARG002
    ) -> spaces.Box:
        shape = self._craftax.observation_space(self._world_params).shape
        return spaces.Box(0.0, 1.0, shape, jnp.float32)

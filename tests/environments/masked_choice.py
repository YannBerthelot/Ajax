"""A discrete task whose legal actions change at every step, written into
its observation, as board-game suites (pgx, Jumanji) give a legal-action mask.

Three actions over episodes of LENGTH steps, cut by the time limit. The
observation is (legal_0, legal_1, legal_2, parity): action 0 is legal on even
steps only, action 1 always, action 2 never. Action 0 pays 1, action 1 pays
0 and action 2, illegal, pays ILLEGAL_PAY, the most: an agent that ignores
the mask is drawn to it. The best legal return takes action 0 on every even
step: BEST_LEGAL_RETURN.
"""

import jax.numpy as jnp
from flax import struct
from gymnax.environments import environment, spaces

LENGTH = 4
ILLEGAL_PAY = 100.0
BEST_LEGAL_RETURN = LENGTH // 2  # 1 on each even step, 0 on the odd ones
N_ACTIONS = 3


@struct.dataclass
class Params(environment.EnvParams):
    max_steps_in_episode: int = LENGTH


def observation_at(time) -> jnp.ndarray:
    even = (jnp.asarray(time) % 2 == 0).astype(jnp.float32)
    return jnp.stack([even, jnp.float32(1.0), jnp.float32(0.0), 1.0 - even])


def legal_actions(obs: jnp.ndarray) -> jnp.ndarray:
    """The legal-action mask the observation carries in its first columns."""
    return obs[..., :N_ACTIONS] > 0.5


class MaskedChoice(environment.Environment):
    @property
    def default_params(self) -> Params:
        return Params()

    def reset_env(self, key, params):
        state = environment.EnvState(time=0)
        return observation_at(state.time), state

    def step_env(self, key, state, action, params):
        action = jnp.reshape(action, ())
        reward = jnp.array([1.0, 0.0, ILLEGAL_PAY])[action]
        state = state.replace(time=state.time + 1)
        return observation_at(state.time), state, reward, jnp.array(False), {}

    def get_obs(self, state, params=None, key=None):
        return observation_at(state.time)

    def observation_space(self, params):
        return spaces.Box(0.0, 1.0, (N_ACTIONS + 1,))

    def action_space(self, params=None):
        return spaces.Discrete(N_ACTIONS)


def make() -> tuple[MaskedChoice, Params]:
    env = MaskedChoice()
    return env, env.default_params

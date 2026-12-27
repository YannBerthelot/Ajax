"""octax's arcade games as gymnax environments: CHIP-8 programs emulated in
JAX (Radji et al., 2025, https://github.com/riiswa/octax). Ajax builds one
from an "octax:GAME" id; the package comes with the octax extra."""

import pkgutil
from typing import Any, Optional

import jax
import jax.numpy as jnp
from flax import struct
from gymnax.environments import environment, spaces

from ajax.networks.networks import CNNSpec, ReferenceNetwork, ReferenceNetworks

#: octax's agents' convolutions alone (OctaxGame.reference_networks).
OCTAX_CONVOLUTIONS = CNNSpec(
    (32, 64, 64), ((8, 4), 4, 3), ((4, 2), 2, 1), padding="SAME", dense_architecture=()
)


def _octax_games() -> Any:
    """octax's games module; an ImportError naming the extra when octax, or
    a package it imports, is missing."""
    try:
        import octax.environments
    except ImportError as error:
        raise ImportError(
            'The "octax:" games come from the octax package. Install it with:'
            ' pip install "ajax-rl[octax]"'
        ) from error
    return octax.environments


def _is_unknown_game(error: Exception) -> bool:
    """Whether octax's create_environment failed on the id itself: no game
    module of that name, a game with levels named without one (its module
    then has no rom_file), or a level with no ROM."""
    if isinstance(error, ModuleNotFoundError):
        return (error.name or "").startswith("octax.environments.")
    if isinstance(error, AttributeError):
        return error.name == "rom_file"
    return isinstance(error, FileNotFoundError)


@struct.dataclass
class OctaxState(environment.EnvState):
    """octax's emulator state, and the frames of the last observation, which
    get_obs reads (the emulator keeps only the screen of the last one)."""

    game: Any
    frames: jax.Array


class OctaxGame(environment.Environment):
    """One octax game with octax's own settings: game as octax's
    create_environment reads it ("brix", "pong"; a game with levels
    takes the level's number, "space_flight3").

    A step holds the action's key down for 4 frames (octax's frame skip),
    and the observation is those 4 frames of the 64 x 32 screen as a
    (32, 64, 4) image (height, width, frames) of 0.0s and 1.0s. Its space
    says bool, as MinAtar's does (BinaryObservations), so a replay keeps it
    in a byte. The last action presses no key. The reward is the change in
    the game's score, unclipped. An episode is terminated when the game is
    over and truncated after episode_length steps (None: octax's 4,500,
    five minutes of play). Every episode starts from the same screen; the
    reset's key seeds the CHIP-8's random-number instruction.
    """

    #: The networks octax's agents train with (riiswa/octax @3aa53b5), which
    #: agents take by default. Its PPO and PQN (octax/agents/ppo.py:18-42,
    #: pqn.py:19-41) read the image through three convolutions at flax's
    #: SAME padding, 32 channels of (8, 4) kernels at (4, 2) strides, 64 of
    #: 4 at 2 and 64 of 3 at 1, each followed by a ReLU, then 256 units and
    #: a ReLU (rejax v0.1.2's MLP, src/rejax/networks.py:11-21), every layer
    #: at flax's default initialisation (lecun_normal kernels, zero biases).
    #: PPO gives its actor and its critic 256 units each after the shared
    #: convolutions (ppo.py:36-42); PQN puts a LayerNorm before their ReLU
    #: (pqn.py:37-41). Other agents take those of PPO's networks. The image
    #: is the 64 x 32 screen as 32 rows, a channel for each of a step's 4
    #: frames, whatever the game.
    reference_networks = ReferenceNetworks(
        image_shape=(32, 64, 4),
        default=ReferenceNetwork(
            cnn_spec=OCTAX_CONVOLUTIONS._replace(dense_architecture=("256", "relu"))
        ),
        by_agent=(
            (
                "PPO",
                ReferenceNetwork(
                    cnn_spec=OCTAX_CONVOLUTIONS,
                    head_architecture=("256", "relu"),
                    head_kernel_init="lecun_normal",
                ),
            ),
            (
                "PQN",
                ReferenceNetwork(
                    cnn_spec=OCTAX_CONVOLUTIONS._replace(
                        dense_architecture=("256", "layernorm", "relu")
                    )
                ),
            ),
        ),
    )

    def __init__(self, game: str, episode_length: Optional[int] = None):
        games = _octax_games()
        settings = {}
        if episode_length is not None:
            settings["max_num_steps_per_episodes"] = episode_length
        try:
            self._game, _ = games.create_environment(game, **settings)
        except (ModuleNotFoundError, AttributeError, FileNotFoundError) as error:
            if not _is_unknown_game(error):
                raise
            known = sorted(
                module.name for module in pkgutil.iter_modules(games.__path__)
            )
            raise ValueError(
                f"No octax game {game!r}. The games are {', '.join(known)}; a game"
                " with levels takes the level's number, as in 'octax:space_flight3'."
            ) from None
        self.game = game

    @property
    def default_params(self) -> environment.EnvParams:
        return environment.EnvParams(
            max_steps_in_episode=self._game.max_num_steps_per_episodes
        )

    # The params are gymnax's signature: a game's settings are fixed when it
    # is built, and gymnax's is_truncated reads the time limit from them.
    def reset_env(
        self,
        key: jax.Array,
        params: environment.EnvParams,  # noqa: ARG002
    ) -> tuple[jax.Array, OctaxState]:
        game, frames, _ = self._game.reset(key)
        return _image(frames), OctaxState(time=game.time, game=game, frames=frames)

    def step_env(
        self,
        key: jax.Array,
        state: OctaxState,
        action: jax.Array,
        params: environment.EnvParams,  # noqa: ARG002
    ) -> tuple[jax.Array, OctaxState, jax.Array, jax.Array, dict]:
        # octax's own truncation is left out: gymnax truncates at the
        # params' max_steps_in_episode (Environment.is_truncated), so a
        # time limit is not taken for the game's end.
        del key  # the game draws from the emulator's own key
        game, frames, reward, terminated, _, info = self._game.step(state.game, action)
        state = OctaxState(time=game.time, game=game, frames=frames)
        terminated = jnp.asarray(terminated, jnp.bool_)
        return _image(frames), state, jnp.asarray(reward, jnp.float32), terminated, info

    def get_obs(
        self,
        state: OctaxState,
        params: Optional[environment.EnvParams] = None,  # noqa: ARG002
        key: Optional[jax.Array] = None,  # noqa: ARG002
    ) -> jax.Array:
        return _image(state.frames)

    @property
    def name(self) -> str:
        return f"octax:{self.game}"

    @property
    def num_actions(self) -> int:
        return self._game.num_actions

    def action_space(
        self,
        params: Optional[environment.EnvParams] = None,  # noqa: ARG002
    ) -> spaces.Discrete:
        return spaces.Discrete(self._game.num_actions)

    def observation_space(
        self,
        params: environment.EnvParams,  # noqa: ARG002
    ) -> spaces.Box:
        # The shape of the frames reset returns, the one octax promises:
        # octax 0.2 stores the emulator's screen packed into bits.
        frames = jax.eval_shape(self._game.reset, jax.random.PRNGKey(0))[1]
        return spaces.Box(0, 1, _image_shape(frames.shape), jnp.bool_)


def _image_shape(frames_shape: tuple[int, ...]) -> tuple[int, int, int]:
    """The image shape of octax's (frames, width, height) screens."""
    frames, width, height = frames_shape
    return (height, width, frames)


def _image(frames: jax.Array) -> jax.Array:
    """octax's (frames, width, height) screens as a (height, width, frames)
    image."""
    return jnp.transpose(frames, (2, 1, 0)).astype(jnp.float32)

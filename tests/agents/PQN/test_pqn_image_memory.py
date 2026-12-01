"""PQN's memory on images: its rollout keeps 0/1 images in a byte, read back
in float32 a minibatch at a time. It does not change the maths.

Contract (collect_experience's compact_observations, PQN.update; the task:
the same results up to float rounding):

- the rollout of an env whose observations are 0/1 images (a bool space)
  keeps obs and next_obs as bool, one byte a value, unless they are
  normalised, which leaves fractions kept in float32;
- the extensions read the observations as float32 0.0 and 1.0, in the
  targets' batch and in each minibatch's loss;
- training on the compact rollout gives the parameters training on its
  float32 copy gives.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ajax import PQN
from ajax.extensions.base import Extension

#: Breakout-MinAtar's 10 x 10 x 4 channels of 0/1, read by MinAtar's CNN
#: (cnn_image_shape="auto"); two envs of eight steps, cut in four minibatches.
SMALL = {"n_envs": 2, "n_steps": 8, "num_minibatches": 4, "n_epochs": 1}

SEEN: list[tuple[str, np.ndarray]] = []


@pytest.mark.parametrize(
    "normalize, stored",
    [(False, jnp.bool_), (True, jnp.float32)],
    ids=["own-images", "normalised"],
)
def test_a_minatar_rollout_keeps_each_image_value_in_one_byte(normalize, stored):
    """The bug it catches: the rollout keeping 0/1 images in float32, four
    times the memory (on octax's 512 envs x 32 steps, 0.5 GB per seed for
    each of obs, next_obs and their shuffled copy), or normalised fractions
    cast to a byte and read back 0/1."""
    agent = PQN(
        "Breakout-MinAtar",
        normalize_observations=normalize,
        expose_recent_rollout=True,
        **SMALL,
    )
    state, _ = agent.train(seed=0, n_timesteps=16, logging_config=None)
    for field in ("obs", "next_obs"):
        assert getattr(state.last_rollout, field).dtype == stored, field


def _keep(phase: str, observations: jax.Array) -> None:
    jax.debug.callback(lambda x: SEEN.append((phase, np.asarray(x))), observations)


@dataclass(frozen=True)
class _ObservationsSeen(Extension):
    """Keeps the observations the update hands its extensions."""

    name: str = "observations-seen"

    def on_target(self, agent_state, ext_state, batch, target, context):
        _keep("on_target", batch["observations"])
        _keep("on_target", batch["next_observations"])
        return target

    def critic_loss(self, agent_state, ext_state, batch, context):
        _keep("critic_loss", batch["observations"])
        return 0.0


def test_the_extensions_read_the_observations_as_float32():
    """The bug it catches: an extension handed the rollout's bool frames,
    on which arithmetic differs from float32's (no negation, ~ a logical
    not), in the targets' batch or in a minibatch's loss."""
    SEEN.clear()
    agent = PQN("Breakout-MinAtar", extensions=[_ObservationsSeen()], **SMALL)
    agent.train(seed=0, n_timesteps=32, logging_config=None)
    jax.effects_barrier()
    assert {phase for phase, _ in SEEN} == {"on_target", "critic_loss"}
    for phase, observations in SEEN:
        assert observations.dtype == np.float32, phase
        assert set(np.unique(observations)) == {0.0, 1.0}, phase


class _FloatRolloutPQN(PQN):
    """PQN whose rollout keeps float32 observations, as before compact ones."""

    reads_compact_observations = False


def test_training_on_the_compact_rollout_gives_the_same_parameters():
    """Two updates of two epochs from the same seed, on the bool rollout and
    on a float32 one. The bug it catches: compact observations read back as
    other values than the env's 0.0 and 1.0."""
    settings = dict(SMALL)
    settings["n_epochs"] = 2
    trained = []
    for agent_class in (PQN, _FloatRolloutPQN):
        agent = agent_class("Breakout-MinAtar", **settings)
        state, _ = agent.train(seed=0, n_timesteps=32, logging_config=None)
        trained.append(state.actor_state.params)
    compact, full = trained
    jax.tree.map(
        lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-7),
        compact,
        full,
    )

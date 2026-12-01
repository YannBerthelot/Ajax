"""PPO's memory on images: its rollout keeps 0/1 images in a byte, and a CNN
critic values the rollout a minibatch's worth of steps at a time. Neither
changes the maths.

Contract (collect_experience's compact_observations, compute_rollout_values'
pieces, PPO.update; the task: the same results up to float rounding):

- the rollout of an env whose observations are 0/1 images (a bool space)
  keeps obs and next_obs as bool, one byte a value, unless they are
  normalised, which leaves fractions kept in float32;
- the values and next values GAE reads are the critic's at each step's own
  observation and next observation, however many pieces compute them;
- training on the compact rollout gives the parameters training on its
  float32 copy gives.
"""

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ajax import PPO
from ajax.extensions.base import Extension
from ajax.networks.networks import predict_value

#: Breakout-MinAtar's 10 x 10 x 4 channels of 0/1, read by MinAtar's CNN
#: (cnn_image_shape="auto"); two envs of eight steps, cut in four minibatches.
SMALL = {"n_envs": 2, "n_steps": 8, "num_minibatches": 4, "n_epochs": 1}

SEEN: list[dict] = []


@pytest.mark.parametrize(
    "normalize, stored",
    [(False, jnp.bool_), (True, jnp.float32)],
    ids=["own-images", "normalised"],
)
def test_a_minatar_rollout_keeps_each_image_value_in_one_byte(normalize, stored):
    """The bug it catches: the rollout keeping 0/1 images in float32, four
    times the memory (0.5 GB per seed for obs alone on octax's 512 envs x
    32 steps), or normalised fractions cast to a byte and read back 0/1."""
    agent = PPO(
        "Breakout-MinAtar",
        normalize_observations=normalize,
        expose_recent_rollout=True,
        **SMALL,
    )
    state, _ = agent.train(seed=0, n_timesteps=16, logging_config=None)
    for field in ("obs", "next_obs"):
        assert getattr(state.last_rollout, field).dtype == stored, field


def _keep(**arrays: Any) -> None:
    jax.debug.callback(
        lambda kw: SEEN.append({k: np.asarray(v) for k, v in kw.items()}), arrays
    )


@dataclass(frozen=True)
class _ValuesInOnePass(Extension):
    """Keeps the values the update hands on_target and the critic's values
    at the same observations in one pass."""

    name: str = "values-in-one-pass"

    def on_target(self, agent_state, ext_state, batch, target, context):
        critic = agent_state.critic_state
        value = lambda x: predict_value(critic, critic.params, x).squeeze(0)  # noqa: E731
        _keep(
            observations=batch["observations"],
            values=batch["values"],
            next_values=batch["next_values"],
            one_pass=value(batch["observations"]),
            next_one_pass=value(batch["next_observations"]),
        )
        return target


def test_the_values_gae_reads_are_each_steps_own_in_pieces():
    """Four pieces of a CNN critic's values, each at its own step and env:
    the values of one pass over the same observations, read back as the
    float32 0.0 and 1.0 the env gave. The bug it catches: pieces put back
    in the wrong order (the steps of one env given to another), a piece
    left out, or observations read as something else than the env's."""
    SEEN.clear()
    agent = PPO(
        "Breakout-MinAtar",
        normalize_observations=False,
        extensions=[_ValuesInOnePass()],
        **SMALL,
    )
    agent.train(seed=0, n_timesteps=32, logging_config=None)
    jax.effects_barrier()
    assert SEEN
    for rows in SEEN:
        observations = rows["observations"]
        assert observations.dtype == np.float32
        assert set(np.unique(observations)) == {0.0, 1.0}
        # Distinct values per step, else a scrambled order would go unseen.
        assert len(np.unique(rows["values"])) > SMALL["n_envs"]
        np.testing.assert_allclose(rows["values"], rows["one_pass"], rtol=1e-5)
        np.testing.assert_allclose(
            rows["next_values"], rows["next_one_pass"], rtol=1e-5
        )


class _FloatRolloutPPO(PPO):
    """PPO whose rollout keeps float32 observations, as before compact ones."""

    reads_compact_observations = False


def test_training_on_the_compact_rollout_gives_the_same_parameters():
    """Two updates of two epochs from the same seed, on the bool rollout and
    on a float32 one. The bug it catches: compact observations read back as
    other values, or a network reading them without the conversion."""
    settings = dict(SMALL)
    settings["n_epochs"] = 2
    trained = []
    for agent_class in (PPO, _FloatRolloutPPO):
        agent = agent_class(
            "Breakout-MinAtar", normalize_observations=False, **settings
        )
        state, _ = agent.train(seed=0, n_timesteps=32, logging_config=None)
        trained.append((state.actor_state.params, state.critic_state.params))
    compact, full = trained
    jax.tree.map(
        lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-7),
        compact,
        full,
    )

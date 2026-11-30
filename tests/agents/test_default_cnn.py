"""Which CNN an agent reading images builds when the caller passes no
cnn_spec.

Contract (ImageObservations' cnn_spec; docs/guide/networks.md and the octax
section of docs/guide/environments.md; owner, 2026-11-30: octax's games
train with octax's own network by default):

- an environment that declares its network (octax's games) gives it to
  every agent reading images, layers and initialisation as declared;
- an environment that declares none leaves the agent's own choice: DQN and
  PQN take MinAtar's network below 36 pixels a side and Mnih et al.'s from
  36, each at its reference's initialisation;
- a cnn_spec the caller passes is the one built.
"""

import pytest

from ajax import DQN, PPO, PQN, UDRL
from ajax.networks.networks import MINATAR_CNN, MNIH_CNN, CNNSpec
from ajax.networks.utils import TORCH_LINEAR

#: octax's agents' network, read off riiswa/octax @3aa53b5
#: octax/agents/ppo.py:20-24 and :30 (flax's Conv: SAME padding, lecun_normal
#: kernels, zero biases, which CNNSpec's kernel_init=None is).
OCTAX_NETWORK = CNNSpec((32, 64, 64), ((8, 4), 4, 3), ((4, 2), 2, 1), 256, "SAME")


@pytest.mark.parametrize("Agent", [DQN, PQN, PPO, UDRL])
def test_every_image_agent_builds_the_network_octax_declares(Agent):
    """Catches an agent keeping its own default (MinAtar's for DQN and PQN,
    the encoder's for PPO and UDRL) over the one the environment declares,
    or restyling it with its reference's initialisation."""
    pytest.importorskip("octax.environments")

    agent = Agent("octax:brix", cnn_image_shape=(32, 64, 4))

    assert agent.network_args.cnn_spec == OCTAX_NETWORK


@pytest.mark.parametrize(
    ("Agent", "env_id", "image", "network"),
    [
        (
            PQN,
            "Breakout-MinAtar",
            (10, 10, 4),
            MINATAR_CNN._replace(kernel_init="he_normal", layer_norm=True),
        ),
        (
            PQN,
            "CartPole-v1",
            (84, 84, 4),
            MNIH_CNN._replace(kernel_init="he_normal", layer_norm=True),
        ),
        (
            DQN,
            "Breakout-MinAtar",
            (10, 10, 4),
            MINATAR_CNN._replace(kernel_init=TORCH_LINEAR),
        ),
        (DQN, "CartPole-v1", (84, 84, 4), MNIH_CNN._replace(kernel_init=TORCH_LINEAR)),
    ],
)
def test_an_environment_declaring_no_network_keeps_the_agents_choice(
    Agent, env_id, image, network
):
    """Catches a declared network leaking to environments that declare none
    (gymnax's MinAtar, and an image size of Atari's)."""
    agent = Agent(env_id, cnn_image_shape=image)

    assert agent.network_args.cnn_spec == network


def test_a_given_cnn_spec_wins_over_the_declared_network():
    """Catches the environment's network replacing the caller's."""
    pytest.importorskip("octax.environments")

    agent = PQN("octax:brix", cnn_image_shape=(32, 64, 4), cnn_spec=MINATAR_CNN)

    assert agent.network_args.cnn_spec == MINATAR_CNN

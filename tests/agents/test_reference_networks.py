"""Which network an agent builds when the caller leaves cnn_spec,
head_architecture and head_kernel_init out, on an environment that declares
its networks (ReferenceNetworks).

Contract (ReferenceNetworks' docstring, docs/guide/networks.md "Networks an
environment declares" and the octax section of docs/guide/environments.md;
owner, 2026-11-30: octax's games train with octax's own networks by
default):

- an environment that declares its networks gives an agent the entry of its
  class, or of the nearest parent class holding one, else the default
  entry; octax's: PPO convolutions only, then 256 units per head at
  lecun_normal; PQN 256 units, a LayerNorm and a ReLU after them; DQN and
  UDRL 256 units and a ReLU;
- an environment that declares none leaves the agent's own CNN: DQN and PQN
  take MinAtar's network below 36 pixels a side and Mnih et al.'s from 36;
- what the caller passes wins over the declared entry.
"""

import dataclasses

import pytest

from ajax import DQN, PPO, PQN, UDRL
from ajax.networks.networks import MINATAR_CNN, MNIH_CNN, CNNSpec
from ajax.networks.utils import TORCH_LINEAR

#: octax's agents' convolutions, read off riiswa/octax @3aa53b5
#: octax/agents/ppo.py:20-24 and :30 (flax's Conv: SAME padding, lecun_normal
#: kernels, zero biases, which CNNSpec's kernel_init=None is).
CONVOLUTIONS = CNNSpec((32, 64, 64), ((8, 4), 4, 3), ((4, 2), 2, 1), padding="SAME")
OCTAX = {"env_id": "octax:brix", "cnn_image_shape": (32, 64, 4)}


def _networks(agent) -> tuple:
    network = agent.network_args
    return network.cnn_spec, network.head_architecture, network.head_kernel_init


@pytest.mark.parametrize(
    ("Agent", "expected"),
    [
        (
            PPO,
            (
                CONVOLUTIONS._replace(dense_architecture=()),
                ("256", "relu"),
                "lecun_normal",
            ),
        ),
        (
            PQN,
            (
                CONVOLUTIONS._replace(dense_architecture=("256", "layernorm", "relu")),
                (),
                None,
            ),
        ),
        (DQN, (CONVOLUTIONS._replace(dense_architecture=("256", "relu")), (), None)),
        (UDRL, (CONVOLUTIONS._replace(dense_architecture=("256", "relu")), (), None)),
    ],
)
def test_each_agent_builds_the_network_octax_declares_for_it(Agent, expected):
    """Catches an agent keeping its own default over the environment's
    entry for it, or reading another agent's entry."""
    pytest.importorskip("octax.environments")

    assert _networks(Agent(**OCTAX)) == expected


def test_a_subclass_takes_its_parents_entry():
    """Catches the lookup reading the class's own name only."""
    pytest.importorskip("octax.environments")

    @dataclasses.dataclass(kw_only=True, eq=False, repr=False)
    class MyPQN(PQN):
        pass

    assert _networks(MyPQN(**OCTAX)) == _networks(PQN(**OCTAX))


@pytest.mark.parametrize(
    ("Agent", "arguments", "expected"),
    [
        (
            PQN,
            {"env_id": "Breakout-MinAtar", "cnn_image_shape": (10, 10, 4)},
            (MINATAR_CNN._replace(kernel_init="he_normal", layer_norm=True), (), None),
        ),
        (
            PQN,
            {"env_id": "CartPole-v1", "cnn_image_shape": (84, 84, 4)},
            (MNIH_CNN._replace(kernel_init="he_normal", layer_norm=True), (), None),
        ),
        (
            DQN,
            {"env_id": "Breakout-MinAtar", "cnn_image_shape": (10, 10, 4)},
            (MINATAR_CNN._replace(kernel_init=TORCH_LINEAR), (), None),
        ),
        (
            DQN,
            {"env_id": "CartPole-v1", "cnn_image_shape": (84, 84, 4)},
            (MNIH_CNN._replace(kernel_init=TORCH_LINEAR), (), None),
        ),
    ],
    ids=["pqn-minatar", "pqn-atari", "dqn-minatar", "dqn-atari"],
)
def test_an_environment_declaring_no_networks_leaves_the_agents_own(
    Agent, arguments, expected
):
    """Catches a declared network reaching environments that declare none
    (gymnax's MinAtar, and an image size of Atari's)."""
    assert _networks(Agent(**arguments)) == expected


def test_the_callers_arguments_win_over_the_declared_networks():
    """Catches the environment's entry replacing what the caller passed."""
    pytest.importorskip("octax.environments")

    agent = PPO(
        **OCTAX,
        cnn_spec=MINATAR_CNN,
        head_architecture=("8", "tanh"),
        head_kernel_init="orthogonal(1)",
    )

    assert _networks(agent) == (MINATAR_CNN, ("8", "tanh"), "orthogonal(1)")

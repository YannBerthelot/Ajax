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
  UDRL 256 units and a ReLU, UDRL's own hidden layers and LayerNorm after
  them and its command (owner, 2026-12-01: the command conditions the
  actions per state on images too);
- an environment that declares none leaves the agent's own CNN: DQN and PQN
  take MinAtar's network below 36 pixels a side and Mnih et al.'s from 36;
- what the caller passes wins over the declared entry;
- (owner, 2026-11-30) an environment declares its image too, which an agent
  left at cnn_image_shape="auto" reads, so an octax id and a MinAtar id
  build their declared CNN with no arguments: MinAtar's network for every
  agent, DQN and PQN at their references' initialisations, the channels
  the game's; an environment object declares the same; None keeps the
  MLP; a shape the caller passes is the one checked; vector environments
  are untouched.
"""

import dataclasses

import pytest

from ajax import DQN, PPO, PQN, UDRL
from ajax.environments.create import build_env_from_id
from ajax.networks.networks import MINATAR_CNN, MNIH_CNN, CNNSpec
from ajax.networks.utils import TORCH_LINEAR

#: octax's agents' convolutions, read off riiswa/octax @3aa53b5
#: octax/agents/ppo.py:20-24 and :30 (flax's Conv: SAME padding, lecun_normal
#: kernels, zero biases, which CNNSpec's kernel_init=None is).
CONVOLUTIONS = CNNSpec((32, 64, 64), ((8, 4), 4, 3), ((4, 2), 2, 1), padding="SAME")
OCTAX = {"env_id": "octax:brix", "cnn_image_shape": (32, 64, 4)}


def purejaxql_image(spec: CNNSpec) -> CNNSpec:
    """``spec`` as PQN's reference builds an image network (mttga/purejaxql
    @47af6d7, pqn_minatar.py:24-68, pqn_atari.py:39-88): he_normal, a
    LayerNorm after every layer, the image divided by 255 first."""
    return spec._replace(kernel_init="he_normal", layer_norm=True, image_divisor=255.0)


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
        (
            UDRL,
            (
                CONVOLUTIONS._replace(dense_architecture=("256", "relu")),
                ("128", "relu", "128", "relu", "layernorm"),
                None,
            ),
        ),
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
            {"env_id": "CartPole-v1", "cnn_image_shape": (10, 10, 4)},
            (purejaxql_image(MINATAR_CNN), (), None),
        ),
        (
            PQN,
            {"env_id": "CartPole-v1", "cnn_image_shape": (84, 84, 4)},
            (purejaxql_image(MNIH_CNN), (), None),
        ),
        (
            DQN,
            {"env_id": "CartPole-v1", "cnn_image_shape": (10, 10, 4)},
            (MINATAR_CNN._replace(kernel_init=TORCH_LINEAR), (), None),
        ),
        (
            DQN,
            {"env_id": "CartPole-v1", "cnn_image_shape": (84, 84, 4)},
            (MNIH_CNN._replace(kernel_init=TORCH_LINEAR), (), None),
        ),
    ],
    ids=["pqn-minatar-size", "pqn-atari-size", "dqn-minatar-size", "dqn-atari-size"],
)
def test_an_environment_declaring_no_networks_leaves_the_agents_own(
    Agent, arguments, expected
):
    """Catches a declared network reaching environments that declare none
    (CartPole, with images of MinAtar's size and of Atari's)."""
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


def _image_network(agent) -> tuple:
    return agent.network_args.cnn_image_shape, agent.network_args.cnn_spec


@pytest.mark.parametrize(
    ("Agent", "env_id", "expected"),
    [
        (
            DQN,
            "Breakout-MinAtar",
            ((10, 10, 4), MINATAR_CNN._replace(kernel_init=TORCH_LINEAR)),
        ),
        (
            PQN,
            "Breakout-MinAtar",
            (
                (10, 10, 4),
                purejaxql_image(MINATAR_CNN),
            ),
        ),
        (PPO, "Breakout-MinAtar", ((10, 10, 4), MINATAR_CNN)),
        (UDRL, "Breakout-MinAtar", ((10, 10, 4), MINATAR_CNN)),
        # Freeway has 7 channels.
        (PPO, "Freeway-MinAtar", ((10, 10, 7), MINATAR_CNN)),
    ],
    ids=["dqn", "pqn", "ppo", "udrl", "ppo-freeway"],
)
def test_a_minatar_id_builds_minatars_cnn_with_no_arguments(Agent, env_id, expected):
    """Catches MinAtar's images read by an MLP again (the image not read
    from the environment), a channel count not the game's, and DQN's and
    PQN's own initialisations lost."""
    assert _image_network(Agent(env_id)) == expected


def test_an_octax_id_builds_octaxs_cnn_with_no_arguments():
    """Catches octax's image left to the caller to pass."""
    pytest.importorskip("octax.environments")

    agent = PQN("octax:brix")

    assert _image_network(agent) == (
        (32, 64, 4),
        CONVOLUTIONS._replace(dense_architecture=("256", "layernorm", "relu")),
    )


def test_a_built_minatar_environment_declares_its_image_too():
    """Catches the declaration read from ids only."""
    env, env_params = build_env_from_id("Breakout-MinAtar")

    agent = PPO(env, env_params=env_params)

    assert _image_network(agent) == ((10, 10, 4), MINATAR_CNN)


@pytest.mark.parametrize("env_id", ["Breakout-MinAtar", "CartPole-v1"])
def test_none_keeps_the_mlp(env_id):
    """Catches the opt-out read as "auto"."""
    assert _image_network(DQN(env_id, cnn_image_shape=None)) == (None, None)


def test_a_passed_image_shape_is_the_one_checked():
    """Catches the declared image replacing the caller's: 5 channels on
    Breakout's 4 are refused, naming the environment's."""
    with pytest.raises(ValueError, match=r"pass cnn_image_shape=\(10, 10, 4\)"):
        DQN("Breakout-MinAtar", cnn_image_shape=(10, 10, 5))


def test_a_passed_cnn_spec_wins_on_minatar():
    """Catches MinAtar's declared network replacing the caller's."""
    assert _image_network(PPO("Breakout-MinAtar", cnn_spec=CNNSpec())) == (
        (10, 10, 4),
        CNNSpec(),
    )


@pytest.mark.parametrize("Agent", [DQN, PQN, PPO, UDRL])
def test_vector_environments_are_untouched(Agent):
    """Catches an image read where the environment declares none."""
    assert _image_network(Agent("CartPole-v1")) == (None, None)

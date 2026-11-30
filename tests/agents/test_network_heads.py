"""Each network's head layers as agent arguments (NetworkHeads).

Contract (NetworkHeads' docstring and docs/guide/networks.md, "Layers per
head"; owner, 2026-11-30: head_architecture becomes an argument of every
agent whose networks Ajax assembles):

- left out, each agent keeps its reference's heads: none for MLP and CNN
  networks, PureJaxRL's 128-unit ReLU heads at orthogonal(2) for recurrent
  PPO;
- what the caller passes is built, field by field: head layers passed
  without an init keep the reference's init;
- APG, DreamerV3 and TD-MPC2, which build their own networks, take no head
  layers, nor does a PID actor.
"""

import gymnax
import jax
import pytest

from ajax import APG, DQN, PPO, SAC, TDMPC2, DreamerV3
from ajax.modules.pid_actor import PIDPolicy
from ajax.networks.memory import MemoryConfig
from ajax.networks.networks import get_initialized_actor_critic
from ajax.state import EnvironmentConfig, NetworkConfig, OptimizerConfig

GRU = MemoryConfig("gru", 8)


def _heads(agent) -> tuple:
    return agent.network_args.head_architecture, agent.network_args.head_kernel_init


@pytest.mark.parametrize(
    ("Agent", "arguments", "expected"),
    [
        (SAC, {"env_id": "Pendulum-v1"}, ((), None)),
        (DQN, {"env_id": "CartPole-v1"}, ((), None)),
        (PPO, {"env_id": "CartPole-v1"}, ((), None)),
        (
            PPO,
            {"env_id": "CartPole-v1", "memory": GRU},
            (("128", "relu"), "orthogonal(2)"),
        ),
    ],
    ids=["sac", "dqn", "ppo", "ppo-gru"],
)
def test_left_out_each_agent_keeps_its_reference_heads(Agent, arguments, expected):
    """Catches the new argument's default replacing an agent's reference
    heads (recurrent PPO's) or adding heads where its reference has none."""
    assert _heads(Agent(**arguments)) == expected


@pytest.mark.parametrize(
    ("Agent", "arguments", "expected"),
    [
        (
            DQN,
            {"head_architecture": ("8", "tanh"), "head_kernel_init": "orthogonal(1)"},
            (("8", "tanh"), "orthogonal(1)"),
        ),
        (
            PPO,
            {"memory": GRU, "head_architecture": ("8", "tanh")},
            (("8", "tanh"), "orthogonal(2)"),
        ),
    ],
    ids=["dqn", "ppo-gru-layers-only"],
)
def test_the_callers_head_layers_are_built(Agent, arguments, expected):
    """Catches the caller's head layers dropped, or an init the caller left
    out replacing the reference's."""
    assert _heads(Agent("CartPole-v1", **arguments)) == expected


@pytest.mark.parametrize("Agent", [APG, DreamerV3, TDMPC2])
def test_agents_building_their_own_networks_take_no_head_layers(Agent):
    """Catches head_architecture accepted and silently unused."""
    with pytest.raises(TypeError, match="has no argument 'head_architecture'"):
        Agent("Pendulum-v1", head_architecture=("8", "relu"))


def test_a_pid_actor_takes_no_head_layers():
    """Catches head layers a PID actor, which has none, would drop."""
    env, env_params = gymnax.make("Pendulum-v1")
    env_config = EnvironmentConfig(
        env=env, env_params=env_params, n_envs=1, continuous=True
    )
    network_config = NetworkConfig(
        actor_architecture=PIDPolicy(),
        critic_architecture=("4",),
        head_architecture=("4", "relu"),
    )
    optimizer = OptimizerConfig(learning_rate=1e-3)

    with pytest.raises(ValueError, match="PID actor has no layers"):
        get_initialized_actor_critic(
            jax.random.PRNGKey(0),
            env_config,
            optimizer,
            optimizer,
            network_config,
            continuous=True,
        )

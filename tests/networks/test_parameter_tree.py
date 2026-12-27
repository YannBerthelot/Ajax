"""The parameter tree the builder and the networks lay out: every
parameter's path and shape. Checkpoints, the shared-encoder copy
(ajax.networks.sharing) and downstream readers address parameters by these
paths, so a restructure of the networks must leave them as they are.

Characterization tests: the paths pin the current layout, not a spec
(only the top names, encoder, memory_cell, ensemble, mean, log_std and
shortcut, are named in the code's documentation); the shapes follow by
hand from each configuration, as the comments work out. A bug they catch:
a module renamed or moved (for example a trunk option no longer forwarded
to the ensemble's members, so the members build an MLP where they should
build a CNN), which would break every saved checkpoint.
"""

import jax
import jax.numpy as jnp

from ajax.environments.create import build_env_from_id
from ajax.networks.memory import MemoryConfig
from ajax.networks.networks import CNNSpec, MultiCritic, get_initialized_actor_critic
from ajax.state import EnvironmentConfig, NetworkConfig, OptimizerConfig


def layout(params) -> dict:
    """Every parameter's path, joined by slashes, and its shape."""
    leaves = jax.tree_util.tree_flatten_with_path(params)[0]
    return {
        jax.tree_util.keystr(path, simple=True, separator="/"): tuple(leaf.shape)
        for path, leaf in leaves
    }


def built(env_id: str, continuous: bool, action_value: bool, **options):
    """The actor's and the two critics' layouts, the hidden layers 8 wide."""
    env, env_params = build_env_from_id(env_id)
    env_config = EnvironmentConfig(
        env=env, env_params=env_params, n_envs=1, continuous=continuous
    )
    optimizer = OptimizerConfig(learning_rate=1e-3)
    network_config = NetworkConfig(
        actor_architecture=("8", "relu"), critic_architecture=("8", "relu"), **options
    )
    actor, critic = get_initialized_actor_critic(
        jax.random.PRNGKey(0),
        env_config,
        optimizer,
        optimizer,
        network_config,
        continuous=continuous,
        action_value=action_value,
        squash=continuous,
        num_critics=2,
    )
    return layout(actor.params), layout(critic.params)


def gru(prefix: str, width_in: int, hidden: int, lead: tuple = ()) -> dict:
    """A GRU cell's parameters under prefix: input kernels from width_in,
    hidden kernels, and biases on the input and candidate gates (flax's
    GRUCell, whose hr and hz have no bias)."""
    cell = f"{prefix}/memory_cell/core/gru_0"
    entries = {}
    for gate in ("ir", "iz", "in"):
        entries[f"{cell}/{gate}/kernel"] = (*lead, width_in, hidden)
        entries[f"{cell}/{gate}/bias"] = (*lead, hidden)
    for gate in ("hr", "hz", "hn"):
        entries[f"{cell}/{gate}/kernel"] = (*lead, hidden, hidden)
    entries[f"{cell}/hn/bias"] = (*lead, hidden)
    return entries


MLP = "encoder/network/layers_0"


def test_discrete_actor_and_state_value_critics_keep_their_layout():
    # CartPole: 4 observations, 2 actions; each critic a value of 1.
    actor, critic = built("CartPole-v1", False, False)
    assert actor == {
        f"params/{MLP}/kernel": (4, 8),
        f"params/{MLP}/bias": (8,),
        "params/model/layers_0/kernel": (8, 2),
        "params/model/layers_0/bias": (2,),
    }
    assert critic == {
        f"params/ensemble/{MLP}/kernel": (2, 4, 8),
        f"params/ensemble/{MLP}/bias": (2, 8),
        "params/ensemble/model/kernel": (2, 8, 1),
        "params/ensemble/model/bias": (2, 1),
    }


def test_squashed_actor_and_q_critics_with_head_layers_keep_their_layout():
    # Pendulum: 3 observations, 1 action; a Q-critic reads both (4), and
    # both networks read their 8 features through a head layer of 4.
    actor, critic = built("Pendulum-v1", True, True, head_architecture=("4", "relu"))
    assert actor == {
        f"params/{MLP}/kernel": (3, 8),
        f"params/{MLP}/bias": (8,),
        "params/head_layers/layers_0/kernel": (8, 4),
        "params/head_layers/layers_0/bias": (4,),
        "params/mean/kernel": (4, 1),
        "params/mean/bias": (1,),
        "params/log_std/kernel": (4, 1),
        "params/log_std/bias": (1,),
    }
    assert critic == {
        f"params/ensemble/{MLP}/kernel": (2, 4, 8),
        f"params/ensemble/{MLP}/bias": (2, 8),
        "params/ensemble/head_layers/layers_0/kernel": (2, 8, 4),
        "params/ensemble/head_layers/layers_0/bias": (2, 4),
        "params/ensemble/model/kernel": (2, 4, 1),
        "params/ensemble/model/bias": (2, 1),
    }


def test_image_actor_and_critics_read_one_convolution_each():
    # Breakout-MinAtar: 10x10x4 images, 3 actions; one 3x3 convolution of 2
    # channels, stride 1 and SAME padding (10*10*2 = 200 features), then a
    # Dense layer of 4.
    spec = CNNSpec(channels=(2,), kernel_sizes=(3,), strides=(1,), feature_dim=4)
    actor, critic = built(
        "Breakout-MinAtar", False, False, cnn_image_shape=(10, 10, 4), cnn_spec=spec
    )
    assert actor == {
        "params/encoder/Conv_0/kernel": (3, 3, 4, 2),
        "params/encoder/Conv_0/bias": (2,),
        "params/encoder/Dense_0/kernel": (200, 4),
        "params/encoder/Dense_0/bias": (4,),
        "params/model/layers_0/kernel": (4, 3),
        "params/model/layers_0/bias": (3,),
    }
    assert critic == {
        "params/ensemble/encoder/Conv_0/kernel": (2, 3, 3, 4, 2),
        "params/ensemble/encoder/Conv_0/bias": (2, 2),
        "params/ensemble/encoder/Dense_0/kernel": (2, 200, 4),
        "params/ensemble/encoder/Dense_0/bias": (2, 4),
        "params/ensemble/model/kernel": (2, 4, 1),
        "params/ensemble/model/bias": (2, 1),
    }


def test_a_shared_encoder_sits_beside_the_ensemble_and_the_actor_keeps_its_heads():
    actor, critic = built("CartPole-v1", False, False, share_encoder=True)
    assert actor == {
        "params/model/layers_0/kernel": (8, 2),
        "params/model/layers_0/bias": (2,),
    }
    assert critic == {
        f"params/{MLP}/kernel": (4, 8),
        f"params/{MLP}/bias": (8,),
        "params/ensemble/model/kernel": (2, 8, 1),
        "params/ensemble/model/bias": (2, 1),
    }


def test_ni_layout_embeds_then_remembers_then_joins_the_shortcut():
    # Pendulum, a GRU of 4 reading the observation's embedding of 2. The
    # actor's shortcut (3 wide) reads the observation (3); its head reads
    # the GRU's 4 joined with it (7). The critic's shortcut (5 wide) reads
    # the observation with the action asked about (4); its head reads
    # 4 + 5 = 9.
    actor, critic = built(
        "Pendulum-v1",
        True,
        True,
        memory=MemoryConfig(kind="gru", hidden_size=4),
        input_embedding=(("observation", 2),),
        shortcut_widths=(3, 5),
    )
    expected_actor = gru("params", 2, 4)
    expected_actor.update(
        {
            "params/encoder/observation/kernel": (3, 2),
            "params/encoder/observation/bias": (2,),
            "params/shortcut/kernel": (3, 3),
            "params/shortcut/bias": (3,),
            "params/head/network/layers_0/kernel": (7, 8),
            "params/head/network/layers_0/bias": (8,),
            "params/mean/kernel": (8, 1),
            "params/mean/bias": (1,),
            "params/log_std/kernel": (8, 1),
            "params/log_std/bias": (1,),
        }
    )
    expected_critic = gru("params/ensemble", 2, 4, lead=(2,))
    expected_critic.update(
        {
            "params/ensemble/encoder/observation/kernel": (2, 3, 2),
            "params/ensemble/encoder/observation/bias": (2, 2),
            "params/ensemble/shortcut/kernel": (2, 4, 5),
            "params/ensemble/shortcut/bias": (2, 5),
            "params/ensemble/head/network/layers_0/kernel": (2, 9, 8),
            "params/ensemble/head/network/layers_0/bias": (2, 8),
            "params/ensemble/model/kernel": (2, 8, 1),
            "params/ensemble/model/bias": (2, 1),
        }
    )
    assert actor == expected_actor
    assert critic == expected_critic


def test_an_ensemble_built_by_hand_takes_its_trunk_options_as_keywords():
    """Downstream projects build MultiCritic directly with trunk options as
    keywords (encoder_kernel_init, value_kernel_init); those keywords must
    keep reaching every member."""
    critic = MultiCritic(
        input_architecture=("8", "relu"),
        num=3,
        encoder_kernel_init="zeros",
        value_kernel_init="xavier_uniform",
    )
    params = critic.init(jax.random.PRNGKey(0), jnp.ones((1, 5)))
    assert layout(params) == {
        f"params/ensemble/{MLP}/kernel": (3, 5, 8),
        f"params/ensemble/{MLP}/bias": (3, 8),
        "params/ensemble/model/kernel": (3, 8, 1),
        "params/ensemble/model/bias": (3, 1),
    }
    encoder_kernel = params["params"]["ensemble"]["encoder"]["network"]["layers_0"]
    assert not encoder_kernel["kernel"].any()

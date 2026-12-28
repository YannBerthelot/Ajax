"""PQN Q-network: a Q(s) -> R^{n_actions} network with per-layer LayerNorm.

LayerNorm after every hidden Dense layer is the stabilising ingredient
that lets PQN (Gallici et al., 2024, "Simplifying Deep Temporal
Difference Learning") regress TD targets without a replay buffer or a
target network. The network reuses DQN's GreedyQPolicy wrapper
so the shared evaluation loop and the epsilon-greedy action pipeline work
unchanged.
"""

from collections.abc import Sequence
from typing import Optional, Tuple, Union

import flax.linen as nn
import jax
import jax.numpy as jnp
from flax.linen.initializers import lecun_normal

from ajax.networks.networks import CNNEncoder, CNNSpec, head_layers
from ajax.networks.q_networks import GreedyQPolicy, masked_q_policy
from ajax.networks.utils import dense, parse_activation
from ajax.types import ActivationFunction, InitializationFunction


class PQNNetwork(nn.Module):
    """MLP Q-network with LayerNorm after each hidden Dense layer.

    The architecture tuple is parsed like Ajax's other networks: numeric
    entries become Dense layers, string entries become activations.
    Each Dense is immediately followed by LayerNorm (so the order
    is Dense -> LayerNorm -> activation), which is PQN's defining trait.

    Returns a GreedyQPolicy so it is a drop-in for DQN's
    QNetwork -- same constructor signature, same return type.
    """

    input_architecture: Sequence[Union[str, ActivationFunction]]
    n_actions: int
    # Accepted for constructor parity with QNetwork (get_initialized_q_network
    # passes them). PQN applies LayerNorm after every hidden Dense, so
    # encoder_layer_norm changes nothing, and penultimate_normalization=True
    # is refused rather than ignored.
    penultimate_normalization: bool = False
    encoder_layer_norm: bool = False
    # Optional CNN front-end for image obs (see NetworkConfig.cnn_image_shape).
    # When set, a CNNEncoder maps the flat image obs to the head's
    # features, in place of the LayerNorm-MLP stack, as purejaxql's image
    # networks do (pqn_minatar.py:67-68, pqn_atari.py:87-88) and DQN's.
    cnn_image_shape: Optional[Tuple[int, int, int]] = None
    cnn_extra_obs_dim: int = 0
    cnn_spec: Optional[CNNSpec] = None
    # The hidden layers' and the Q-value layer's kernel inits, as QNetwork's;
    # None keeps the reference code's below.
    kernel_init: Optional[Union[str, InitializationFunction]] = None
    output_kernel_init: Optional[Union[str, InitializationFunction]] = None
    # The layers between the features and the Q-values, as QNetwork's; None
    # init: the hidden layers', else the reference code's lecun_normal.
    head_architecture: Sequence[Union[str, ActivationFunction]] = ()
    head_kernel_init: Optional[Union[str, InitializationFunction]] = None
    # The MLP stack's compute dtype (NetworkConfig.compute_dtype); its
    # features return in float32. The CNN front-end stays float32.
    compute_dtype: Optional[str] = None
    # The input's legal-action mask columns (ActionMask), as QNetwork's.
    action_mask_columns: Optional[Tuple[int, int]] = None

    @nn.compact
    def __call__(self, obs: jax.Array) -> GreedyQPolicy:
        if self.penultimate_normalization:
            raise ValueError(
                "PQN's network does not take penultimate_normalization=True: it"
                " applies LayerNorm after every hidden Dense. Leave it False."
            )
        if self.cnn_image_shape is not None:
            features = CNNEncoder(
                self.cnn_image_shape, self.cnn_extra_obs_dim, self.cnn_spec
            )(obs)
        else:
            features = obs
            # Every Dense starts as in PQN's reference code, flax's Dense
            # default: mttga/purejaxql (purejaxql/pqn_gymnax.py:52,
            # :56) sets no initializer, so kernels are lecun_normal, biases 0.
            for layer in self.input_architecture:
                if str(layer).isnumeric():
                    features = dense(
                        int(layer),
                        self.kernel_init,
                        None,
                        lecun_normal(),
                        dtype=self.compute_dtype,
                    )(features)
                    features = nn.LayerNorm(dtype=self.compute_dtype)(features)
                else:
                    features = parse_activation(layer)(features)
            features = features.astype(jnp.float32)
        # Penultimate (post-activation) features, exposed for
        # plasticity/conditioning probes. sow is a no-op unless the
        # caller marks "intermediates" mutable -- zero training cost.
        self.sow("intermediates", "encoder_features", features)
        features = head_layers(
            self.head_architecture,
            self.head_kernel_init,
            self.kernel_init,
            lecun_normal(),
        )(features)
        q_values = dense(self.n_actions, self.output_kernel_init, None, lecun_normal())(
            features
        )
        return masked_q_policy(q_values, obs, self.action_mask_columns)

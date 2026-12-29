import dataclasses
import math
from collections.abc import Callable, Sequence
from typing import Any, NamedTuple, Optional, Tuple, Union

import distrax
import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from flax.core import FrozenDict
from flax.linen.initializers import constant, lecun_normal, orthogonal

from ajax.controller import (
    feature_width,
    observation_layout,
    policy_action_dim,
    reads_previous_action,
)
from ajax.environments.utils import get_state_action_shapes
from ajax.extensions.observe import pid_terms_at
from ajax.latent import unit_l2
from ajax.modules.pid_actor import PIDActor, PIDPolicy, check_pid_actor
from ajax.networks import values
from ajax.networks.context import CONTEXT_LAYERS, ContextLayer
from ajax.networks.convolution import per_seed_convolution
from ajax.networks.distributions import (
    StateDependentNormal,
    masked_categorical,
    squash,
)
from ajax.networks.ensembles import stacked
from ajax.networks.memory import (
    MemoryCell,
    MemoryConfig,
    init_carry,
    parse_memory_config,
)
from ajax.networks.sharing import borrow_encoder, shared_encoder_params
from ajax.networks.utils import (
    TORCH_LINEAR,
    dense,
    parse_activation,
    parse_architecture,
    parse_initialization,
    tx_from_config,
    uniform_init,
)

# Re-exported: these lived here before ajax.networks.values.
from ajax.networks.values import (  # noqa: F401
    action_value_input,
    get_policy_updating_batch_statistics,
    in_critic_units,
    phi_star_critic_state,
    predict_value,
    predict_value_sequence,
    predict_value_updating_batch_statistics,
)
from ajax.random_keys import derive_key
from ajax.state import (
    LOG_STD_BOUNDS,
    EnvironmentConfig,
    LoadedTrainState,
    NetworkConfig,
    OptimizerConfig,
    check_log_std_bounds,
)
from ajax.types import ActivationFunction, InitializationFunction

# Re-exported too. Assigned, not imported: functions below take a parameter
# named action_value, which the linter reads as redefining an import.
action_value = values.action_value
state_value = values.state_value


class Encoder(nn.Module):
    input_architecture: Sequence[Union[str, ActivationFunction]]
    penultimate_normalization: bool = False
    kernel_init: Optional[Union[str, InitializationFunction]] = None
    bias_init: Optional[Union[str, InitializationFunction]] = None
    # Opt-in LayerNorm on the output features. Off by default: the SAC,
    # TD3, PPO and DQN papers use plain MLPs. Ignored under
    # penultimate_normalization, which takes precedence.
    layer_norm: bool = False
    # The layers' compute dtype ("bfloat16"; None: float32), set by
    # ActorCritic.train(precision=...). The parameters stay float32 and the
    # features return in float32 (ajax.precision).
    dtype: Optional[str] = None
    # A ContextLayer of this kind as the first hidden layer, its width and
    # activation the architecture's first; it reads the input's last
    # context_width columns as its context and the others as its features.
    context_layer: Optional[str] = None
    context_width: int = 0

    def setup(self):
        architecture = tuple(self.input_architecture)
        if self.context_layer is not None:
            width, activation, architecture = split_first_layer(architecture)
            self.context = ContextLayer(
                self.context_layer, width, activation, dtype=self.dtype
            )
        layers = parse_architecture(
            architecture, self.kernel_init, self.bias_init, self.dtype
        )
        self.network = nn.Sequential(layers) if layers else None
        if self.layer_norm:
            self.norm = nn.LayerNorm()

    def __call__(self, x):
        if self.context_layer is not None:
            width = self.context_width
            x = self.context(x[..., :-width], x[..., -width:])
        features = x if self.network is None else self.network(x)
        if self.dtype is not None:
            features = features.astype(jnp.float32)
        if self.penultimate_normalization:
            return unit_l2(features)
        if self.layer_norm:
            return self.norm(features)
        return features


def split_first_layer(
    architecture: Tuple[Union[str, ActivationFunction], ...],
) -> Tuple[
    int, Optional[ActivationFunction], Tuple[Union[str, ActivationFunction], ...]
]:
    """An architecture's first hidden layer, its width and activation (None
    when a width or a norm follows it), and the layers after them."""
    if not architecture or not str(architecture[0]).isnumeric():
        raise ValueError(
            "A context layer is the first hidden layer: the architecture must"
            f" start with its width, got {architecture}."
        )
    after = architecture[1:]
    if after and str(after[0]) not in ("layernorm", "batchrenorm"):
        if not str(after[0]).isnumeric():
            return int(architecture[0]), parse_activation(after[0]), after[1:]
    return int(architecture[0]), None, after


class CNNSpec(NamedTuple):
    """CNN encoder architecture: conv stack + projection width.

    CNNSpec() is CNNEncoder's default architecture. channels,
    kernel_sizes and strides hold one entry per convolution (CNNEncoder
    refuses other lengths); each kernel_sizes / strides entry may be an
    int (square) or an
    (h, w) tuple. A NamedTuple -> hashable, so it is safe as a flax
    module field and as a NetworkConfig field. padding is
    flax's nn.Conv padding; layer_norm puts a LayerNorm after every
    convolution and the projection, before its ReLU; kernel_init names
    every layer's initializer as ajax.networks.utils.dense reads
    it, "torch_linear" drawing kernel and bias uniform in
    +-1/sqrt(fan_in) (torch's and Torch7's default); None is flax's
    lecun_normal with zero biases.

    dense_architecture replaces the projection (feature_dim units
    and a ReLU) with the layers it names after the flattened convolutions,
    written as an MLP architecture is: ("256", "layernorm", "relu"),
    or () for the convolutions' features as they are. Its widths start
    at kernel_init, and layer_norm then covers the convolutions
    only; a "layernorm" token puts one where it is wanted.

    image_divisor divides the image before the first convolution (255
    maps 8-bit pixels to [0, 1]); features after the image are not divided.
    """

    channels: Tuple[int, ...] = (16, 32)
    kernel_sizes: Tuple = (4, 3)
    strides: Tuple = (2, 2)
    feature_dim: int = 128
    padding: str = "SAME"
    layer_norm: bool = False
    kernel_init: Optional[str] = None
    dense_architecture: Optional[Tuple[str, ...]] = None
    image_divisor: float = 1.0


#: Mnih et al. (2015)'s network: google-deepmind/dqn
#: (dqn/convnet_atari3.lua:10-13; no padding, convnet.lua:27-33).
MNIH_CNN = CNNSpec((32, 64, 64), (8, 4, 3), (4, 2, 1), 512, "VALID")
#: MinAtar's network (Young & Tian, 2019): one 3x3 convolution of 16 channels,
#: no padding, then 128 units (kenjyoung/MinAtar, examples/dqn.py:72,
#: :79-80), the one purejaxql's MinAtar PQN also builds (mttga/purejaxql,
#: purejaxql/pqn_minatar.py:38-50).
MINATAR_CNN = CNNSpec((16,), (3,), (1,), 128, "VALID")


def reference_cnn(image_shape: Tuple[int, int, int]) -> CNNSpec:
    """Mnih et al.'s network when the image fits it, 36 pixels a side or
    more (its three VALID convolutions leave nothing of less), else
    MinAtar's, made for MinAtar's 10 x 10 images."""
    if min(image_shape[:2]) < 3:
        raise ValueError(
            f"No reference network reads a {image_shape[:2]} image (MinAtar's"
            " needs 3 pixels a side); pass a cnn_spec."
        )
    return MNIH_CNN if min(image_shape[:2]) >= 36 else MINATAR_CNN


def _conv(
    features: int, kernel: Tuple, strides: Tuple, spec: CNNSpec, in_channels: int
) -> nn.Conv:
    """spec's convolution; torch_linear's bound reads the fan-in, the
    kernel's area times the input channels."""
    bias_init = constant(0.0)
    if spec.kernel_init == TORCH_LINEAR:
        bound = 1.0 / math.sqrt(kernel[0] * kernel[1] * in_channels)
        kernel_init = bias_init = uniform_init(bound)
    else:
        kernel_init = parse_initialization(spec.kernel_init, lecun_normal())
    return nn.Conv(
        features,
        kernel_size=kernel,
        strides=strides,
        padding=spec.padding,
        kernel_init=kernel_init,
        bias_init=bias_init,
        conv_general_dilated=per_seed_convolution,
    )


def _maybe_norm(spec: CNNSpec, x: jax.Array) -> jax.Array:
    return nn.LayerNorm()(x) if spec.layer_norm else x


def observation_encoder(
    network: nn.Module,
    architecture: Optional[Sequence[Union[str, ActivationFunction]]] = None,
) -> nn.Module:
    """The encoder that a network (an Actor, a Critic or a MultiCritic) reads
    its observations with, before any memory: a CNNEncoder for
    image observations, else the MLP Encoder of architecture
    (None: the network's input_architecture). Built in the network's
    setup, so it is the network's own submodule. A network with an input
    embedding (Ni et al.'s layout) reads its parts through a
    PartEmbedding instead."""
    if getattr(network, "input_embedding", ()):
        return PartEmbedding(network.input_embedding, network.embedding_kernel_init)
    if network.cnn_image_shape is not None:
        return CNNEncoder(
            network.cnn_image_shape, network.cnn_extra_obs_dim, network.cnn_spec
        )
    return Encoder(
        input_architecture=(
            network.input_architecture if architecture is None else architecture
        ),
        penultimate_normalization=network.penultimate_normalization,
        kernel_init=network.encoder_kernel_init,
        layer_norm=network.encoder_layer_norm,
        dtype=network.compute_dtype,
        context_layer=getattr(network, "context_layer", None),
        context_width=getattr(network, "context_width", 0),
    )


#: Ni et al.'s input embedding as a network reads it
#: (NetworkConfig.input_embedding): per part, its name, its columns as
#: (start, stop) ranges of the observation, and its embedding's width.
EmbeddingParts = Tuple[Tuple[str, Tuple[Tuple[int, int], ...], int], ...]


def take_columns(x: jax.Array, ranges: Tuple[Tuple[int, int], ...]) -> jax.Array:
    """The columns of x in ranges, joined in order."""
    return jnp.concatenate([x[..., start:stop] for start, stop in ranges], axis=-1)


class PartEmbedding(nn.Module):
    """Each part of the input through its own Dense layer and ReLU, the
    results joined in order: Ni et al. (2022)'s embedders before their
    memory, one torch Linear and ReLU per input, joined as (action, reward,
    observation) (pomdp-baselines, utils/helpers.py:201-226;
    policies/models/recurrent_actor.py:36-46, :101-109)."""

    parts: EmbeddingParts
    kernel_init: Optional[Union[str, InitializationFunction]] = None

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        embeddings = []
        for name, ranges, width in self.parts:
            layer = dense(width, self.kernel_init, None, lecun_normal(), name=name)
            embeddings.append(nn.relu(layer(take_columns(x, ranges))))
        return jnp.concatenate(embeddings, axis=-1)


def shortcut_layer(network: nn.Module) -> Optional[nn.Module]:
    """Ni et al.'s shortcut of network (its shortcut_width), built in
    its setup; None without one."""
    if not network.shortcut_width:
        return None
    return dense(
        network.shortcut_width,
        network.embedding_kernel_init,
        None,
        lecun_normal(),
        name="shortcut",
    )


def observation_ranges(parts: EmbeddingParts) -> Tuple[Tuple[int, int], ...]:
    """The columns of the observation part of an input embedding."""
    for name, ranges, _ in parts:
        if name == "observation":
            return ranges
    raise ValueError("An input embedding with a shortcut needs an 'observation' part.")


def join_after_memory(
    network: nn.Module,
    features: jax.Array,
    observation: jax.Array,
    query: Optional[jax.Array] = None,
) -> jax.Array:
    """What a network's layers after its memory read: the memory's features
    joined with Ni et al.'s shortcut, the current observation (with the
    action asked about, query) through one Dense layer and ReLU
    (pomdp-baselines, recurrent_actor.py:76-80, :136-140;
    recurrent_critic.py:70-82, :164-182), or, without a shortcut, with the
    action asked about alone. observation is what the memory read, the
    observation part's columns of it are the shortcut's."""
    if network.shortcut_width:
        current = take_columns(observation, observation_ranges(network.input_embedding))
        if query is not None:
            current = jnp.concatenate([current, query], axis=-1)
        return jnp.concatenate([features, nn.relu(network.shortcut(current))], axis=-1)
    if query is not None:
        return jnp.concatenate([features, query], axis=-1)
    return features


def head_layers(
    architecture: Sequence[Union[str, ActivationFunction]],
    kernel_init: Optional[Union[str, InitializationFunction]],
    encoder_kernel_init: Optional[Union[str, InitializationFunction]],
    default_kernel_init: Optional[InitializationFunction] = None,
) -> Callable[[jax.Array], jax.Array]:
    """The hidden layers a network's output layers read its trunk (encoder,
    then memory block) through (NetworkConfig.head_architecture), started
    with kernel_init, else the encoder's, else default_kernel_init
    (the network's own convention; None: parse_layer's); none: the features
    as they are. Built in the network's setup, so they are the network's
    own."""
    if not architecture:
        return lambda features: features
    if kernel_init is None:
        kernel_init = encoder_kernel_init
    return nn.Sequential(
        parse_architecture(architecture, kernel_init, None, None, default_kernel_init)
    )


class ReferenceNetwork(NamedTuple):
    """The network an environment's authors train an agent with, as an
    environment declares it (ReferenceNetworks): cnn_spec, the
    image encoder (read with cnn_image_shape), head_architecture,
    each network's hidden layers after its trunk, and head_kernel_init,
    their kernel initializer. A field left None keeps the agent's own
    reference."""

    cnn_spec: Optional[CNNSpec] = None
    head_architecture: Optional[Tuple[str, ...]] = None
    head_kernel_init: Optional[str] = None


class ReferenceNetworks(NamedTuple):
    """The networks an environment declares as its reference_networks
    attribute (octax's games and gymnax's MinAtar games do, through
    ajax.environments.create.declared_networks): image_shape, the
    (height, width, channels) image its observations hold, which an agent
    reading images takes for cnn_image_shape="auto"; the entry default; and an
    entry for each agent its authors train their own way, as (agent class
    name, network) pairs. An agent takes the entry of its class, or of
    the nearest parent class holding one (a subclass of PQN takes PQN's),
    else the entry default, whole; the arguments its caller passes win over it."""

    image_shape: Optional[Tuple[int, int, int]] = None
    default: ReferenceNetwork = ReferenceNetwork()
    by_agent: Tuple[Tuple[str, ReferenceNetwork], ...] = ()

    def for_agent(self, agent_class: type) -> ReferenceNetwork:
        entries = dict(self.by_agent)
        for cls in agent_class.__mro__:
            if cls.__name__ in entries:
                return entries[cls.__name__]
        return self.default


class CNNEncoder(nn.Module):
    """Conv encoder for image observations packed flat as (H x W x C + extra_dim,).

    The flat layout (rather than native NHWC) keeps Ajax's existing collector
    and command-augmentation paths working unchanged: extra trailing scalar
    dims (e.g. UDRL's (d_r, d_h) command) are concatenated to the embedding
    AFTER the convolutions, so the conv stack only sees the image.

    The image is assumed to be stored in NHWC order: a Flatten wrapper in
    user code must transpose a stack-first array (T, H, W) into (H, W, T)
    before flattening so reshape(H, W, C) recovers the right layout.
    """

    image_shape: Tuple[int, int, int]  # (H, W, C)
    extra_obs_dim: int = 0
    spec: Optional[CNNSpec] = None  # None: CNNSpec()

    @nn.compact
    def __call__(self, x):
        spec = self.spec if self.spec is not None else CNNSpec()
        H, W, C = self.image_shape
        img_flat = H * W * C
        if x.shape[-1] != img_flat + self.extra_obs_dim:
            raise ValueError(
                f"CNNEncoder reads {img_flat} image dims {self.image_shape} and"
                f" {self.extra_obs_dim} trailing dims, got {x.shape[-1]} dims."
            )
        if self.extra_obs_dim > 0:
            img = x[..., :img_flat]
            extra = x[..., img_flat:]
        else:
            img = x
            extra = None
        img = img.reshape(*x.shape[:-1], H, W, C)
        if spec.image_divisor != 1.0:
            img = img / spec.image_divisor
        if not len(spec.channels) == len(spec.kernel_sizes) == len(spec.strides):
            raise ValueError(
                "CNNSpec takes one kernel size and one stride per convolution:"
                f" channels {spec.channels}, kernel_sizes {spec.kernel_sizes},"
                f" strides {spec.strides}. Give the three tuples one length."
            )
        for c, k, s in zip(spec.channels, spec.kernel_sizes, spec.strides, strict=True):
            # Each kernel/stride entry may be an int (square) or an (h, w)
            # tuple -- the latter for non-square images (e.g. octax's 64x32).
            ks = k if isinstance(k, tuple) else (k, k)
            st = s if isinstance(s, tuple) else (s, s)
            img = _conv(c, ks, st, spec, img.shape[-1])(img)
            img = nn.relu(_maybe_norm(spec, img))
        # Flatten the spatial+channel dims while preserving leading batch dims.
        img = img.reshape(*img.shape[:-3], -1)
        if spec.dense_architecture is None:
            feat = dense(spec.feature_dim, spec.kernel_init, None, lecun_normal())(img)
            feat = nn.relu(_maybe_norm(spec, feat))
        else:
            feat = img
            for layer in parse_architecture(
                spec.dense_architecture,
                spec.kernel_init,
                default_kernel_init=lecun_normal(),
            ):
                feat = layer(feat)
        if extra is not None:
            feat = jnp.concatenate([feat, extra], axis=-1)
        return feat


def check_log_std_head(
    state_independent: bool,
    log_std_init: Optional[Union[float, str]],
    log_std_kernel_init: Optional[Union[str, InitializationFunction]],
) -> None:
    """Refuse a log-std head whose start is set twice or not at all: the
    learned parameter needs a float log_std_init and has no kernel; the
    Dense head takes log_std_init as its bias (a float: a constant; a
    string: an initializer) unless its kernel init is "torch_linear", whose
    layer draws the bias (log_std_init None)."""
    if state_independent:
        if not isinstance(log_std_init, (int, float)) or log_std_kernel_init:
            raise ValueError(
                "A state-independent log-std is one parameter: it needs a"
                " float log_std_init and takes no log_std_kernel_init."
            )
    elif (log_std_kernel_init == TORCH_LINEAR) != (log_std_init is None):
        raise ValueError(
            f"A {TORCH_LINEAR!r} log-std head draws its bias: log_std_init must"
            " be None with it, and set otherwise."
        )


class Trunk(nn.Module):
    """The options of a network's trunk, the layers between its input and
    its output layers: the encoder its observations go through (an MLP, a
    CNN or Ni et al.'s input embedding), then the memory block and the head
    layers. Actor, Critic and MultiCritic take them under these names, so
    the builder and MultiCritic pass them on as one set (trunk_options).
    Keyword-only, so each network keeps its own positional arguments.
    """

    _: dataclasses.KW_ONLY
    penultimate_normalization: bool = False
    # The output layers' bias init (NetworkConfig.actor_bias_init or
    # critic_bias_init).
    bias_init: Optional[Union[str, InitializationFunction]] = None
    encoder_kernel_init: Optional[Union[str, InitializationFunction]] = None
    # Opt-in LayerNorm on the encoder's output (see Encoder.layer_norm).
    encoder_layer_norm: bool = False
    # The observation encoder's compute dtype (NetworkConfig.compute_dtype).
    compute_dtype: Optional[str] = None
    # A CNNEncoder over flat image observations in place of the MLP encoder
    # (NetworkConfig.cnn_image_shape). The builder sets it on state-value
    # critics only: an action-value critic joins the action to the
    # observation, which the CNN's reshape does not expect, so SAC-style
    # Q(s,a) critics keep the MLP encoder.
    cnn_image_shape: Optional[Tuple[int, int, int]] = None
    cnn_extra_obs_dim: int = 0
    cnn_spec: Optional[CNNSpec] = None
    # A memory block between the encoder and the output layers. When set,
    # __call__ takes time-major (T, B, obs) plus (hidden_state, done) and
    # returns (output, new_hidden_state); a MultiCritic's members each own
    # their carry, stacked on a leading axis (hidden_state leaves are (num,
    # batch, hidden)). None keeps the network feedforward and the call
    # signature unchanged.
    memory: Optional[MemoryConfig] = None
    # The hidden layers the output layers read the memory's (or the
    # encoder's) features through (NetworkConfig.head_architecture), after
    # a Q-critic's action joins them.
    head_architecture: Sequence[Union[str, ActivationFunction]] = ()
    head_kernel_init: Optional[Union[str, InitializationFunction]] = None
    # Ni et al.'s layout (NetworkConfig.input_embedding): the memory reads
    # the parts' embeddings, and input_architecture runs after it (as head)
    # on its output joined with the shortcut (shortcut_width,
    # join_after_memory), which a Q-critic's reads with the action asked
    # about (Ni et al.'s critic, recurrent_critic.py:70-99). With a
    # MultiCritic's share_encoder, the input embedding, the memory and the
    # shortcut are the members' one trunk, as Ni et al.'s qf1 and qf2 read
    # one RNN (recurrent_critic.py:95-99, :184-186).
    input_embedding: EmbeddingParts = ()
    shortcut_width: int = 0
    embedding_kernel_init: Optional[Union[str, InitializationFunction]] = None


#: Trunk's options, by name (flax adds parent and name to every module).
TRUNK_OPTIONS = tuple(
    field.name
    for field in dataclasses.fields(Trunk)
    if field.name not in ("parent", "name")
)


def trunk_options(network: Trunk, **changes: Any) -> dict[str, Any]:
    """The trunk options of network, with changes, to build another
    network with the same trunk."""
    options = {name: getattr(network, name) for name in TRUNK_OPTIONS}
    options.update(changes)
    return options


class Actor(Trunk):
    """The stochastic policy of SAC, REDQ, ASAC, AVG, PPO, APO and UDRL: a
    Normal head for continuous actions (Squashed bounds it), a
    Categorical one for discrete. Expert guidance acts at the loss level,
    not in the architecture, which keeps the policy unconstrained.
    """

    input_architecture: Sequence[Union[str, ActivationFunction]]
    action_dim: int
    continuous: bool = False
    # The log-std head, every std starting at exp(log_std_init). False (the
    # default here): a Dense layer over the encoder's features
    # (state-dependent, SAC's). True: one learned log-std per action
    # dimension. Either is clipped to log_std_bounds (None: not
    # clipped). PPO's default is True, log_std_init 0 and no clip, as its
    # reference code learns it: OpenAI Baselines (ppo2's
    # common/distributions.py:96-106; ppo1's ppo1/mlp_policy.py:36-39,
    # gaussian_fixed_var=True), CleanRL
    # (ppo_continuous_action.py:129) and PureJaxRL
    # (ppo_continuous_action.py:41).
    log_std_state_independent: bool = False
    # The head's output read as a log-variance, std = exp(out / 2), after
    # log_std_bounds (NetworkConfig.log_variance_head).
    log_variance_head: bool = False
    # None only for a "torch_linear" log-std head, whose layer draws its
    # bias: the starting std is then the layer's, not one constant.
    log_std_init: Optional[Union[float, str]] = -1.0
    log_std_bounds: Optional[Tuple[float, float]] = LOG_STD_BOUNDS
    # NetworkConfig.log_std_sigmoid_range: the head's output read through a
    # sigmoid scaled onto (low, high), in place of the clip.
    log_std_sigmoid_range: Optional[Tuple[float, float]] = None
    # The output layers' kernel inits (parse_initialization strings or
    # callables, or "torch_linear"), so an agent can start them as its
    # reference code does. None keeps orthogonal(0.01) for the logits (the
    # comment in setup cites it) and a zero kernel for the state-dependent
    # log-std head (std=exp(log_std_init) at init); the mean's is
    # mean_kernel_init below.
    logits_kernel_init: Optional[Union[str, InitializationFunction]] = None
    log_std_kernel_init: Optional[Union[str, InitializationFunction]] = None
    # Mean-head kernel init (a parse_initialization string or a
    # callable). None keeps orthogonal(0.01), a small initial mean.
    # brax PPO uses lecun_uniform for the mean head, which gives an
    # initial mean magnitude ~17x bigger than orthogonal(0.01) --
    # essential for the eval (deterministic mean) action to be non-zero
    # at the start of training. When the mean stays at ~0 (the
    # default), eval = tanh(near_zero) ≈ near_zero and the arm doesn't
    # move; combined with the wide std=1 exploration noise this produces
    # the "train_reward >> eval_reward" pathology on continuous control.
    mean_kernel_init: Optional[Union[str, InitializationFunction]] = None
    # The mean head's output through tanh, so the Gaussian's mean, not its
    # samples, stays in [-1, 1]: APO's reference code's head, xtma/rlpyt
    # (rlpyt/models/pg/mujoco_ff_model.py:23, :40-41,
    # mu_nonlinearity=torch.nn.Tanh).
    tanh_mean: bool = False
    # The input's last context_width columns read through a ContextLayer of
    # this kind (NetworkConfig.context_layer): its first hidden layer on an
    # MLP, its output layers after a CNN (the mean's for continuous actions;
    # the log-std head reads the features alone).
    context_layer: Optional[str] = None
    context_width: int = 0
    # gSDE's head (NetworkConfig.state_dependent_noise, which the GSDE
    # extension sets): a log-std matrix over the last hidden features, each
    # entry starting at log_std_init, in place of the log-std head; the
    # policy is a StateDependentNormal.
    state_dependent_noise: bool = False
    # The (start, stop) columns of the input holding a legal-action mask (the
    # ActionMask feature, ajax.extensions.masking), which a discrete policy
    # applies to its logits; None: every action is legal.
    action_mask_columns: Optional[Tuple[int, int]] = None

    @property
    def reads_context_at_output(self) -> bool:
        return self.context_layer is not None and self.cnn_image_shape is not None

    def setup(self):
        check_log_std_bounds(self.log_std_bounds)
        if self.memory is not None:
            self.memory_cell = MemoryCell(self.memory)
        self.encoder = observation_encoder(self)
        if self.input_embedding:
            self.head = Encoder(
                self.input_architecture, kernel_init=self.encoder_kernel_init
            )
            self.shortcut = shortcut_layer(self)
        self.head_layers = head_layers(
            self.head_architecture, self.head_kernel_init, self.encoder_kernel_init
        )
        # Discrete logits start near 0 (a near-uniform policy) unless
        # logits_kernel_init sets them, as in OpenAI Baselines
        # (common/policies.py:49, init_scale=0.01), CleanRL
        # (ppo.py:115), PureJaxRL (ppo.py:33) and SB3 2.5.0
        # (common/policies.py:620), and like the mean head below.
        if self.continuous:
            if not self.state_dependent_noise:
                check_log_std_head(
                    self.log_std_state_independent,
                    self.log_std_init,
                    self.log_std_kernel_init,
                )
            if self.reads_context_at_output:
                self.mean = ContextLayer(self.context_layer, self.action_dim)
            else:
                self.mean = dense(
                    self.action_dim,
                    self.mean_kernel_init,
                    self.bias_init,
                    orthogonal(0.01),
                    name="mean",
                )
            # The state-dependent head's zero kernel outputs its bias at
            # init: std=exp(log_std_init). The state-independent Param
            # lives outside the encoder so exploration does not couple to
            # the value-estimating features; flax requires it declared in
            # setup() (or an @nn.compact method).
            if self.state_dependent_noise:
                check_state_dependent_noise_head(self)
                self.noise_std = StateDependentNoiseStd(
                    self.action_dim, self.log_std_init, self.log_std_bounds
                )
            elif not self.log_std_state_independent:
                # A float log_std_init is the bias's constant; a string is
                # its initializer (Ni et al.'s uniform, actor.py:118-121).
                bias_init = self.log_std_init
                if isinstance(bias_init, (int, float)):
                    bias_init = constant(bias_init)
                self.log_std = dense(
                    self.action_dim,
                    self.log_std_kernel_init,
                    bias_init,
                    nn.initializers.zeros,
                    name="log_std",
                )
            else:
                self.log_std_param = self.param(
                    "log_std_param",
                    nn.initializers.constant(self.log_std_init),
                    (self.action_dim,),
                )
        elif self.reads_context_at_output:
            self.logits = ContextLayer(self.context_layer, self.action_dim)
        else:
            self.model = nn.Sequential(
                [
                    dense(
                        self.action_dim,
                        self.logits_kernel_init,
                        self.bias_init,
                        orthogonal(0.01),
                    ),
                    distrax.Categorical,
                ],
            )

    def policy_from_features(self, embedding, obs=None) -> distrax.Distribution:
        """The policy at the features of its encoder (and memory block):
        the layers after them. Also read alone, on a shared encoder's
        features computed once for the actor and the critic
        (recurrent.policy_and_values_on_minibatch). obs, the input the
        features were computed from, carries the legal-action mask where
        action_mask_columns is set."""
        context = None
        if self.reads_context_at_output:
            # The CNN encoder joins the context columns after its features.
            width = self.context_width
            embedding, context = embedding[..., :-width], embedding[..., -width:]
        embedding = self.head_layers(embedding)
        if self.continuous:
            if context is None:
                mean = self.mean(embedding)
            else:
                mean = self.mean(embedding, context)
            if self.tanh_mean:
                mean = jnp.tanh(mean)
            if self.state_dependent_noise:
                # SB3 reads the noise off the policy's last hidden layer,
                # latent_pi (common/policies.py:600-603, :705).
                return StateDependentNormal(mean, embedding, self.noise_std(embedding))
            if self.log_std_state_independent:
                log_std = jnp.broadcast_to(self.log_std_param, mean.shape)
            else:
                log_std = self.log_std(embedding)
            if self.log_std_sigmoid_range is not None:
                low, high = self.log_std_sigmoid_range
                log_std = low + (high - low) * jax.nn.sigmoid(log_std)
            elif self.log_std_bounds is not None:
                log_std = jnp.clip(log_std, *self.log_std_bounds)
            std = jnp.exp(0.5 * log_std if self.log_variance_head else log_std)
            return distrax.Normal(mean, std)
        if context is not None:
            policy = distrax.Categorical(self.logits(embedding, context))
        else:
            policy = self.model(embedding)
        if self.action_mask_columns is None:
            return policy
        if obs is None:
            raise ValueError("A masked policy needs the input holding its mask.")
        start, stop = self.action_mask_columns
        return masked_categorical(policy.logits, obs[..., start:stop] > 0.5)

    def __call__(self, obs, hidden_state=None, done=None):
        embedding = self.encoder(obs)
        if self.memory is not None:
            if hidden_state is None or done is None:
                raise ValueError(
                    "Recurrent Actor requires hidden_state and done flags."
                )
            hidden_state, embedding = self.memory_cell(hidden_state, embedding, done)
            if self.input_embedding:
                embedding = self.head(join_after_memory(self, embedding, obs))
            return self.policy_from_features(embedding, obs), hidden_state
        return self.policy_from_features(embedding, obs)


def check_state_dependent_noise_head(actor: "Actor") -> None:
    """gSDE's head replaces the log-std head: refuse the settings that only
    the latter reads, rather than ignore them."""
    if not isinstance(actor.log_std_init, (int, float)):
        raise ValueError("gSDE's log-std matrix starts at a float log_std_init.")
    others = {
        "log_std_kernel_init": actor.log_std_kernel_init,
        "log_std_sigmoid_range": actor.log_std_sigmoid_range,
        "log_variance_head": actor.log_variance_head,
    }
    given = sorted(name for name, value in others.items() if value)
    if given:
        raise ValueError(
            f"gSDE replaces the log-std head, which {', '.join(given)} shape."
        )


class StateDependentNoiseStd(nn.Module):
    """gSDE's exploration std matrix, exp(log_std) with one learned
    log-std per (feature, action), every one starting at log_std_init:
    stable-baselines3 2.9.2's full_std=True, use_expln=False defaults
    (common/policies.py:458-459), its matrix built by proba_distribution_net
    (common/distributions.py:539-543) and read by get_std (:497-501).
    log_std_bounds, when given, clips it as the log-std head's."""

    action_dim: int
    log_std_init: float
    log_std_bounds: Optional[Tuple[float, float]] = None

    @nn.compact
    def __call__(self, latent: jax.Array) -> jax.Array:
        shape = (latent.shape[-1], self.action_dim)
        log_std = self.param("log_std", constant(self.log_std_init), shape)
        if self.log_std_bounds is not None:
            log_std = jnp.clip(log_std, *self.log_std_bounds)
        return jnp.exp(log_std)


class Squashed(nn.Module):
    """actor with its policy bounded by tanh (squash): any
    actor, stochastic or deterministic, feedforward or recurrent. The two
    share one scope, so the parameters are actor's alone."""

    actor: nn.Module
    log_det_eps: float = 0.0  # Squash's: 0 keeps the exact log-det
    sigma_point_mean: bool = False  # Squash's: False, tanh of the latent's mean

    def setup(self):
        nn.share_scope(self, self.actor)

    def __call__(self, *args, **kwargs):
        out = self.actor(*args, **kwargs)
        if isinstance(out, tuple):  # a recurrent actor's (policy, carry)
            policy = squash(out[0], self.log_det_eps, self.sigma_point_mean)
            return (policy, *out[1:])
        return squash(out, self.log_det_eps, self.sigma_point_mean)

    def policy_from_features(
        self, features: jax.Array, obs: Optional[jax.Array] = None
    ) -> distrax.Distribution:
        """actor's policy at its encoder's features, squashed."""
        policy = self.actor.policy_from_features(features, obs)
        return squash(policy, self.log_det_eps, self.sigma_point_mean)


class Critic(Trunk):
    input_architecture: Sequence[Union[str, ActivationFunction]]
    # A recurrent Q-critic's current action: the input's last query_dim
    # features skip the encoder and the memory, which read the rest (the
    # observation and the previous action, action_value_input), and
    # join the memory's output at a head of the encoder's architecture. A
    # queried action never feeds the carry, as in Ni et al. (2022)'s
    # recurrent critic: its memory reads the embedded previous action,
    # reward and observation, and the current action joins its output
    # (pomdp-baselines, recurrent_critic.py:129-139, :165-186).
    query_dim: int = 0
    # The value layer's kernel init (as Actor's output layers'); None keeps
    # orthogonal(1.0).
    value_kernel_init: Optional[Union[str, InitializationFunction]] = None
    # The head's outputs: one value, or a distributional critic's quantiles
    # of the return (TQC's), whose mean __call__ returns.
    n_quantiles: int = 1
    # An output head's width in place of those (NetworkConfig.critic_head's
    # outputs): __call__ returns its raw outputs, which the value readers
    # decode with the train state's head (networks.values.predict_value).
    head_outputs: Optional[int] = None
    # A member of a MultiCritic sharing its encoder (share_encoder): it reads
    # the encoder's features and is its value layer alone, or, for a
    # Q-critic (query_dim), the features with the action through a head of
    # its own architecture, as SAC-AE's critic (the action joins after the
    # encoder).
    reads_features: bool = False

    def setup(self):
        self.head_layers = head_layers(
            self.head_architecture, self.head_kernel_init, self.encoder_kernel_init
        )
        if self.reads_features:
            if self.query_dim or self.input_embedding:
                self.head = Encoder(
                    input_architecture=self.input_architecture,
                    penultimate_normalization=self.penultimate_normalization,
                    kernel_init=self.encoder_kernel_init,
                    layer_norm=self.encoder_layer_norm,
                )
            self.model = dense(
                self.outputs,
                self.value_kernel_init,
                self.bias_init,
                orthogonal(1.0),
            )
            return
        if self.memory is not None:
            self.memory_cell = MemoryCell(self.memory)
            if self.query_dim or self.input_embedding:
                self.head = Encoder(
                    input_architecture=self.input_architecture,
                    kernel_init=self.encoder_kernel_init,
                    layer_norm=self.encoder_layer_norm,
                )
            self.shortcut = shortcut_layer(self)
        self.encoder = observation_encoder(self)
        self.model = dense(
            self.outputs, self.value_kernel_init, self.bias_init, orthogonal(1.0)
        )

    @property
    def outputs(self) -> int:
        """The head's width: its quantiles, or an output head's."""
        if self.head_outputs is None:
            return self.n_quantiles
        return self.head_outputs

    def __call__(self, x: jax.Array, hidden_state=None, done=None):
        """The value: the head's output or the mean of its quantiles; an
        output head's raw outputs (head_outputs)."""
        out = self.quantiles(x, hidden_state, done)
        if self.outputs == 1 or self.head_outputs is not None:
            return out
        if self.memory is None:
            return out.mean(-1, keepdims=True)
        values, hidden_state = out
        return values.mean(-1, keepdims=True), hidden_state

    def quantiles(self, x: jax.Array, hidden_state=None, done=None):
        """The head's n_quantiles outputs (and the carry, with memory)."""
        if self.reads_features:
            if self.query_dim or self.input_embedding:
                x = self.head(x)
            return self.model(self.head_layers(x))
        if self.memory is None:
            return self.model(self.head_layers(self.encoder(x)))
        if hidden_state is None or done is None:
            raise ValueError("Recurrent Critic requires hidden_state and done flags.")
        query = None
        if self.query_dim:
            x, query = x[..., : -self.query_dim], x[..., -self.query_dim :]
        hidden_state, feat = self.memory_cell(hidden_state, self.encoder(x), done)
        if query is not None or self.input_embedding:
            feat = self.head(join_after_memory(self, feat, x, query))
        return self.model(self.head_layers(feat)), hidden_state

    def apply_encoder(self, x: jax.Array) -> jax.Array:
        """The encoder's features alone, without the value head (read by
        ajax.extensions.instrumentation.CriticDiagnostics)."""
        return self.encoder(x)


class MultiCritic(Trunk):
    """Ensemble of num critics, vmapped over a leading parameter axis."""

    input_architecture: Sequence[Union[str, ActivationFunction]]
    num: int = 4
    query_dim: int = 0  # see Critic.query_dim
    value_kernel_init: Optional[Union[str, InitializationFunction]] = None
    n_quantiles: int = 1  # see Critic.n_quantiles
    head_outputs: Optional[int] = None  # see Critic.head_outputs
    # One encoder and memory block for every member, outside the ensemble
    # (NetworkConfig.share_encoder), its parameters under "encoder" and
    # "memory_cell" as the actor's would be; the members are value layers
    # on its features. Its one carry keeps the ensemble layout, with one
    # member: hidden_state leaves are (1, batch, hidden).
    share_encoder: bool = False
    # The shared encoder's layers: the actor's architecture, which the actor
    # reads it with. A Q-critic's members keep input_architecture for their
    # heads over its features and the action. None: input_architecture.
    encoder_architecture: Optional[Sequence[Union[str, ActivationFunction]]] = None

    def setup(self):
        if self.share_encoder:
            if self.memory is not None:
                self.memory_cell = MemoryCell(self.memory)
            self.encoder = observation_encoder(self, self.encoder_architecture)
            self.shortcut = shortcut_layer(self)
        # x (and done) are broadcast across the ensemble; the carry is
        # mapped over its leading (num,) axis so each member evolves its
        # own memory. NOTE: the recurrent in_axes spec matches __call__'s
        # 3-arg signature; apply_encoder (1 arg) is only used by
        # CriticDiagnostics, which therefore needs a feedforward critic.
        member_memory = None if self.share_encoder else self.memory
        in_axes = (None, 0, None) if member_memory is not None else None
        if self._input_per_member:
            # Each member reads its own copy of x on the ensemble axis, so its
            # first Dense layer is a batched matmul like the layers after
            # it. A broadcast x leaves the ensemble axis among layer 0's output
            # columns, and moving it to the front costs XLA a transpose of
            # the activations, their gradient and the kernel gradient each
            # step: about 3% of SAC's GPU kernel time at 1 to 128 seeds
            # (PERFORMANCE_REPORT.md, 2026-12-28).
            in_axes = 0
        # A capture reads each member's own activations (stacked keeps the
        # intermediates per member).
        Vmapped = stacked(
            Critic,
            self.num,
            in_axes=in_axes,
            methods=("__call__", "apply_encoder", "quantiles"),
        )
        # A shared trunk's shortcut is outside the members, as its memory.
        self.ensemble = Vmapped(
            input_architecture=self.input_architecture,
            query_dim=self.query_dim,
            value_kernel_init=self.value_kernel_init,
            n_quantiles=self.n_quantiles,
            head_outputs=self.head_outputs,
            reads_features=self.share_encoder,
            **trunk_options(
                self,
                memory=member_memory,
                shortcut_width=0 if self.share_encoder else self.shortcut_width,
            ),
        )

    def __call__(self, x: jax.Array, hidden_state=None, done=None):
        if self.share_encoder:
            features, hidden_state = self._shared_features(x, hidden_state, done)
            values = self.ensemble(features)
            return values if self.memory is None else (values, hidden_state)
        if self.memory is not None:
            # Returns (values, new_hidden_state): values (num, T, B, 1),
            # hidden leaves (num, B, hidden).
            return self.ensemble(x, hidden_state, done)
        return self.ensemble(self._per_member(x))

    def quantiles(self, x: jax.Array, hidden_state=None, done=None):
        """Every member's quantiles, the ensemble axis first."""
        if self.share_encoder:
            features, hidden_state = self._shared_features(x, hidden_state, done)
            quantiles = self.ensemble.quantiles(features)
            return quantiles if self.memory is None else (quantiles, hidden_state)
        if self.memory is not None:
            return self.ensemble.quantiles(x, hidden_state, done)
        return self.ensemble.quantiles(self._per_member(x))

    @property
    def _input_per_member(self) -> bool:
        """Whether the members read x on the ensemble axis: a feedforward
        critic with its own dense encoder per member. A CNN's convolution
        batches differently and is left as it was (not measured)."""
        return (
            not self.share_encoder
            and self.memory is None
            and self.cnn_image_shape is None
            and not getattr(self, "input_embedding", ())
        )

    def _per_member(self, x: jax.Array) -> jax.Array:
        """x, one copy per member on a leading axis when the members read
        it there (_input_per_member)."""
        if not self._input_per_member:
            return x
        return jnp.broadcast_to(x, (self.num, *x.shape))

    def _shared_features(self, x: jax.Array, hidden_state, done) -> tuple:
        """The shared encoder's features at x, through the memory block if
        there is one, and the memory's next carry (None without one). A
        Q-critic's action (the last query_dim inputs) skips the encoder and
        the memory and joins their features, so asking about another action
        never changes the memory (Critic.query_dim)."""
        action = None
        if self.query_dim:
            x, action = x[..., : -self.query_dim], x[..., -self.query_dim :]
        features = self.encoder(x)
        if self.memory is not None:
            if hidden_state is None or done is None:
                raise ValueError(
                    "Recurrent Critic requires hidden_state and done flags."
                )
            carry = jax.tree.map(lambda leaf: leaf[0], hidden_state)
            carry, features = self.memory_cell(carry, features, done)
            hidden_state = jax.tree.map(lambda leaf: leaf[None], carry)
        return join_after_memory(self, features, x, action), hidden_state

    def encode(self, x: jax.Array) -> jax.Array:
        """The shared encoder's features at x (share_encoder, without
        memory), which values_from_features and the actor's
        policy_from_features read: one pass for both networks
        (recurrent.policy_and_values_on_minibatch)."""
        return self._shared_features(x, None, None)[0]

    def values_from_features(self, features: jax.Array) -> jax.Array:
        """Every member's value at the shared encoder's features (encode)."""
        return self.ensemble(features)

    def apply_encoder_ensemble(self, x: jax.Array) -> jax.Array:
        """Per-ensemble-member encoder features, shape (num, ..., d)
        (ajax.extensions.instrumentation.CriticDiagnostics); a
        shared encoder's, on an ensemble axis of one."""
        if self.share_encoder:
            if self.query_dim:
                x = x[..., : -self.query_dim]
            return self.encoder(x)[None]
        return self.ensemble.apply_encoder(self._per_member(x))


def check_context_layer(
    network_config: NetworkConfig,
    extra_obs_dim: int,
    memory: Optional[MemoryConfig],
    actor: Optional[nn.Module],
) -> None:
    """Refuses a context layer (NetworkConfig.context_layer) the actor cannot
    build: it reads the columns the agent appends to its observation, in the
    Actor this module builds, its first layer before any memory or after a
    CNN with no memory between them."""
    kind = network_config.context_layer
    if kind is None:
        return
    if kind not in CONTEXT_LAYERS:
        raise ValueError(f"context_layer is one of {CONTEXT_LAYERS}, got {kind!r}.")
    if extra_obs_dim == 0:
        raise ValueError(
            "A context layer reads the columns the agent appends to its"
            " observation (extra_obs_dim); this agent appends none."
        )
    unsupported = {
        "a prebuilt actor": actor is not None,
        "a PID actor": isinstance(network_config.actor_architecture, PIDPolicy),
        "a shared encoder": network_config.share_encoder,
        "an input embedding": bool(network_config.input_embedding),
        "memory after a CNN": memory is not None
        and network_config.cnn_image_shape is not None,
    }
    for name, present in unsupported.items():
        if present:
            raise ValueError(f"A context layer does not support {name}.")


def check_share_encoder(
    network_config: NetworkConfig, action_value: bool, observers: Sequence = ()
) -> None:
    """Refuse a shared encoder (network_config.share_encoder) the
    networks cannot have, the run's observation features being
    observers."""
    if not network_config.share_encoder:
        return
    if isinstance(network_config.actor_architecture, PIDPolicy):
        raise ValueError("share_encoder needs an encoder: a PID actor has none.")
    memory = network_config.memory is not None
    if action_value and memory and not reads_previous_action(observers):
        raise ValueError(
            "A memory shared with a Q-critic reads the previous action, as the"
            " critic's does (Ni et al. 2022), so the actor must read it too:"
            " add PreviousAction() (ajax.extensions.observe) to the extensions."
        )
    architectures = (
        network_config.actor_architecture,
        network_config.critic_architecture,
    )
    if any("batchrenorm" in architecture for architecture in architectures):
        raise ValueError(
            "A shared encoder's running statistics are the critic's, which the"
            " actor's own training pass would also move: share_encoder takes no"
            " 'batchrenorm' layer."
        )
    if action_value:
        # The encoder is the actor's architecture; the critic's own layers
        # read its features with the action.
        return
    if network_config.cnn_image_shape is None and tuple(
        network_config.actor_architecture
    ) != tuple(network_config.critic_architecture):
        raise ValueError(
            "With share_encoder one encoder reads for both networks, so"
            " actor_architecture and critic_architecture must be the same, got"
            f" {network_config.actor_architecture} and"
            f" {network_config.critic_architecture}."
        )


def embedding_parts(
    network_config: NetworkConfig, env_config: EnvironmentConfig, extra_obs_dim: int
) -> EmbeddingParts:
    """network_config.input_embedding as the networks read it
    (EmbeddingParts): each part's columns in the observation with
    its features (env_config.observers); the "observation" part takes
    every column no other part names."""
    if not network_config.input_embedding:
        return ()
    if network_config.memory is None:
        raise ValueError(
            "input_embedding is Ni et al.'s layout around a memory block: it"
            " needs memory."
        )
    if network_config.cnn_image_shape is not None or extra_obs_dim:
        raise ValueError(
            "input_embedding reads flat observations with their features alone:"
            " no CNN, no command appended."
        )
    env_width = get_state_action_shapes(env_config.env)[0][-1]
    layout = observation_layout(env_width, env_config.observers, env_config)
    named: dict[str, Tuple[int, int]] = {}
    for name, _ in network_config.input_embedding:
        if name == "observation":
            continue
        try:
            columns = layout.slice(name)
        except KeyError as error:
            raise ValueError(
                f"input_embedding's part {name!r} is an observation feature's"
                " columns: add the feature (ajax.extensions.observe) to the"
                " extensions."
            ) from error
        named[name] = (columns.start, columns.stop)
    rest = []
    start = 0
    for begin, end in sorted(named.values()):
        if begin > start:
            rest.append((start, begin))
        start = end
    if start < layout.width:
        rest.append((start, layout.width))
    parts = []
    for name, width in network_config.input_embedding:
        ranges = tuple(rest) if name == "observation" else (named[name],)
        parts.append((name, ranges, width))
    return tuple(parts)


def previous_step_columns(env_config: EnvironmentConfig) -> Tuple[Tuple[int, int], ...]:
    """The observation's columns the PreviousAction and PreviousReward
    features append (those reading the previous action or reward), as
    (start, stop) ranges."""
    env_width = get_state_action_shapes(env_config.env)[0][-1]
    layout = observation_layout(env_width, env_config.observers, env_config)
    columns = []
    for feature in env_config.observers:
        if getattr(feature, "reads_previous_action", False) or getattr(
            feature, "reads_previous_reward", False
        ):
            found = layout.slice(feature.name)
            columns.append((found.start, found.stop))
    return tuple(columns)


def action_mask_columns(env_config: EnvironmentConfig) -> Optional[Tuple[int, int]]:
    """The (start, stop) observation columns of the legal-action mask a
    feature appends (one with masks_actions, ajax.extensions.masking); None
    without one."""
    masks = [f for f in env_config.observers if getattr(f, "masks_actions", False)]
    if not masks:
        return None
    if len(masks) > 1:
        raise ValueError("One legal-action mask at most: the policy reads one.")
    env_width = get_state_action_shapes(env_config.env)[0][-1]
    layout = observation_layout(env_width, env_config.observers, env_config)
    found = layout.slice(masks[0].name)
    return (found.start, found.stop)


def with_torch_linear_layers(network_args: NetworkConfig) -> NetworkConfig:
    """network_args with every dense layer, and a CNN's, at torch
    nn.Linear's default init (TORCH_LINEAR, which draws the biases too), as
    Stable-Baselines3 leaves its networks with ortho_init=False. A memory
    block and a learned log-std parameter, gSDE's matrix too, keep their
    own; the layers' parameters keep their shapes and paths."""
    kernels: dict[str, Any] = dict.fromkeys(
        (
            "encoder_kernel_init",
            "mean_kernel_init",
            "logits_kernel_init",
            "value_kernel_init",
            "head_kernel_init",
        ),
        TORCH_LINEAR,
    )
    cnn = network_args.cnn_spec
    if cnn is not None:
        kernels["cnn_spec"] = cnn._replace(kernel_init=TORCH_LINEAR)
    gsde = network_args.state_dependent_noise
    if not (network_args.log_std_state_independent or gsde):
        # A log-std head is a dense layer too, its start then the layer's.
        # gSDE's matrix replaces it and is a parameter, which SB3 starts at
        # log_std_init whatever ortho_init (proba_distribution_net).
        kernels.update(log_std_kernel_init=TORCH_LINEAR, log_std_init=None)
    return network_args.replace(actor_bias_init=None, critic_bias_init=None, **kernels)


def get_initialized_actor_critic(
    key: jax.Array,
    env_config: EnvironmentConfig,
    actor_optimizer_config: OptimizerConfig,
    critic_optimizer_config: OptimizerConfig,
    network_config: NetworkConfig,
    continuous: bool = False,
    action_value: bool = False,
    squash: bool = False,
    num_critics: int = 4,
    extra_obs_dim: int = 0,
    actor: Optional[nn.Module] = None,
    members: int = 1,
) -> Tuple[LoadedTrainState, LoadedTrainState]:
    """
    Create actor and critic networks, their initializers and log-std head
    as network_config sets them; a prebuilt actor (TD3's
    deterministic one) replaces the Actor built here. The squash
    argument wraps a continuous actor in Squashed (a discrete actor keeps
    its Categorical).

    extra_obs_dim: dimensions the agent appends to obs at run time (UDRL's
    command), so the network is initialised on the input width it will be
    fed; the observation features (env_config.observers) join them.

    A PIDPolicy as network_config.actor_architecture makes the
    actor a PIDActor (see ajax.modules.pid_actor). The
    actions are the policy's (ajax.controller.policy_action_dim:
    gain mode's gains).

    With network_config.share_encoder the two read one encoder (and
    memory block): the critic's, which its optimiser steps; the actor's
    state holds its heads and a copy of it (shared_params).
    """
    check_share_encoder(network_config, action_value, env_config.observers)
    action_dim = policy_action_dim(env_config)

    memory = parse_memory_config(network_config.memory)
    check_context_layer(network_config, extra_obs_dim, memory, actor)
    parts = embedding_parts(network_config, env_config, extra_obs_dim)
    actor_shortcut, critic_shortcut = network_config.shortcut_widths

    # A CNN critic is only valid for state-value critics; an action-value
    # critic (SAC's Q(s,a)) keeps the MLP.
    cnn_image_shape = network_config.cnn_image_shape
    critic_cnn_image_shape = None if action_value else cnn_image_shape
    # Dims appended to the env's observation at run time: UDRL's command
    # and the observation features. A CNN passes them through after the
    # convolutions, with the env's own trailing dims, the same way in the
    # actor and the critic.
    obs_extra = extra_obs_dim + feature_width(env_config)  # with the features
    # What the actor's and the critics' trunks share; their bias inits,
    # image shapes and shortcuts are their own.
    trunk: dict[str, Any] = {
        "penultimate_normalization": network_config.penultimate_normalization,
        "encoder_kernel_init": network_config.encoder_kernel_init,
        "encoder_layer_norm": network_config.encoder_layer_norm,
        "compute_dtype": network_config.compute_dtype,
        "cnn_extra_obs_dim": network_config.cnn_extra_obs_dim + obs_extra,
        "cnn_spec": network_config.cnn_spec,
        "memory": memory,
        "head_architecture": network_config.head_architecture,
        "head_kernel_init": network_config.head_kernel_init,
        "input_embedding": parts,
        "embedding_kernel_init": network_config.embedding_kernel_init,
    }

    mask_columns = action_mask_columns(env_config)
    if mask_columns is not None and (continuous or actor is not None):
        # The mask acts on the logits of the Actor built below; a prebuilt or
        # continuous actor has none, and would act unmasked.
        raise ValueError("A legal-action mask needs a discrete policy over logits.")
    if actor is not None:
        pass
    elif isinstance(network_config.actor_architecture, PIDPolicy):
        check_pid_actor(continuous, memory)
        if network_config.head_architecture:
            raise ValueError(
                "A PID actor has no layers to put head_architecture"
                f" {tuple(network_config.head_architecture)} after: pass"
                " head_architecture=(), or hidden layers as actor_architecture."
            )
        # The agent's mean and log-std settings (kernel inits, log_std_init)
        # are for its Gaussian MLP actor's head, often its reference code's:
        # the PID actor in its place has one learned log-std parameter and
        # always starts it at its own PID_LOG_STD_INIT, whatever the agent.
        if network_config.state_dependent_noise:
            raise ValueError("gSDE reads hidden features a PID actor does not have.")
        policy = network_config.actor_architecture
        actor = PIDActor(
            policy=policy,
            action_dim=action_dim,
            tanh_mean=network_config.tanh_mean,
            log_std_bounds=network_config.log_std_bounds,
            terms_at=pid_terms_at(env_config, policy.n_errors),
        )
    else:
        actor = Actor(
            input_architecture=network_config.actor_architecture,
            action_dim=action_dim,
            continuous=continuous,
            bias_init=network_config.actor_bias_init,
            cnn_image_shape=cnn_image_shape,
            shortcut_width=actor_shortcut,
            log_std_state_independent=network_config.log_std_state_independent,
            log_variance_head=network_config.log_variance_head,
            log_std_init=network_config.log_std_init,
            log_std_bounds=network_config.log_std_bounds,
            log_std_sigmoid_range=network_config.log_std_sigmoid_range,
            mean_kernel_init=network_config.mean_kernel_init,
            logits_kernel_init=network_config.logits_kernel_init,
            log_std_kernel_init=network_config.log_std_kernel_init,
            tanh_mean=network_config.tanh_mean,
            context_layer=network_config.context_layer,
            context_width=extra_obs_dim,
            state_dependent_noise=network_config.state_dependent_noise,
            action_mask_columns=mask_columns,
            **trunk,
        )
    if squash and continuous:  # a discrete policy has no range to bound
        actor = Squashed(
            actor,
            network_config.squash_log_det_eps,
            network_config.squash_sigma_point_mean,
        )
    # A shared encoder is the actor's (check_share_encoder refuses a PID actor).
    actor_architecture = network_config.actor_architecture
    shared_architecture = (
        None
        if isinstance(actor_architecture, PIDPolicy) or not network_config.share_encoder
        else actor_architecture
    )
    # The critics read one encoder when the actor shares it too.
    members_share = network_config.share_encoder or network_config.critics_share_encoder
    critic = MultiCritic(
        input_architecture=network_config.critic_architecture,
        num=num_critics,
        bias_init=network_config.critic_bias_init,
        cnn_image_shape=critic_cnn_image_shape,
        shortcut_width=critic_shortcut,
        # The action joins after a recurrent or a shared encoder.
        query_dim=(
            action_dim if action_value and (memory is not None or members_share) else 0
        ),
        value_kernel_init=network_config.value_kernel_init,
        n_quantiles=network_config.critic_quantiles,
        head_outputs=getattr(network_config.critic_head, "outputs", None),
        share_encoder=members_share,
        encoder_architecture=shared_architecture,
        **trunk,
    )

    actor_tx = tx_from_config(actor_optimizer_config)
    # The critics' optimiser, an ensemble's, is laid out for the members
    # trained at once (moments_by_size); the actor is one network.
    critic_tx = tx_from_config(
        critic_optimizer_config, per_member=True, members=members
    )
    actor_key, critic_key = jax.random.split(key)

    observation_shape, action_shape = get_state_action_shapes(env_config.env)

    if obs_extra > 0:
        _obs_shape = list(observation_shape)
        _obs_shape[-1] += obs_extra
        observation_shape = tuple(_obs_shape)

    # Flax network.init only reads init_x's shape, so a batch of 1 does:
    # n_envs rows would allocate an n_envs-times larger zero tensor for
    # nothing, which matters with many envs or image observations.
    init_obs = jnp.zeros((1, *observation_shape))
    if env_config.policy_action_dim is not None:
        action_shape = (env_config.policy_action_dim,)
    init_action = jnp.zeros((1, *action_shape))

    actor_state = init_network_state(
        init_x=init_obs,
        network=actor,
        key=actor_key,
        tx=actor_tx,
        memory=memory,
        n_envs=env_config.n_envs,
    )
    # A recurrent Q-critic's memory reads the action taken before each
    # observation: in the observation where it carries it (PreviousAction),
    # else appended to it.
    in_observation = reads_previous_action(env_config.observers)
    appends_previous_action = action_value and memory is not None and not in_observation
    critic_state = init_network_state(
        init_x=(
            action_value_input(
                init_obs, init_action, init_action if appends_previous_action else None
            )
            if action_value
            else init_obs
        ),
        network=critic,
        key=critic_key,
        tx=critic_tx,
        memory=memory,
        n_envs=env_config.n_envs,
    )
    critic_state = critic_state.replace(
        critic_head=network_config.critic_head,
        previous_action_in_observation=in_observation,
        previous_step_columns=(
            previous_step_columns(env_config) if memory is not None else ()
        ),
    )
    if network_config.share_encoder:
        if "encoder" not in actor_state.params["params"]:
            raise ValueError(
                "share_encoder needs an actor reading its observations through"
                f" an encoder; {type(actor).__name__} has none."
            )
        actor_state = borrow_encoder(
            actor_state, shared_encoder_params(critic_state.params)
        )
    return actor_state, critic_state


def get_initialized_critic(
    key: jax.Array,
    env_config: EnvironmentConfig,
    critic_optimizer_config: OptimizerConfig,
    network_config: NetworkConfig,
    num_critics: int = 2,
    extra_obs_dim: int = 0,
) -> LoadedTrainState:
    """Initialize a standalone critic network (no actor). Same architecture as
    the online critic so predict_value can be called on its params directly.
    Always feedforward: its one reader (MCPretrain's frozen expert critic)
    only calls predict_value."""
    critic = MultiCritic(
        input_architecture=network_config.critic_architecture,
        penultimate_normalization=network_config.penultimate_normalization,
        encoder_layer_norm=network_config.encoder_layer_norm,
        num=num_critics,
        head_architecture=network_config.head_architecture,
    )

    critic_tx = tx_from_config(critic_optimizer_config, per_member=True)

    observation_shape, action_shape = get_state_action_shapes(env_config.env)

    obs_extra = extra_obs_dim + feature_width(env_config)  # with the features
    if obs_extra > 0:
        _obs_shape = list(observation_shape)
        _obs_shape[-1] += obs_extra
        observation_shape = tuple(_obs_shape)

    init_obs = jnp.zeros((1, *observation_shape))
    init_action = jnp.zeros((1, *action_shape))

    return init_network_state(
        init_x=jnp.hstack([init_obs, init_action]),
        network=critic,
        key=key,
        tx=critic_tx,
        n_envs=env_config.n_envs,
    )


def init_network_carry(network, memory: MemoryConfig, key: jax.Array, batch_size: int):
    """Fresh carry for network. Ensembles (modules exposing num)
    get one carry per member, stacked on a leading (num,) axis; members
    sharing one memory block (MultiCritic.share_encoder) have one carry,
    on an axis of one."""
    carry = init_carry(memory, key, batch_size)
    num = getattr(network, "num", None)
    if getattr(network, "share_encoder", False):
        num = 1
    if num is not None:
        carry = jax.tree.map(lambda x: jnp.repeat(x[None], num, axis=0), carry)
    return carry


def init_network_state(
    init_x: jax.Array,
    network: nn.Module,
    key: jax.Array,
    tx: optax.GradientTransformation,
    n_envs: int = 1,
    memory: Optional[MemoryConfig] = None,
) -> LoadedTrainState:
    """Initialise network on init_x into a LoadedTrainState.

    With a memory config the network is recurrent: it is initialised on
    a single-step time-major sequence and the state carries a fresh carry
    batch-sized to n_envs.
    """
    if memory is None:
        variables = dict(network.init(key, init_x))
        hidden_state = None
    else:
        # The parameters initialise on key as without memory, so a layer
        # both networks have starts from the same weights; the carry draws
        # on a key derived from it.
        carry_key = derive_key(key, "memory_carry")
        # The live carry is batch-sized to n_envs; the init forward pass
        # uses a carry matching init_x's (possibly smaller) batch — param
        # shapes don't depend on the batch dim, so init with batch=1 obs
        # (see get_initialized_actor_critic) stays cheap.
        hidden_state = init_network_carry(network, memory, carry_key, n_envs)
        init_carry_batch = init_network_carry(
            network, memory, carry_key, init_x.shape[0]
        )
        variables = dict(
            network.init(
                key,
                init_x[None, ...],
                hidden_state=init_carry_batch,
                done=jnp.zeros((1, init_x.shape[0]), dtype=bool),
            )
        )
    # Running statistics (BatchRenorm's) live apart from the trained params.
    batch_stats = variables.pop("batch_stats", None)
    params: FrozenDict[str, Any] = FrozenDict(variables)
    return LoadedTrainState.create(
        params=params,
        tx=tx,
        apply_fn=network.apply,
        hidden_state=hidden_state,
        recurrent=memory is not None,
        target_params=params,
        batch_stats=None if batch_stats is None else FrozenDict(batch_stats),
    )

"""TD-JEPA's networks: an encoder with its ensemble of predictors; the
task-conditioned policy is ajax.zero_shot's. docs/algorithms/tdjepa.md gives
the layers' sources."""

from __future__ import annotations

import math

import flax.linen as nn
import jax
from flax.linen.initializers import orthogonal

from ajax.latent import BranchedPredictor
from ajax.networks.ensembles import stacked
from ajax.networks.networks import Encoder

# Shared with the other zero-shot agents; TDJEPA.py and its tests import them from here.
from ajax.networks.utils import TORCH_LAYER_NORM, output_width  # noqa: F401
from ajax.zero_shot.networks import TaskConditionedActor  # noqa: F401

#: The predictors' output-layer bias, (members, width) in an
#: EncoderAndPredictor's parameters: a path suffix for
#: OptimizerConfig.rate_scales, which an extension's optimizer_settings
#: reaches as the critic's (TDJEPA.init).
PREDICTOR_OUTPUT_BIAS = "predictor/net/head/bias"


class SuccessorFeatures(nn.Module):
    """One member of a predictor: the latent read with the action and with
    the task vector (ajax.latent.BranchedPredictor), a hidden layer and a
    linear output, orthogonal at gain sqrt 2 as the reference's parallel
    layers."""

    embedding: tuple[str, ...]
    hidden: tuple[str, ...]
    features: int

    def setup(self) -> None:
        init = orthogonal(math.sqrt(2.0))
        self.net = BranchedPredictor(
            condition_embedding=Encoder(self.embedding, kernel_init=init),
            action_embedding=Encoder(self.embedding, kernel_init=init),
            trunk=Encoder(self.hidden, kernel_init=init),
            head=nn.Dense(self.features, kernel_init=init),
        )

    def __call__(
        self, latent: jax.Array, action: jax.Array, task: jax.Array
    ) -> jax.Array:
        return self.net(latent, action, task)

    def head_features(
        self, latent: jax.Array, action: jax.Array, task: jax.Array
    ) -> jax.Array:
        """The hidden features the linear output reads."""
        return self.net.head_features(latent, action, task)


class EncoderAndPredictor(nn.Module):
    """An encoder (phi or psi) and its ensemble of predictors, which read
    its latent; parameters under ``encoder`` and ``predictor``, the
    members' on a leading axis."""

    encoder_architecture: tuple[str, ...]
    embedding: tuple[str, ...]
    hidden: tuple[str, ...]
    features: int
    members: int

    def setup(self) -> None:
        self.encoder = Encoder(self.encoder_architecture, kernel_init=orthogonal(1.0))
        self.predictor = stacked(
            SuccessorFeatures, self.members, methods=("__call__", "head_features")
        )(self.embedding, self.hidden, self.features)

    def encode(self, obs: jax.Array) -> jax.Array:
        return self.encoder(obs)

    def predict(
        self, latent: jax.Array, action: jax.Array, task: jax.Array
    ) -> jax.Array:
        return self.predictor(latent, action, task)

    def head_features(
        self, latent: jax.Array, action: jax.Array, task: jax.Array
    ) -> jax.Array:
        """Each member's hidden features, which its output layer reads
        (members, batch, width): predict is head_features times each
        member's kernel plus its bias (PREDICTOR_OUTPUT_BIAS)."""
        return self.predictor.head_features(latent, action, task)

    def __call__(self, obs: jax.Array, action: jax.Array, task: jax.Array) -> jax.Array:
        return self.predict(self.encode(obs), action, task)

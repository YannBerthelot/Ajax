"""TD-JEPA's networks: an encoder with its ensemble of predictors, and the
task-conditioned policy. docs/algorithms/tdjepa.md gives the layers'
sources."""

from __future__ import annotations

import math

import flax.linen as nn
import jax
import jax.numpy as jnp
from flax.linen.initializers import orthogonal

from ajax.latent import BranchedPredictor
from ajax.networks.distributions import Deterministic
from ajax.networks.ensembles import stacked
from ajax.networks.networks import Encoder

#: torch's LayerNorm (epsilon 1e-5, two-pass variance), the reference's.
TORCH_LAYER_NORM = "layernorm(1e-5, two_pass=True)"
#: The predictors' output-layer bias, (members, width) in an
#: EncoderAndPredictor's parameters: a path suffix for
#: OptimizerConfig.rate_scales, which an extension's optimizer_settings
#: reaches as the critic's (TDJEPA.init).
PREDICTOR_OUTPUT_BIAS = "predictor/net/head/bias"


def output_width(architecture: tuple[str, ...]) -> int:
    """The width of an architecture's last Dense layer."""
    return int(
        next(str(layer) for layer in reversed(architecture) if str(layer).isnumeric())
    )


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


class TaskConditionedActor(nn.Module):
    """pi(phi(s), z): the policy on the state encoder's latent with the task
    vector, a tanh mean. It reads an observation with the task vector
    appended, phi held constant: phi's parameters are the state encoder's,
    which the training loop copies here (LoadedTrainState.shared_params)."""

    encoder_architecture: tuple[str, ...]
    embedding: tuple[str, ...]
    hidden: tuple[str, ...]
    action_dim: int
    task_dim: int

    def setup(self) -> None:
        init = orthogonal(1.0)
        self.encoder = Encoder(self.encoder_architecture, kernel_init=init)
        self.policy = BranchedPredictor(
            condition_embedding=Encoder(self.embedding, kernel_init=init),
            action_embedding=Encoder(self.embedding, kernel_init=init),
            trunk=Encoder(self.hidden, kernel_init=init),
            head=nn.Dense(self.action_dim, kernel_init=init),
        )

    def from_latent(self, latent: jax.Array, task: jax.Array) -> Deterministic:
        return Deterministic(jnp.tanh(self.policy(latent, condition=task)))

    def __call__(self, obs_and_task: jax.Array) -> Deterministic:
        obs, task = (
            obs_and_task[..., : -self.task_dim],
            obs_and_task[..., -self.task_dim :],
        )
        return self.from_latent(jax.lax.stop_gradient(self.encoder(obs)), task)

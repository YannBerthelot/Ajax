"""The task-conditioned policy of the zero-shot agents (TD-JEPA, FB)."""

from __future__ import annotations

import flax.linen as nn
import jax
import jax.numpy as jnp
from flax.linen.initializers import orthogonal

from ajax.latent import BranchedPredictor
from ajax.networks.distributions import Deterministic
from ajax.networks.networks import Encoder


class TaskConditionedActor(nn.Module):
    """pi(phi(s), z): the policy on a state encoder's latent with the task
    vector, a tanh mean, its two embeddings the forward-backward networks'
    (ajax.latent.BranchedPredictor; Touati, Rapin and Ollivier, ICLR 2023,
    App. G.2). It reads an observation with the task vector appended, phi
    held constant: TD-JEPA's phi is its state encoder's, which the training
    loop copies here (LoadedTrainState.shared_params); with no encoder
    (``encoder_architecture=()``, FB's) phi is the observation itself."""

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


__all__ = ["TaskConditionedActor"]

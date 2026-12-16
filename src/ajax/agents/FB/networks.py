"""The forward-backward networks: the backward map B, the forward map F
with its members, and the task-conditioned policy (ajax.zero_shot's, on the
raw observation). docs/algorithms/fb.md gives the layers' sources."""

from __future__ import annotations

import flax.linen as nn
import jax
from flax.linen.initializers import orthogonal

from ajax.latent import BranchedPredictor
from ajax.networks.ensembles import stacked
from ajax.networks.networks import Encoder
from ajax.zero_shot.networks import TaskConditionedActor

#: Every layer starts orthogonal at gain 1, its bias 0 (the reference's
#: weight_init).
INIT = orthogonal(1.0)


class ForwardBackward(nn.Module):
    """B(s) and F(s, a, z), parameters under ``backward_map`` and
    ``forward_map``. F reads the observation with the action in one
    embedding and with the task vector in another
    (ajax.latent.BranchedPredictor); its members share those embeddings and
    each has its own layers after them (members on a leading axis)."""

    backward_architecture: tuple[str, ...]
    embedding: tuple[str, ...]
    hidden: tuple[str, ...]
    features: int
    members: int

    def setup(self) -> None:
        self.backward_map = Encoder(self.backward_architecture, kernel_init=INIT)
        head = (*self.hidden, str(self.features))
        self.forward_map = BranchedPredictor(
            condition_embedding=Encoder(self.embedding, kernel_init=INIT),
            action_embedding=Encoder(self.embedding, kernel_init=INIT),
            trunk=Encoder((), kernel_init=INIT),
            head=stacked(Encoder, self.members)(head, kernel_init=INIT),
        )

    def backward(self, obs: jax.Array) -> jax.Array:
        """B(s) [..., d]."""
        return self.backward_map(obs)

    def forward(self, obs: jax.Array, action: jax.Array, task: jax.Array) -> jax.Array:
        """F(s, a, z) [members, ..., d]."""
        return self.forward_map(obs, action, task)

    def __call__(self, obs: jax.Array, action: jax.Array, task: jax.Array) -> jax.Array:
        self.backward(obs)
        return self.forward(obs, action, task)


def task_policy(
    embedding: tuple[str, ...],
    hidden: tuple[str, ...],
    action_dim: int,
    task_dim: int,
) -> TaskConditionedActor:
    """pi(s, z): the zero-shot agents' policy with no state encoder, so it
    reads the observation itself (the reference's actor, which has the same two
    embeddings, layers and tanh mean)."""
    return TaskConditionedActor((), embedding, hidden, action_dim, task_dim)

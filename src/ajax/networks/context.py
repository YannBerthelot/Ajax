"""Layers whose context input sets how they read their features.

Srivastava et al. (2019) condition Upside-Down RL's behaviour function on its
command through "fast weights": plain concatenation gave inconsistent results
(Sec. 3, App. C). They used the two simplest forms, gated and bilinear, at the
first layer of an MLP and at the last layer of a CNN. The authors' LunarLander
notebook builds them as FastWeightLayer and starts every Dense layer in them
orthogonal (gain 1) with zero biases (ProductNetwork.init_params, init_hyper).
Nothing here knows about commands: the context is any input columns.
"""

from __future__ import annotations

from typing import Any, Optional

import flax.linen as nn
import jax
import jax.numpy as jnp
from flax.linen.initializers import orthogonal

from ajax.types import ActivationFunction

#: The context layers make_actor_critic builds (NetworkConfig.context_layer).
CONTEXT_LAYERS = ("bilinear", "gated")


class ContextLayer(nn.Module):
    """units outputs from features o and context c (App. C):

    - gated: y = f(V o + q) * sigmoid(U c + p);
    - bilinear: y = f(W o + b), W = U c + p reshaped to (o's width, units),
      b = V c + q.

    f is ``activation``; None leaves it out, as an output layer has none.
    """

    kind: str
    units: int
    activation: Optional[ActivationFunction] = None
    dtype: Optional[Any] = None

    @nn.compact
    def __call__(self, features: jax.Array, context: jax.Array) -> jax.Array:
        if self.kind not in CONTEXT_LAYERS:
            raise ValueError(
                f"A context layer is one of {CONTEXT_LAYERS}, got {self.kind!r}."
            )
        init = orthogonal(1.0)
        if self.kind == "gated":
            outputs = nn.Dense(
                self.units, kernel_init=init, dtype=self.dtype, name="features"
            )(features)
            if self.activation is not None:
                outputs = self.activation(outputs)
            gate = nn.Dense(
                self.units, kernel_init=init, dtype=self.dtype, name="gate"
            )(context)
            return outputs * nn.sigmoid(gate)
        width = features.shape[-1]
        weights = nn.Dense(
            width * self.units, kernel_init=init, dtype=self.dtype, name="weights"
        )(context)
        weights = weights.reshape(*context.shape[:-1], width, self.units)
        bias = nn.Dense(self.units, kernel_init=init, dtype=self.dtype, name="bias")(
            context
        )
        outputs = jnp.einsum("...i,...ij->...j", features, weights) + bias
        if self.activation is not None:
            outputs = self.activation(outputs)
        return outputs

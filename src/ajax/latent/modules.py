"""Encoders and predictors of latent states, composed from any trunk and head.

A latent model reads observations through an encoder and predicts latent
states with a predictor. Both are a trunk (hidden layers) followed by a head
(the layer to the latent and its normalisation). The agent picks the layers
and passes them in; these modules fix only the inputs and the order they are
read in. Their parameters sit under ``trunk`` and ``head``.

* :class:`LatentEncoder`: an observation and an optional condition (a task
  embedding, say) to a latent: TD-MPC2's encoder ``h``.
* :class:`LatentPredictor`: a latent, an optional condition and an optional
  action, concatenated, to a latent: TD-MPC2's latent dynamics ``d``.
* :class:`BranchedPredictor`: the same inputs, read by two embeddings, one of
  the latent with the action, one of the latent with the condition, before
  the trunk: the forward-backward networks' successor features and policy,
  and TD-JEPA's predictors and actor.

Pass the layers when the parent module is built, in its ``setup``; flax
adopts them under the field names::

    self.encoder = LatentEncoder(trunk=NormedMLP.tdmpc2(1, 256), head=head)
"""

from __future__ import annotations

from typing import Optional

import flax.linen as nn
import jax
import jax.numpy as jnp


def concat_inputs(
    x: jax.Array,
    condition: Optional[jax.Array] = None,
    action: Optional[jax.Array] = None,
) -> jax.Array:
    """``[x, condition, action]`` with the absent parts left out.

    The condition ``[..., C]`` is broadcast over the leading axes of ``x``,
    so one task embedding serves a whole horizon and batch (TD-MPC2,
    ``nicklashansen/tdmpc2@5f6fade``, ``world_model.py:78-120``).
    """
    parts = [x]
    if condition is not None:
        parts.append(jnp.broadcast_to(condition, (*x.shape[:-1], condition.shape[-1])))
    if action is not None:
        parts.append(action)
    return jnp.concatenate(parts, axis=-1)


class LatentEncoder(nn.Module):
    """``head(trunk([obs, condition]))``: an observation to a latent state.

    ``head`` None returns the trunk's output.
    """

    trunk: nn.Module
    head: Optional[nn.Module] = None

    def __call__(
        self, obs: jax.Array, condition: Optional[jax.Array] = None
    ) -> jax.Array:
        x = self.trunk(concat_inputs(obs, condition))
        return x if self.head is None else self.head(x)


class LatentPredictor(nn.Module):
    """``head(trunk([z, condition, action]))``: a latent state's prediction.

    One step of latent dynamics when the head maps to the latent space, a
    multi-step prediction when it is trained so (a successor feature, say).
    ``head`` None returns the trunk's output.
    """

    trunk: nn.Module
    head: Optional[nn.Module] = None

    def __call__(
        self,
        z: jax.Array,
        action: Optional[jax.Array] = None,
        condition: Optional[jax.Array] = None,
    ) -> jax.Array:
        x = self.trunk(concat_inputs(z, condition, action))
        return x if self.head is None else self.head(x)


class BranchedPredictor(nn.Module):
    """``head(trunk([action_embedding([z, action]), condition_embedding([z,
    condition])]))``.

    The forward-backward networks' layout (Touati, Rapin and Ollivier, ICLR
    2023; ``facebookresearch/td_jepa@840a745``, ``nn_models.py:208-277``): a
    task-conditioned value reads the latent with the action in one embedding
    and with the task vector in another, so neither input is drowned by the
    other's width. Without an action the first embedding reads ``z`` alone
    (the policy's layout). ``head`` None returns the trunk's output.
    """

    condition_embedding: nn.Module
    action_embedding: nn.Module
    trunk: nn.Module
    head: Optional[nn.Module] = None

    def __call__(
        self,
        z: jax.Array,
        action: Optional[jax.Array] = None,
        condition: Optional[jax.Array] = None,
    ) -> jax.Array:
        x = self.head_features(z, action, condition)
        return x if self.head is None else self.head(x)

    def head_features(
        self,
        z: jax.Array,
        action: Optional[jax.Array] = None,
        condition: Optional[jax.Array] = None,
    ) -> jax.Array:
        """The trunk's output, which the head reads."""
        with_action = self.action_embedding(concat_inputs(z, action=action))
        with_condition = self.condition_embedding(concat_inputs(z, condition))
        return self.trunk(jnp.concatenate([with_action, with_condition], axis=-1))


__all__ = ["BranchedPredictor", "LatentEncoder", "LatentPredictor", "concat_inputs"]

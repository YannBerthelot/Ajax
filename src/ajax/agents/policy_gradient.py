"""What the policy-gradient agents (PPO, its average-reward descendant APO,
and REINFORCE) share beside their equations: the update's logs and the
policy metrics of the two clipped-surrogate agents.

Each agent keeps its own critic metrics (PPO logs the residual, APO the
value bias and the reward rate), and REINFORCE its own policy metrics: its
loss has no ratio and no clip to log."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from flax import struct


@struct.dataclass
class PolicyAuxiliaries:
    """The policy metrics of PPO and APO, whose losses are both the clipped
    surrogate with an entropy bonus."""

    policy_loss: jax.Array
    log_probs: jax.Array
    old_log_probs: jax.Array
    clip_fraction: jax.Array
    entropy: jax.Array
    approx_kl: jax.Array
    policy_std: jax.Array
    # The loss builds these metrics before the gradient exists; the update
    # fills it in after the step.
    grad_norm: jax.Array | float = jnp.nan


@struct.dataclass
class AuxiliaryLogs:
    """One update's logs: the policy's and the critic's metrics, each in the
    agent's own class, and the extensions' training metrics."""

    policy: Any
    value: Any
    extensions: dict

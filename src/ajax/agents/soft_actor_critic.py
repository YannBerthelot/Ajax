"""What the soft actor-critics (SAC and its descendants: ASAC, AVG, CrossQ,
REDQ, RVI-SAC, TQC) share beside their equations and their temperature
(ajax.agents.temperature): the networks each starts from."""

from __future__ import annotations

from typing import Any

import jax


def make_soft_networks(context: Any, key: jax.Array, num_critics: int) -> tuple:
    """A squashed Gaussian actor and num_critics Q critics, drawn from key
    (each agent splits or derives it as its own key scheme does)."""
    return context.make_actor_critic(
        key,
        continuous=True,
        action_value=True,
        squash=True,
        num_critics=num_critics,
    )

"""EVarEst: the critics' regression loss traded between the residuals' bias
and their variance (Berthelot, Mathieu, Akrour & Preux, "EVarEst:
Error-Variance penalized Estimation for Deep Reinforcement Learning", EWRL
2025, eqs. 5-6).

With delta the residuals of one critic on a batch (prediction minus target),
the paper's objective is

    L(alpha) = alpha * mean(delta)^2 + (1 - alpha) * var(delta),

the population variance (ddof 0) over the batch. alpha = 0.5 gives half the
mean squared error, alpha = 0 is AVEC's residual variance (Flet-Berliac et
al., ICLR 2021), invariant to a constant shift of the targets, and alpha = 1
keeps the bias alone. Every alpha > 0 has the same minimiser at any positive
scale; the scale matters only through the optimiser (Adam's eps, a gradient
clip shared with the actor), so it is a setting:

* ``"twice"``: 2 L(alpha), what the authors' code trains
  (YannBerthelot/BiVWAC@a4057d69, stable_baselines3/common/bivwac_core.py
  lines 7-11 and 38-40). The mean squared error at alpha = 0.5, the variance
  term at that scale for every alpha, and alpha = 0 allowed.
* ``"over_alpha"``: L(alpha) / alpha = MSE + (1 - 2 alpha) / alpha * var,
  the paper's eq. 6. The mean squared error at alpha = 0.5; alpha > 0.

Each critic of an ensemble has its own bias and variance, as in the authors'
code, where each twin critic's loss is its own (bivwac_sac.py lines
388-396): pooling the critics' residuals into one variance would add a term
pulling their levels together.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import jax
import jax.numpy as jnp

from ajax.extensions.base import Extension, ExtensionContext

SCALINGS = ("twice", "over_alpha")


def evarest_objective(
    predictions: jax.Array, targets: jax.Array, alpha: float, scaling: str
) -> jax.Array:
    """EVarEst's loss of the critics' predictions (ensemble axis first)
    against targets (broadcast against one member's): each member's
    alpha * bias^2 + (1 - alpha) * variance of its residuals over the
    batch, scaled (the module docstring), then averaged over the members."""
    residuals = predictions - targets
    batch_axes = tuple(range(1, residuals.ndim))
    bias = jnp.mean(residuals, axis=batch_axes)
    variance = jnp.var(residuals, axis=batch_axes)
    per_member = alpha * bias**2 + (1.0 - alpha) * variance
    scale = 2.0 if scaling == "twice" else 1.0 / alpha
    return scale * jnp.mean(per_member)


@dataclass(frozen=True)
class EVarEst(Extension):
    """The critics regress by EVarEst's loss (:func:`evarest_objective`) in
    place of their mean squared error. On PPO it needs
    ``clip_value_loss=False``: its clip acts on each squared error."""

    alpha: float = 0.5
    scaling: str = "twice"
    name: str = "evarest"
    #: One bias and one variance per critic pool a row's outputs: on a
    #: critic of vector targets (TD-JEPA's) they would mix its dimensions.
    requires: ClassVar[frozenset[str]] = frozenset({"value_critic"})

    def __post_init__(self) -> None:
        if self.scaling not in SCALINGS:
            raise ValueError(
                f"EVarEst's scaling is one of {SCALINGS}, got {self.scaling!r}."
            )
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError(f"EVarEst's alpha is in [0, 1], got {self.alpha}.")
        if self.scaling == "over_alpha" and self.alpha == 0.0:
            raise ValueError(
                "EVarEst's over_alpha scaling divides by alpha: alpha = 0 (AVEC)"
                " needs scaling='twice'."
            )

    def critic_objective(
        self,
        predictions: jax.Array,
        targets: jax.Array,
        ext_state: Any,
        context: ExtensionContext,
    ) -> jax.Array:
        del ext_state, context  # a fixed alpha: no state, no schedule
        return evarest_objective(predictions, targets, self.alpha, self.scaling)


__all__ = ["EVarEst", "evarest_objective"]

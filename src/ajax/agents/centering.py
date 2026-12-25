"""Centering: an offset a TD target subtracts, learned as an estimate of the
reward rate, so that an undiscounted (average-reward) learner's values stay
bounded and a discounted one's lose the large constant r(pi) / (1 - gamma)
(Naik, Wan, Tomar & Sutton, "Reward Centering", RLC 2024). Each rule is one
choice of relative value iteration's reference function f(Q) (Abounadi,
Bertsekas & Borkar, 2001; Devraj & Meyn's Relative Q-learning, 2021), which
at its fixed point reads the reward rate:

* RVIBatchMean: the batch mean of the target's next values, followed slowly
  (Hisaki & Ono, ICML 2024, Eq. 18), RVI-SAC's;
* TDErrorCentering: moved by the mean TD error (Naik et al. 2024, Eq. 10),
  "value-based reward centering";
* ReferencePoint: the target critics' value at one state-action pair, ASAC's
  Q(0, 0) (Adamczyk et al., 2025) and RVI-SAC's reference variant.

A rule turns the stored offset into the one the target subtracts
(``offset_for_target``), then, once the target is built, into the one stored
for the next update (``next_offset``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import jax
import jax.numpy as jnp
from flax import struct


@struct.dataclass
class CenteringInputs:
    """What a rule may read: the next values V'(s') the target bootstrapped
    (before gamma and the mask), its TD errors (the centred target minus the
    critics' mean prediction), and target_value_at(observation, action), the
    target critics' mean value at one row (zeros where the observation or
    action is None); None for an agent with no target-critic reader, which
    ReferencePoint refuses."""

    next_values: jax.Array
    td_errors: Optional[jax.Array] = None
    target_value_at: Optional[Callable] = struct.field(pytree_node=False, default=None)


@dataclass(frozen=True)
class RVIBatchMean:
    """offset <- (1 - rate) offset + rate gain mean_B V'(s') (Hisaki & Ono,
    Eq. 18; yhisaki/average-reward-drl b5b0d31, rvi_sac.py:170, :188).
    0.005 is their Table 1's kappa and their runs' (rvi_sac.yaml)."""

    rate: float = 0.005
    gain: float = 1.0

    def offset_for_target(
        self, offset: jax.Array, inputs: CenteringInputs
    ) -> jax.Array:
        del inputs
        return offset

    def next_offset(self, offset: jax.Array, inputs: CenteringInputs) -> jax.Array:
        batch_mean = self.gain * jnp.mean(inputs.next_values)
        return (1 - self.rate) * offset + self.rate * batch_mean


@dataclass(frozen=True)
class TDErrorCentering:
    """offset <- offset + step_size mean_B delta, delta the TD error of the
    centred target (Naik et al. 2024, Eq. 10, where step_size is eta times the
    critic's step size)."""

    step_size: float

    def offset_for_target(
        self, offset: jax.Array, inputs: CenteringInputs
    ) -> jax.Array:
        del inputs
        return offset

    def next_offset(self, offset: jax.Array, inputs: CenteringInputs) -> jax.Array:
        assert inputs.td_errors is not None, "TDErrorCentering reads the TD errors"
        return offset + self.step_size * jnp.mean(inputs.td_errors)


@dataclass(frozen=True)
class ReferencePoint:
    """offset = gain Q'(s_ref, a_ref), the target critics' mean value at one
    state-action pair, read when the target is built (ASAC's Q(0, 0); zeros
    where observation or action is None). A list, as a config file gives
    one, is kept as a tuple."""

    observation: Optional[tuple[float, ...]] = None
    action: Optional[tuple[float, ...]] = None
    gain: float = 1.0

    def __post_init__(self) -> None:
        for name in ("observation", "action"):
            values = getattr(self, name)
            if values is not None:
                object.__setattr__(self, name, tuple(values))

    def offset_for_target(
        self, offset: jax.Array, inputs: CenteringInputs
    ) -> jax.Array:
        del offset
        assert inputs.target_value_at is not None, "ReferencePoint reads Q'(s, a)"
        reference = inputs.target_value_at(self.observation, self.action)
        return self.gain * jnp.mean(reference)

    def next_offset(self, offset: jax.Array, inputs: CenteringInputs) -> jax.Array:
        del inputs
        return offset


CenteringRule = RVIBatchMean | TDErrorCentering | ReferencePoint


def reference_reader(
    target_value_at: Callable[[jax.Array, jax.Array], jax.Array],
    observations: jax.Array,
    actions: jax.Array,
) -> Callable[[Optional[Sequence[float]], Optional[Sequence[float]]], jax.Array]:
    """CenteringInputs.target_value_at from a critic's reader over arrays
    (update_steps.critic_value_readers'): it reads one row, the observation
    and action given as sequences (a config's tuples or lists; None: zeros),
    shaped and typed as one row of the batch's observations and actions."""

    def as_row(values: Optional[Sequence[float]], like: jax.Array) -> jax.Array:
        width = like.shape[-1]
        if values is None:
            return jnp.zeros((1, width), like.dtype)
        row = jnp.asarray(values, like.dtype).reshape(1, -1)
        if row.shape[-1] != width:
            raise ValueError(
                f"ReferencePoint: a reference of {row.shape[-1]} values for an"
                f" input of {width}."
            )
        return row

    def at(
        observation: Optional[Sequence[float]], action: Optional[Sequence[float]]
    ) -> jax.Array:
        return target_value_at(
            as_row(observation, observations), as_row(action, actions)
        )

    return at

"""Proportional prioritised experience replay (Schaul, Quan, Antonoglou and
Silver, "Prioritized Experience Replay", ICLR 2016).

Row i of the replay is drawn with probability

    P(i) = p_i^alpha / sum_k p_k^alpha,    p_i = |delta_i| + eps,

where delta_i is the TD error of the row's last critic step and a new row
takes the largest priority so far (Algorithm 1, line 6). Each row of a
batch weighs in the critics' squared error by

    w_i = (N P(i))^(-beta) / max_j w_j,

beta annealed linearly from beta0 to 1 over the run (sec. 3.4). The paper's
settings for the proportional variant: alpha 0.6, beta0 0.4; eps, a small
constant, is OpenAI baselines' 1e-6. The maximum is over the batch's
rows, as in Fujimoto, Meger and Precup's PER for TD3 (NeurIPS 2020; their
code, sfujim/LAP-PAL, continuous/utils.py) and Dopamine's Rainbow; OpenAI
baselines and torchrl take it over the replay's rows instead, which only
rescales a batch's weights. A row's error with twin or ensemble critics is
their largest absolute TD error, as Fujimoto et al.'s PER_TD3 takes it
(Extension.replay_priority, which another extension may override).

The replay keeps the priorities in a sum tree beside its rows
(ajax.buffers.priorities), on the device wherever the rows are, and saves
them with them; each seed and sweep member keeps its own.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import jax
import jax.numpy as jnp

from ajax.extensions.base import Extension, ExtensionContext
from ajax.schedule import progress


@dataclass(frozen=True)
class PrioritisedReplay(Extension):
    """The agent's replay draws its rows by priority and its critics weigh
    each row's squared error by its importance weight (the module
    docstring). An extension replacing the critics' loss
    (critic_objective, critic_head) applies the weights itself and says so
    (applies_importance_weights); one setting the priorities from its own
    error implements replay_priority."""

    alpha: float = 0.6
    beta0: float = 0.4
    eps: float = 1e-6
    name: str = "prioritised_replay"
    prioritises_replay: ClassVar[bool] = True
    #: One TD error per row: a critic of one value per row.
    requires: ClassVar[frozenset[str]] = frozenset(
        {"off_policy", "scalar_target", "value_critic"}
    )
    batch_keys: ClassVar[dict[str, frozenset[str]]] = {
        "importance_weights": frozenset({"replay_probabilities"})
    }

    def __post_init__(self) -> None:
        if not self.alpha >= 0.0:
            raise ValueError(
                f"PrioritisedReplay's alpha is at least 0, got {self.alpha}."
            )
        if not 0.0 <= self.beta0 <= 1.0:
            raise ValueError(
                f"PrioritisedReplay's beta0 is in [0, 1], got {self.beta0}."
            )
        if not self.eps > 0.0:
            raise ValueError(
                f"PrioritisedReplay's eps is above 0, so that every row can be"
                f" drawn, got {self.eps}."
            )

    def check_stack(self, stack: Sequence[Extension]) -> None:
        """Refuses an objective that would drop the weights, and the replays
        of two rings, whose kept ring holds no priorities."""
        from ajax.extensions.retained import RLPD, RetainedDemonstrations

        for other in stack:
            if isinstance(other, (RLPD, RetainedDemonstrations)):
                raise ValueError(
                    f"{type(other).__name__} keeps rows in a ring of its own,"
                    " which PrioritisedReplay does not prioritise yet."
                )
            # A critic head (HLGaussCritic) replaces the loss as an objective does.
            loss = {"critic_objective", "critic_head"} & other.implemented_phases()
            if loss and not other.applies_importance_weights:
                raise ValueError(
                    f"{type(other).__name__} replaces the critics' loss and does"
                    " not apply PrioritisedReplay's importance weights"
                    " (Extension.applies_importance_weights)."
                )

    def beta(self, context: ExtensionContext) -> jax.Array:
        """beta at the context's step: beta0 annealed linearly to 1 at the
        end of the run."""
        done = jnp.clip(progress(context.step, context.total_steps), 0.0, 1.0)
        return self.beta0 + (1.0 - self.beta0) * done

    def importance_weights(
        self, agent_state: Any, ext_state: Any, batch: Any, context: ExtensionContext
    ) -> jax.Array:
        """(N P(i))^(-beta) / max_j (N P(j))^(-beta) over the batch: N cancels."""
        del agent_state, ext_state
        probability = batch["replay_probabilities"]
        return (probability / jnp.min(probability)) ** -self.beta(context)

    def priority_leaves(self, errors: jax.Array) -> jax.Array:
        """The sum tree's leaves of rows of the given errors: p^alpha, with
        p = error + eps."""
        return (errors + self.eps) ** self.alpha


__all__ = ["PrioritisedReplay"]

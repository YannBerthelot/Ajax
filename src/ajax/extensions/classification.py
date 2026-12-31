"""HL-Gauss: Q-critics trained by classification (Farebrother et al., "Stop
Regressing: Training Value Functions via Classification for Scalable Deep
RL", ICML 2024).

Each critic outputs logits over num_bins bins of [v_min, v_max]; its Q is the
expectation of the bins' centres under their softmax, which every reader of Q
sees (the actor's loss, the twin minimum of the target, evaluation, the
extensions). The critics train on the cross-entropy against the histogram of
N(y, sigma^2) over the bins for each TD target y, in place of their mean
squared error. The transform is ajax.distributional.HLGauss.

The support should hold the task's returns: a target off it is clipped to its
edge. Its bins' width is the loss's scale, fixed whatever the rewards' scale.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Mapping

from ajax.distributional import HLGauss
from ajax.extensions.base import Extension

_STRUCTURE = "it shapes the critics' network and their bins when the program is built."


@dataclass(frozen=True)
class HLGaussCritic(Extension):
    """The critics classify their values over num_bins bins of [v_min,
    v_max], with Gaussian targets of standard deviation sigma_ratio times a
    bin's width (HLGauss; the paper's defaults, 101 bins and 0.75). v_min and
    v_max are the bins' outer edges, not the centres of the end bins."""

    v_min: float
    v_max: float
    num_bins: int = 101
    sigma_ratio: float = 0.75
    name: str = "hl_gauss_critic"
    unsweepable: ClassVar[Mapping[str, str]] = dict.fromkeys(
        ("v_min", "v_max", "num_bins", "sigma_ratio"), _STRUCTURE
    )

    def __post_init__(self) -> None:
        self.critic_head()  # its checks, at construction

    def critic_head(self) -> HLGauss:
        return HLGauss(self.v_min, self.v_max, self.num_bins, self.sigma_ratio)


__all__ = ["HLGaussCritic"]

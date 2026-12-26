"""What REDQ needs beside its algorithm: the families it belongs to, what
it declares to the framework and the extensions, how its settings reach the
networks and optimisers, and its state and metrics.

REDQ.py holds the algorithm and its hyperparameters; docs/algorithms/redq.md
gives each default's source.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Union

import jax
import jax.numpy as jnp
from flax import struct

from ajax.agents.families import (
    BELLMAN_CONTEXT,
    EncoderSharing,
    EntropyTemperature,
    ExpertGuided,
    GradientClipping,
    ObservationNormalization,
    PolicyUpdateStart,
    RecurrentReplayAgent,
    RewardNormalization,
    refuse_counts_below,
)
from ajax.agents.recurrent import ni_initialisation
from ajax.agents.REDQ.presets import MBPO_TARGET_ENTROPY
from ajax.agents.temperature import SoftActorCriticState, TemperatureAuxiliaries
from ajax.buffers.utils import BEHAVIOUR_FIELDS
from ajax.controller import policy_action_dim
from ajax.schedule import Schedule

#: The reference's initialiser of every kernel, Glorot-uniform.
GLOROT = "xavier_uniform"


@dataclass(kw_only=True, eq=False, repr=False)
class REDQWiring(
    EntropyTemperature,
    PolicyUpdateStart,
    GradientClipping,
    ObservationNormalization,
    RewardNormalization,
    ExpertGuided,
    EncoderSharing,
    RecurrentReplayAgent,
):
    """REDQ's base: the families it belongs to and its declarations."""

    # -- Declarations: what the framework and the extensions read ------------
    name = "REDQ"
    capabilities = frozenset(
        {
            "actor",
            "critic_ensemble",
            "discounted",
            "entropy_temperature",
            "next_action_target",
            "obs_networks",
            "off_policy",
            "policy_density",
            "one_step_target",
            "q_critic",
            "replay",
            "target_critic",
            "reward_learning",
            "warmup",
        }
    )
    # The size of the random subset of critics its target takes its minimum
    # over, which IBRL draws when it acts.
    extension_context = RecurrentReplayAgent.extension_context.union(
        BELLMAN_CONTEXT, {"subset_size"}
    )
    stores_expert_actions = True
    supported_buffer_fields = RecurrentReplayAgent.supported_buffer_fields.union(
        {"raw_next_obs", "return_to_go"}
    ).union(BEHAVIOUR_FIELDS)

    # -- How the options reach the networks and optimisers -------------------
    def actor_critic_args(self: Any) -> dict[str, Any]:
        """The reference's initialisation: Glorot-uniform kernels with gain
        1 and zero biases in every layer of the policy and the critics, the
        mean and log-std layers included, whatever the reference's comments
        say. Recurrent REDQ (memory set) starts as Ni et al.'s recurrent
        SAC."""
        args: dict[str, Any] = {"squash": True}
        if self.memory is not None:
            args.update(ni_initialisation())
            return args
        args.update(
            {
                "encoder_kernel_init": GLOROT,
                "value_kernel_init": GLOROT,
                "mean_kernel_init": GLOROT,
                "log_std_kernel_init": GLOROT,
                "log_std_init": 0.0,
            }
        )
        return args

    def optimizer_settings(self: Any) -> dict[str, Any]:
        # torch's Adam eps, which the reference keeps, as does recurrent
        # SAC's reference.
        return {"eps": self.adam_eps}

    def network_settings(self: Any) -> dict[str, Any]:
        # REDQ's log-probability subtracts log(1 - tanh^2 + 1e-6).
        return {"squash_log_det_eps": 1e-6}

    @property
    def target_entropy(self: Any) -> Schedule:
        """MBPO's target entropy for the env (target_entropy_per_dim
        "mbpo"), else the shared rule's: per dimension times the policy's
        action width."""
        per_dim: Union[Schedule, Literal["mbpo"]] = self.target_entropy_per_dim
        if isinstance(per_dim, str):
            width = policy_action_dim(self.env_args)
            return resolve_target_entropy(per_dim, width, self.env_id)
        return super().target_entropy

    # -- Refusing what cannot run --------------------------------------------
    def check(self: Any) -> None:
        refuse_counts_below(
            "REDQ",
            1,
            subset_size=self.subset_size,
            num_critic_updates=self.num_critic_updates,
        )
        if self.subset_size > self.num_critics:
            # REDQ draws the target critics without repeats.
            raise ValueError(
                f"REDQ's subset_size is at most num_critics ({self.num_critics}),"
                f" got {self.subset_size}: set subset_size={self.num_critics} or"
                " fewer."
            )

    def setup(self: Any) -> None:
        # Refuse, when built, a target entropy MBPO's table cannot resolve:
        # the property raises.
        _ = self.target_entropy


def resolve_target_entropy(
    per_dim: Union[float, Literal["mbpo"]], action_dim: int, env_id: object
) -> float:
    """per_dim per action dimension, or with "mbpo" MBPO's target entropy for
    env_id."""
    if not isinstance(per_dim, str):
        return per_dim * action_dim
    if per_dim != "mbpo":
        raise ValueError(
            f"target_entropy_per_dim takes a number or 'mbpo', not {per_dim!r}."
        )
    if not isinstance(env_id, str) or env_id not in MBPO_TARGET_ENTROPY:
        raise ValueError(
            f"target_entropy_per_dim='mbpo': MBPO's table has no {env_id!r}; it"
            f" has {sorted(MBPO_TARGET_ENTROPY)}."
        )
    return MBPO_TARGET_ENTROPY[env_id]


# -- State and logged metrics -------------------------------------------------
@struct.dataclass(kw_only=True)
class REDQState(SoftActorCriticState):
    """REDQ's state: a soft actor-critic's, nothing more."""


@struct.dataclass
class PolicyAuxiliaries:
    policy_loss: jax.Array
    log_pi: jax.Array
    q_mean: jax.Array


@struct.dataclass
class ValueAuxiliaries:
    critic_loss: jax.Array
    target_q: jax.Array
    log_probs: jax.Array
    # Scale-free ensemble divergence diagnostics (no gradient): whether the
    # ensemble diversified in function space.
    ensemble_q_std: jax.Array
    mean_pairwise_q_dist: jax.Array


@struct.dataclass
class AuxiliaryLogs:
    temperature: TemperatureAuxiliaries
    policy: PolicyAuxiliaries
    value: ValueAuxiliaries
    extensions: dict  # the extensions' training metrics


def q_ensemble_divergence(q_preds: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Diagnostics, in Q's units, for how spread out the critic ensemble is,
    computed with no gradient (telemetry only): the std across the critics of
    each (s, a) value, averaged over the batch (ensemble_q_std), and the mean
    L2 distance between the critics' flattened values over all off-diagonal
    pairs (mean_pairwise_q_dist). The pairwise distance also grows with the
    square root of the batch size."""
    ensemble_values = jax.lax.stop_gradient(q_preds)
    ensemble_size = ensemble_values.shape[0]
    ensemble_std = jnp.std(ensemble_values, axis=0).mean()

    flat_values = ensemble_values.reshape(ensemble_size, -1)
    differences = flat_values[:, None, :] - flat_values[None, :, :]
    distances = jnp.sqrt(jnp.sum(differences**2, axis=-1) + 1e-12)
    off_diagonal_sum = distances.sum() - jnp.trace(distances)
    mean_pairwise = off_diagonal_sum / (ensemble_size * (ensemble_size - 1))
    return ensemble_std, mean_pairwise

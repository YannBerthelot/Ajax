"""What DQN needs beside its algorithm: the options it shares with other
agents, what it declares to the framework and the extensions, how its
settings reach the network and optimiser, and its state and metrics.

DQN.py holds the algorithm and its hyperparameters; docs/algorithms/dqn.md
gives each default's source.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, ClassVar, Optional

import jax
import jax.numpy as jnp
from flax import struct

from ajax.agents.critics import (
    ValueAuxiliaries,
    compute_huber_1_td_loss,
    compute_mse_td_loss,
    q_network_value_readers,
)
from ajax.agents.families import (
    KEPT_IN_OPTIMISERS,
    SCHEDULE_LENGTH,
    ExpertGuided,
    GradientClipping,
    ImageObservations,
    ObservationNormalization,
    ReplayAgent,
    RewardNormalization,
    TrainContext,
    refuse_counts_below,
)
from ajax.agents.loop import LOOP_PHASES
from ajax.evaluate import ValueEstimate
from ajax.networks.networks import reference_cnn
from ajax.networks.q_networks import q_network_value
from ajax.networks.utils import TORCH_LINEAR
from ajax.state import BaseAgentState


@dataclass(kw_only=True, eq=False, repr=False)
class DQNWiring(
    GradientClipping,
    ObservationNormalization,
    RewardNormalization,
    ExpertGuided,
    ImageObservations,
    ReplayAgent,
):
    """DQN's base: the families it belongs to and its declarations."""

    # -- Declarations: what the framework and the extensions read ------------
    name = "DQN"
    action_space = "discrete"
    #: Declared by its family, refused here (ActorCritic.unsweepable).
    unsweepable: ClassVar[Mapping[str, str]] = MappingProxyType(
        {
            "torch_linear_init": "its layers start as torch's nn.Linear already.",
            "learning_rate": KEPT_IN_OPTIMISERS,
            "epsilon_decay_frac": SCHEDULE_LENGTH,
        }
    )
    inert: ClassVar[frozenset[str]] = frozenset({"torch_linear_init"})
    capabilities = frozenset(
        {
            "discounted",
            "next_action_target",
            "legal_action_mask",
            "obs_networks",
            "off_policy",
            "one_step_target",
            "q_critic",
            "replay",
            "target_critic",
            "reward_learning",
            "warmup",
        }
    )
    # Its explore pipeline runs the warm-up's chooser (choose_warmup_action);
    # the replay family's collector stores what the run's chooser picks
    # (choose_replay_action). critic_objective replaces its TD loss.
    supported_extension_phases = LOOP_PHASES.union(
        {
            "on_target",
            "critic_loss",
            "critic_objective",
            "choose_warmup_action",
            "choose_replay_action",
        }
    )
    # Unannotated, as the whole contract, so the dataclass makes it no field.
    phase_batch_keys = {  # noqa: RUF012
        "on_target": frozenset(
            {
                "actions",
                "dones",
                "reward_scale",
                "next_actions",
                "next_values",
                "terminated",
                "predictions",
                "target_value_at",
            }
        ),
        "critic_loss": frozenset({"actions", "q_state"}),
    }
    stores_expert_actions = True

    def check(self: Any) -> None:
        refuse_counts_below(
            "DQN", 1, target_update_interval=self.target_update_interval
        )

    # -- How the options reach the network and optimiser ---------------------
    # These methods read DQN's own fields (learning_rate, architecture, ...).
    def actor_critic_args(self: Any) -> dict[str, Any]:
        # DQN has one Q-network: both of ActorCritic's slots take it. Its
        # reference builds it from Torch7 layers it never re-initialises, and
        # Torch7's nn.Linear draws kernel and bias uniform in
        # +-1/sqrt(fan_in): "torch_linear", for the MLP encoder and the Q head.
        args: dict[str, Any] = {
            "actor_learning_rate": self.learning_rate,
            "critic_learning_rate": self.learning_rate,
            "actor_architecture": self.architecture,
            "critic_architecture": self.architecture,
            "encoder_kernel_init": TORCH_LINEAR,
            "value_kernel_init": TORCH_LINEAR,
        }
        # The image network of the reference: Mnih et al.'s, or MinAtar's for
        # images too small for it (reference_cnn), at Torch7's initialisation.
        # The image is resolved by now ("auto" read); str narrows the type.
        image = self.cnn_image_shape
        if image is not None and not isinstance(image, str) and self.cnn_spec is None:
            args["cnn_spec"] = reference_cnn(image)._replace(kernel_init=TORCH_LINEAR)
        return args

    def sweepable_fields(self: Any) -> frozenset[str]:
        # On images the RMSProp's eps follows the batch (optimizer_settings).
        fields: frozenset[str] = super().sweepable_fields()
        if self.cnn_image_shape is None:
            return fields
        return fields.difference({"adam_eps"})

    def optimizer_settings(self: Any) -> dict[str, Any]:
        # Vector observations: CleanRL's torch Adam at its defaults, eps 1e-8.
        if self.cnn_image_shape is None:
            return {"eps": self.adam_eps}
        # Images: Mnih et al.'s centred RMSProp, both averages decaying at
        # 0.95, eps 0.01 inside the square root of a gradient summed over
        # the batch. Ajax's TD loss averages over the batch, so the same step
        # takes eps 0.01 / batch_size**2.
        eps = 0.01 / self.batch_size**2
        return {"optimizer": "centered_rmsprop", "beta_2": 0.95, "eps": eps}

    def default_td_loss(self: Any) -> Callable:
        """The reference's TD loss: CleanRL's squared error on vector
        observations; on images Mnih et al.'s TD error clipped to [-1, 1],
        the Huber loss of delta 1."""
        if self.cnn_image_shape is None:
            return compute_mse_td_loss
        return compute_huber_1_td_loss

    def value_estimate(self: Any) -> ValueEstimate:
        # The greedy policy's max_a Q(s, a), not a critic's Q at an actor's
        # action (the family's choice for a q_critic).
        return ValueEstimate(q_network_value, self.gamma, self.reward_scale)


# -- The extensions' targets, in the shape DQN's update calls them -----------
def adjust_value_targets_by_extensions(
    agent_state: Any,
    batch: Any,
    dones: jax.Array,
    target_q: jax.Array,
    next_actions: Optional[jax.Array],
    next_values: Optional[jax.Array],
    gamma: float,
    reward_scale: float,
    key: jax.Array,
    context: TrainContext,
) -> tuple[jax.Array, dict, tuple]:
    """target_q, the target on the replay batch, as the extensions' on_target
    phase adjusts it, their metrics and their states. They also read the
    Q-network's predictions at the batch's actions and a reader of its
    values (target_value_at)."""
    target_batch = {
        "observations": batch.obs,
        "actions": batch.action,
        "next_observations": batch.next_obs,
        "rewards": batch.reward,
        "dones": dones,
        "gamma": gamma,
        "reward_scale": reward_scale,
        "next_actions": next_actions,
        "next_values": next_values,
        "terminated": batch.terminated.astype(jnp.float32),
    }
    predictions, target_value_at = q_network_value_readers(
        agent_state.actor_state, batch.obs, batch.action
    )
    target_batch.update(
        {"predictions": predictions, "target_value_at": target_value_at}
    )
    return context.extensions.adjust_value_targets(
        agent_state,
        target_batch,
        target_q,
        agent_state.collector_state.timestep,
        key,
        context.total_timesteps,
    )


# -- State and logged metrics -------------------------------------------------
@struct.dataclass(kw_only=True)
class DQNState(BaseAgentState):
    """DQN carries a single Q-network, no actor and no temperature: in
    actor_state, which the shared evaluation reads; critic_state mirrors it
    at init and is left inert."""


@struct.dataclass
class PolicyAuxiliaries:
    epsilon: jax.Array  # the exploration rate at the collector's timestep


@struct.dataclass
class AuxiliaryLogs:
    # Nested one level deep so ajax.log.flatten_dict names the metrics
    # value/ then the field's name, as the other agents' auxiliaries are named.
    value: ValueAuxiliaries
    policy: PolicyAuxiliaries
    extensions: dict  # the extensions' training metrics

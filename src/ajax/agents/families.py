"""The agents' families. An agent declares its hyperparameters once, as the
fields of a dataclass, and writes what its paper defines: its networks, its
init (on its own key layout), its update and its equations. Its
family builds everything else from those fields, the same for every member:
the constructor, the logged run config, the optimisers, the replay, the extensions' binding, the collector's storage,
the training loop's shape and the evaluation's value estimate::

    @dataclass(kw_only=True, eq=False, repr=False)
    class IQL(ObservationNormalization, ExpertGuided, ReplayAgent):
        expectile: float = 0.7
        ...

        def init(self, key, context): ...
        def update(self, agent_state, context): ...

An agent learning from a replay of transitions is a ReplayAgent, one
learning from each rollout of its current policy an OnPolicyAgent, one
whose iteration is its own (a differentiable rollout, a replay of segments)
an OwnIterationAgent, and one storing rows in a replay of its own, sized
per call (a world model's), an OwnReplayAgent. The shared knobs an
algorithm may take beyond the ones every agent takes (gradient clipping,
normalisation, an expert, image observations) are field mixins. The family
reads some fields by name (DeclaredAgent, ReplayAgent, OnPolicyAgent).
Every agent, family and mixin carries the literal @dataclass decorator,
which the API docs read the constructor from; the contract an agent declares
for the extensions and the loop (name, capabilities, ...) stays
unannotated, so it is no field.
"""

from __future__ import annotations

import copy
import dataclasses
import inspect
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass
from functools import partial, wraps
from types import MappingProxyType
from typing import Any, ClassVar, Literal, Optional, Self, TypeVar, Union, cast

import jax
import jax.numpy as jnp
from flax.errors import ScopeParamShapeError
from gymnax import EnvParams

from ajax.agents import update_steps
from ajax.agents.base import (
    ActorCritic,
    extra_positional_arguments,
    named_arguments,
    one_member,
    unknown_argument,
    warn_widths_without_activation,
)
from ajax.agents.loop import (
    LOOP_PHASES,
    Evaluation,
    TrainLoop,
    Update,
    with_actor_metrics_slot,
)
from ajax.agents.presets import presets_of
from ajax.agents.recurrent import (
    NI_FEATURES,
    NI_LAYOUT,
    NI_MEMORY_INITS,
    NI_MEMORY_WIDTH,
    NI_WINDOW_STEPS,
    NI_WINDOWS,
    replayed_window,
    stored_actor_carry_dim,
    unsupported_recurrent_options,
    with_features,
)

# Imported under another name: ReplayAgent's own hook is make_replay_buffer.
from ajax.agents.recurrent import make_replay_buffer as make_recurrent_replay_buffer
from ajax.agents.sweep import swept, switch
from ajax.agents.update_steps import REPLAY_BATCH_KEYS, reached
from ajax.buffers.ring import count_ring_rows, size_ring
from ajax.buffers.successors import (
    UNKNOWN_LIMIT_SHARE,
    automatic_share,
    check_final_observations,
    warn_clipped_observations,
)
from ajax.buffers.utils import (
    BEHAVIOUR_FIELDS,
    count_replay_rows,
    get_buffer,
    grow_replay,
    mean_of_written_rows,
    min_replay_rows,
    placed_replay,
    with_final_room,
    with_whole_next_obs,
)
from ajax.controller import (
    ExecutedActionMaps,
    executed_action_maps,
    executed_fn,
    make_run_controller,
    policy_action_dim,
)
from ajax.environments.create import declared_networks
from ajax.environments.interaction import init_collector_state
from ajax.environments.row_collector import resume_tick
from ajax.environments.utils import (
    get_env_type,
    get_raw_env,
    get_state_action_shapes,
    shortest_time_limit,
    steps_in_python,
)
from ajax.evaluate import ValueEstimate, held_out_env_args, policy_returns
from ajax.extensions.base import Extension, ExtensionStack, holds_expert
from ajax.interrupt import SAVE_SECONDS
from ajax.logging.progress import Evaluations
from ajax.networks.memory import (
    MemoryConfig,
    parse_memory_config,
    with_reference_defaults,
)
from ajax.networks.networks import (
    CNNSpec,
    ReferenceNetwork,
    action_value,
    get_initialized_actor_critic,
    state_value,
    with_torch_linear_layers,
)
from ajax.networks.sharing import mirror_shared_encoder
from ajax.policy import Policy, PolicyParts, evaluation_policy
from ajax.random_keys import split_by_index
from ajax.render import animation_suffix, render_episode
from ajax.schedule import Schedule, schedule_value_at
from ajax.state import (
    AlphaConfig,
    EnvironmentConfig,
    NetworkConfig,
    OptimizerConfig,
    Transition,
)
from ajax.types import BufferType, EnvType, SweptNormalization
from ajax.user_warnings import warn_user

#: The arguments of ActorCritic's initialiser: a field so named reaches it.
ACTOR_CRITIC_ARGS = frozenset(
    inspect.signature(ActorCritic.__init__).parameters
).difference({"self"})
#: Why a sweep refuses a number construction builds into the optimisers
#: (ActorCritic.unsweepable): a member would step with the agent's own.
KEPT_IN_OPTIMISERS = (
    "construction builds it into the optimisers, which no member rebuilds yet"
    " (derived_at_construction)."
)
#: Why a sweep refuses the length of a linear schedule.
SCHEDULE_LENGTH = (
    "the schedule clamps its length with Python's max while the program is"
    " built (ajax.schedule)."
)
#: What an agent gives BellmanPretrain: its discount, its memory flag and
#: its family's critic step without extensions (ReplayAgent.extension_values).
BELLMAN_CONTEXT = frozenset(
    {"gamma", "recurrent", "reward_scale", "update_target_fn", "update_value_fn"}
)
#: The fields the value estimate of an agent claiming the "discounted"
#: capability reads: its gamma, which it declares, and its
#: reward_scale, 1 (the rewards unscaled) where it declares none (PPO).
DISCOUNT_FIELDS = ("gamma", "reward_scale")


@dataclass(frozen=True, eq=False)
class TrainContext:
    """What one train() call gives the agent's init and update, beyond its
    hyperparameters.

    It holds:

    - the run's environment config (env_args);
    - the network and optimiser configs (network_args,
      actor_optimizer_args, critic_optimizer_args);
    - the extensions, bound to this run;
    - the replay: a replay agent's buffer, an own-replay agent's own (None
      on-policy);
    - how to build the collector (make_collector);
    - the run's horizon (total_timesteps);
    - whether the run is recurrent (its networks have memory);
    - the residual-action hook (executed), None without a residual policy.

    Why it exists: an agent's hyperparameters are its fields, fixed once it
    is built. Everything that depends on one train() call (the env and the
    configs it may override, the extensions bound to them, the horizon) is
    passed explicitly to init and update, where SB3 keeps it as attributes
    of the agent and PureJaxRL in closures inside its make_train. One agent
    then trains any number of runs, and a test calls init or update alone
    on agent.make_context(total_timesteps) (passed in, never global).
    """

    env_args: EnvironmentConfig
    network_args: NetworkConfig
    actor_optimizer_args: OptimizerConfig
    critic_optimizer_args: OptimizerConfig
    extensions: ExtensionStack
    total_timesteps: int
    #: make_collector(key, **options): the collector state, its replay storing
    #: what the run needs (options: init_collector_state's, an agent's).
    make_collector: Callable[..., Any]
    #: A replay agent's BufferType, or an own-replay agent's replay.
    buffer: Any = None
    recurrent: bool = False
    #: (actions, a_expert) -> actions the critics score under a residual
    #: policy (controller.executed_fn); None otherwise.
    executed: Optional[Callable] = None
    #: A train_offline run: every tick updates once and counts one timestep.
    offline: bool = False
    #: The agent's torch_linear_init (TorchLinearInit): a separate run's
    #: Python bool, a sweep member's 0 or 1.
    torch_linear_init: Any = False

    def executed_action_maps(self, batch: Transition) -> ExecutedActionMaps:
        """The maps from the policy's actions to the actions the env
        executed at batch's rows, at s and at s', which the critics score
        (controller.executed_action_maps)."""
        return executed_action_maps(self.executed, batch)

    def make_scored_actions(self, batch: Transition) -> ExecutedActionMaps:
        """executed_action_maps's name before 0.9.0, with a warning until a
        later release."""
        warn_user(
            "TrainContext.make_scored_actions is now executed_action_maps; the"
            " old name still works and goes in a later release.",
            FutureWarning,
        )
        return self.executed_action_maps(batch)

    def make_actor_critic(
        self,
        key: jax.Array,
        build: Callable = get_initialized_actor_critic,
        critic_optimizer_args: Optional[OptimizerConfig] = None,
        **options: Any,
    ) -> tuple[Any, Any]:
        """build's actor and critic train states on this run's configs
        (another critic optimiser's with critic_optimizer_args), initialised
        as torch_linear_init says (initialise)."""
        critic_args = critic_optimizer_args or self.critic_optimizer_args
        return self.initialise(
            lambda network_args: build(
                key,
                self.env_args,
                self.actor_optimizer_args,
                critic_args,
                network_args,
                **options,
            )
        )

    def initialise(self, build: Callable[[NetworkConfig], Any]) -> Any:
        """build(network_args): train states initialised as the configs set
        them, or every layer torch's (with_torch_linear_layers). A sweep
        member's 0 or 1 picks between both, drawn with the same keys; they
        differ only in their arrays' values (their modules' init settings,
        which the apply functions do not read), so every array of the
        configured structure is the one its member picked."""
        torch_args = with_torch_linear_layers(self.network_args)
        flag = self.torch_linear_init
        if not swept(flag):
            return build(torch_args if flag else self.network_args)
        configured, torch = build(self.network_args), build(torch_args)
        paths, other = array_paths(configured), array_paths(torch)
        if paths != other:
            raise ValueError(
                "torch_linear_init cannot vary in one program here: its two"
                " initialisations name their arrays apart"
                f" ({sorted(set(paths).symmetric_difference(other))[:2]})."
            )
        picked = switch(flag, jax.tree.leaves(torch), jax.tree.leaves(configured))
        return jax.tree.unflatten(jax.tree.structure(configured), picked)


def array_paths(tree: Any) -> list[str]:
    """Each array's path in tree, in its order."""
    return [
        jax.tree_util.keystr(p) for p, _ in jax.tree_util.tree_leaves_with_path(tree)
    ]


def refuse_counts_below(agent: str, minimum: int, **counts: Optional[int]) -> None:
    """Raise ValueError naming the first count below minimum (None counts
    are left to their default). Counts reach jitted modulo and division,
    where a zero raises nothing and the run trains wrongly."""
    for name, value in counts.items():
        if value is not None and value < minimum:
            raise ValueError(
                f"{agent}'s {name} is at least {minimum}, got {value}: set"
                f" {name}={minimum} or more."
            )


# -- Shared knobs an algorithm may take beyond the ones every agent takes ---
@dataclass(kw_only=True, eq=False, repr=False)
class GradientClipping:
    """Gradient clipping of both networks' optimisers.

    Args:
        max_grad_norm: Clip each network's gradients to this global norm
            (OptimizerConfig); None leaves them unclipped, as does +inf, a
            sweep's "none".
    """

    max_grad_norm: Optional[float] = None

    sweepable: ClassVar[frozenset[str]] = frozenset({"max_grad_norm"})
    derived_at_construction: ClassVar[Mapping[str, tuple]] = MappingProxyType(
        {
            "max_grad_norm": (
                ("actor_optimizer_args", "max_grad_norm"),
                ("critic_optimizer_args", "max_grad_norm"),
            )
        }
    )


@dataclass(kw_only=True, eq=False, repr=False)
class AdamEpsilon:
    """The epsilon of both networks' optimisers (OptimizerConfig.eps), for
    the agents on the shared training loop.

    Args:
        adam_eps: Added to the root of the second moment in each step's
            denominator; each agent defaults to its reference's (torch's
            1e-8 unless its page says otherwise).
    """

    adam_eps: float = 1e-8

    derived_at_construction: ClassVar[Mapping[str, tuple]] = MappingProxyType(
        {
            "adam_eps": (
                ("actor_optimizer_args", "eps"),
                ("critic_optimizer_args", "eps"),
            )
        }
    )


@dataclass(kw_only=True, eq=False, repr=False)
class TimeLimits:
    """How the agents on the shared collector learn across a time limit.

    Args:
        bootstrap_truncations: A truncated episode's last step bootstraps on
            the value of its final state; False stores it as a termination,
            which ends the return there, as ppo2 and CleanRL read gym's time
            limits (the env still resets as before).
    """

    bootstrap_truncations: bool = True

    sweepable: ClassVar[frozenset[str]] = frozenset({"bootstrap_truncations"})

    def make_collector(self, key: jax.Array, *args: Any, **options: Any) -> Any:
        """The collector state; a sweep member's (bootstrap_truncations
        traced) stores its time limits as its own."""
        if swept(self.bootstrap_truncations):
            options["swept_bootstrap_truncations"] = jnp.asarray(
                self.bootstrap_truncations, jnp.float32
            )
        return super().make_collector(key, *args, **options)  # type: ignore[misc]


@dataclass(kw_only=True, eq=False, repr=False)
class TorchLinearInit:
    """The networks' initialisation, for the agents whose networks Ajax
    builds (TrainContext.initialise).

    Args:
        torch_linear_init: Every dense layer, a CNN's too, at torch
            nn.Linear's default (kernel and bias uniform in
            +-1/sqrt(fan_in)), as Stable-Baselines3 with ortho_init=False,
            in place of the agent's initialisers; a memory block and a
            learned log-std keep theirs.
    """

    torch_linear_init: bool = False

    sweepable: ClassVar[frozenset[str]] = frozenset({"torch_linear_init"})


@dataclass(kw_only=True, eq=False, repr=False)
class ObservationNormalization:
    """Observations normalised inside the agent.

    Args:
        normalize_observations: Normalise the observations the networks read
            by running statistics.
        observation_clip: With normalize_observations, clip the normalised
            observations to +-observation_clip, as baselines' VecNormalize
            does (clipob=10). An on-policy agent's, stored normalised at
            collection; a replay agent normalises inside its networks, which
            do not clip, so it refuses one.
    """

    normalize_observations: bool = False
    observation_clip: Optional[float] = None

    #: A sweep switches normalisation per member (0 or 1), every member
    #: keeping the statistics; on-policy agents also vary the clip (+inf for
    #: none).
    sweepable: ClassVar[frozenset[str]] = frozenset(
        {"normalize_observations", "observation_clip"}
    )
    switched_off_when_built_on: ClassVar[frozenset[str]] = frozenset(
        {"normalize_observations"}
    )

    def sweepable_fields(self) -> frozenset[str]:
        fields: frozenset[str] = super().sweepable_fields()  # type: ignore[misc]
        if not self.normalize_observations:
            # Built without, the agent keeps no statistics a member could read.
            return fields.difference({"normalize_observations", "observation_clip"})
        if self.replays_transitions:  # type: ignore[attr-defined]
            # Its networks normalise what they read, unclipped (check).
            return fields.difference({"observation_clip"})
        return fields

    def make_collector(self, key: jax.Array, *args: Any, **options: Any) -> Any:
        """The collector state; a sweep member's (normalize_observations or
        observation_clip traced) reads the observations as its own, by the
        statistics every member keeps, which whatever normalises with them
        reads (ajax.environments.obs_norm)."""
        applied, clip = self.normalize_observations, self.observation_clip
        if swept(applied) or swept(clip):
            options["swept_obs_normalization"] = SweptNormalization(
                applied=jnp.asarray(applied, jnp.float32),
                clip=jnp.asarray(jnp.inf if clip is None else clip, jnp.float32),
            )
        return super().make_collector(key, *args, **options)  # type: ignore[misc]


@dataclass(kw_only=True, eq=False, repr=False)
class RewardNormalization:
    """Rewards normalised before the agent learns from them.

    Args:
        normalize_rewards: Divide the rewards learned from by the running
            standard deviation of the discounted return and clip them to
            +-10, as SB3's VecNormalize does (the logged returns stay in the
            env's units).
        reward_normalization_gamma: With normalize_rewards, that return's
            discount: the agent's gamma if None (0.99 for an agent without
            one), 0 for the single-step reward's standard deviation.
    """

    normalize_rewards: bool = False
    reward_normalization_gamma: Optional[float] = None

    #: A sweep switches it per member (0 or 1), every member keeping the
    #: statistics.
    sweepable: ClassVar[frozenset[str]] = frozenset({"normalize_rewards"})
    switched_off_when_built_on: ClassVar[frozenset[str]] = frozenset(
        {"normalize_rewards"}
    )

    def sweepable_fields(self) -> frozenset[str]:
        # The env wrapper discounts the return it divides by with the gamma
        # the agent was built with (reward_normalization_gamma None): a
        # member sweeping gamma would keep that one and train apart from
        # its separate run.
        fields: frozenset[str] = super().sweepable_fields()  # type: ignore[misc]
        if not self.normalize_rewards:
            # Built without, the env has no normaliser keeping statistics.
            return fields.difference({"normalize_rewards"})
        if self.reward_normalization_gamma is None:
            return fields.difference({"gamma"})
        return fields

    def make_collector(self, key: jax.Array, *args: Any, **options: Any) -> Any:
        """The collector state; a sweep member's (normalize_rewards traced)
        learns from the env's normalised reward or its own: the rollout
        keeps one, a replay divides by the statistics or not
        (interaction.reward_statistics)."""
        if swept(self.normalize_rewards):
            options["swept_reward_normalization"] = jnp.asarray(
                self.normalize_rewards, jnp.float32
            )
        return super().make_collector(key, *args, **options)  # type: ignore[misc]


@dataclass(kw_only=True, eq=False, repr=False)
class ExpertGuided:
    """An expert the agent tracks.

    Args:
        expert_policy: An expert the collector tracks: its actions, from its
            state along each trajectory, feed the observation features, a
            residual policy and the extensions reading them; each evaluation
            logs its return. It speaks the env's units; the agent reads it in
            its own (agent.expert).
        eval_expert_policy: The expert whose return each evaluation logs
            instead, which takes no other part in the run.
    """

    expert_policy: Optional[Callable] = None
    eval_expert_policy: Optional[Callable] = None


@dataclass(kw_only=True, eq=False, repr=False)
class ImageObservations:
    """Observations holding an image, which the networks read through a CNN
    encoder (NetworkConfig).

    Args:
        cnn_image_shape: The image's (height, width, channels), flattened
            first in each observation. "auto": the image the environment
            declares (octax's games, gymnax's MinAtar games), else none;
            None reads the observations with the MLP encoder.
        cnn_extra_obs_dim: The features after the image, read beside the
            encoder's output.
        cnn_spec: The encoder's layers (CNNSpec); None: the network the
            environment declares for the agent (its reference_networks,
            as octax's games do), else the agent's own default.
    """

    cnn_image_shape: Union[tuple[int, int, int], Literal["auto"], None] = "auto"
    cnn_extra_obs_dim: int = 0
    cnn_spec: Optional[CNNSpec] = None


@dataclass(kw_only=True, eq=False, repr=False)
class NetworkHeads:
    """Each network's own hidden layers after its trunk
    (NetworkConfig.head_architecture), for the agents whose networks Ajax
    assembles: the actor's and each critic's, between the trunk (the
    encoder, then the memory block; shared with share_encoder) and the
    output layers; a Q-network's, between its encoder and its Q-values.

    Args:
        head_architecture: Those layers, written as an architecture is
            (("256", "relu")); () reads the trunk's features
            linearly. None: the network the environment declares for the
            agent (reference_networks), else the agent's reference.
        head_kernel_init: Their kernel initializer, named as the other
            kernel initializer settings (the arguments ending in kernel_init)
            are. None: as head_architecture's default, else the encoder's.
    """

    head_architecture: Optional[tuple[str, ...]] = None
    head_kernel_init: Optional[str] = None


@dataclass(kw_only=True, eq=False, repr=False)
class EncoderSharing:
    """An actor and a critic that may read their observations through one
    encoder.

    Args:
        share_encoder: One encoder (the MLP or CNN, and the memory block) for
            the actor and the critic (NetworkConfig.share_encoder): the
            critic owns it and the critic's optimiser steps it, at
            critic_learning_rate. PPO and APO train it with both losses
            (one step down their sum); an agent with a Q-critic with the
            critic's loss alone, its actor reading it detached. False: each
            network has its own. None: what the agent's reference code does
            (reference_share_encoder).
    """

    share_encoder: Optional[bool] = None

    def reference_share_encoder(self) -> bool:
        """Whether the agent's reference code gives the actor and the critic
        one encoder, for the networks this agent builds. The model-free
        references keep them apart (sfujim/TD3 TD3.py:81, :85;
        xtma/rlpyt models/pg/mujoco_ff_model.py:34-55; Ni et al.
        2022's recurrent ones, twni2016/pomdp-baselines
        policies/learner.py:213); an agent whose reference shares overrides
        this, citing it."""
        return False


# A mixin's methods read the agent's attributes (env_args, its optimisers),
# which only the agent has: their self is typed Any.
@dataclass(kw_only=True, eq=False, repr=False)
class EntropyTemperature:
    """The entropy temperature alpha of a soft actor-critic, learned towards
    a target entropy (Haarnoja et al., 2018b) unless the agent fixes it
    (ajax.agents.temperature).

    Args:
        alpha_learning_rate: The temperature's Adam learning rate; None: the
            actor's (CrossQ's authors step every network at one rate).
        alpha_init: The temperature's initial value.
        target_entropy_per_dim: The target entropy per dimension of the
            policy's actions (gain mode's gains): a constant, or a function
            of the timestep (ajax.schedule).
        alpha_update_start: The env steps collected before the
            temperature's steps are kept (0: from the first update).
    """

    alpha_learning_rate: Optional[float] = 3e-4
    alpha_init: float = 1.0
    target_entropy_per_dim: Schedule = -1.0
    alpha_update_start: int = 0
    #: Beside its numbers, the learning rate a sweep may vary
    #: (ActorCritic.sweepable): None, the actor's, is no number to sweep.
    sweepable: ClassVar[frozenset[str]] = frozenset({"alpha_learning_rate"})
    #: Set on ReplayAgent.before_env_steps's copy alone.
    ignores_update_starts: ClassVar[bool] = False
    #: The timestep before which the loop calling this copy's update runs
    #: none (ReplayAgent.from_update_start): a start at or before it is
    #: reached at every update.
    first_update_timestep: ClassVar[int] = 0
    #: Set on ReplayAgent.without_actor_steps's copy alone.
    leaves_actor_out: ClassVar[bool] = False

    @property
    def alpha_args(self: Any) -> AlphaConfig:
        """The temperature's learning rate and initial value."""
        rate = self.alpha_learning_rate
        if rate is None:
            rate = self.actor_optimizer_args.learning_rate
        return AlphaConfig(learning_rate=rate, alpha_init=self.alpha_init)

    @property
    def target_entropy(self: Any) -> Schedule:
        """target_entropy_per_dim times the policy's action width (gain
        mode's gains), at each timestep for a schedule."""
        per_dim, width = self.target_entropy_per_dim, policy_action_dim(self.env_args)
        if callable(per_dim):
            return lambda timestep: per_dim(timestep) * width
        return per_dim * width

    def target_entropy_at(self, timestep: Any) -> jax.Array:
        """The target entropy at timestep."""
        return jnp.asarray(schedule_value_at(self.target_entropy, timestep))

    def temperature_update_due(
        self, timestep: Any, extensions: Any
    ) -> Union[bool, jax.Array]:
        """Whether the temperature's step counts at timestep: from
        alpha_update_start on (update_steps.reached), never while an
        extension sets the temperature itself (MEW) or on a gradient step
        leaving the actor out (ReplayAgent.without_actor_steps)."""
        if extensions.sets_temperature or self.leaves_actor_out:
            return False
        if self.ignores_update_starts:
            return True
        if self.alpha_update_start <= self.first_update_timestep:
            return True
        return reached(self.alpha_update_start, timestep)


@dataclass(kw_only=True, eq=False, repr=False)
class PolicyUpdateStart:
    """An actor-critic whose actor's steps count from a timestep on, every
    replay actor-critic's knob (SAC's, kept for its probes and its users).

    Args:
        policy_update_start: The env steps collected before the actor's
            steps are kept (0: from the first update).
    """

    policy_update_start: int = 0
    #: Set on ReplayAgent.before_env_steps's copy alone.
    ignores_update_starts: ClassVar[bool] = False
    #: As EntropyTemperature's (ReplayAgent.from_update_start).
    first_update_timestep: ClassVar[int] = 0
    #: As EntropyTemperature's (ReplayAgent.without_actor_steps).
    leaves_actor_out: ClassVar[bool] = False

    def policy_update_due(self, timestep: Any) -> Union[bool, jax.Array]:
        """Whether the actor's step counts at timestep: from
        policy_update_start on (update_steps.reached); the Python True, with
        no gate, where every update comes after it; the Python False on a
        gradient step leaving the actor out (ReplayAgent.without_actor_steps)."""
        if self.leaves_actor_out:
            return False
        if self.ignores_update_starts:
            return True
        if self.policy_update_start <= self.first_update_timestep:
            return True
        return reached(self.policy_update_start, timestep)

    def keeps_actor_metrics(self) -> bool:
        """An actor waiting for policy_update_start skips the updates before
        it, which log its last step's metrics (update_steps.run_actor_if)."""
        return self.policy_update_start > 0


def _agents_acting_in(action_space: str) -> list[str]:
    """The names of Ajax's agents acting in action_space."""
    import ajax  # ajax imports this module: resolved at call time

    agents = [getattr(ajax, name) for name in ajax.__all__]
    return sorted(
        agent.__name__
        for agent in agents
        if isinstance(agent, type)
        and issubclass(agent, DeclaredAgent)
        and agent.action_space in (action_space, "any")
    )


def _train_state(agent_state: Any) -> Any:
    """The state of train's (state, evaluations), or of the state itself;
    the evaluations alone are refused, since no policy is in them."""
    if isinstance(agent_state, tuple) and len(agent_state) == 2:
        agent_state = agent_state[0]
    if isinstance(agent_state, Evaluations):
        raise TypeError(
            "This is train's second value, the evaluations; pass the first,"
            " the state: state, evaluations = agent.train(...)."
        )
    if agent_state is None or isinstance(agent_state, (int, float, str)):
        raise TypeError(
            f"{agent_state!r} is not a state: pass the state agent.train or"
            " ajax.load returned, first, as in agent.evaluate(state, episodes=5)."
        )
    return agent_state


_Acting = TypeVar("_Acting", bound=Callable[..., Any])


def acts_with_its_own_state(method: _Acting) -> _Acting:
    """method saying so when the state it is given was trained by another
    agent or on another environment: its networks then meet inputs of
    another shape, which flax reports as a parameter of the wrong shape
    without naming the state."""

    @wraps(method)
    def call(self: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            return method(self, *args, **kwargs)
        except ScopeParamShapeError as error:
            raise ValueError(
                f"{self.name} cannot act with this state: its networks read"
                " inputs of another shape than this agent's environment gives"
                f" ({str(error).split(' (http')[0]}) A state acts with the"
                " agent and the environment that trained it: pass the one this"
                " agent's train or load returned."
            ) from error

    return cast("_Acting", call)


@dataclass(eq=False, repr=False)
class DeclaredAgent(ActorCritic):
    """An agent whose constructor is its fields' (keyword-only but
    env_id): the knobs every agent takes, its family's, its mixins' and
    its own.

    The family reads some fields by name. Every field named like an
    ActorCritic argument (ACTOR_CRITIC_ARGS:
    actor_learning_rate, critic_architecture, ...) reaches it;
    expert_policy is the agent's expert; an agent claiming the
    discounted capability declares gamma, or construction raises
    TypeError, and reward_scale if it scales its rewards
    (DISCOUNT_FIELDS). Its family may read more
    (ReplayAgent, OnPolicyAgent).

    Args:
        env_id: The environment's id, or an environment.
        n_envs: The environments stepped in parallel.
        env_params: The environment's parameters; its defaults if None.
        weight_decay: Decoupled weight decay of the networks' optimisers
            (OptimizerConfig).
        episode_length: Simulator steps per episode (brax / playground).
        action_repeat: Simulator steps per agent step (brax / playground).
        extensions: The extensions applied in the training loop.
    """

    env_id: Union[str, EnvType]
    _: KW_ONLY
    n_envs: int = 1
    env_params: Optional[EnvParams] = None
    weight_decay: float = 0.0
    episode_length: Optional[int] = None
    action_repeat: int = 1
    extensions: Sequence[Extension] = ()

    #: The action spaces the algorithm acts in: "continuous", "discrete", "any".
    action_space: ClassVar[str] = "continuous"
    #: Its loop (make_context's TrainLoop) stops on train's checkpoint_path.
    stops_between_chunks: ClassVar[bool] = True

    #: Arguments an agent no longer takes, each with what replaces it: passing
    #: one raises with that, not as an unknown argument.
    removed_arguments: ClassVar[Mapping[str, str]] = MappingProxyType({})

    #: Numbers a sweep refuses (ActorCritic.unsweepable).
    unsweepable: ClassVar[Mapping[str, str]] = MappingProxyType(
        {
            "weight_decay": (
                "construction builds it into the optimisers, whose chain takes a"
                " decay step only above 0; no member rebuilds them yet."
            )
        }
    )

    def __new__(cls, *positional: Any, **kwargs: Any) -> Self:
        # Python's own TypeError names an unknown argument and nothing else.
        parameters = inspect.signature(cls.__init__).parameters
        takes = [
            name
            for name, parameter in parameters.items()
            if parameter.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
            and name != "self"
        ]
        if len(positional) > len(takes):
            raise TypeError(extra_positional_arguments(cls.__name__, positional, takes))
        open_ended = any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        )
        for name in kwargs:
            if name in cls.removed_arguments:
                raise TypeError(
                    f"{cls.__name__} no longer takes {name!r}:"
                    f" {cls.removed_arguments[name]} (the CHANGELOG's upgrade notes)."
                )
            if name not in parameters and not open_ended:
                raise TypeError(unknown_argument(cls.__name__, name, parameters))
        return super().__new__(cls)

    def __post_init__(self) -> None:
        # The run config the loggers record: the call, before any check.
        self.config = {
            field.name: getattr(self, field.name)
            for field in dataclasses.fields(self)
            if field.init
        }
        self.config.update({"algo_name": self.name})
        # Before anything reads the image (actor_critic_args): from the id,
        # as the environment is built later.
        self._reference_networks = declared_networks(self.env_id)
        if isinstance(self, ImageObservations) and self.cnn_image_shape == "auto":
            networks = self._reference_networks
            image = None if networks is None else networks.image_shape
            object.__setattr__(self, "cnn_image_shape", image)
        names = self.field_names()
        if "discounted" in self.capabilities and "gamma" not in names:
            raise TypeError(
                f"{self.name} claims the 'discounted' capability, so it declares"
                " gamma, the discount its value estimate reads."
            )
        self.check()
        for name in sorted(names):
            if name.endswith("architecture"):
                warn_widths_without_activation(self.name, name, getattr(self, name))
        shared = {
            name: getattr(self, name) for name in ACTOR_CRITIC_ARGS.intersection(names)
        }
        derived = self.actor_critic_args()
        # A derived argument may resolve a field the caller left None (PPO's
        # reference initialisation), never replace a value the caller gave.
        given = sorted(
            name
            for name in set(derived).intersection(shared)
            if shared[name] is not None
        )
        if given:
            raise TypeError(
                f"{self.name}.actor_critic_args() may only fill a field left None;"
                f" it would replace {', '.join(given)}."
            )
        expert = getattr(self, "expert_policy", None)
        arguments = dict(shared)
        arguments.update(derived)
        ActorCritic.__init__(self, **arguments)
        # ActorCritic writes the expert in agent units over the field: the
        # wrapper moves to expert, and the field keeps the caller's, which
        # dataclasses.replace passes to the next agent (on its own env).
        self._expert = getattr(self, "expert_policy", None)
        if expert is not None:
            self.expert_policy = expert
        if self.action_space != "any" and self.env_args.continuous != (
            self.action_space == "continuous"
        ):
            found = "continuous" if self.env_args.continuous else "discrete"
            raise ValueError(
                f"{self.name} only supports {self.action_space} action spaces."
                f" This environment's actions are {found}; the agents acting"
                f" in them: {', '.join(_agents_acting_in(found))}."
            )
        settings = self.optimizer_settings()
        # The extensions' (a critic-only eps) over the agent's reference, on
        # the networks the agent has: elsewhere they would change nothing.
        extension_settings = self.extension_stack.optimizer_settings()
        lacking = sorted(set(extension_settings).difference(self.run_capabilities()))
        if lacking:
            raise ValueError(
                f"An extension sets the optimiser of {self.name}'s"
                f" {' and '.join(lacking)}, which {self.name} has none of."
            )
        for network in ("actor", "critic"):
            name = f"{network}_optimizer_args"
            own = {**settings, **extension_settings.get(network, {})}
            setattr(self, name, getattr(self, name).replace(**own))
        network_settings = self.network_settings()
        # The extensions' (GSDE's actor head) over the agent's reference.
        network_settings.update(self.extension_stack.network_settings())
        if network_settings:
            self.network_args = self.network_args.replace(**network_settings)
        if isinstance(self, TimeLimits):
            bootstraps = self.bootstrap_truncations
            self.env_args = self.env_args.replace(bootstrap_truncations=bootstraps)
        if isinstance(self, EncoderSharing):
            share_encoder = self.share_encoder
            if share_encoder is None:
                share_encoder = self.reference_share_encoder()
            self.network_args = self.network_args.replace(share_encoder=share_encoder)
        self._use_the_reference_networks()
        self._build_family()
        self.setup()
        self._check_image_encoder()
        object.__setattr__(self, "_built", True)

    def _use_the_reference_networks(self) -> None:
        """The network the environment declares for this agent (its
        reference_networks, ReferenceNetworks.for_agent; octax's games:
        their authors' networks; MinAtar's: MinAtar's) over the agent's own
        reference, field by field, and the caller's cnn_spec, head_architecture and
        head_kernel_init over both. Read after the environment is built,
        which the agent's own reference (actor_critic_args) comes before."""
        declared = self._reference_networks
        reference = (
            ReferenceNetwork() if declared is None else declared.for_agent(type(self))
        )
        settings: dict[str, Any] = {}
        if isinstance(self, ImageObservations) and self.cnn_image_shape is not None:
            if self.cnn_spec is None and reference.cnn_spec is not None:
                settings["cnn_spec"] = reference.cnn_spec
        if isinstance(self, NetworkHeads):
            for name in ("head_architecture", "head_kernel_init"):
                value = getattr(self, name)
                if value is None:
                    value = getattr(reference, name)
                if value is not None:
                    settings[name] = value
        if "head_architecture" in settings:
            settings["head_architecture"] = tuple(settings["head_architecture"])
        if settings:
            self.network_args = self.network_args.replace(**settings)

    def _check_image_encoder(self) -> None:
        """Says when a gymnax environment's image observations are read
        without the CNN encoder, unless the caller chose it (None), and
        refuses an image shape other than the environment's."""
        env = self.env_args.env
        if not isinstance(self, ImageObservations) or get_env_type(env) != "gymnax":
            return
        raw = get_raw_env(env)
        image = tuple(raw.observation_space(raw.default_params).shape)
        if len(image) != 3:
            return
        if self.cnn_image_shape is None:
            if self.config.get("cnn_image_shape") is None:
                return
            warn_user(
                f"The observations are images of shape {image}, read here by an"
                " MLP on the flattened image. Pass"
                f" cnn_image_shape={image} to read them with a CNN encoder."
            )
        elif self.cnn_extra_obs_dim == 0 and tuple(self.cnn_image_shape) != image:
            raise ValueError(
                f"cnn_image_shape={tuple(self.cnn_image_shape)}, but the"
                f" environment's images have shape {image} (height, width,"
                f" channels): pass cnn_image_shape={image}."
            )

    def __setattr__(self, name: str, value: Any) -> None:
        # Fixed once built, so what trains is what the run config logs;
        # other attributes (network_args, a monkeypatched method) stay
        # writable.
        built = getattr(self, "_built", False)
        if built and name in self.field_names():
            raise AttributeError(
                f"{self.name}'s {name} is fixed once the agent is built (its run"
                f" config logs it): build another, dataclasses.replace(agent,"
                f" {name}=...)."
            )
        object.__setattr__(self, name, value)

    @classmethod
    def field_names(cls) -> frozenset[str]:
        return frozenset(field.name for field in dataclasses.fields(cls))  # type: ignore[arg-type]

    @classmethod
    def preset(cls, name: str, env_id: Union[str, EnvType], **overrides: Any) -> Self:
        """The agent with the settings its reference tunes for the task
        name, from its module's PRESETS table (ajax.agents.presets), the
        overrides given winning over them. Its run config records the
        name under "preset"."""
        table = presets_of(cls)
        if name not in table:
            known = ", ".join(sorted(table)) or "none"
            raise ValueError(
                f"{cls.__name__} has no preset {name!r}; its presets: {known}."
            )
        arguments = dict(table[name].overrides)
        arguments.update(overrides)
        agent = cls(env_id, **arguments)
        agent.config.update({"preset": name})
        return agent

    def _build_family(self) -> None:
        """What the family builds from the fields, before the agent's
        setup (ReplayAgent: the replay)."""

    # -- What an agent may add (each a no-op here; none needs super()) -------
    def check(self) -> None:
        """Refuse arguments the algorithm cannot take, before anything is
        built."""

    def actor_critic_args(self) -> dict[str, Any]:
        """ActorCritic arguments the paper fixes (initialisations, heads) or
        derives from the fields (CrossQ's learning rates and widths). One
        named like a field only resolves it where the caller left it None
        (TypeError otherwise)."""
        return {}

    def optimizer_settings(self) -> dict[str, Any]:
        """OptimizerConfig settings both networks' optimisers take (the
        reference's Adam: its eps, its betas)."""
        return {}

    def network_settings(self) -> dict[str, Any]:
        """NetworkConfig settings the reference fixes beyond ActorCritic's
        arguments (REDQ's squash_log_det_eps, TQC's critic_quantiles)."""
        return {}

    def extension_values(self, configs: dict[str, Any]) -> dict[str, Any]:
        """Values only the agent has, which its extension_context may name
        (configs: the run's env_args, network_args and optimisers)."""
        del configs
        return {}

    def evaluation_options(self) -> dict[str, Any]:
        """Each evaluation's options beyond the expert and the critic's
        estimate (ajax.log.evaluate_and_log's: APO's
        avg_reward_mode)."""
        return {}

    def evaluation_kwargs(self) -> dict[str, Any]:
        """Each evaluation's arguments: the expert, the critic's estimate,
        the expert whose return it logs (eval_expert_policy, in agent units)
        and the agent's evaluation_options."""
        kwargs = {"expert_policy": self.expert, "value_estimate": self.value_estimate()}
        eval_expert = getattr(self, "eval_expert_policy", None)
        if eval_expert is not None:
            kwargs.update({"eval_expert_policy": self._in_agent_units(eval_expert)})
        kwargs.update(self.evaluation_options())
        return kwargs

    def uniform_steps(self) -> Optional[int]:
        """The steps an off-policy family's collection acts uniformly for:
        the warm-up, until learning_starts (None), for an agent claiming the
        warmup capability; none otherwise (TQC's authors act with the policy
        from the first step)."""
        return None if "warmup" in self.capabilities else 0

    def keeps_actor_metrics(self) -> bool:
        """Whether the update keeps its actor's last metrics on the state, for
        the updates whose actor step it skips to log
        (update_steps.run_actor_if): the loop gives the state their slot."""
        return False

    def setup(self) -> None:
        """What the agent derives or checks once its env, networks and family
        are built: IQL's value optimiser, PPO's checks of its minibatch scheme
        (they need n_envs)."""

    def check_recurrent_options(self, extensions: Sequence[Extension]) -> None:
        """Refuse what a run with memory cannot take: an expert or
        extensions, which the shared collection does not carry through a
        recurrent policy (APG's rollout does)."""
        unsupported_recurrent_options(
            self.name, expert_policy=self.expert, extensions=tuple(extensions) or None
        )

    @property
    def expert(self) -> Any:
        """The agent's expert in agent units (ActorCritic wraps it), if any;
        the expert_policy field holds the one passed in."""
        return self._expert

    def value_estimate(self) -> Optional[ValueEstimate]:
        """The critic's estimate of the return each evaluation compares, on
        the agent's discount and reward scale; none without a discounted
        critic."""
        capabilities = self.capabilities
        if "discounted" not in capabilities:
            return None
        if "q_critic" in capabilities:
            value = action_value
        elif "v_critic" in capabilities:
            value = state_value
        else:
            return None
        # gamma is declared (__post_init__); reward_scale is 1 where it is not.
        gamma, reward_scale = (getattr(self, name, 1.0) for name in DISCOUNT_FIELDS)
        return ValueEstimate(value, gamma, reward_scale)

    @named_arguments
    def policy(self, agent_state: Any, seed_index: int = 0) -> Policy:
        """The policy of seed seed_index of agent_state (train's state, or
        its (state, out)), acting in the environment's units exactly as the
        agent's evaluation acts (ajax.policy.Policy)."""
        agent_state = _train_state(agent_state)
        seeds = int(jax.tree.leaves(agent_state.rng)[0].shape[0])
        if not 0 <= seed_index < seeds:
            raise IndexError(
                f"seed_index={seed_index}, but the state holds {seeds} seed(s):"
                f" 0 to {seeds - 1}."
            )
        one_seed = one_member(agent_state, seed_index)
        return Policy(self.policy_parts(), one_seed)

    @named_arguments
    @acts_with_its_own_state
    def evaluate(
        self,
        agent_state: Any,
        episodes: int = 10,
        seed: int = 0,
        env: Any = None,
        env_params: Any = None,
    ) -> jax.Array:
        """The returns of fresh episodes (their number is episodes) of each
        member's trained policy: a row per member of agent_state (train's state, or its
        (state, out)), a column per episode. The policy acts as
        agent.policy does, exactly as the agent's evaluation acts; the argument seed
        draws the episodes' starts. On a Gymnasium environment the episodes
        step in Python, a member after another. Its mean over a row is that
        member's score::

            state, _ = agent.train(seed=[0, 1], n_timesteps=50_000)
            agent.evaluate(state).mean(axis=1)

        The arguments env and env_params evaluate the policy elsewhere, for a
        generalisation or robustness study: env an environment by id (as
        the constructor takes it) or an env object, env_params its params,
        or the training environment's changed params when env is not given.
        The environment must give observations of the same shape and take
        the same actions as the training one; one that does not is refused::

            longer = agent.env_args.env_params.replace(length=1.0)
            agent.evaluate(state, env_params=longer)
        """
        agent_state = _train_state(agent_state)
        env_args = held_out_env_args(self.env_args, env, env_params)
        acting = self
        if env_args is not self.env_args:
            # The policy maps its actions onto the bounds of the environment
            # it acts in, and its controller reads that environment.
            acting = copy.copy(self)
            object.__setattr__(acting, "env_args", env_args)
        build = acting.policy_parts()
        members = int(jax.tree.leaves(agent_state)[0].shape[0])
        keys = split_by_index(jax.random.PRNGKey(seed), members)

        def one_member(state: Any, key: jax.Array) -> jax.Array:
            return policy_returns(env_args, build(state), episodes, key)[0]

        if not steps_in_python(env_args.env):
            return jax.jit(jax.vmap(one_member))(agent_state, keys)
        # A Gymnasium environment steps in Python on one pool of copies:
        # the members run one after another, as they train.
        run = jax.jit(one_member)
        rows = [
            run(jax.tree.map(lambda leaf, m=member: leaf[m], agent_state), keys[member])
            for member in range(members)
        ]
        return jnp.stack(rows)

    @named_arguments
    @acts_with_its_own_state
    def render(
        self,
        agent_state: Any,
        path: Any,
        seed_index: int = 0,
        seed: int = 0,
        max_steps: Optional[int] = None,
        draw: Optional[Callable[[Any], Any]] = None,
    ) -> str:
        """Saves one fresh episode of seed seed_index's trained policy as an
        animation at path, and returns the path. The policy acts as in
        agent.evaluate; the argument seed draws the episode's start, and
        max_steps cuts a long episode short. The file is a .gif, or
        an .html page on Brax (ajax.render.animation_suffix)::

            state, _ = agent.train(seed=0, n_timesteps=50_000)
            agent.render(state, "cartpole.gif")

        The argument draw draws an environment Ajax has no drawing for, such as one
        of your own: a function from one environment state (its own
        fields, without a leading axis) to a (height, width, 3)
        picture, 8-bit or floats in [0, 1]. Given, it is what draws."""
        path = str(path)
        suffix = animation_suffix(self.env_args.env, draw)
        if not path.lower().endswith(suffix):
            raise ValueError(
                f"An episode of this environment is saved as a {suffix} file:"
                f" pass a path ending in {suffix}, not {path!r}."
            )
        policy = self.policy(agent_state, seed_index)
        parts = policy.build(policy.agent_state)
        render_episode(
            self.env_args, parts, jax.random.PRNGKey(seed), path, max_steps, draw
        )
        return path

    @named_arguments
    @acts_with_its_own_state
    def log_episode(
        self,
        agent_state: Any,
        logging_config: Any,
        step: int,
        seed_index: int = 0,
        seed: int = 0,
        max_steps: Optional[int] = None,
        draw: Optional[Callable[[Any], Any]] = None,
    ) -> str:
        """Saves one fresh episode of seed seed_index's trained policy, as
        agent.render does, and logs it with its return at environment step
        step to the run the last train call logged for that seed, through
        each backend of logging_config with a log_episode method
        (TensorBoardBackend, WandbBackend). Returns the file's path,
        folder/videos/RUN_ID/step_STEP.gif (.html on Brax)::

            logging = LoggingConfig(backends=(TensorBoardBackend("runs"),))
            state, _ = agent.train(seed=0, n_timesteps=50_000, logging_config=logging)
            agent.log_episode(state, logging, step=50_000)

        The episode is the one agent.evaluate(state, episodes=1, seed=seed)
        scores for that seed, and the logged return is its score; it is cut
        short after max_steps steps, if given. The animation has a frame per
        action: the state at the reset and after every step but the last,
        whose state is already the next episode's (and after the last too,
        when max_steps cuts the episode)."""
        suffix = animation_suffix(self.env_args.env, draw)
        # Set by train; an agent never trained has none.
        run_ids = getattr(self, "run_ids", [])
        if seed_index >= len(run_ids):
            raise ValueError(
                f"No logged run has seed index {seed_index}: log_episode logs to"
                " the runs of the last train call given a logging_config, and"
                f" that call logged {len(run_ids)}. Train with"
                " logging_config=LoggingConfig(...) first."
            )
        run_id = run_ids[seed_index]
        folder = os.path.join(logging_config.folder or ".", "videos", run_id)
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, f"step_{step}{suffix}")
        state = _train_state(agent_state)
        members = int(jax.tree.leaves(state)[0].shape[0])
        # evaluate's key for this member, so the episode is the one it scores.
        key = split_by_index(jax.random.PRNGKey(seed), members)[seed_index]
        policy = self.policy(state, seed_index)
        parts = policy.build(policy.agent_state)
        episode_return = render_episode(
            self.env_args, parts, key, path, max_steps, draw
        )
        for backend in logging_config.run_backends:
            log = getattr(backend, "log_episode", None)
            if log is not None:
                log(run_id, step, path, episode_return)
        return path

    def policy_parts(self) -> Callable[[Any], PolicyParts]:
        """How the agent acts on one seed's state: as the shared evaluation
        acts (ajax.policy.evaluation_policy), through the run's controller,
        its extensions bound as in training."""
        loop, _ = self.make_context(1)
        return partial(
            evaluation_policy,
            self.env_args,
            expert_policy=self.expert,
            controller=make_run_controller(self.env_args, None, loop.extensions),
            recurrent=self.network_args.memory is not None,
        )

    @named_arguments
    @acts_with_its_own_state
    def predict(
        self,
        agent_state: Any,
        observation: Any,
        seed_index: int = 0,
        deterministic: bool = True,
    ) -> jax.Array:
        """The action at observation (one, or a batch with a row per env) in
        the environment's units, as agent.policy(agent_state, seed_index)
        acts at an episode's start; the policy is built once per state and
        seed. A policy carrying memory from one step to the next refuses:
        one call cannot carry it, agent.policy does."""
        if not deterministic:
            raise ValueError(
                "predict acts as the evaluation does, on the actor's mean or"
                " most likely action: deterministic=False is not supported."
            )
        cached = getattr(self, "_predicting", None)
        if cached is None or cached[0] is not agent_state or cached[1] != seed_index:
            # Concrete also when predict is first called inside a traced
            # function (record's rollout): the policy is kept across calls.
            with jax.ensure_compile_time_eval():
                policy = self.policy(agent_state, seed_index)
            if policy.has_memory:
                raise ValueError(
                    f"{self.name}'s policy carries memory from one step to the"
                    " next (a recurrent actor, a stateful expert or feature, a"
                    " command, a world model's state), which one predict call"
                    " cannot carry: act with policy = agent.policy(state),"
                    " carry = policy.reset(n_envs), policy.act(obs, carry, ...)."
                )
            self._predicting = (agent_state, seed_index, policy)
        policy = self._predicting[2]
        observation = jnp.asarray(observation)
        obs_shape, _ = get_state_action_shapes(self.env_args.env)
        rank = len(obs_shape)
        sized = all(isinstance(size, int) for size in obs_shape)
        own = observation.shape[max(observation.ndim - rank, 0) :]
        if sized and (own != tuple(obs_shape) or observation.ndim > rank + 1):
            raise ValueError(
                f"observation has shape {observation.shape}; this environment's"
                f" have shape {tuple(obs_shape)}: pass one, or a batch with a"
                " row per env."
            )
        single = observation.ndim == len(obs_shape)
        batch = observation[None] if single else observation
        action, _ = policy.act(batch, policy.reset(batch.shape[0]))
        return action[0] if single else action

    def make_context(
        self,
        total_timesteps: int,
        num_episode_test: int = 1,
        *,
        env_args: Optional[EnvironmentConfig] = None,
        actor_optimizer_args: Optional[OptimizerConfig] = None,
        critic_optimizer_args: Optional[OptimizerConfig] = None,
        network_args: Optional[NetworkConfig] = None,
        extensions: Optional[Sequence[Extension]] = None,
        run_ids: Optional[Sequence[str]] = None,
        logging_config: Any = None,
        start_timestep: int = 0,
        end_timestep: Optional[int] = None,
        offline_data: Any = None,
    ) -> tuple[TrainLoop, TrainContext]:
        """The loop and the context of one train function, on the agent's
        own configs and extensions unless others are given: the extensions
        bound to the keys of its extension_context. Its family's
        make_train builds the run on them; a test calls
        agent.make_context(n) to call init or update alone."""
        configs: dict[str, Any] = {
            "env_args": env_args,
            "actor_optimizer_args": actor_optimizer_args,
            "critic_optimizer_args": critic_optimizer_args,
            "network_args": network_args,
        }
        configs = {
            name: getattr(self, name) if config is None else config
            for name, config in configs.items()
        }
        if extensions is None:
            extensions = tuple(self.extension_stack.extensions)
        # The networks this call's extensions shape (GSDE's actor head), as
        # the agent's own extensions shaped its network_args when it was built.
        stack = ExtensionStack(extensions)
        network_settings = stack.network_settings()
        if network_settings:
            configs["network_args"] = configs["network_args"].replace(
                **network_settings
            )
        # And their optimisers (a sweep member's swept eps among them).
        for network, settings in stack.optimizer_settings().items():
            name = f"{network}_optimizer_args"
            configs[name] = configs[name].replace(**settings)
        env_args, network_args = configs["env_args"], configs["network_args"]
        buffer = getattr(self, "buffer", None)  # a replay agent's
        recurrent = network_args.memory is not None
        given = dict(configs)
        given.update(
            {
                "expert_policy": self.expert,
                "buffer": buffer,
                "extensions": tuple(extensions),
                "recurrent": recurrent,
            }
        )
        declared = self.field_names()
        given.update(
            {
                name: getattr(self, name)
                for name in ("gamma", "reward_scale", "num_critics", "subset_size")
                if name in declared
            }
        )
        given.update(self.extension_values(configs))
        unknown = sorted(self.extension_context.difference(given.keys()))
        if unknown:
            raise ValueError(
                f"{self.name}'s extension_context names {', '.join(unknown)},"
                " which DeclaredAgent.make_context does not give its extensions (it"
                f" gives {', '.join(sorted(given))})."
            )
        agent_context = {name: given[name] for name in sorted(self.extension_context)}
        bound = ExtensionStack(extensions).bind_to_agent(**agent_context).extensions
        if recurrent:
            self.check_recurrent_options(bound)
        loop = TrainLoop.create(
            env_args,
            total_timesteps,
            num_episode_test,
            run_ids,
            logging_config,
            bound,
            start_timestep=start_timestep,
            end_timestep=end_timestep,
            expert_policy=self.expert,
            offline_data=offline_data,
            unroll_ticks=getattr(self, "unrolls_ticks", False),
            stop=getattr(self, "stops_on", None),
            plans_ticks=getattr(self, "plans_ticks", None),
        )
        context = TrainContext(
            **configs,
            extensions=loop.extensions,
            total_timesteps=total_timesteps,
            make_collector=partial(
                self.make_collector, loop=loop, network_args=network_args
            ),
            buffer=buffer,
            recurrent=recurrent,
            executed=executed_fn(env_args),
            offline=offline_data is not None,
            torch_linear_init=getattr(self, "torch_linear_init", False),
        )
        return loop, context

    def make_collector(
        self, key: jax.Array, loop: TrainLoop, network_args: NetworkConfig, **options
    ) -> Any:
        """The collector state (init_collector_state), holding a
        stateful expert's state and each env's step in its episode for an
        extension that reads it (JSRLCurriculum), with options an agent's
        own."""
        del network_args
        return init_collector_state(
            key,
            env_args=loop.env_args,
            mode=loop.env_args.mode,
            expert_policy=self.expert,
            count_episode_steps=reads_step_in_episode(loop.extensions),
            **options,
        )


def measure_replay(agent_state: Any) -> dict:
    """What each evaluation logs of a replay agent's replay: the share of its
    rows an expert acted in (replay/expert_share), where the replay keeps the
    flags (a run with an expert). Read at each evaluation, not each update,
    over the whole replay, not one batch."""
    buffer_state = agent_state.collector_state.buffer_state
    if buffer_state is None or "is_expert" not in buffer_state.experience:
        return {}
    return {"replay/expert_share": mean_of_written_rows(buffer_state, "is_expert")}


def reads_step_in_episode(extensions: Iterable[Extension]) -> bool:
    """Whether an extension reads each env's step in its episode, which the
    collector then counts."""
    return any(extension.reads_step_in_episode for extension in extensions)


def reads_last_rollout(extensions: Iterable[Extension]) -> bool:
    """Whether an extension reads the agent's last rollout, which the agent
    then keeps."""
    return any(extension.reads_last_rollout for extension in extensions)


@dataclass(kw_only=True, eq=False, repr=False)
class ReplayAgent(
    AdamEpsilon, TimeLimits, TorchLinearInit, NetworkHeads, DeclaredAgent
):
    """An off-policy agent on a replay of transitions
    (TrainLoop.off_policy): one step per env per iteration and, from
    learning_starts, gradient_steps updates every train_frequency steps;
    offline (train_offline) one update per iteration on a replay of the
    dataset.

    Beyond DeclaredAgent's names, the family reads
    buffer_size, batch_size and learning_starts, which every
    member declares with its paper's values. An agent writes init
    and update, and may replace collection's action pipeline
    (choose_behaviour).

    Args:
        buffer_size: The replay's capacity, in transitions. A run reserves
            memory for the rows it writes up to its horizon
            (total_timesteps), at most buffer_size // n_envs per env, so a
            short run's replay is small (ajax.buffers.ring).
        batch_size: The rows each update samples.
        learning_starts: The env steps collected before the first update
            (0: none).
        train_frequency: The env steps between updates, as SB3's train_freq
            and CleanRL's (dqn.py:195): from learning_starts, an update on
            each tick whose steps collected reach a multiple of it
            (update_steps.reaches_multiple); 1, the default, every tick. An
            evaluation between two updates logs the last one's metrics.
        gradient_steps: The updates on each tick that trains, each on a
            batch it samples on a key of its own, as SB3's gradient_steps:
            at train_frequency 1 and one env, the updates per env step, the
            replay ratio of D'Oro et al. (2023) and REDQ's G. The logs keep
            the tick's last update's metrics, and the extensions'
            post_update runs once a tick, after it, as after DQN's
            n_gradient_steps. Pretraining and an offline iteration update
            once.
        gradient_steps_repeat: What a tick's gradient steps before its last
            repeat: "update", the whole update; "critic", the update with
            the actor's and the temperature's steps left out
            (without_actor_steps), so that the actor steps once a tick, as
            in REDQ (Chen et al., 2021). The critics' targets then follow
            the agent's own rule: SAC's step after every critic step, TD3's
            with its actor, whose policy_delay counts every update. Only an
            actor-critic gating its actor (policy_update_due) takes it.
        replay_on_host: Keep the replay's rows in pinned host memory
            instead of the accelerator's (ajax.buffers.host): the same
            batches for the same keys, each copied to the device as it is
            sampled, which then holds the working set only, so more runs
            share a GPU. Code reading the rows outside the replay's add and
            sample (DAgger's passes, MEW's recent rewards, the expert share
            an expert-guided run logs) refuses a host ring as it compiles.
        replay_final_share: The replay stores each observation once
            (ajax.buffers.successors): a row's next observation is read off
            the next row's, and the rows whose next observation differs (an
            episode a time limit cut, a dataset's terminal row) keep theirs
            among final observations kept for this share of the ring's rows
            (and for every row of a ring of at most 4096 rows per env).
            Its batches are those of a replay storing next_obs whole. None:
            each row stores its next_obs. "auto", the default, takes 1 / L
            from the env's time limit of L agent steps, all that cut episodes
            can need (terminations need none); 0.1, with a warning, where
            the env declares no limit; and None under 10 steps and where no
            share is a bound (an agent keeping terminal observations, a
            dataset in the replay). Set it by hand on an env without a
            declared limit (1 / its limit) or one that also truncates
            episodes by itself: a run needing more than its share stops at
            the end of the chunk (the ticks between two evaluations or
            saves; a call with neither, at its end), naming one that is
            enough. The final observations stay on the device, replay_on_host
            or not.
        replay_obs_decimals: An exploratory option, off by default: the
            replay keeps float observations rounded to this many decimal
            places, as int16, read back as float32, so their rows take half
            the memory (Grossman and Plancher, "Just Round", ICRA 2023: 2 is
            their SAC setting, 1 their PPO one). The agent acts on the env's
            own observations; its updates read rounded ones, so a run is not
            the paper's algorithm: confirmatory runs store float32 (None).
            A checkpoint restores only into the mode it was saved in
            (restore_into's replay_rounding_change converts it).
        replay_obs_float16: The same exploratory option, storing float
            observations as float16: the same memory, with a step relative
            to the value (2^-11 of it) instead of a fixed one, so it keeps
            observations int16 cannot hold at a useful step (Humanoid's
            contact forces, in the thousands). Not with replay_obs_decimals.
        replay_obs_clip: The bound observations are clamped to before
            they are stored in 16 bits (clip * 10^decimals within int16);
            None: 127 when rounding, float16's largest (65504) as float16.
            The train call warns, by dimension, when it clamped any.
    """

    buffer_size: int
    batch_size: int
    learning_starts: int
    train_frequency: int = 1
    gradient_steps: int = 1
    gradient_steps_repeat: Literal["update", "critic"] = "update"
    replay_on_host: bool = False
    replay_final_share: Union[float, None, Literal["auto"]] = "auto"
    replay_obs_decimals: Optional[int] = None
    replay_obs_float16: bool = False
    replay_obs_clip: Optional[float] = None

    replays_transitions = True
    # A dataset's next action, which its replay keeps for a reader (TargetBC);
    # a collected row's is unknown (NaN).
    supported_buffer_fields = frozenset({"next_action"})
    # The default pipelines run the warm-up's chooser (choose_warmup_action);
    # an agent replacing them passes it on (choose_behaviour). The shared
    # collector writes the replay (choose_replay_action).
    supported_extension_phases = LOOP_PHASES.union(
        {
            "on_target",
            "critic_loss",
            "actor_loss",
            "transform_action",
            "actuate",
            "choose_warmup_action",
            "choose_replay_action",
        }
    )
    phase_batch_keys = REPLAY_BATCH_KEYS
    pretrain_context = frozenset({"buffer", "env_args", "seed_index", "update"})
    extension_context = frozenset(
        {"actor_optimizer_args", "buffer", "env_args", "expert_policy"}
    )

    def init(self, key: jax.Array, context: TrainContext) -> Any:
        """A fresh agent state, on the agent's own key layout."""
        raise NotImplementedError

    def update(self, agent_state: Any, context: TrainContext) -> tuple[Any, Any]:
        """One update: (agent_state, logged metrics)."""
        raise NotImplementedError

    def update_start(self) -> int:
        """The env steps collected before the first update."""
        return self.learning_starts

    def choose_behaviour(self, context: TrainContext) -> Optional[Callable]:
        """The action pipeline collection runs; None: the policy's, uniform
        during the warm-up or its chooser's. An agent's own runs the
        chooser too (context.env_args.warmups)."""
        del context
        return None

    def before_env_steps(self) -> Any:
        """The agent as it updates on a dataset before acting, where no env
        step will open its starts (ignores_update_starts). A copy: the agent
        that trains online keeps them, as its run config logs them."""
        agent: Any = copy.copy(self)
        agent.ignores_update_starts = True
        return agent

    def from_update_start(self) -> Any:
        """The agent as the online loop updates it, from update_start() on:
        a wait for a timestep at or before it (policy_update_start,
        alpha_update_start; SAC's 2,000 under its 10,000 learning_starts) is
        over at every update, so its gate, a lax.cond in every update, goes.
        A copy, as before_env_steps's."""
        online: Any = copy.copy(self)
        online.first_update_timestep = self.update_start()
        return online

    def without_actor_steps(self) -> Any:
        """The agent as it runs the gradient steps of a tick before the
        last one under gradient_steps_repeat "critic": policy_update_due and
        temperature_update_due are the Python False, so its update steps
        the critics alone and keeps no actor step (one computed for the
        temperature, as SAC's, is dropped). A copy, as before_env_steps's."""
        critics_alone: Any = copy.copy(self)
        critics_alone.leaves_actor_out = True
        return critics_alone

    def tick_update(
        self, online: Any, context: TrainContext, gradient_steps: int
    ) -> Update:
        """The update of a tick that trains: online's, gradient_steps times
        (update_steps.scan_on_indexed_keys), the steps before the last on
        without_actor_steps's copy under gradient_steps_repeat "critic",
        each followed by the actor's copy of a shared encoder taken from
        the critic (the loop's post_update follows the last)."""

        def updating(agent: Any) -> Callable[[Any, Any], tuple[Any, Any]]:
            return lambda agent_state, _: agent.update(agent_state, context)

        if gradient_steps == 1:
            return updating(online)
        earlier = online
        if self.gradient_steps_repeat == "critic":
            earlier = online.without_actor_steps()

        def earlier_step(agent_state: Any, _: Any) -> tuple[Any, Any]:
            agent_state, aux = earlier.update(agent_state, context)
            return mirror_shared_encoder(agent_state), aux

        def update(agent_state: Any, _transition: Any) -> tuple[Any, Any]:
            # The steps' scan carries one structure, but an update skipping
            # its actor's step (a policy delay, each earlier step under
            # "critic") writes the slot of the actor's last metrics
            # (update_steps.run_actor_if): the state gets it first, as the
            # loop's one_update reads it, and an agent keeping no actor
            # metrics drops it after.
            slotted = with_actor_metrics_slot(
                agent_state, lambda state: earlier.update(state, context)[0]
            )
            stepped, aux = update_steps.scan_on_indexed_keys(
                earlier_step, slotted, gradient_steps, updating(online)
            )
            if agent_state.last_actor_metrics is None:
                if not online.keeps_actor_metrics():
                    stepped = stepped.replace(last_actor_metrics=None)
            return stepped, aux

        return update

    def _build_family(self) -> None:
        if self.gradient_steps < 1:
            raise ValueError(
                f"gradient_steps is at least 1, got {self.gradient_steps}."
            )
        share = self.replay_final_share
        in_range = type(share) in (int, float) and 0 < cast(float, share) <= 1
        if not (in_range or share in (None, "auto")):
            raise ValueError(
                "replay_final_share is 'auto', None or a share of the replay's rows"
                f" in (0, 1], got {share!r}."
            )
        repeat = self.gradient_steps_repeat
        if repeat not in ("update", "critic"):
            raise ValueError(
                f"gradient_steps_repeat is 'update' or 'critic', got {repeat!r}."
            )
        if repeat == "critic" and not isinstance(self, PolicyUpdateStart):
            raise ValueError(
                f"{self.name} has no actor step to leave out of its gradient"
                " steps: gradient_steps_repeat='critic' takes an actor-critic;"
                " 'update' repeats its whole update."
            )
        self._refuse_unrecorded_behaviour()
        if share == "auto" and self.final_share() and self.time_limit() is None:
            warn_user(
                "This environment declares no time limit, so its replay keeps"
                f" final observations for {UNKNOWN_LIMIT_SHARE} of its rows, a"
                " heuristic. Set replay_final_share to 1 / its time limit in"
                " agent steps, or None to store each row's next_obs."
            )
        self.buffer = self.make_replay_buffer()

    def _refuse_unrecorded_behaviour(self) -> None:
        """Refuse an extension asking for the distribution each row's action
        was drawn from (BEHAVIOUR_FIELDS, which supported_buffer_fields lists
        where the actor is a tanh-squashed Gaussian) where a row holds no
        single draw of it: a window replayed through the actor's memory, or
        an n-step row, which sums the steps of several actions."""
        asked = sorted(
            BEHAVIOUR_FIELDS.intersection(self.extension_stack.buffer_fields())
        )
        n_step = getattr(self, "n_step", 1)
        reasons = [
            *(
                ["its networks have memory"]
                if self.network_args.memory is not None
                else []
            ),
            *([f"its rows sum n_step={n_step} steps"] if n_step > 1 else []),
        ]
        if asked and reasons:
            raise ValueError(
                f"{self.name} cannot store {asked}, the distribution of each"
                f" row's action: {' and '.join(reasons)}."
            )

    def evaluation_kwargs(self) -> dict[str, Any]:
        """DeclaredAgent's, and what each evaluation logs of the replay
        (measure_replay)."""
        kwargs = super().evaluation_kwargs()
        kwargs.update({"agent_metrics": measure_replay})
        return kwargs

    def make_replay_buffer(self) -> BufferType:
        return get_buffer(self.buffer_size, self.batch_size, self.n_envs)

    def final_share(self, offline: bool = False) -> Optional[float]:
        """replay_final_share as a number, or None, next_obs stored whole;
        offline: the call trains on a dataset. A collected row keeps a final
        observation where a time limit cut its episode (bootstrap_obs), and
        with keeps_terminal_obs at each termination, which nothing bounds,
        as nothing bounds a dataset's."""
        extensions = self.extension_stack.extensions
        if any(e.rewrites_last_observation for e in extensions):
            return None
        if self.replay_final_share != "auto":
            return self.replay_final_share
        if offline or any(e.writes_dataset_rows for e in extensions):
            return None
        if self.keeps_terminal_obs:
            return None
        return automatic_share(self.time_limit())

    def time_limit(self) -> Optional[int]:
        """The env's shortest time limit, in agent steps; None: not declared."""
        return shortest_time_limit(self.env_args.env, self.env_args.env_params)

    def sweepable_fields(self) -> frozenset[str]:
        # The share sizes the replay's arrays, which every member shares.
        fields: frozenset[str] = super().sweepable_fields()  # type: ignore[misc]
        # So do the rounding's settings, static in its program.
        return fields.difference({"replay_final_share", "replay_obs_clip"})

    def check_result(self, state: Any, out: Any) -> None:
        """Refuses a result whose replay overwrote final observations its
        rows still needed (replay_final_share), and warns when its rounding
        clamped observations; a traced call is not checked."""
        del out
        replay = state.collector_state.buffer_state
        # A traced call (jax.eval_shape, or train inside the caller's own
        # program) holds no values to read: the checks read a run's result.
        if any(isinstance(x, jax.core.Tracer) for x in jax.tree.leaves(replay)):
            return
        check_final_observations(replay)
        warn_clipped_observations(replay)

    def replay_window(self) -> Optional[int]:
        """The rows one replayed sample spans; None: rows alone."""
        return None

    def replay_length(self, rows_per_env: int) -> int:
        """The ring length of the replay of a run writing rows_per_env rows
        per env (ajax.buffers.ring): one more, so that it never reports
        full before its capacity, buffer_size // n_envs, at most that, and
        at least the rows it holds before it can sample."""
        minimum = min_replay_rows(self.batch_size, self.n_envs, self.replay_window())
        capacity = self.buffer_size // self.n_envs
        return count_ring_rows(rows_per_env + 1, capacity, minimum)

    def _prepare_call(
        self,
        state: Any,
        n_timesteps: int,
        start: int,
        horizon: int,
        train_options: dict,
    ) -> tuple[Any, dict]:
        """ActorCritic's, a call that trains sizing its replay for the run's
        horizon, as OwnReplayAgent's does: a run in calls allocates it in
        its first call and never grows it, so each call of the same length
        runs the same programs (a ring of another length is another program
        to compile) and copies no ring. A 0-step call (a checkpoint
        skeleton) keeps its ring."""
        to_horizon = horizon - start if n_timesteps else 0
        return super()._prepare_call(state, to_horizon, start, horizon, train_options)

    def resumed_state(self, state: Any, n_timesteps: int, train_options: dict) -> Any:
        """state, its replay where replay_on_host keeps it and grown to the
        uninterrupted run's ring (replay_length) where it is shorter: the
        run writes one row per env and tick of the n_timesteps to its
        horizon (_prepare_call), none offline. A shorter ring that has
        overwritten rows is refused (size_ring)."""
        collector = state.collector_state
        # Moved first: a ring grows where the run keeps it.
        replay = placed_replay(collector.buffer_state, self.replay_on_host)
        held, written = count_replay_rows(replay)
        offline = train_options.get("offline_data") is not None
        ticks = 0 if offline else n_timesteps // self.n_envs
        wanted = self.replay_length(written + ticks)
        rows = size_ring(held, written, wanted, "buffer_size")
        share = self.final_share(offline)
        if share is None:
            replay = with_whole_next_obs(replay)
        if rows != held:
            replay = grow_replay(replay, rows, share)
        # A converted checkpoint's store of final observations fits those
        # it holds, an earlier run's its own share: it gets this one's.
        replay = with_final_room(replay, share)
        if replay is collector.buffer_state:
            return state
        return state.replace(collector_state=collector.replace(buffer_state=replay))

    def stores_state(self) -> bool:
        """Whether the replay keeps the actor's recurrent state (R2D2's
        stored state)."""
        return False

    def make_collector(
        self, key: jax.Array, loop: TrainLoop, network_args: NetworkConfig, **options
    ) -> Any:
        """The collector state, its replay storing what the run reads: the
        expert's data where it is held, the fields the extensions ask for,
        and options (init_collector_state's), an agent's own. On to the
        bases' (TimeLimits'), which add theirs."""
        fields = loop.extensions.buffer_fields()
        stored = self.stores_expert_actions and holds_expert(
            self.expert, loop.extensions
        )
        return super().make_collector(
            key,
            loop,
            network_args,
            buffer=self.buffer,
            replay_rows=self.replay_length(loop.replay_rows_per_env()),
            actor_carry_dim=stored_actor_carry_dim(
                network_args.memory, self.stores_state()
            ),
            include_raw_obs=stored,
            include_raw_next_obs="raw_next_obs" in fields,
            include_return_to_go="return_to_go" in fields,
            include_next_action="next_action" in fields,
            include_behaviour=BEHAVIOUR_FIELDS.intersection(fields),
            include_is_expert=stored,
            replay_on_host=self.replay_on_host,
            replay_final_share=self.final_share(loop.offline_data is not None),
            replay_obs_decimals=self.replay_obs_decimals,
            replay_obs_float16=self.replay_obs_float16,
            replay_obs_clip=self.replay_obs_clip,
            **options,
        )

    def make_train(
        self,
        env_args: EnvironmentConfig,
        actor_optimizer_args: OptimizerConfig,
        critic_optimizer_args: OptimizerConfig,
        network_args: NetworkConfig,
        total_timesteps: int,
        num_episode_test: int,
        run_ids: Optional[Sequence[str]] = None,
        logging_config: Any = None,
        start_timestep: int = 0,
        end_timestep: Optional[int] = None,
        offline_data: Any = None,
        extensions: Sequence[Extension] = (),
    ) -> Callable:
        """The train function ActorCritic.train builds: the loop
        over init and update."""
        loop, context = self.make_context(
            total_timesteps,
            num_episode_test,
            env_args=env_args,
            actor_optimizer_args=actor_optimizer_args,
            critic_optimizer_args=critic_optimizer_args,
            network_args=network_args,
            extensions=extensions,
            run_ids=run_ids,
            logging_config=logging_config,
            start_timestep=start_timestep,
            end_timestep=end_timestep,
            offline_data=offline_data,
        )
        recurrent = context.recurrent
        offline = self.before_env_steps()
        # Offline, every tick updates once and the timestep counts the updates.
        online = self.from_update_start() if loop.offline_data is None else self
        steps = self.gradient_steps if loop.offline_data is None else 1
        return loop.off_policy(
            partial(self.init, context=context),
            self.tick_update(online, context, steps),
            self.update_start(),
            uniform_steps=self.uniform_steps(),
            recurrent=recurrent,
            collect_kwargs={
                "buffer": self.buffer,
                "action_pipeline": self.choose_behaviour(context),
                "store_hidden": recurrent and self.stores_state(),
            },
            eval_kwargs=self.evaluation_kwargs(),
            keeps_actor_metrics=self.keeps_actor_metrics(),
            pretrain_update=lambda agent_state, _transition: offline.update(
                agent_state, context
            ),
            update_every=self.train_frequency,
        )

    def extension_values(self, configs: dict[str, Any]) -> dict[str, Any]:
        """A discounted Q critic with targets gives BellmanPretrain its
        critic step on a replay batch without any extension
        (update_value_fn, the agent's update_critic) and the targets'
        Polyak update (update_target_fn): an agent naming them in its
        extension_context writes update_critic(agent_state, batch,
        carries, context) -> (agent_state, aux with critic_loss, metrics)."""
        wanted = {"discounted", "q_critic", "target_critic"}
        if not wanted.issubset(self.capabilities) or not hasattr(self, "update_critic"):
            return {}
        update_critic = self.update_critic

        def update_critic_alone(
            agent_state: Any,
            batch: Transition,
            recurrent: bool,
            gamma: float,
            extensions: Any,
            reward_scale: float = 1.0,
        ) -> tuple[Any, Any, dict]:
            # BellmanPretrain's call (pretrain_critic_bellman). The step reads
            # the agent's own gamma and reward scale, with no extension, no
            # residual policy (executed None) and a horizon of 1.
            del gamma, reward_scale
            context = TrainContext(
                **configs,
                extensions=extensions,
                total_timesteps=1,
                make_collector=self.make_collector,
                buffer=self.buffer,
                recurrent=recurrent,
            )
            return update_critic(agent_state, batch, None, context)

        return {
            "update_value_fn": update_critic_alone,
            "update_target_fn": update_steps.update_target_networks,
        }


@dataclass(kw_only=True, eq=False, repr=False)
class RecurrentReplayAgent(ReplayAgent):
    """A replay agent that may have memory: it then trains on replayed
    windows of burn_in + sequence_length + 1 steps with R2D2's burn-in
    (ajax.agents.recurrent), and its learning_starts must give
    each env more steps than a window.

    Its networks with memory are Ni et al. (2022)'s (ajax.agents.recurrent:
    NI_LAYOUT, NI_MEMORY_WIDTH, NI_MEMORY_INITS, ni_initialisation, which
    the agent's actor_critic_args takes). They read the previous action and
    the previous reward, so a run with memory observes both: PreviousAction
    and PreviousReward join its extensions where it has none of them (on by
    default, as Ni et al.'s networks read them). The family names neither:
    reference_features and reference_layout do, and a subclass overrides
    the two together.

    Its batch_size counts rows without memory, windows with it; None is
    256 rows (each agent's reference's) or Ni et al.'s 64 windows. The
    window defaults are theirs too: 64 trained steps from a zero memory, no
    burn-in.

    Args:
        memory: The networks' memory block (MemoryConfig or its dict form);
            None keeps them feedforward.
        burn_in: The steps that rebuild the recurrent state before a replayed
            window's trained steps.
        sequence_length: The trained steps of a replayed window.
        stored_state: R2D2's stored-state replay: replayed windows start from
            the actor's recurrent state recorded at collection (Kapturowski
            et al. 2019).
    """

    memory: Optional[Union[MemoryConfig, dict]] = None
    burn_in: int = 0
    sequence_length: int = NI_WINDOW_STEPS
    stored_state: bool = False

    supports_memory = True

    def __post_init__(self) -> None:
        # Resolved before the run config records them, so the log keeps
        # what runs.
        if self.batch_size is None:
            # 256 rows: every family member's reference (its docstring's).
            self.batch_size = NI_WINDOWS if self.memory is not None else 256
        if self.memory is not None:
            self.memory = with_reference_defaults(
                parse_memory_config(self.memory), NI_MEMORY_INITS, NI_MEMORY_WIDTH
            )
            self.extensions = with_features(self.extensions, self.reference_features())
        super().__post_init__()

    def _build_family(self) -> None:
        if self.memory is not None:
            self.network_args = self.network_args.replace(**self.reference_layout())
        super()._build_family()

    def reference_features(self) -> tuple[Extension, ...]:
        """The observation features a run with memory observes, each added
        where its extensions have none of the kind: those reference_layout's
        memory reads (Ni et al.'s previous action and previous reward). A
        subclass returning none also returns a reference_layout embedding
        none; a Q-critic's memory then reads the previous action the replay
        appends (ajax.agents.recurrent.previous_actions)."""
        return NI_FEATURES

    def reference_layout(self) -> dict[str, Any]:
        """The NetworkConfig fields of the networks with memory (Ni et
        al.'s layout); {} keeps the agent's own."""
        return NI_LAYOUT

    def make_replay_buffer(self) -> BufferType:
        return make_recurrent_replay_buffer(
            self,
            self.n_envs,
            self.network_args.memory,
            self.buffer_size,
            self.batch_size,
        )

    def replay_window(self) -> Optional[int]:
        return replayed_window(self, self.network_args.memory)

    def stores_state(self) -> bool:
        return self.stored_state


@dataclass(kw_only=True, eq=False, repr=False)
class IncrementalAgent(
    AdamEpsilon, TimeLimits, TorchLinearInit, NetworkHeads, DeclaredAgent
):
    """An agent learning from each step as it comes, without a replay
    (TrainLoop.off_policy): one step per env per iteration, then one update
    on that step alone, for each step collected from learning_starts on, so
    never on a warm-up step (AVG, Vasan et al., 2024). An agent writes init
    and update, and may record statistics of every collected step
    (update_step_statistics).

    Args:
        learning_starts: The env steps collected before the first step the
            agent learns from.
        expose_recent_rollout: Keep each step on agent_state.last_rollout,
            a one-step rollout, even when no extension reads it.
    """

    learning_starts: int
    expose_recent_rollout: bool = False

    extension_context = frozenset({"env_args"})
    keeps_last_rollout = True

    # The default pipeline runs the warm-up's chooser (choose_warmup_action).
    supported_extension_phases = LOOP_PHASES.union(
        {
            "on_target",
            "critic_loss",
            "actor_loss",
            "transform_action",
            "actuate",
            "choose_warmup_action",
        }
    )
    pretrain_context = frozenset({"env_args", "seed_index", "update"})
    extension_context = frozenset({"actor_optimizer_args", "env_args", "expert_policy"})

    def init(self, key: jax.Array, context: TrainContext) -> Any:
        """A fresh agent state, on the agent's own key layout."""
        raise NotImplementedError

    def update(
        self, agent_state: Any, transition: Transition, context: TrainContext
    ) -> tuple[Any, Any]:
        """One update on the step just collected: (agent_state, logged
        metrics)."""
        raise NotImplementedError

    def update_step_statistics(
        self, agent_state: Any, transition: Transition, context: TrainContext
    ) -> Any:
        """What the agent records from every collected step, before the
        update (AVG's TD-error scale)."""
        del transition, context
        return agent_state

    def make_train(
        self,
        env_args: EnvironmentConfig,
        actor_optimizer_args: OptimizerConfig,
        critic_optimizer_args: OptimizerConfig,
        network_args: NetworkConfig,
        total_timesteps: int,
        num_episode_test: int,
        run_ids: Optional[Sequence[str]] = None,
        logging_config: Any = None,
        start_timestep: int = 0,
        end_timestep: Optional[int] = None,
        extensions: Sequence[Extension] = (),
    ) -> Callable:
        """The train function ActorCritic.train builds: the loop over init,
        update_step_statistics and update. It takes no dataset: without a
        replay there is no offline training (train_offline refuses it)."""
        loop, context = self.make_context(
            total_timesteps,
            num_episode_test,
            env_args=env_args,
            actor_optimizer_args=actor_optimizer_args,
            critic_optimizer_args=critic_optimizer_args,
            network_args=network_args,
            extensions=extensions,
            run_ids=run_ids,
            logging_config=logging_config,
            start_timestep=start_timestep,
            end_timestep=end_timestep,
        )
        stores_raw_next_obs = "raw_next_obs" in loop.extensions.buffer_fields()
        # The update learns from the step itself: its critic scores the action
        # the step executed, as a replay agent's scores its rows' actions.
        collect_kwargs = {
            "store_raw_next_obs": stores_raw_next_obs,
            "store_executed_action": True,
        }
        return loop.off_policy(
            partial(self.init, context=context),
            partial(self.update, context=context),
            self.learning_starts,
            uniform_steps=self.uniform_steps(),
            expose_rollout=self.expose_recent_rollout
            or reads_last_rollout(loop.extensions),
            after_collect=partial(self.update_step_statistics, context=context),
            collect_kwargs=collect_kwargs,
            eval_kwargs=self.evaluation_kwargs(),
            keeps_actor_metrics=self.keeps_actor_metrics(),
        )


@dataclass(kw_only=True, eq=False, repr=False)
class OnPolicyAgent(
    AdamEpsilon, TimeLimits, TorchLinearInit, NetworkHeads, DeclaredAgent
):
    """An on-policy agent (TrainLoop.on_policy): each iteration
    collects n_steps per env with the current policy, then one
    update on that rollout, n_epochs passes over its
    minibatches (ajax.agents.minibatch). The rollout keeps each
    observation normalised with the statistics of its step
    (EnvironmentConfig.store_normalized_obs), as SB3's VecNormalize does.

    The family reads n_steps, n_epochs and num_minibatches,
    which every member declares with its paper's values, and brax's
    num_resets_per_eval and num_evals where an agent declares them.
    An agent writes init and update, and may replace
    collection's action pipeline (choose_behaviour) and add to each
    evaluation (evaluation_options).

    Args:
        n_steps: The steps each env collects per iteration.
        n_epochs: The passes of each update over the rollout.
        num_minibatches: The minibatches of each pass (PPO derives them
            from batch_size at 0).
        expose_recent_rollout: Keep each rollout on
            agent_state.last_rollout even when no extension reads it.
    """

    n_steps: int
    n_epochs: int
    num_minibatches: int
    expose_recent_rollout: bool = False

    extension_context = frozenset({"env_args"})
    keeps_last_rollout = True
    #: Whether update reads the rollout's observations back with as_read,
    #: which lets the rollout keep them as a replay does: bool for 0/1 images
    #: (collect_experience's compact_observations).
    reads_compact_observations = False

    def smallest_evaluation_spacing(self) -> int:
        """A rollout: n_steps in each env."""
        return self.env_args.n_envs * self.n_steps

    def init(self, key: jax.Array, context: TrainContext) -> Any:
        """A fresh agent state, on the agent's own key layout."""
        raise NotImplementedError

    def update(
        self,
        agent_state: Any,
        rollout: Transition,
        agent_state_at_rollout_start: Any,
        context: TrainContext,
    ) -> tuple[Any, Any]:
        """One update on the (n_steps, n_envs) rollout collected from
        agent_state_at_rollout_start (a recurrent agent replays the rollout
        from that state's memories): (agent_state, logged metrics)."""
        raise NotImplementedError

    def choose_behaviour(self, context: TrainContext) -> Optional[Callable]:
        """The action pipeline collection runs; None: the policy's sample."""
        del context
        return None

    def make_train(
        self,
        env_args: EnvironmentConfig,
        actor_optimizer_args: OptimizerConfig,
        critic_optimizer_args: OptimizerConfig,
        network_args: NetworkConfig,
        total_timesteps: int,
        num_episode_test: int,
        run_ids: Optional[Sequence[str]] = None,
        logging_config: Any = None,
        start_timestep: int = 0,
        end_timestep: Optional[int] = None,
        extensions: Sequence[Extension] = (),
    ) -> Callable:
        """The train function ActorCritic.train builds: the loop
        over init and update. It takes no dataset: an
        on-policy agent learns from its own rollouts (train_offline
        refuses it)."""
        loop, context = self.make_context(
            total_timesteps,
            num_episode_test,
            env_args=env_args,
            actor_optimizer_args=actor_optimizer_args,
            critic_optimizer_args=critic_optimizer_args,
            network_args=network_args,
            extensions=extensions,
            run_ids=run_ids,
            logging_config=logging_config,
            start_timestep=start_timestep,
            end_timestep=end_timestep,
        )
        # An update that stays correct on actions its policy did not choose
        # (PQN's Q-learning) learns from the actions the steps executed, which
        # the action stage may substitute (JSRL): their rewards and next
        # observations are the rollout's.
        collect_kwargs = {
            "action_pipeline": self.choose_behaviour(context),
            "store_executed_action": "off_policy" in self.capabilities,
            "compact_observations": self.reads_compact_observations,
        }
        return loop.on_policy(
            partial(self.init, context=context),
            partial(self.update, context=context),
            self.n_steps,
            recurrent=context.recurrent,
            expose_rollout=self.expose_recent_rollout
            or reads_last_rollout(loop.extensions),
            forced_resets=(
                getattr(self, "num_resets_per_eval", 0),
                getattr(self, "num_evals", 1),
            ),
            collect_kwargs=collect_kwargs,
            eval_kwargs=self.evaluation_kwargs(),
        )


@dataclass(kw_only=True, eq=False, repr=False)
class OwnIterationAgent(DeclaredAgent):
    """An agent whose iteration is its own (TrainLoop.train): it acts and
    learns its way, then the loop evaluates on its cadence, logs and
    resumes. UDRL collects n_steps per env and fits its replay of the best
    whole episodes (Srivastava et al., 2019); APG takes a gradient step
    through a differentiable rollout.

    An agent writes init, iterate (applying the extensions' post_update
    where its order puts it), report (the training metrics an evaluation
    logs), evaluation_metrics and count_iteration_steps. It may take options per train
    call (configure_call), and return every iteration's output instead of
    the evaluations (returns_iterations, make_iteration_output). It takes no
    dataset: train_offline refuses it.
    """

    # The loop's phases but observe, action, eval_action and track_memory, which
    # no shared collector or evaluation meets; an agent adds the phases its
    # iteration applies.
    supported_extension_phases = LOOP_PHASES.difference(
        {"observe", "action", "eval_action", "track_memory"}
    )
    #: Whether train returns every iteration's output (make_iteration_output),
    #: stacked, logging or not, instead of the evaluations.
    returns_iterations = False

    def init(self, key: jax.Array, context: TrainContext) -> Any:
        """A fresh agent state, on the agent's own key layout."""
        raise NotImplementedError

    def iterate(self, agent_state: Any, context: TrainContext) -> tuple[Any, Any]:
        """One iteration, the extensions' post_update applied: (agent_state,
        aux, which report and make_iteration_output read)."""
        raise NotImplementedError

    def report(self, agent_state: Any, aux: Any) -> dict:
        """The training metrics an evaluation logs, timestep included."""
        raise NotImplementedError

    def evaluation_metrics(
        self,
        agent_state: Any,
        key: jax.Array,
        context: TrainContext,
        num_episode_test: int,
    ) -> dict:
        """The policy's evaluation metrics, on num_episode_test episodes."""
        raise NotImplementedError

    def policy_parts(self) -> Callable[[Any], PolicyParts]:
        """How the agent acts: its own, as its evaluation is."""
        raise NotImplementedError

    def count_iteration_steps(self, context: TrainContext) -> tuple[int, str]:
        """The env steps one iteration takes, and how a warning names them."""
        raise NotImplementedError

    def update_metrics(self, context: TrainContext) -> Optional[Callable[[Any], Any]]:
        """For an agent updating on some iterations only (UDRL's training
        phases): a state to the metrics of its update, whose structure gives
        the state the slot it keeps its last update's metrics in, logged
        between updates (BaseAgentState.last_update_metrics). None: an
        update every iteration."""
        del context
        return None

    def configure_call(
        self, context: TrainContext, n_iterations: int
    ) -> tuple[TrainContext, Optional[Callable[[Any], Any]]]:
        """The context of one train call of n_iterations iterations, and how
        a state it resumes from is transformed (None: as it is). An agent
        taking options per call declares them as keywords here."""
        del n_iterations
        return context, None

    def make_iteration_output(self, aux: Any, evaluations: Optional[dict]) -> Any:
        """What an iteration returns: its evaluations, which the loop records
        (None without logging); with returns_iterations, the agent's own."""
        del aux
        return evaluations

    def make_train(
        self,
        env_args: EnvironmentConfig,
        actor_optimizer_args: OptimizerConfig,
        critic_optimizer_args: OptimizerConfig,
        network_args: NetworkConfig,
        total_timesteps: int,
        num_episode_test: int,
        run_ids: Optional[Sequence[str]] = None,
        logging_config: Any = None,
        start_timestep: int = 0,
        end_timestep: Optional[int] = None,
        extensions: Sequence[Extension] = (),
        **call_options: Any,
    ) -> Callable:
        """The train function ActorCritic.train builds: the loop over init
        and iterate, call_options going to configure_call. It takes no
        dataset (train_offline refuses it)."""
        # An option configure_call does not take is refused before
        # make_context starts the logging worker.
        options = set(inspect.signature(self.configure_call).parameters)
        options = options.difference({"context", "n_iterations"})
        unknown = sorted(set(call_options).difference(options))
        if unknown:
            raise TypeError(f"{self.name}.train takes no {', '.join(unknown)}.")
        loop, context = self.make_context(
            total_timesteps,
            num_episode_test,
            env_args=env_args,
            actor_optimizer_args=actor_optimizer_args,
            critic_optimizer_args=critic_optimizer_args,
            network_args=network_args,
            extensions=extensions,
            run_ids=run_ids,
            logging_config=logging_config,
            start_timestep=start_timestep,
            end_timestep=end_timestep,
        )
        steps, unit = self.count_iteration_steps(context)
        loop.warn_if_partial(steps, unit)
        n_iterations = max(loop.budget // steps, 1)
        context, resume = self.configure_call(context, n_iterations, **call_options)
        evaluation = Evaluation(
            metrics=self.report,
            every=loop.log_frequency and max(loop.log_frequency // steps, 1),
            evaluate=partial(
                self.evaluation_metrics,
                context=context,
                num_episode_test=num_episode_test,
            ),
        )

        def log(agent_state: Any, aux: Any, index: Any, tick: Any) -> tuple[Any, Any]:
            agent_state, evaluations = loop.evaluate_every(
                agent_state, aux, index, tick, evaluation
            )
            return agent_state, self.make_iteration_output(aux, evaluations)

        def iteration(agent_state: Any, index: Any, tick: Any) -> tuple[Any, Any]:
            agent_state, aux = self.iterate(agent_state, context)
            if self.returns_iterations:  # every iteration's output, evaluated
                return log(agent_state, aux, index, tick)
            return agent_state, aux

        return loop.train(
            partial(self.init, context=context),
            iteration,
            n_iterations,
            evaluations=evaluation.count(n_iterations),
            resume=resume,
            returns_iterations=self.returns_iterations,
            log=log,
            due=evaluation.ticks,
            update_metrics=self.update_metrics(context),
        )


@dataclass(kw_only=True, eq=False, repr=False)
class OwnReplayAgent(DeclaredAgent):
    """An agent storing rows in a replay of its own (TrainLoop.off_policy's
    hooks): each tick its row collector acts and stores one row per env, it
    runs the updates its schedule gives the absolute tick, and the loop
    evaluates on its cadence, logs and resumes. DreamerV3 trains on windows
    of the replay at a train ratio (Hafner et al., 2023).

    It is no ReplayAgent: its replay holds rows, not transitions, sized for
    each call (prepare_replay), and it takes no dataset. It assumes the row
    collector (ajax.environments.row_collector): a resumed run starts at the
    tick of the rows it counted, and each env copy may carry its own system.

    An agent writes prepare_replay, init, collect, count_updates, update,
    report and evaluation_metrics; it may count its ticks (count_ticks), restart what
    it logs after each log (make_after_log) and check a call (check_run).
    """

    # The own-iteration family's phases: no shared collector or evaluation
    # meets an observation.
    supported_extension_phases = OwnIterationAgent.supported_extension_phases
    pretrain_context = frozenset({"env_args", "seed_index", "update"})
    supports_batched_env_params = True

    def prepare_replay(
        self, start_tick: int, end_tick: int, agent_state: Any
    ) -> tuple[Any, Any]:
        """The replay of a call training from tick start_tick, holding the
        rows the run writes up to tick end_tick (its horizon's, or start_tick
        for a 0-tick call), and the state it resumes from (None for a fresh
        run), its replay moved into that replay's shapes. The agent records
        the sizes."""
        raise NotImplementedError

    def init(self, key: jax.Array, context: TrainContext) -> Any:
        """A fresh agent state, on the agent's own key layout."""
        raise NotImplementedError

    def collect(
        self, agent_state: Any, tick: jax.Array, context: TrainContext
    ) -> tuple[Any, Any]:
        """Act and store one row per env at the absolute tick: (agent_state,
        what update reads)."""
        raise NotImplementedError

    def count_updates(
        self, agent_state: Any, tick: jax.Array, context: TrainContext
    ) -> jax.Array:
        """The updates run after the tick's rows (an int32 count)."""
        raise NotImplementedError

    def update(
        self, agent_state: Any, experience: Any, context: TrainContext
    ) -> tuple[Any, Any]:
        """One update on the replay; the loop folds post_update after it."""
        raise NotImplementedError

    def report(self, agent_state: Any, aux: Any) -> dict:
        """The training metrics an evaluation logs, timestep included."""
        raise NotImplementedError

    def evaluation_metrics(
        self,
        agent_state: Any,
        key: jax.Array,
        context: TrainContext,
        num_episode_test: int,
    ) -> dict:
        """The policy's evaluation metrics, on num_episode_test episodes."""
        raise NotImplementedError

    def policy_parts(self) -> Callable[[Any], PolicyParts]:
        """How the agent acts: its own, as its evaluation is."""
        raise NotImplementedError

    def count_ticks(self, n_timesteps: int, start_tick: int) -> int:
        """The ticks of n_timesteps from start_tick: one row per env each."""
        del start_tick
        return n_timesteps // self.env_args.n_envs

    def steps_before(self, tick: Any) -> Any:
        """The timesteps the absolute ticks before tick take: one row per
        env each."""
        return tick * self.env_args.n_envs

    def make_after_log(self) -> Optional[Callable[[Any, jax.Array], Any]]:
        """What runs on every tick after the logging gate (Evaluation's
        after_log). None by default: an identity would still trace the gate."""
        return None

    def check_run(self, agent_state: Any, end_tick: int) -> None:
        """Check the state a call ended with, at tick end_tick."""
        del agent_state, end_tick

    def value_estimate(self) -> Optional[ValueEstimate]:
        """None: the agent evaluates itself (evaluation_metrics), so the shared
        evaluation's critic estimate is never compared; a world model's
        critic reads its latent state, not the observation that estimate
        passes."""
        return None

    def resume_iteration_offset(self, initial_state: Any) -> int:
        """The absolute tick of a resumed run, equal across seeds
        (row_collector.resume_tick), so that every schedule of the tick
        continues instead of restarting."""
        return resume_tick(initial_state.collector_state, self.env_args.n_envs)

    def _prepare_call(
        self,
        state: Any,
        n_timesteps: int,
        start: int,
        horizon: int,
        train_options: dict,
    ) -> tuple[Any, dict]:
        """The call's replay (prepare_replay), which continues the replay of
        the uninterrupted run when it resumes, and the state moved into it;
        make_train takes the replay and the tick the call starts at, and
        check_run the tick it ends at (call_end_tick). A replay the caller
        passes, as ActorCritic.train(agent, replay=...), is the call's: none
        is prepared beside it."""
        start_tick = 0 if state is None else self.resume_iteration_offset(state)
        end_tick = start_tick + self.count_ticks(n_timesteps, start_tick)
        self.call_end_tick = end_tick
        if "replay" in train_options:
            if "start_tick" in train_options:
                return state, {}
            return state, {"start_tick": start_tick}
        # A call that trains sizes its replay for the run's horizon, so that a
        # run in chunks allocates it in its first chunk and never grows it.
        # A grown replay's shorter one stays in XLA's pinned host pool,
        # which keeps what it frees and rounds each block up to a power of
        # two: a 10-seed DreamerV3 run of 1M steps, in chunks, would have
        # ended near 260 GB of host memory. A 0-tick call (a checkpoint
        # skeleton) is sized as before (prepare_replay).
        sized_to = end_tick
        if end_tick > start_tick:
            sized_to = start_tick + self.count_ticks(horizon - start, start_tick)
        replay, resumed = self.prepare_replay(start_tick, sized_to, state)
        return resumed, {"replay": replay, "start_tick": start_tick}

    def train(
        self,
        seed: Union[int, Sequence[int]] = 42,
        n_timesteps: int = int(1e6),
        num_episode_test: int = 10,
        logging_config: Any = "default",
        on_ids_ready: Optional[Callable] = None,
        initial_state: Any = None,
        total_timesteps: Optional[int] = None,
        sweep: Any = None,
        devices: Optional[Sequence[Any]] = None,
        precision: Optional[str] = None,
        runs_at_once: Optional[int] = None,
        unroll_ticks: bool = False,
        checkpoint_path: Optional[str] = None,
        checkpoint_every: float = SAVE_SECONDS,
        **kwargs: Any,
    ) -> tuple[Any, Any]:
        """ActorCritic.train, then check_run at the tick the call ended at:
        a run this agent's mode cannot learn is refused once trained (for
        TD-MPC2, a paper-era run whose env terminated, or an episodic run
        that never updated). ActorCritic.train does not check, so a caller
        can still read what such a run learned, as
        tests/probing/world_models/test_tdmpc2_chain.py does."""
        state, out = super().train(
            seed=seed,
            n_timesteps=n_timesteps,
            num_episode_test=num_episode_test,
            logging_config=logging_config,
            on_ids_ready=on_ids_ready,
            initial_state=initial_state,
            total_timesteps=total_timesteps,
            sweep=sweep,
            devices=devices,
            precision=precision,
            runs_at_once=runs_at_once,
            unroll_ticks=unroll_ticks,
            checkpoint_path=checkpoint_path,
            checkpoint_every=checkpoint_every,
            **kwargs,
        )
        # A checkpointed call's own calls check (an interrupted one ended early).
        stopped = self.stops_on is not None and self.stops_on.stopped_at is not None
        if checkpoint_path is None and not stopped:
            self.check_run(state, self.call_end_tick)
        return state, out

    def make_train(
        self,
        env_args: EnvironmentConfig,
        actor_optimizer_args: OptimizerConfig,
        critic_optimizer_args: OptimizerConfig,
        network_args: NetworkConfig,
        total_timesteps: int,
        num_episode_test: int,
        run_ids: Optional[Sequence[str]] = None,
        logging_config: Any = None,
        start_timestep: int = 0,
        end_timestep: Optional[int] = None,
        extensions: Sequence[Extension] = (),
        *,
        replay: Any,
        start_tick: int = 0,
    ) -> Callable:
        """The train function ActorCritic.train builds: off_policy's ticks of
        the agent's collect, count_updates and update on the call's replay,
        evaluating every log_frequency timesteps. It takes no dataset
        (train_offline refuses it)."""
        loop, context = self.make_context(
            total_timesteps,
            num_episode_test,
            env_args=env_args,
            actor_optimizer_args=actor_optimizer_args,
            critic_optimizer_args=critic_optimizer_args,
            network_args=network_args,
            extensions=extensions,
            run_ids=run_ids,
            logging_config=logging_config,
            start_timestep=start_timestep,
            end_timestep=end_timestep,
        )
        context = dataclasses.replace(context, buffer=replay)
        loop.warn_if_partial(env_args.n_envs, "n_envs")
        log_frequency = loop.log_frequency
        evaluation = Evaluation(
            metrics=self.report,
            every=log_frequency,
            evaluate=partial(
                self.evaluation_metrics,
                context=context,
                num_episode_test=num_episode_test,
            ),
            after_log=self.make_after_log(),
            steps_before=self.steps_before,
        )

        def count_updates(tick: jax.Array, agent_state: Any) -> jax.Array:
            return self.count_updates(agent_state, tick, context)

        return loop.off_policy(
            partial(self.init, context=context),
            partial(self.update, context=context),
            collect=partial(self.collect, context=context),
            n_updates=count_updates,
            evaluation=evaluation,
            num_ticks=self.count_ticks(loop.budget, start_tick),
        )

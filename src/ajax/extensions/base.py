"""The Extension framework — composable research features for any agent.

An Extension is a research feature (expert guidance, observation
augmentation, online behavioural cloning, target modifiers, exploration
schemes, instrumentation, …) that attaches to *any* agent without
bloating the agent's own file. It implements only the lifecycle *phases*
it touches; an agent's training loop folds every extension through each
phase, in list order.

Design contract
---------------
* **Static.** Extensions are plain Python objects passed as static
  arguments to the jitted training step, so the fold unrolls at trace
  time (a Python for loop over a fixed tuple — no dynamic dispatch). Every
  extension must therefore be *hashable*: the default id-based hash is
  fine for a one-off instance; a @dataclass(frozen=True) is preferred
  for instances carrying config, so the JIT cache is reused across
  equivalent runs.
* **State lives in the pytree.** An extension never stores mutable state
  on self — only frozen config. Anything that changes during
  training is a pytree returned by Extension.init_state and
  carried in BaseAgentState.ext_state (one entry per extension; the
  default, an empty tuple, means stateless, zero overhead).
* **No-op by default.** Every phase method has a default that is the
  identity / 0.0 / {} / unchanged-state, so an extension is
  exactly as invasive as the phases it overrides, and an empty
  ExtensionStack is genuinely zero-cost.
* **Keys by name.** In every phase an extension draws on a key of its
  own, derived from its name and occurrence (extension_key_names), so
  adding, removing or moving another extension changes none of its keys.
  Where its pretrain or post_update runs the agent's own steps, the stack
  lends it a key off the agent's and takes the agent's back after. The
  exception is action_noise_key, which receives the collector's step key,
  so that the policy's sample stays the agent's.

Phases
------
The phases, their call sites and folds: PHASES below and
docs/developer/extension-phases.md.

on_target, critic_loss and actor_loss may return (value,
metrics) instead of their value: metrics, a dict of scalars named
EXTENSION/METRIC, is logged with the update's own metrics (the last
update's, or the mean over the update's epochs and minibatches, as the
agent logs its own). Two extensions logging one name raise.
on_target may also return (target, metrics, ext_state): the
extension's state after the update's target, which it learns from
(ValueCentering's offset, ResetCost's reset critic); the others keep theirs.

Phase batches
-------------
The batch dict of a phase holds the keys COMMON_BATCH_KEYS
lists, on every agent that folds it, and those the agent declares in its
phase_batch_keys (on the shared steps: TARGET_KEYS, CRITIC_LOSS_KEYS
and the others in ajax.agents.update_steps). An extension raises on a key
it needs and does not find, rather than return a no-op. gamma is
None for an average-reward agent, dones is where the target cut the
bootstrap and targets the target, held constant; the critic (DQN's and PQN's
q_state) and the actor come at the differentiated parameters. The replay
agents' raw_observations is None in a run without an expert, whose replay
does not keep them. a_expert is the agent's expert_policy's action
at each row, stored at collection from the expert's state along the
trajectory; None without one.
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, ClassVar, Optional

import jax
import jax.numpy as jnp
from flax import struct

from ajax.agents.sweep import number_settings
from ajax.extensions.capabilities import PHASE_NEEDS, check_capabilities
from ajax.random_keys import derive_extension_key
from ajax.user_warnings import warn_user


@struct.dataclass
class ExtensionContext:
    """Shared context handed to every extension phase.

    step and rng are traced; total_steps is static so it can
    drive Python-level decisions (e.g. schedule lengths) at trace time.
    The pretrain phase of a run on ajax.agents.loop.TrainLoop also
    gets its static env_args and, off-policy, its update(agent_state,
    experience) -> (agent_state, aux) and replay buffer, so an
    extension can run the agent's own update; each is None where the run
    has none. seed_index (traced) is the seed's place among those trained
    together, for what names a file per seed. A critic_objective's context
    holds the batch's importance_weights (Extension.importance_weights),
    [batch, 1], where an extension of the stack weighs the rows; None
    otherwise.
    """

    step: jax.Array  # current global timestep (traced)
    rng: jax.Array  # a PRNG key for this phase call (traced)
    total_steps: int = struct.field(pytree_node=False, default=0)
    env_args: Any = struct.field(pytree_node=False, default=None)
    update: Optional[Callable] = struct.field(pytree_node=False, default=None)
    buffer: Any = struct.field(pytree_node=False, default=None)
    seed_index: Any = None
    importance_weights: Any = None


# Phase methods an Extension may override. Used for the construction-time
# applicability check (an extension implementing a phase an agent never
# folds is almost certainly a user error).
PHASES: tuple[str, ...] = (
    "pretrain",
    "reward",
    "observe",
    "on_target",
    "critic_loss",
    "critic_objective",
    "critic_head",
    "actor_loss",
    "action",
    "eval_action",
    "transform_action",
    "actuate",
    "choose_warmup_action",
    "choose_replay_action",
    "track_memory",
    "network_settings",
    "optimizer_settings",
    "action_noise_key",
    "after_collect",
    "post_update",
    "eval_metrics",
    "importance_weights",
    "replay_priority",
)

#: The phases the controller alone runs, in collection and evaluation: an
#: extension implementing only these holds no state and draws no key in the
#: learner (ActorCritic lifts it out of the learner's stack).
CONTROLLER_PHASES = frozenset(
    {"observe", "choose_warmup_action", "choose_replay_action", "actuate"}
)

#: The keys of each phase's batch every agent folding it passes ("Phase
#: batches" above); an agent declares the others its folds pass in its
#: phase_batch_keys.
COMMON_BATCH_KEYS: dict[str, frozenset[str]] = {
    "on_target": frozenset({"observations", "next_observations", "rewards", "gamma"}),
    "critic_loss": frozenset({"observations", "targets"}),
    "actor_loss": frozenset({"actor_params"}),
}


def check_extensions(
    agent_name: str,
    stack: Iterable["Extension"],
    capabilities: Iterable[str],
    phases: frozenset,
    *,
    context: Iterable[str] = (),
    pretrain_context: Iterable[str] = (),
    buffer_fields: Iterable[str] = (),
    batch_keys: Mapping[str, Iterable[str]] = {},
    agent_expert: Any = None,
    takes_expert_policy: bool = False,
    stores_expert_actions: bool = False,
) -> None:
    """Reject the extensions of stack that cannot run on agent_name,
    whose run has capabilities and whose code folds phases, binds the
    context keys, fills the pretrain_context fields, stores the
    buffer_fields and passes, per phase, the batch_keys beyond the
    common ones
    (ajax.extensions.capabilities.check_capabilities), or that call
    a stateful expert without its state (check_extension_experts).

    Raises a ValueError naming the offending extensions of the first failing
    check (missing capabilities, then unwired phases, then expert state): an
    extension whose phase an agent never folds would otherwise be silently
    ignored. Agents call it
    at construction (the ActorCritic constructor).
    """
    stack = tuple(stack)
    check_capabilities(
        agent_name,
        stack,
        capabilities,
        phases=phases,
        context=context,
        pretrain_context=pretrain_context,
        buffer_fields=buffer_fields,
        batch_keys={
            phase: COMMON_BATCH_KEYS.get(phase, frozenset()).union(
                frozenset(batch_keys.get(phase, ()))
            )
            for phase in PHASES
        },
        takes_expert_policy=takes_expert_policy,
    )
    check_extension_experts(agent_name, stack, agent_expert, stores_expert_actions)


def holds_expert(agent_expert: Any, stack: Iterable["Extension"]) -> bool:
    """Whether a run has an expert: the agent's expert_policy, or one an
    extension holds (its expert_fields). Replay keeps the raw
    observations and the expert flags, which only experts read, for such
    a run (init_buffer's include_raw_obs, include_is_expert)."""
    return agent_expert is not None or any(
        getattr(ext, field, None) is not None
        for ext in stack
        for field in ext.expert_fields
    )


def check_extension_experts(
    agent_name: str,
    stack: Sequence["Extension"],
    agent_expert: Any = None,
    stores_expert_actions: bool = False,
) -> None:
    """Reject an extension calling a stateful expert (one with
    init_state, called expert(state, obs)) without its state.

    An extension calls the experts it declares (Extension.experts)
    on the observations it is given, where no state of the expert exists:
    a stateful one is allowed only as the agent's expert_policy of an
    agent that stores that expert's actions from its state
    (stores_expert_actions), for an extension that reads them
    (reads_agent_expert_actions). Stateless experts are always allowed.
    """
    for ext in stack:
        for expert in ext.experts():
            if not hasattr(expert, "init_state"):
                continue
            stored = expert is agent_expert and stores_expert_actions
            if stored and ext.reads_agent_expert_actions:
                continue
            raise ValueError(
                f"{type(ext).__name__} calls its expert without a state, and this"
                " expert is stateful (it has init_state). An extension uses a"
                " stateful expert only as the agent's expert_policy, whose"
                " actions the agent stores from the expert's state, and only"
                " if the extension reads them; here"
                + (
                    f" {type(ext).__name__} does not read them."
                    if stored
                    else f" {agent_name} does not store this expert's actions."
                )
                + " To keep only the extension's use of the expert, give the"
                " agent the same expert as its expert_policy, on an agent that"
                " stores its actions (stores_expert_actions); or give the"
                " extension a stateless expert."
            )


#: Why a sweep refuses a number of an extension acting through the agent's
#: controller (its observers, transforms and warmups), which construction
#: builds (Extension.unsweepable).
BUILT_INTO_THE_CONTROLLER = (
    "it acts through the agent's controller, built with the agent, which no"
    " member rebuilds."
)


#: Why a sweep refuses a number no sweep test shows reaching training yet: a
#: short run of its option-smoke row trains alike at two of its values.
NOT_SHOWN_TO_TRAIN = (
    "a short run of its test row trains alike at two of its values: no sweep"
    " test shows it reaching training yet."
)


class Extension:
    """Base class for a composable research feature.

    Subclass and override only the phases the feature touches. Keep
    subclasses hashable (@dataclass(frozen=True) is the recommended
    form) and stateless on self — see the module docstring.
    """

    #: Human-readable label, used in logs and the applicability check.
    name: str = "extension"
    #: Replay-buffer fields beyond the agent's own that this extension reads
    #: from the batches it is given (raw_next_obs: the environment's own
    #: next observation). An agent stores a field only when an extension of
    #: its stack declares it, and rejects one it cannot provide.
    buffer_fields: ClassVar[frozenset[str]] = frozenset()
    #: The capabilities it needs beyond those its phases imply (needs,
    #: ajax.extensions.capabilities).
    requires: ClassVar[frozenset[str]] = frozenset()
    #: The capabilities it gives the other extensions of its stack (MCPretrain:
    #: phi_star).
    provides: ClassVar[frozenset[str]] = frozenset()
    #: The field names a sweep may vary in one program (a sweep names them
    #: "<class>.<field>", ajax.agents.sweep): numbers its phases read while
    #: training, from which construction keeps nothing. Each is covered by a test that a
    #: sweep trains as separate runs of its configurations would. Every field
    #: annotated as a number is one (sweep.number_settings); a subclass
    #: declares its others and refuses numbers in unsweepable.
    sweepable: ClassVar[frozenset[str]] = frozenset()
    #: The numbers a sweep may not vary, each with the reason its refusal
    #: gives.
    unsweepable: ClassVar[Mapping[str, str]] = {}
    #: The agent-context keys it cannot work without (bind_to_agent).
    context: ClassVar[frozenset[str]] = frozenset()
    #: The ExtensionContext fields its pretrain reads (env_args,
    #: update, buffer, seed_index), which the agent's loop fills.
    pretrain_context: ClassVar[frozenset[str]] = frozenset()
    #: Per phase, the batch keys it reads beyond those every agent folding
    #: the phase passes (COMMON_BATCH_KEYS).
    batch_keys: ClassVar[Mapping[str, frozenset[str]]] = {}
    #: Whether the extension reads the agent's stored actions of its expert
    #: when that expert is the agent's (check_extension_experts).
    reads_agent_expert_actions: ClassVar[bool] = False
    #: The fields holding an expert (raw observations in, env-unit actions
    #: out), which ExtensionStack.with_experts converts.
    expert_fields: ClassVar[frozenset[str]] = frozenset()
    #: Whether the extension reads each env's step within its episode
    #: (CollectorState.step_in_episode), which an agent counts only then.
    reads_step_in_episode: ClassVar[bool] = False
    #: Where the extension's action phase sits relative to the warm-up
    #: (ajax.environments.action_stage.ACTION_SLOTS: "pre_warmup" or
    #: "post_warmup"); None for an extension that does not choose actions.
    action_slot: ClassVar[Optional[str]] = None
    #: Whether the extension reads the action executed before each
    #: observation (ObserveInputs.previous_action), which the collector then
    #: computes.
    reads_previous_action: ClassVar[bool] = False
    #: Whether the extension reads the reward paid for the action executed
    #: before each observation (ObserveInputs.previous_reward), which the
    #: collector then computes.
    reads_previous_reward: ClassVar[bool] = False
    #: Whether the extension reads the training progress, whose horizon the
    #: collector then keeps (max_timesteps).
    reads_progress: ClassVar[bool] = False
    #: Whether the extension reads the agent's last rollout
    #: (agent_state.last_rollout), which an on-policy or incremental
    #: agent then keeps.
    reads_last_rollout: ClassVar[bool] = False
    #: Whether the extension sets a maximum-entropy agent's temperature
    #: itself (MEW), so the agent's own temperature step stands aside.
    sets_temperature: ClassVar[bool] = False
    #: Whether the agent's target goes on through a termination, bootstrapping
    #: on the reset observation the replay stores there (ResetCost), instead of
    #: cutting (update_steps.bootstrap_cuts).
    continues_through_terminations: ClassVar[bool] = False
    #: Whether the extension changes the collector's last observation after
    #: its row is stored (CHEQ's weight column): each row's next observation
    #: then differs from the next row's, so the replay keeps next_obs whole
    #: (ReplayAgent.replay_final_share).
    rewrites_last_observation: ClassVar[bool] = False
    #: Whether the extension has the replay draw its rows by priority
    #: (ajax.extensions.prioritised.PrioritisedReplay): the agent's replay
    #: then keeps a priority per row (ajax.buffers.priorities), and its
    #: critic steps set the rows' they sample (update_steps.reprioritise).
    prioritises_replay: ClassVar[bool] = False
    #: Whether its critic_objective applies the batch's importance weights,
    #: which its context then holds (ExtensionContext.importance_weights): a
    #: stack weighing the rows refuses an objective that would drop them.
    applies_importance_weights: ClassVar[bool] = False
    #: Whether the extension writes a dataset's rows to the agent's replay
    #: (PriorData), whose episodes may end anywhere: no time limit bounds the
    #: final observations they need (ReplayAgent.replay_final_share's "auto").
    writes_dataset_rows: ClassVar[bool] = False

    #: Whether the observation normaliser covers the columns observe
    #: appends (an expert's action, already in action units, stays raw).
    observes_normalised: ClassVar[bool] = True
    #: Whether the columns observe appends are a legal-action mask, which a
    #: discrete policy applies to its logits (ActionMask).
    masks_actions: ClassVar[bool] = False

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        declared, refused = set(number_settings(cls)), {}
        for base in reversed(cls.__mro__):
            declared.update(vars(base).get("sweepable", ()))
            refused.update(vars(base).get("unsweepable", {}))
        cls.unsweepable = refused
        cls.sweepable = frozenset(declared.difference(refused))

    # -- observe: observation features -------------------------------------
    def observation_width(self, env_args: Any) -> int:
        """The columns observe appends to every observation."""
        del env_args
        return 0

    def init_observer(self, n_envs: int) -> Any:
        """Its per-env state at an episode start (an empty tuple: none)."""
        del n_envs
        return ()

    def observe(self, inputs: Any, state: Any) -> tuple[jax.Array, Any]:
        """The (n_envs, observation_width) columns it appends to the
        observation inputs describes (ajax.controller.ObserveInputs)
        and its state after that observation. It runs whenever an
        observation arrives, in collection and evaluation alike, and its
        columns are stored with the observation (ajax.controller). The
        default appends none."""
        return jnp.zeros((*inputs.raw_obs.shape[:-1], 0)), state

    #: A logged run of it logs every test episode's return, as
    #: LoggingConfig.episode_returns asks for.
    logs_episode_returns: ClassVar[bool] = False
    #: A logged run of it logs the training metrics' means over the updates
    #: since the last log, as LoggingConfig.training_metrics="mean" asks for.
    logs_window_means: ClassVar[bool] = False

    # -- lifecycle -------------------------------------------------------
    def init_state(self, agent_state: Any, rng: jax.Array) -> Any:
        """Return this extension's initial pytree state.

        Called once, on fresh initialisation only (skipped on resume).
        The default, an empty tuple, marks a stateless extension — no pytree
        overhead in BaseAgentState.ext_state.
        """
        del agent_state, rng
        return ()

    def pretrain(
        self, agent_state: Any, ext_state: Any, context: ExtensionContext
    ) -> tuple[Any, Any]:
        """One-shot step before the training loop (e.g. MC/BC pre-train).

        Returns the (possibly updated) (agent_state, ext_state).
        """
        del context
        return agent_state, ext_state

    def replay_rows(self, n_envs: int) -> int:
        """The rows its pretrain writes into a replay of n_envs envs
        (ExpertPrefill, PriorData); none by default."""
        del n_envs
        return 0

    def pretrain_updates(self) -> int:
        """The agent updates its pretrain runs before any env step
        (ExpertPrefill's and PriorData's offline_updates); none by default."""
        return 0

    # -- per-iteration transforms (on_target may update its own state) ---
    def on_target(
        self,
        agent_state: Any,
        ext_state: Any,
        batch: Any,
        target: jax.Array,
        context: ExtensionContext,
    ) -> Any:
        """Transform the TD / value target; or return (target, metrics),
        or (target, metrics, ext_state) to update its own state (the
        module docstring)."""
        del agent_state, ext_state, batch, context
        return target

    def critic_loss(
        self, agent_state: Any, ext_state: Any, batch: Any, context: ExtensionContext
    ) -> Any:
        """Extra additive critic-loss term (summed across extensions); or
        (term, metrics)."""
        del agent_state, ext_state, batch, context
        return 0.0

    def critic_objective(
        self,
        predictions: jax.Array,
        targets: jax.Array,
        ext_state: Any,
        context: ExtensionContext,
    ) -> jax.Array:
        """The critics' regression loss, in place of the agent's mean squared
        error: predictions are the critics' values with the ensemble axis
        first (one member for a single critic), targets broadcast against one
        member's and no gradient flows back through them. ext_state is this
        extension's state as the previous update left it (this update's
        on_target may then update it: a temperature or a dual's step) and
        context the update's (the collector's step). The agent keeps its
        own factors around it (PPO's vf_coef * 0.5, TD3's sum over its
        critics). The default is that mean squared error; one extension of a
        stack at most overrides it (ExtensionStack.bind_critic_objective)."""
        del ext_state, context
        return jnp.mean((predictions - targets) ** 2)

    def critic_head(self) -> Any:
        """The Q-critics' output head in place of one value (HLGauss): a
        pytree with a static outputs, the critics' width; decode(raw), the Q
        that every reader sees (networks.values.decode_head); and
        loss(raw, targets) per row, which replaces the critics' mean squared
        error. Its leaves, if any, are state that the head's methods read and
        that post_update may replace on the critic's train state
        (critic_state.replace(critic_head=...)), with the critics' params,
        as PopArt would. None by default; one extension of a stack at most
        sets one, and none of its others then sets a critic_objective."""
        return None

    def actor_loss(
        self, agent_state: Any, ext_state: Any, batch: Any, context: ExtensionContext
    ) -> Any:
        """Extra additive actor-loss term (summed across extensions); or
        (term, metrics)."""
        del agent_state, ext_state, batch, context
        return 0.0

    def importance_weights(
        self, agent_state: Any, ext_state: Any, batch: Any, context: ExtensionContext
    ) -> jax.Array:
        """The weight of each row of a replay batch in the critics' loss,
        [batch, 1], which corrects for the rows' draw (PrioritisedReplay's);
        batch holds the probability each row was drawn with,
        replay_probabilities, and its replay_slots. The agent's own loss
        weighs each row's squared error by it, and an extension's
        critic_objective gets it in its context. One extension of a stack at
        most implements it."""
        del agent_state, ext_state, context
        return jnp.ones_like(batch["replay_probabilities"])

    def replay_priority(
        self, agent_state: Any, ext_state: Any, batch: Any, context: ExtensionContext
    ) -> jax.Array:
        """Each sampled row's error after a critic step, [batch], from which
        a prioritised replay sets its priority, in place of the critics'
        largest absolute TD error (update_steps.reprioritise): an extension
        whose critic predicts otherwise (a separate level head) gives its own
        here. batch is the critic_loss phase's, at the critics' parameters
        before the step, with their TD errors, td_errors, prediction minus
        target, [members, batch, 1]. One extension of a stack at most
        implements it, and only beside one prioritising the replay."""
        del agent_state, ext_state, context
        return largest_td_error(batch["td_errors"])

    # -- action overrides (across a stack, the last non-None wins) -------
    def action(
        self,
        agent_state: Any,
        ext_state: Any,
        obs: jax.Array,
        rng: jax.Array,
        context: ExtensionContext,
    ) -> jax.Array | None:
        """Override the collection-time action; None defers."""
        del agent_state, ext_state, obs, rng, context
        return None

    def eval_action(
        self,
        agent_state: Any,
        ext_state: Any,
        obs: jax.Array,
        rng: jax.Array,
        context: ExtensionContext,
    ) -> jax.Array | None:
        """Override the evaluation-time action; None defers. obs is the
        shared evaluation's dict (ajax.evaluate.step_environment):
        executed_action, expert_action (the agent's expert's, None without
        one), observations (the critics' input) and raw_obs; expert_mask,
        written into it, marks where the expert's action was taken. rng is
        the extension's own key."""
        del agent_state, ext_state, obs, rng, context
        return None

    def transform_action(self, actions: jax.Array, inputs: Any) -> jax.Array:
        """The executed action from the policy's actions and the
        expert's (ajax.controller.TransformInputs), before the action
        is chosen: the warm-up and the acting modes act on executed actions,
        and the critics score them; the policy's by default."""
        del inputs
        return actions

    def actuate(self, actions: jax.Array, inputs: Any) -> tuple[jax.Array, Any]:
        """The env's action from the chosen actions (warm-up draws
        included), executed through the expert of inputs
        (ajax.controller.TransformInputs), and the expert's state
        after it. The replay stores the chosen actions; the default executes
        them as they are."""
        return actions, inputs.expert_state

    def policy_action_dim(self, env_args: Any, expert: Any) -> Optional[int]:
        """The dimension of the actions the policy chooses, where it is not
        the env's (gain mode: the expert's learnable gains); None: the env's."""
        del env_args, expert
        return None

    def choose_warmup_action(
        self, uniform_actions: jax.Array, inputs: Any
    ) -> tuple[jax.Array, jax.Array]:
        """The actions a warm-up step takes instead of uniform_actions, and
        whether the expert took them, one boolean for the step
        (ajax.controller.WarmupInputs); by default the uniform ones."""
        del inputs
        return uniform_actions, jnp.zeros((), dtype=jnp.bool_)

    def choose_replay_action(
        self, executed_actions: jax.Array, policy_actions: jax.Array
    ) -> jax.Array:
        """The actions a replay row stores for a step: by default the ones
        executed (residual, warm-up or expert actions included), which
        generated the step's reward and next observation."""
        del policy_actions
        return executed_actions

    def track_memory(
        self,
        expert: Any,
        memory: Any,
        obs: jax.Array,
        command: jax.Array,
        applied: jax.Array,
    ) -> Any:
        """The agent's expert's memory after a step from memory at obs, once
        the env has stepped: command is the action sent, applied the action
        the actuator made of it, both in agent units. The expert's own step by
        default."""
        del command, applied
        return expert(memory, obs)[1]

    def policy_action_for_expert(self, policy_actions: jax.Array) -> jax.Array:
        """For an action transform: the policy action, shaped like
        policy_actions, at which it executes its expert's own action. The
        rows the expert acts in (its prefill) store it as the policy's."""
        raise NotImplementedError(
            f"{self.name} names no policy action that executes its expert's action."
        )

    def reward(
        self,
        agent_state: Any,
        ext_state: Any,
        batch: Any,
        rewards: jax.Array,
        context: ExtensionContext,
    ) -> tuple[jax.Array, Any, dict]:
        """Replace a rollout's rewards before the agent's targets read
        them. Returns (rewards, ext_state, metrics)."""
        del agent_state, batch, context
        return rewards, ext_state, {}

    # -- the policy's structure and its exploration noise ---------------
    def network_settings(self) -> dict[str, Any]:
        """NetworkConfig fields it sets (GSDE's state_dependent_noise);
        none by default."""
        return {}

    def optimizer_settings(self) -> dict[str, dict[str, Any]]:
        """OptimizerConfig fields it sets, per network: {"critic": {"eps":
        1e-3}} gives the critic alone Adam's eps 1e-3, over the agent's
        reference; none by default."""
        return {}

    def action_noise_key(
        self, ext_state: Any, key: jax.Array, context: ExtensionContext
    ) -> jax.Array:
        """The key a collection step's policy sample draws its noise with,
        from the collector's key for that step; key itself by
        default. context.step is the collector's timestep."""
        del ext_state, context
        return key

    # -- state-threading + logging --------------------------------------
    def after_collect(
        self,
        agent_state: Any,
        ext_state: Any,
        transition: Any,
        context: ExtensionContext,
    ) -> Any:
        """Its state after a collection step: transition is the step's, one
        row per env (its executed_action the action each env executed,
        warm-up and the action stage's included), agent_state the state the
        step left (its collector's episodic_return_state.last_return holds
        the return of each episode that ended there). context.rng is the
        phase's own key, which no other draw reads. Unchanged by default."""
        del agent_state, transition, context
        return ext_state

    def post_update(
        self, agent_state: Any, ext_state: Any, context: ExtensionContext
    ) -> tuple[Any, Any]:
        """Hook after the update step. Returns (agent_state, ext_state)."""
        del context
        return agent_state, ext_state

    def eval_metrics(
        self,
        agent_state: Any,
        ext_state: Any,
        rng: jax.Array,
        context: ExtensionContext,
    ) -> dict:
        """Extra metrics, merged into the eval log."""
        del agent_state, ext_state, rng, context
        return {}

    # -- introspection ---------------------------------------------------
    def experts(self) -> tuple:
        """The experts this extension calls itself, on the observations it
        is given (without a state); none by default."""
        return ()

    def uses_expert_actions_as_policy_actions(self) -> bool:
        """Whether it puts an expert's actions where the policy's actions go:
        as the actor's target, or as an action its critics score. Gain mode
        refuses it, since there the expert's actions are env actions and the
        policy's are gains. None does by default."""
        return False

    def needs(self) -> frozenset[str]:
        """The capabilities it needs: those its phases imply and those it
        requires."""
        return self.requires.union(
            *(PHASE_NEEDS.get(phase, ()) for phase in self.implemented_phases())
        )

    def reads(self) -> Mapping[str, frozenset[str]]:
        """Per phase, the batch keys it reads (batch_keys)."""
        return self.batch_keys

    def implemented_phases(self) -> frozenset[str]:
        """The phases this extension actually overrides (vs the no-op base)."""
        return frozenset(
            phase
            for phase in PHASES
            if getattr(type(self), phase) is not getattr(Extension, phase)
        )

    # -- agent-context binding ------------------------------------------
    def check_stack(self, stack: Sequence["Extension"]) -> None:
        """Raise when the stack it runs in cannot hold it (another
        extension's place or the keys it reads; ValueCentering, ResetCost),
        checked as the stack binds to its agent. Any stack by default."""
        del stack

    def bind_to_agent(self, **agent_context: Any) -> "Extension":
        """Return self, optionally populating closed-over agent context.

        The default is the identity: an extension ignores every kwarg it
        does not need. One that closes over values the agent factory
        resolves (env_args, buffer, …; e.g. MCPretrain,
        PhiRefresh) overrides this to return a new frozen instance
        with them filled in, so a whole stack binds without per-extension
        type checks (ExtensionStack.bind_to_agent).
        """
        del agent_context
        return self


def phase_output(out: Any) -> tuple[Any, dict]:
    """A training phase's value and metrics: it returns its value, or
    (value, metrics) (the module docstring)."""
    if isinstance(out, tuple) and len(out) == 2 and isinstance(out[1], dict):
        return out
    return out, {}


def largest_td_error(td_errors: jax.Array) -> jax.Array:
    """Each row's largest absolute TD error over the critics, [batch], from
    their errors [members, batch, 1]: Fujimoto, Meger and Precup's priority
    for twin critics (NeurIPS 2020; sfujim/LAP-PAL, continuous/PER_TD3.py)."""
    return jnp.max(jnp.abs(td_errors), axis=0)[..., 0]


def weighted_squared_error(
    predictions: jax.Array, targets: jax.Array, weights: jax.Array
) -> jax.Array:
    """The mean over the critics and rows of each row's squared error times
    its weight, [batch, 1] (an importance-sampled mean squared error)."""
    return jnp.mean(weights * (predictions - targets) ** 2)


def merge_metrics(*metrics: dict, kind: str = "training") -> dict:
    """The extensions' metrics of one kind (training or evaluation) in one
    dict; a name two of them log raises (two extensions of one class report
    the same names)."""
    merged: dict = {}
    for named in metrics:
        clash = sorted(set(merged).intersection(named))
        if clash:
            raise ValueError(
                f"Two extensions in the stack log the {kind} metrics {clash};"
                " each name is logged once, so a stack holds one extension"
                " reporting it."
            )
        merged.update(named)
    return merged


def extension_key_names(extensions: Sequence[Extension]) -> tuple[str, ...]:
    """Each extension's key name, "name#occurrence": its name (its class's
    qualified name where it keeps the base's) and how many extensions of
    that name come before it in the stack, so two of one class get keys of
    their own."""
    seen: dict[str, int] = {}
    names = []
    for extension in extensions:
        name = extension.name
        if name == Extension.name:
            name = type(extension).__qualname__
        occurrence = seen.get(name, 0)
        seen[name] = occurrence + 1
        names.append(f"{name}#{occurrence}")
    return tuple(names)


class ExtensionStack:
    """A folded, immutable collection of extensions.

    Holds the static tuple of Extension objects and folds them
    through each phase in list order. An empty stack is a true no-op.
    Hashable (so it can be a JIT static argument) iff its extensions are.
    """

    __slots__ = ("extensions",)

    def __init__(self, extensions: Sequence[Extension] = ()):
        if isinstance(extensions, Extension):
            # tuple() would fail on it saying only that it is not iterable.
            raise TypeError(
                "extensions takes a sequence of extensions; for one, write"
                f" extensions=({type(extensions).__name__}(...),)"
            )
        self.extensions: tuple[Extension, ...] = tuple(extensions)
        objectives = [
            e.name
            for e in self.extensions
            if "critic_objective" in e.implemented_phases()
        ]
        heads = [e.name for e in self.extensions if e.critic_head() is not None]
        if len(objectives) + len(heads) > 1:
            raise ValueError(
                f"The extensions {objectives + heads} each replace the critics'"
                " loss (critic_objective, critic_head); a stack holds one of"
                " them at most."
            )
        for phase, does in (
            ("importance_weights", "weigh the replay's rows"),
            ("replay_priority", "set the replay's priorities"),
        ):
            names = [e.name for e in self.extensions if phase in e.implemented_phases()]
            if len(names) > 1:
                raise ValueError(
                    f"The extensions {names} each {does} ({phase}); a stack"
                    " holds one of them at most."
                )

    def __len__(self) -> int:
        return len(self.extensions)

    def __bool__(self) -> bool:
        return bool(self.extensions)

    def __iter__(self):
        return iter(self.extensions)

    def __hash__(self) -> int:
        return hash(self.extensions)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, ExtensionStack) and self.extensions == other.extensions

    def __repr__(self) -> str:
        names = ", ".join(e.name for e in self.extensions)
        return f"ExtensionStack({names})"

    def implemented_phases(self) -> frozenset[str]:
        """The phases at least one extension of the stack implements."""
        return frozenset().union(*(e.implemented_phases() for e in self.extensions))

    def buffer_fields(self) -> frozenset[str]:
        """The replay-buffer fields the stack's extensions declare they read."""
        return frozenset().union(*(e.buffer_fields for e in self.extensions))

    def bind_critic_objective(
        self,
        agent_state: Any,
        step: Any,
        rng: jax.Array,
        total_steps: int,
        weights: Optional[jax.Array] = None,
    ) -> Optional[Callable[[jax.Array, jax.Array], jax.Array]]:
        """The critics' regression loss an extension of the stack puts in
        place of the agent's mean squared error (Extension.critic_objective),
        a function of the predictions and targets alone: bound to that
        extension's own state in agent_state and to a context at step, on its
        key off rng, holding the batch's importance weights. None, the
        agent's own, when none does; with weights, the mean squared error
        of each row weighted by its own (Schaul et al. 2016, Algorithm 1,
        line 13)."""
        for i, extension in enumerate(self.extensions):
            if "critic_objective" in extension.implemented_phases():
                context = ExtensionContext(
                    step=step,
                    rng=self._keys(rng)[i],
                    total_steps=total_steps,
                    importance_weights=weights,
                )
                return functools.partial(
                    extension.critic_objective,
                    ext_state=agent_state.ext_state[i],
                    context=context,
                )
        if weights is None:
            return None
        return functools.partial(weighted_squared_error, weights=weights)

    @property
    def prioritised_replay(self) -> Any:
        """The extension of the stack prioritising the replay
        (Extension.prioritises_replay); None without one."""
        found = [e for e in self.extensions if e.prioritises_replay]
        return found[0] if found else None

    def apply_importance_weights(
        self, agent_state: Any, batch: Any, step: Any, rng: jax.Array, total_steps: int
    ) -> Optional[jax.Array]:
        """The batch's importance weights of the extension implementing
        Extension.importance_weights; None without one."""
        return self._apply_one(
            "importance_weights", agent_state, batch, step, rng, total_steps
        )

    def apply_replay_priority(
        self, agent_state: Any, batch: Any, step: Any, rng: jax.Array, total_steps: int
    ) -> Optional[jax.Array]:
        """The rows' errors of the extension implementing
        Extension.replay_priority; None without one."""
        return self._apply_one(
            "replay_priority", agent_state, batch, step, rng, total_steps
        )

    def _apply_one(
        self,
        phase: str,
        agent_state: Any,
        batch: Any,
        step: Any,
        rng: jax.Array,
        total_steps: int,
    ) -> Optional[jax.Array]:
        """phase's value of the one extension implementing it, at its state
        in agent_state, on its key off rng; None without one."""
        for i, extension in enumerate(self.extensions):
            if phase in extension.implemented_phases():
                context = ExtensionContext(
                    step=step, rng=self._keys(rng)[i], total_steps=total_steps
                )
                method = getattr(extension, phase)
                return method(agent_state, agent_state.ext_state[i], batch, context)
        return None

    @property
    def sets_temperature(self) -> bool:
        """Whether an extension of the stack sets the temperature
        (Extension.sets_temperature)."""
        return any(e.sets_temperature for e in self.extensions)

    @property
    def continues_through_terminations(self) -> bool:
        """Whether an extension of the stack has the target go on through a
        termination (Extension.continues_through_terminations)."""
        return any(e.continues_through_terminations for e in self.extensions)

    def _keys(self, rng: jax.Array) -> tuple[jax.Array, ...]:
        """Each extension's key off rng, by its key name (extension_key_names)."""
        names = extension_key_names(self.extensions)
        return tuple(derive_extension_key(rng, name) for name in names)

    # Each apply method builds its phase's ExtensionContext and reads (and,
    # for state-threading phases, writes) agent_state.ext_state, in list
    # order (the pretraining runs the replay's seeders first,
    # apply_pretrain). On an empty stack it returns its input unchanged
    # without building a context, so an agent without extensions traces
    # nothing extra and never needs to guard a call.

    def apply_init(
        self, agent_state: Any, rng: jax.Array, total_steps: int, **run_fields: Any
    ) -> Any:
        """A fresh run's extension setup: every extension's initial state,
        then its one-shot pretrain at step 0 (rng split between the
        two; run_fields: apply_pretrain's). Skipped on resume, where
        the state already carries both."""
        if not self.extensions:
            return agent_state
        init_key, pretrain_key = jax.random.split(rng)
        agent_state = self.apply_init_states(agent_state, init_key)
        return self.apply_pretrain(
            agent_state, jnp.asarray(0), pretrain_key, total_steps, **run_fields
        )

    def apply_init_states(self, agent_state: Any, rng: jax.Array) -> Any:
        """agent_state with every extension's initial state (one key
        each) in its ext_state."""
        if not self.extensions:
            return agent_state
        keys = self._keys(rng)
        return agent_state.replace(
            ext_state=tuple(
                ext.init_state(agent_state, keys[i])
                for i, ext in enumerate(self.extensions)
            )
        )

    def apply_pretrain(
        self,
        agent_state: Any,
        step: Any,
        rng: jax.Array,
        total_steps: int,
        **run_fields: Any,
    ) -> Any:
        """The one-shot pretrain; returns the updated agent_state.
        run_fields: the run's ExtensionContext fields
        (env_args, update, buffer, seed_index)."""
        if not self.extensions:
            return agent_state
        keys, updates_key = self._keys(rng), agent_state.rng
        # A pretrain running the agent's own steps (BellmanPretrain,
        # PriorData's updates) draws on a key lent off the agent's, which
        # then gets its own back: no extension moves the updates' stream.
        lent_keys = self._keys(updates_key)
        # The replay's seeders (ExpertPrefill, PriorData) run first, in stack
        # order, since the other pretraining (BellmanPretrain) reads what
        # they write. Each keeps its place in the stack, and so its state.
        seeds = ["seeded_replay" in extension.provides for extension in self.extensions]
        order = [index for index, seed in enumerate(seeds) if seed]
        order.extend(index for index, seed in enumerate(seeds) if not seed)
        for index in order:
            context = ExtensionContext(
                step=step, rng=keys[index], total_steps=total_steps, **run_fields
            )
            lent = agent_state.replace(rng=lent_keys[index])
            agent_state, own_state = self.extensions[index].pretrain(
                lent, agent_state.ext_state[index], context
            )
            # The agent's updates it ran (PriorData's, BellmanPretrain's) move
            # the states of the extensions learning from their targets, and a
            # later pretraining reads the states the earlier ones left.
            ext_states = list(agent_state.ext_state)
            ext_states[index] = own_state
            agent_state = agent_state.replace(
                rng=updates_key, ext_state=tuple(ext_states)
            )
        return agent_state

    def apply_post_update(
        self,
        agent_state: Any,
        step: Any,
        rng: jax.Array,
        total_steps: int,
    ) -> Any:
        """Every extension's post_update; returns the updated
        agent_state."""
        if not self.extensions:
            return agent_state
        # On a key lent off the agent's, as the pretraining (apply_pretrain).
        keys, updates_key = self._keys(rng), agent_state.rng
        lent_keys = self._keys(updates_key)
        for i, ext in enumerate(self.extensions):
            context = ExtensionContext(step=step, rng=keys[i], total_steps=total_steps)
            lent = agent_state.replace(rng=lent_keys[i])
            agent_state, own_state = ext.post_update(
                lent, agent_state.ext_state[i], context
            )
            # An agent update run inside a post_update moves the states of
            # the extensions learning from its targets: keep those moves.
            ext_states = list(agent_state.ext_state)
            ext_states[i] = own_state
            agent_state = agent_state.replace(
                rng=updates_key, ext_state=tuple(ext_states)
            )
        return agent_state

    def apply_after_collect(
        self, agent_state: Any, transition: Any, rng: jax.Array, total_steps: int
    ) -> Any:
        """agent_state with the states every after_collect returns, in
        list order, each extension on its own key off rng."""
        collecting = [
            index
            for index, ext in enumerate(self.extensions)
            if "after_collect" in ext.implemented_phases()
        ]
        if not collecting:
            return agent_state
        keys, ext_states = self._keys(rng), list(agent_state.ext_state)
        step = agent_state.collector_state.timestep
        for index in collecting:
            context = ExtensionContext(
                step=step, rng=keys[index], total_steps=total_steps
            )
            ext_states[index] = self.extensions[index].after_collect(
                agent_state, ext_states[index], transition, context
            )
        return agent_state.replace(ext_state=tuple(ext_states))

    def apply_reward(
        self,
        agent_state: Any,
        batch: Any,
        rewards: jax.Array,
        step: Any,
        rng: jax.Array,
        total_steps: int,
    ) -> tuple[Any, jax.Array, dict]:
        """Every extension's reward, in list order, each seeing the
        previous rewards; returns the state (the extensions' states
        updated), the rewards and the metrics."""
        if not self.extensions:
            return agent_state, rewards, {}
        ext_states = list(agent_state.ext_state)
        metrics: dict[str, Any] = {}
        for i, (ext, key) in enumerate(
            zip(self.extensions, self._keys(rng), strict=True)
        ):
            context = ExtensionContext(step=step, rng=key, total_steps=total_steps)
            rewards, ext_states[i], ext_metrics = ext.reward(
                agent_state, ext_states[i], batch, rewards, context
            )
            metrics = merge_metrics(metrics, ext_metrics)
        return agent_state.replace(ext_state=tuple(ext_states)), rewards, metrics

    def adjust_value_targets(
        self,
        agent_state: Any,
        batch: Any,
        target: jax.Array,
        step: Any,
        rng: jax.Array,
        total_steps: int,
    ) -> tuple[jax.Array, dict, tuple]:
        """Every extension's on_target; returns the (possibly reshaped)
        target, the extensions' metrics and their states, those that
        returned one updated."""
        if not self.extensions:
            return target, {}, agent_state.ext_state
        metrics: dict = {}
        ext_states, keys = list(agent_state.ext_state), self._keys(rng)
        for i, ext in enumerate(self.extensions):
            context = ExtensionContext(step=step, rng=keys[i], total_steps=total_steps)
            out = ext.on_target(agent_state, ext_states[i], batch, target, context)
            if isinstance(out, tuple) and len(out) == 3:
                target, ext_metrics, ext_states[i] = out
            else:
                target, ext_metrics = phase_output(out)
            metrics = merge_metrics(metrics, ext_metrics)
        return target, metrics, tuple(ext_states)

    def apply_on_target(
        self, *args: Any, **kwargs: Any
    ) -> tuple[jax.Array, dict, tuple]:
        # The name adjust_value_targets had before 0.9.0, kept with a warning
        # until a later release (CLAUDE.md, refactoring rule 10).
        warn_user(
            "ExtensionStack.apply_on_target is now adjust_value_targets; the"
            " old name still works and goes in a later release.",
            FutureWarning,
        )
        return self.adjust_value_targets(*args, **kwargs)

    def compute_extensions_critic_loss(
        self,
        agent_state: Any,
        batch: Any,
        step: Any,
        rng: jax.Array,
        total_steps: int,
    ) -> tuple[jax.Array | float, dict]:
        """Every extension's critic_loss; returns the summed additive
        critic-loss term and the extensions' metrics."""
        return self._compute_extensions_loss(
            "critic_loss", agent_state, batch, step, rng, total_steps
        )

    def compute_extensions_actor_loss(
        self,
        agent_state: Any,
        batch: Any,
        step: Any,
        rng: jax.Array,
        total_steps: int,
    ) -> tuple[jax.Array | float, dict]:
        """Every extension's actor_loss; returns the summed additive
        actor-loss term and the extensions' metrics."""
        return self._compute_extensions_loss(
            "actor_loss", agent_state, batch, step, rng, total_steps
        )

    def _compute_extensions_loss(
        self,
        phase: str,
        agent_state: Any,
        batch: Any,
        step: Any,
        rng: jax.Array,
        total_steps: int,
    ) -> tuple[jax.Array | float, dict]:
        if not self.extensions:
            return 0.0, {}
        total: jax.Array | float = 0.0
        metrics: dict = {}
        ext_states, keys = agent_state.ext_state, self._keys(rng)
        for i, ext in enumerate(self.extensions):
            context = ExtensionContext(step=step, rng=keys[i], total_steps=total_steps)
            out = getattr(ext, phase)(agent_state, ext_states[i], batch, context)
            term, ext_metrics = phase_output(out)
            total = total + term
            metrics = merge_metrics(metrics, ext_metrics)
        return total, metrics

    def network_settings(self) -> dict[str, Any]:
        """The NetworkConfig fields its extensions set, in stack order, and
        the critics' output head (critic_head) its extension sets; two
        setting one field differently raise."""
        # At most one head (__init__).
        heads = [e.critic_head() for e in self.extensions]
        heads = [head for head in heads if head is not None]
        settings: dict[str, Any] = {"critic_head": heads[0]} if heads else {}
        for ext in self.extensions:
            for name, value in ext.network_settings().items():
                if name in settings and settings[name] != value:
                    raise ValueError(
                        f"Two extensions set the network's {name} differently."
                    )
                settings[name] = value
        return settings

    def optimizer_settings(self) -> dict[str, dict[str, Any]]:
        """The OptimizerConfig fields its extensions set, per network
        ("actor", "critic"), in stack order; two setting one field
        differently raise."""
        settings: dict[str, dict[str, Any]] = {}
        for ext in self.extensions:
            for network, fields in ext.optimizer_settings().items():
                if network not in ("actor", "critic"):
                    raise ValueError(
                        f"{type(ext).__name__} sets the optimiser of {network!r};"
                        " the networks are 'actor' and 'critic'."
                    )
                merged = settings.setdefault(network, {})
                for name, value in fields.items():
                    if name in merged and merged[name] != value:
                        raise ValueError(
                            f"Two extensions set the {network}'s optimiser's"
                            f" {name} differently."
                        )
                    merged[name] = value
        return settings

    def apply_action_noise_key(
        self, agent_state: Any, key: jax.Array, step: Any
    ) -> jax.Array:
        """The collector's key passed through every extension's
        action_noise_key, in stack order (the key itself without one)."""
        for i, ext in enumerate(self.extensions):
            if "action_noise_key" in ext.implemented_phases():
                context = ExtensionContext(step=step, rng=key)
                key = ext.action_noise_key(agent_state.ext_state[i], key, context)
        return key

    def apply_eval_metrics(
        self,
        agent_state: Any,
        step: Any,
        rng: jax.Array,
        total_steps: int,
    ) -> dict:
        """The extensions' evaluation metrics, merged as the training ones
        are, so a name two extensions log raises (each extension gets its
        own key, which its context carries too)."""
        if not self.extensions:
            return {}
        logged = []
        ext_states, keys = agent_state.ext_state, self._keys(rng)
        for i, ext in enumerate(self.extensions):
            context = ExtensionContext(step=step, rng=keys[i], total_steps=total_steps)
            logged.append(
                ext.eval_metrics(agent_state, ext_states[i], keys[i], context)
            )
        return merge_metrics(*logged, kind="evaluation")

    def bind_to_agent(self, **agent_context: Any) -> "ExtensionStack":
        """Return a new stack with every extension bound to agent_context
        (each Extension.bind_to_agent picks the kwargs it needs);
        each agent factory passes the context it owns. An empty stack
        returns self.
        """
        if not self.extensions:
            return self
        if self.prioritised_replay is None and any(
            "replay_priority" in e.implemented_phases() for e in self.extensions
        ):
            raise ValueError(
                "An extension of the stack sets the replay's priorities"
                " (replay_priority), and none prioritises the replay: add"
                " PrioritisedReplay(...) to the extensions."
            )
        for ext in self.extensions:
            ext.check_stack(self.extensions)
        return ExtensionStack(
            tuple(ext.bind_to_agent(**agent_context) for ext in self.extensions)
        )

    def with_experts(self, convert: Callable[[Any], Any]) -> "ExtensionStack":
        """The stack with the convert function applied to every expert its
        extensions hold (their expert_fields; one still None is left). A
        convert function memoised by identity keeps one expert one object, which
        ajax.extensions.expert.reads_stored_expert_actions compares."""

        def converted(ext: Extension) -> Extension:
            experts = {f: getattr(ext, f) for f in ext.expert_fields}
            changes = {f: convert(e) for f, e in experts.items() if e is not None}
            if not changes:
                return ext
            # An extension holding an expert is a dataclass (the recommended
            # frozen form, which the field test enforces); the base is not.
            return dataclasses.replace(ext, **changes)  # type: ignore[type-var]

        return ExtensionStack(tuple(converted(ext) for ext in self.extensions))

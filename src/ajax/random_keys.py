"""Random keys by name, not by turn.

An agent keeps two streams of keys: its updates' (the agent state's rng) and
its collection's (the collector state's rng). Each advances once per update
or collection step, its carry first (split_carry_first), so a step asking
for one more key moves no other draw. Every other key of a step is derived
from the step's key by name (derive_key), or by index in an inner loop
(fold_index): a draw that exists only under a flag, an option, a condition,
a count or an extension never advances a stream, and two runs that differ by
it share every other draw (common random numbers: Law and Kelton; streams
and substreams, L'Ecuyer et al. 2002; cited from memory, unverified).

Keys are built with fold_in alone, which does not depend on JAX's
jax_threefry_partitionable flag. Under its default (on), fold_in(key, i) is
split(key, n)[i], so split_carry_first(key, n) is split(key, n + 1) and the
keys of an earlier split are kept bit for bit.
"""

from __future__ import annotations

import zlib

import jax
import jax.numpy as jnp

#: Set in every name's tag: a split or an inner loop hands out the indices
#: from 0, far below it, so no derived key is a key one of them hands out.
NAMED_TAG_BIT = 0x80000000


def make_tag(name: str) -> int:
    """The tag a key named name is folded with: the name's CRC-32 with the
    top bit set, the same in every process (Python's hash is salted per
    process)."""
    return zlib.crc32(name.encode()) | NAMED_TAG_BIT


#: Every name a key is derived by (derive_key), so that the registry's test
#: sees each tag once.
NAMES: tuple[str, ...] = (
    # A random rollout's reset, each step's action and its env step, off the
    # rollout's key (ajax.representation.probe_set).
    "rollout_reset",
    "rollout_action",
    "rollout_env_step",
    # The collection's stream of a checkpoint saved before it had its own
    # (ajax.checkpoint), derived from the updates' stream.
    "collector",
    # The forced resets' key, off the collection's stream
    # (ajax.environments.interaction.force_reset).
    "forced_reset",
    # The extensions' post_update key, off the updates' stream
    # (ajax.agents.update_steps.apply_post_update).
    "post_update",
    # An actor step's key when the step counts on some updates only
    # (ajax.agents.update_steps.derive_actor_key).
    "actor",
    # A replay's draw from its retained ring, and the rows it keeps, off the
    # batch's key (ajax.buffers.utils.sample_two_buffers).
    "retained_rows",
    "retained_share",
    # PPO's and APO's minibatch keys, off each epoch's key.
    "minibatch_entropy",
    # ExpertWarmup's decision, off the uniform actions' key.
    "warmup_decision",
    # EpsilonGreedyPresample's draws off its own key: whether each env explores,
    # and the uniform action it would take (ajax.extensions.porl).
    "presample_choice",
    "presample_action",
    # A recurrent network's initial carry, off its initialisation key
    # (ajax.networks.networks.init_network_state).
    "memory_carry",
    # The action stage's key, off the collection's or the evaluation's
    # carry, from which each of its extensions' keys derives by its key name
    # (ajax.environments.action_stage).
    "action_stage",
    # IBRL's draws off its own key: the critics it selects on, and its soft
    # choice (ajax.extensions.target_mods.IBRL).
    "critic_subset",
    "soft_choice",
    # A wrapper's own draws, off the key its inner env is handed whole, so
    # wrapping an env leaves the env's draws as they were (ajax.wrappers:
    # the observation noise, InitialStateWrapper's initial state;
    # ajax.environments.model_reference: the reference trajectory).
    "observation_noise",
    "initial_state",
    "reference",
    # TD-MPC2's task embeddings, off its initialisation key, apart from the
    # networks' (ajax.agents.TDMPC2.core).
    "task_embeddings",
    # An evaluation's keys, off eval_rng, per training phase: the offline
    # updates' count restarts online (ajax.log.evaluation_keys).
    "online_evaluation",
    "offline_evaluation",
    # An env's episodes, off the key its reset is handed, and each episode's
    # start, off the episode's key, whose steps draw at their indices
    # (ajax.wrappers.episode_start_key).
    "episodes",
    "episode_start",
    # A trained policy's stream, off its seed's eval_rng, for the steps it
    # is given no key (ajax.policy.Policy).
    "policy",
    # The reset cost's critic, off its agent's initialisation key, apart from
    # the agent's networks (ajax.agents.RVISAC; ajax.extensions.reset_cost).
    "reset_critic",
    # An agent's four streams at its initialisation, off its seed's key: its
    # updates', its networks', its collection's and its evaluation's
    # (ajax.agents.RVISAC; the older agents split the key by position).
    "updates",
    "networks",
    "collection",
    "evaluation",
    # A target's next actions, off its step's key (ajax.agents.RVISAC).
    "next_actions",
    # A MuJoCo task's reset draws, off its reset key: the noise on the
    # positions and on the velocities, Reacher's goal, Pusher's object
    # (the gymnasium-mjx package's tasks, behind "mujoco:<id>").
    "reset_qpos",
    "reset_qvel",
    "reset_goal",
    "reset_object",
    # UDRL's warm-up actions, off each step's action key, and the commands
    # it draws after a training phase, off the collection's stream
    # (ajax.agents.UDRL).
    "udrl_warm_up_action",
    "udrl_fresh_command",
    # A sampled action's key in evaluation, off the step's key, apart from
    # the choosers' (ajax.policy.make_act, Controller.samples_discrete_actions).
    "evaluation_action",
    # A task-conditioned agent's draws: the task vectors of an update's rows,
    # the goals that replace some (their order and which), and the rows its
    # evaluation infers a task from (ajax.zero_shot).
    "task_vectors",
    "goal_order",
    "goal_choice",
    "task_inference",
    # TD-JEPA's networks, off its networks' key, and its update's draws, off
    # the update's key, beside next_actions (ajax.agents.TDJEPA).
    "state_encoder",
    "task_encoder",
    "task_policy",
    "replay_batch",
    "training_tasks",
    "policy_noise",
    # An extension's critic objective, off its update's extensions' key
    # (ajax.agents.update_steps.bind_critic_objective).
    "critic_objective",
    # The extensions' importance weights of a replay batch and their
    # priorities of its rows, off the update's extensions' key
    # (ajax.agents.update_steps.weigh_rows and reprioritise).
    "importance_weights",
    "replay_priority",
    # TD-JEPA's on_target folds, one per predictor, off its update's
    # extensions' key (ajax.agents.TDJEPA.adjust_predictor_targets).
    "phi_target",
    "psi_target",
    # The forward-backward agent's F and B, off its networks' key, beside
    # task_policy; its update draws on TD-JEPA's names (ajax.agents.FB).
    "forward_backward",
    # A critic ensemble's randomized prior, off its networks' key: SAC's
    # critics' (ajax.agents.SAC.wiring.with_critic_prior), FB's forward
    # members' (ajax.agents.FB.FB.init).
    "critic_prior",
    # VC-FB's actions off the data, off FB's update key, beside next_actions
    # (ajax.agents.FB.FB.conservative_actions).
    "conservative_actions",
    # The order of MC pretraining's regression rows, shuffled on each pass,
    # off the key its expert rollout draws on
    # (ajax.extensions.pretrain.pretrain_critic_mc).
    "mc_batch_order",
    # The extensions' after_collect key, off the collection's stream, which
    # it does not advance (ajax.agents.loop.TrainLoop.off_policy).
    "after_collect",
    # A colored-noise sequence's Fourier coefficients, off its key
    # (ajax.extensions.exploration.colored_noise).
    "noise_real_part",
    "noise_imaginary_part",
    # HeldMembers's members and draws (ajax.extensions.held_members): the
    # members' networks and each env's first actor off its state's key; a
    # member's samples off its update's key; the agent's share and the
    # member drawn off a draw's key.
    "member_networks",
    "first_held_actor",
    "member_next_action",
    "member_actor_sample",
    "member_temperature_sample",
    "held_actor_share",
    "held_actor_member",
)

TAGS: dict[str, int] = {name: make_tag(name) for name in NAMES}

#: A step's extensions' key (ajax.agents.update_steps.derive_extensions_key),
#: at the value it had before the registry: "EXTS".
EXTENSIONS_KEY_TAG = 0x45585453

#: ExpertPrefill's stream off the pretrain key, at the value it had before
#: the registry: "pref". CloningPretrain and MCPretrain roll the expert out
#: on split(key, n), so a small tag would reuse one of their keys.
EXPERT_PREFILL_KEY_TAG = 0x70726566


def derive_key(key: jax.Array, name: str) -> jax.Array:
    """The key named name of a step on key: no split of key, and no other
    name, hands it out. name must be registered (NAMES)."""
    return jax.random.fold_in(key, TAGS[name])


def derive_extension_key(key: jax.Array, key_name: str) -> jax.Array:
    """The key of the extension of key_name (its name and occurrence in its
    stack, ajax.extensions.base.extension_key_names) off key. Its tag is
    made as a registered name's, from a name the extension's author chose,
    which the occurrence's "#" keeps apart from every registered name."""
    return jax.random.fold_in(key, make_tag(key_name))


def split_carry_first(key: jax.Array, n: int) -> tuple[jax.Array, ...]:
    """The carry, then n keys: fold_in(key, 0), then fold_in(key, i) for i
    from 1 to n. A step that asks for one more key keeps the carry and the
    keys before it."""
    return tuple(jax.random.fold_in(key, index) for index in range(n + 1))


def fold_index(key: jax.Array, index: int | jax.Array) -> jax.Array:
    """The key of an inner loop's step index (a scan's, a minibatch's), so
    the loop's length moves no other key."""
    return jax.random.fold_in(key, index)


def split_by_index(key: jax.Array, n: int) -> jax.Array:
    """The keys of steps 0 to n - 1 of an inner loop (fold_index), stacked
    on a leading axis."""
    indices = jnp.arange(n, dtype=jnp.uint32)
    return jax.vmap(jax.random.fold_in, in_axes=(None, 0))(key, indices)

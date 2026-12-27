"""Collecting experience: one step of every env, kept as a transition and a
replay row.

collect_experience, init_collector_state, force_reset and the replay rows
(replay_row) are here. The env's reset and step are in
ajax.environments.env_io, the agent's choice of action in
ajax.environments.acting, and the expert's side of a step in
ajax.environments.expert_acting.
"""

from typing import Any, Callable, NamedTuple, Optional

import flashbax as fbx
import jax
import jax.numpy as jnp
from jax.tree_util import Partial as partial

from ajax.agents.sweep import switch
from ajax.buffers.utils import (
    BEHAVIOUR_FIELDS,
    init_buffer,
    row_schema,
    stored_observation_dtype,
)
from ajax.controller import (
    ActingState,
    _observe_inputs,
    acting_state,
    feature_columns,
    feature_width,
    init_observers,
    observe_features,
    read_the_residual,
    restart_observers,
)
from ajax.environments.acting import (
    ActionPipelineResult,
    Explore,
    default_pipeline,
    epsilon_greedy,
    executed_action,
    explore_pipeline,
    get_action_and_new_agent_state,
    get_pi,
    get_pi_sequence,
    policy_pipeline,
    stored_behaviour,
    with_action_noise_keys,
)
from ajax.environments.env_io import (
    APPLIED_ACTION_KEY,
    applied_action,
    bootstrap_obs,
    get_final_obs,
    get_raw_final_obs,
    get_raw_obs,
    holds_many_envs,
    init_rolling_mean,
    non_finite_env_steps,
    normalisation_info,
    reset,
    reward_statistics,
    step,
    update_episodic_return,
    with_normalisation_info,
    with_reward_statistics,
)
from ajax.environments.expert_acting import (
    act_through_expert,
    expert_collect_kwargs,
    expert_step,
    with_expert_state,
)
from ajax.environments.obs_norm import (
    init_agent_obs_norm,
    mirror_obs_norm,
    normalized_obs,
    update_obs_norm,
)
from ajax.environments.utils import (
    agent_action_to_env,
    env_keys,
    get_state_action_shapes,
    raw_obs_columns,
)
from ajax.networks.memory import flatten_carry
from ajax.random_keys import derive_key, split_carry_first
from ajax.state import (
    BaseAgentState,
    CollectorState,
    EnvironmentConfig,
    Transition,
    zeros_like_abstract_pytree,
)
from ajax.types import BufferType, SweptNormalization
from ajax.wrappers import (
    NON_FINITE_STEPS_KEY,
    RAW_REWARD_KEY,
)

# Names other modules, tests and downstream projects import from here, kept
# importable since they moved to acting, env_io and expert_acting (CLAUDE.md,
# refactoring rule 10: expand, then contract). New code imports them from
# their own modules.
__all__ = [
    "APPLIED_ACTION_KEY",
    "ActingState",
    "ActionPipelineResult",
    "Explore",
    "act_through_expert",
    "applied_action",
    "bootstrap_obs",
    "epsilon_greedy",
    "executed_action",
    "expert_collect_kwargs",
    "expert_step",
    "explore_pipeline",
    "get_action_and_new_agent_state",
    "get_final_obs",
    "get_pi",
    "get_pi_sequence",
    "get_raw_final_obs",
    "get_raw_obs",
    "holds_many_envs",
    "init_rolling_mean",
    "non_finite_env_steps",
    "normalisation_info",
    "policy_pipeline",
    "reset",
    "reward_statistics",
    "step",
    "update_episodic_return",
    "with_action_noise_keys",
    "with_reward_statistics",
]


def step_features(
    env_args: EnvironmentConfig,
    mode: str,
    expert: Any,
    observer_states: Any,
    env_state: Any,
    raw_final_obs: jax.Array,
    expert_state: Any,
    ended: jax.Array,
    executed_action: jax.Array,
    paid_reward: jax.Array,
    **at: Any,
) -> tuple[jax.Array, jax.Array, Any]:
    """A step's observation features (env_args.observers): those of the
    next row's observation, the reset one where an episode ended, from fresh
    observer and expert states; those of the step's final observation (the
    transition's next) from the continuing observer_states, the expert's
    expert_state after this step's call; and the observers' states after
    the next observation. executed_action is the action the envs
    executed this step, in agent units, and paid_reward what the
    environment paid for it. at: the inputs' timestep and
    horizon, or progress (ajax.controller.ObserveInputs)."""
    observers, n_envs = env_args.observers, env_args.n_envs
    start, expert_start = restart_observers(
        ended, observers, observer_states, expert, expert_state, n_envs
    )
    raw_next = get_raw_obs(env_state, env_args.env, mode, env_args.env_params)
    next_inputs = _observe_inputs(
        observers,
        raw_next.astype(jnp.float32),
        env_args.env,
        env_args.env_params,
        executed_action,
        paid_reward,
        expert=expert,
        expert_state=expert_start,
        **at,
    )
    final_inputs = next_inputs._replace(
        raw_obs=raw_final_obs, expert_state=expert_state
    )
    next_columns, states = feature_columns(next_inputs, observers, start)
    final_columns, _ = feature_columns(final_inputs, observers, observer_states)
    return next_columns, final_columns, states


def replay_row(
    schema: Any,
    *,
    obs: jax.Array,
    action: jax.Array,
    reward: jax.Array,
    terminated: jax.Array,
    truncated: jax.Array,
    next_obs: jax.Array,
    raw_obs: jax.Array,
    is_expert: jax.Array,
    a_expert: jax.Array,
    next_a_expert: jax.Array,
    raw_next_obs: jax.Array,
    policy_action: jax.Array,
    actor_carry: Optional[jax.Array] = None,
    seam: Optional[jax.Array] = None,
    behaviour: Optional[dict] = None,
) -> dict:
    """One replay row per env, as the live collector and the expert prefill
    store it, holding the fields the replay's schema keeps (init_buffer): the
    action stored, the one the policy chose (policy_action), the distribution
    the stored action was drawn from (behaviour, stored_behaviour's; NaN
    where None), and the rest. Raises, naming the field, when the schema
    holds one it cannot fill."""
    row = {
        "obs": obs,
        "action": action,
        "reward": reward,
        "terminated": terminated,
        "truncated": truncated,
        "next_obs": next_obs,
        "raw_obs": raw_obs,
        "is_expert": is_expert,
        "a_expert": a_expert,
        "next_a_expert": next_a_expert,
        "raw_next_obs": raw_next_obs,
        # Unknown until the episode ends: no Cal-QL floor on the row.
        "return_to_go": jnp.full(reward.shape, -jnp.inf),
        # The next step's action, unknown yet: no TargetBC penalty.
        "next_action": jnp.full(action.shape, jnp.nan, jnp.float32),
        "policy_action": policy_action,
        # Live rows follow each other.
        "seam": jnp.zeros_like(reward) if seam is None else seam,
        # No draw of the actor's known (BEHAVIOUR_FIELDS).
        "behaviour_loc": jnp.full(action.shape, jnp.nan, jnp.float32),
        "behaviour_log_scale": jnp.full(action.shape, jnp.nan, jnp.float32),
        "behaviour_log_prob": jnp.full(reward.shape, jnp.nan, jnp.float32),
        **(behaviour or {}),
    }
    if actor_carry is not None:
        row["actor_carry"] = actor_carry
    unfilled = [name for name in schema if name not in row]
    if unfilled:
        raise ValueError(f"This collector cannot fill the replay's {unfilled}.")
    return {name: value for name, value in row.items() if name in schema}


class ObservationTail(NamedTuple):
    """Columns an agent appends to its observations after the env's and the
    features' (UDRL's command: a desired return and horizon), which the
    observation statistics leave out. next_columns gives the next
    observation's from the step: next_columns(agent_state, tail, reward,
    done, key), tail the current observation's columns, reward the reward
    the agent learns from, done where an episode ended and key a draw of the
    collection's own stream."""

    width: int
    next_columns: Callable


@partial(
    jax.jit,
    static_argnames=[
        "recurrent",
        "mode",
        "env_args",
        "buffer",
        "action_pipeline",
        "next_expert_fn",
        "track_expert",
        "store_hidden",
        "store_raw_next_obs",
        "store_executed_action",
        "compact_observations",
        "expert",
        "observation_tail",
    ],
)
def collect_experience(
    agent_state: BaseAgentState,
    _: Any,
    recurrent: bool,
    mode: str,
    env_args: EnvironmentConfig,
    buffer: Optional[BufferType] = None,
    uniform: bool = False,
    action_pipeline: Optional[Callable] = None,
    next_expert_fn: Optional[Callable] = None,
    track_expert: Optional[Callable] = None,
    store_hidden: bool = False,
    store_raw_next_obs: bool = False,
    store_executed_action: bool = False,
    compact_observations: bool = False,
    expert: Any = None,
    observation_tail: Optional[ObservationTail] = None,
) -> tuple[BaseAgentState, Transition]:
    """Collect one step of experience. store_raw_next_obs keeps the env's
    own next observation on the transition (raw_next_obs), for an agent
    updating on it (AVG) whose extensions read it; store_executed_action
    keeps the action the step executed, as a replay row would store it
    (executed_action), for such an agent's critic. compact_observations
    keeps the transition's obs and next_obs in the dtype a replay stores
    them in (stored_observation_dtype: bool for 0/1 images, a quarter of
    float32's memory), for an update that reads them back with as_read.
    expert (the agent's, in agent units) is what its observation features
    read (env_args.observers). observation_tail: the columns the agent
    appends to every observation (ObservationTail); the transition's next
    observation carries the next one's.

    Args:
        action_pipeline: Optional callable that handles agent-specific action
            selection (obs augmentation, expert exploration, residual RL, etc.).
            When None, the policy's (policy_pipeline): uniform during
            the warm-up, the policy's action after.
            Signature: (agent_state, acting, raw_obs, rng, uniform, mix_key,
                action_key) -> ActionPipelineResult, acting the
                step's ajax.controller.ActingState, rng the
                collection's carry, which only the action stage derives its
                key from (apply_action_extensions).
        track_expert: The expert's next state from what the step applied, once
            the env has stepped (expert_collect_kwargs); None: the pipeline's.
    """
    # The collection's own stream: an update drawing more or fewer keys
    # leaves the env steps, the actions' noise and the warm-up as they were.
    rng, action_key, step_key, mix_key = split_carry_first(
        agent_state.collector_state.rng, 3
    )

    rng_step = env_keys(step_key, mode, env_args.n_envs)

    # R2D2-style stored-state replay: the actor's carry BEFORE this step is
    # the hidden state valid for last_obs (the transition's obs). Snapshot
    # it now — the action selection below advances the live carry.
    if store_hidden:
        actor_carry_before = jax.lax.stop_gradient(
            flatten_carry(agent_state.actor_state.hidden_state)
        )

    # Update obs running stats with the current last_obs (BEFORE the
    # forward pass), then sync into actor/critic so the very first step
    # of training already uses non-zero stats. This avoids a step-1
    # divide-by-≈0 in apply_obs_norm.
    if (
        agent_state.collector_state.obs_norm_info is not None
        and not env_args.store_normalized_obs
    ):
        counted = agent_state.collector_state.last_obs
        if observation_tail is not None:
            counted = counted[:, : -observation_tail.width]
        _, new_obs_norm_info = update_obs_norm(
            counted,
            agent_state.collector_state.obs_norm_info,
            raw_obs_columns(env_args.env),
        )
        agent_state = mirror_obs_norm(
            agent_state.replace(
                collector_state=agent_state.collector_state.replace(
                    obs_norm_info=new_obs_norm_info
                )
            ),
            new_obs_norm_info,
        )

    # Raw obs (needed by action_pipeline for expert policy). It is written
    # to the float32-schema buffer; coerce int obs (e.g. discrete probing
    # envs) so flashbax's dtype check passes.
    raw_obs = get_raw_obs(
        agent_state.collector_state.env_state,
        env_args.env,
        mode,
        env_args.env_params,
    ).astype(jnp.float32)

    # The agent's own pipeline (SAC's expert, EDGE, the value box, ...) or
    # the policy's.
    pipeline = default_pipeline(action_pipeline, recurrent, env_args.n_envs)
    acting = acting_state(agent_state)
    result = pipeline(agent_state, acting, raw_obs, rng, uniform, mix_key, action_key)
    env_action = result.env_action
    action = result.policy_action
    zeros = jnp.zeros((env_args.n_envs, 1), dtype=jnp.float32)
    log_probs = zeros if result.log_probs is None else result.log_probs
    is_expert_flag = zeros if result.is_expert_flag is None else result.is_expert_flag
    in_value_box = zeros if result.in_value_box is None else result.in_value_box
    entry_bonus = zeros if result.entry_bonus is None else result.entry_bonus
    new_expert_state = result.new_expert_state
    # A recurrent actor's memory would stay frozen without its advanced carry.
    if result.new_actor_hidden is not None:
        agent_state = agent_state.replace(
            actor_state=agent_state.actor_state.replace(
                hidden_state=result.new_actor_hidden
            )
        )
    raw_action = action if result.raw_action is None else result.raw_action
    # A replay row keeps the action executed: the env steps on it clipped to the
    # box (agent_action_to_env), and an unsquashed sample (IQL's) can leave it.
    executed = env_action
    if buffer is not None and env_args.continuous:
        executed = jnp.clip(env_action, -1.0, 1.0)
    buffer_action = executed if result.buffer_action is None else result.buffer_action
    kept_choice = (
        action if result.stored_policy_action is None else result.stored_policy_action
    )
    # Critics reading a residual policy's residual score what the policy chose.
    if read_the_residual(env_args.transforms):
        buffer_action = kept_choice
    # The run's replay action chooser (StorePolicyAction) may store another.
    for chooser in env_args.replay_action_choosers:
        buffer_action = chooser.choose_replay_action(buffer_action, action)

    obsv, env_state, reward, terminated, truncated, info = jax.lax.stop_gradient(
        step(
            rng_step,
            agent_state.collector_state.env_state,
            agent_action_to_env(
                env_action, env_args.env, env_args.env_params, env_args.action_units
            ),
            env_args.env,
            mode,
            env_args.env_params,
        )
    )
    if track_expert is not None:
        applied = applied_action(info, env_action, env_args.env, env_args.env_params)
        new_expert_state = track_expert(acting, raw_obs, env_action, applied)

    # The env's own reward: a reward normaliser in the env stack keeps it in
    # info, and without one the step's reward is already the env's own.
    own_reward = info.get(RAW_REWARD_KEY, reward).astype(reward.dtype)

    final_obs = get_final_obs(info, obsv).astype(obsv.dtype)
    # The same in the environment's own units, what an expert reads.
    raw_final_obs = get_raw_final_obs(info, final_obs)

    observer_states = agent_state.collector_state.observer_states
    if env_args.observers:
        # The features of the next observation and of the step's final one
        # (the transition's next).
        collector = agent_state.collector_state
        next_columns, final_columns, observer_states = step_features(
            env_args,
            mode,
            expert,
            collector.observer_states,
            env_state,
            raw_final_obs,
            new_expert_state,
            jnp.logical_or(terminated, truncated),
            env_action,
            # The env's own reward, as an evaluation and a deployed policy
            # pass it: a normalised one would change scale with the statistics.
            own_reward,
            timestep=collector.timestep,
            horizon=collector.max_timesteps,
        )
        obsv = jnp.concatenate([obsv, next_columns], axis=-1)
        final_obs = jnp.concatenate([final_obs, final_columns], axis=-1)

    obs_norm_info = agent_state.collector_state.obs_norm_info
    if env_args.store_normalized_obs:
        # The next observation counts in the statistics it is normalised
        # with, and so is the step's final one (the transition's next).
        columns = raw_obs_columns(env_args.env)
        obsv, obs_norm_info = update_obs_norm(obsv, obs_norm_info, columns)
        final_obs = normalized_obs(final_obs, obs_norm_info, columns)

    # The replay keeps the env's own reward (own_reward, read above), which a
    # replayed batch divides by the normaliser's current statistics
    # (get_batch_from_buffer).
    normalizes_rewards = agent_state.collector_state.swept_reward_normalization
    if normalizes_rewards is not None:
        reward = jnp.where(normalizes_rewards, reward, own_reward)
    # The value box: its entry pays the bonus (zeros without a box) and ends
    # the agent's episode, the bonus standing in for the bootstrap.
    reward = reward + entry_bonus[..., 0]
    if result.box_entry is not None:
        terminated = jnp.logical_or(
            terminated.astype(bool), result.box_entry[..., 0] > 0
        ).astype(terminated.dtype)
    if observation_tail is not None:
        # The next observation's tail, read from the reward the agent learns
        # from; a key of the collection's stream, drawn after the step's.
        width = observation_tail.width
        rng, tail_key = split_carry_first(rng, 1)
        tail = observation_tail.next_columns(
            agent_state,
            agent_state.collector_state.last_obs[:, -width:],
            reward,
            jnp.logical_or(terminated, truncated),
            tail_key,
        )
        obsv = jnp.concatenate([obsv, tail], axis=-1)
        final_obs = jnp.concatenate([final_obs, tail], axis=-1)
    # What the agent learns from: a time limit it does not bootstrap through
    # stored as a termination. The collection's own bookkeeping (resets,
    # episode returns) keeps the env's flags.
    bootstraps = agent_state.collector_state.swept_bootstrap_truncations
    stored_terminated, stored_truncated = switch(
        env_args.bootstrap_truncations if bootstraps is None else bootstraps,
        (terminated, truncated),
        (jnp.maximum(terminated, truncated), jnp.zeros_like(truncated)),
    )

    # Computed once for the buffer write and the on-policy Transition
    # below; zeros without an expert. The buffer keeps them only when its
    # schema has the fields (init_buffer's include_expert_fields).
    expert_action = (
        result.a_expert
        if result.a_expert is not None
        else jnp.zeros_like(buffer_action)
    )
    if next_expert_fn is not None:
        next_expert_action = jax.lax.stop_gradient(
            next_expert_fn(new_expert_state, raw_final_obs)
        )
    else:
        next_expert_action = jnp.zeros_like(buffer_action)

    # The transition's next observation: the final one (where an episode
    # ended, the one before the reset).
    next_obs_for_buffer = final_obs
    new_last_obs = obsv

    buffer_state = agent_state.collector_state.buffer_state
    if buffer_state is not None and buffer is not None:
        behaviour = None
        if result.behaviour is not None and BEHAVIOUR_FIELDS.intersection(
            buffer_state.experience
        ):
            behaviour = stored_behaviour(result.behaviour, buffer_action)
        # The fields the buffer holds: those a reader asked for
        # (init_buffer), or all a checkpoint from before kept.
        row = replay_row(
            row_schema(buffer_state),
            obs=agent_state.collector_state.last_obs,
            action=buffer_action,
            reward=(own_reward + entry_bonus[..., 0])[:, None],
            terminated=stored_terminated[:, None],
            truncated=stored_truncated[:, None],
            next_obs=bootstrap_obs(
                new_last_obs,
                final_obs,
                stored_terminated,
                stored_truncated,
                env_args.keep_terminal_obs,
            ),
            raw_obs=raw_obs,
            is_expert=is_expert_flag,
            a_expert=expert_action,
            next_a_expert=next_expert_action,
            raw_next_obs=raw_final_obs.astype(jnp.float32),
            policy_action=kept_choice,
            actor_carry=actor_carry_before if store_hidden else None,
            behaviour=behaviour,
        )
        buffer_state = buffer.add(buffer_state, row)

    observations = agent_state.collector_state.last_obs
    next_observations = next_obs_for_buffer
    if compact_observations:
        stored_dtype = stored_observation_dtype(env_args)
        observations = observations.astype(stored_dtype)
        next_observations = next_observations.astype(stored_dtype)
    transition = Transition(
        obs=observations,
        action=action,
        raw_action=raw_action,
        reward=reward[:, None],
        terminated=stored_terminated[:, None],
        truncated=stored_truncated[:, None],
        raw_obs=raw_obs,
        next_obs=next_observations,
        log_prob=log_probs,
        a_expert=expert_action,
        next_a_expert=next_expert_action,
        raw_next_obs=(
            raw_final_obs.astype(jnp.float32) if store_raw_next_obs else None
        ),
        executed_action=buffer_action if store_executed_action else None,
        q_values=result.q_values,
    )

    # The Train return sums what the env paid, in its own units (a reward
    # normaliser keeps it in info), and the value box's bonus. Without a
    # normaliser, reward already carries the bonus, added above. The raw
    # reward is cast straight to float32 here rather than read from
    # own_reward, whose cast to the reward's dtype could round it first.
    paid = (
        info[RAW_REWARD_KEY].astype(jnp.float32) + entry_bonus[..., 0]
        if RAW_REWARD_KEY in info
        else reward
    )
    new_episodic_return_state, episodic_mean_return = update_episodic_return(
        agent_state.collector_state.episodic_return_state,
        paid,
        done=jnp.logical_or(terminated, truncated),
    )

    # Per-env step counter for the JSRL curriculum, None unless the agent
    # initialised it (int32 zeros of shape (n_envs,)).
    step_in_episode = agent_state.collector_state.step_in_episode
    if step_in_episode is not None:
        episode_done = terminated.astype(jnp.bool_) | truncated.astype(jnp.bool_)
        episode_done = episode_done.reshape(step_in_episode.shape)
        next_step_in_episode = jnp.where(
            episode_done, jnp.zeros_like(step_in_episode), step_in_episode + 1
        )
    else:
        next_step_in_episode = None

    new_collector_state = agent_state.collector_state.replace(
        rng=rng,
        _env_state=env_state,
        last_obs=new_last_obs,
        timestep=agent_state.collector_state.timestep + env_args.n_envs,
        last_terminated=terminated,
        last_truncated=truncated,
        episodic_return_state=new_episodic_return_state,
        episodic_mean_return=episodic_mean_return,
        buffer_state=buffer_state,
        last_expert_frac=jnp.mean(is_expert_flag),
        last_in_box=in_value_box.astype(jnp.float32),
        obs_norm_info=obs_norm_info,
        observer_states=observer_states,
        **({"expert_state": new_expert_state} if new_expert_state is not None else {}),
        **(
            {"step_in_episode": next_step_in_episode}
            if next_step_in_episode is not None
            else {}
        ),
    )

    agent_state = agent_state.replace(collector_state=new_collector_state)
    return agent_state, transition


def preallocate_last_rollout(
    agent_state: BaseAgentState, length: int, **collect_kwargs: Any
) -> BaseAgentState:
    """agent_state with a zero last_rollout shaped like one rollout.

    An agent exposing its latest rollout (an extension reading it, or
    expose_recent_rollout) writes
    it on agent_state.last_rollout every iteration. Allocating it before
    the first one keeps the scan carry's structure fixed (None would
    become a Transition). collect_kwargs are the agent's
    collect_experience arguments; length its steps per rollout.
    """
    collect = partial(collect_experience, **collect_kwargs)
    _, rollout = jax.eval_shape(
        lambda state: jax.lax.scan(collect, state, xs=None, length=length),
        agent_state,
    )
    return agent_state.replace(last_rollout=zeros_like_abstract_pytree(rollout))


def reset_features(
    obs: jax.Array,
    env_state: Any,
    env_args: EnvironmentConfig,
    mode: str,
    expert: Any,
    progress: Any,
) -> tuple[jax.Array, Any]:
    """Reset observations obs with their features (env_args.observers),
    from fresh observer and expert states at the training progress, and
    the observers' states after them."""
    n_envs = env_args.n_envs
    stateful = expert is not None and hasattr(expert, "init_state")
    raw = get_raw_obs(env_state, env_args.env, mode, env_args.env_params)
    inputs = _observe_inputs(
        env_args.observers,
        raw.astype(jnp.float32),
        env_args.env,
        env_args.env_params,
        expert=expert,
        expert_state=expert.init_state(n_envs) if stateful else None,
        progress=progress,
    )
    fresh = init_observers(env_args.observers, n_envs)
    return observe_features(obs, inputs, env_args.observers, fresh)


def init_collector_state(
    rng: jax.Array,
    env_args: EnvironmentConfig,
    mode: str,
    buffer: Optional[fbx.flat_buffer.TrajectoryBuffer] = None,
    window_size: int = 10,
    include_expert_fields: bool = False,
    actor_carry_dim: int = 0,
    include_raw_next_obs: bool = False,
    include_raw_obs: bool = False,
    include_is_expert: bool = False,
    expert_policy: Any = None,
    include_return_to_go: bool = False,
    include_next_action: bool = False,
    include_policy_action: bool = False,
    include_seam: bool = False,
    include_behaviour: frozenset = frozenset(),
    count_episode_steps: bool = False,
    replay_rows: Optional[int] = None,
    replay_on_host: bool = False,
    replay_final_share: Optional[float] = None,
    replay_obs_decimals: Optional[int] = None,
    replay_obs_float16: bool = False,
    replay_obs_clip: Optional[float] = None,
    swept_obs_normalization: Optional[SweptNormalization] = None,
    swept_reward_normalization: Optional[jax.Array] = None,
    swept_bootstrap_truncations: Optional[jax.Array] = None,
):
    """Initialise the rollout collector: its first observations carry their
    features (env_args.observers) at progress 0; the training loop gives
    it the run's horizon (ajax.agents.loop.with_horizon). With the
    agent's expert_policy the replay keeps the expert's actions
    (a_expert, next_a_expert) and the collector holds a stateful
    expert's initial state (with_expert_state). With
    count_episode_steps it counts each env's steps in its episode
    (step_in_episode), for the extensions that read them (JSRLCurriculum);
    without, collection skips the count. replay_rows is the replay's ring
    length (init_buffer's rows_per_env), replay_on_host whether it keeps its
    rows in host memory (init_buffer's on_host), replay_final_share whether
    it stores each observation once (init_buffer's final_share),
    replay_obs_decimals, replay_obs_float16 and replay_obs_clip whether it
    stores its observations in 16 bits (init_buffer's obs_decimals,
    obs_float16 and obs_clip). A sweep member reads its own
    normalisations: swept_obs_normalization (NormalizationInfo.swept) and
    swept_reward_normalization and swept_bootstrap_truncations
    (CollectorState's)."""
    include_expert_fields = include_expert_fields or expert_policy is not None
    last_done = jnp.zeros(env_args.n_envs)

    reset_key, rng = jax.random.split(rng)
    reset_keys = env_keys(reset_key, mode, env_args.n_envs)
    last_obs, env_state = reset(reset_keys, env_args.env, mode, env_args.env_params)
    obs_shape, action_shape = get_state_action_shapes(env_args.env)
    if env_args.policy_action_dim is not None:  # gain mode's gains
        action_shape = (env_args.policy_action_dim,)

    observer_states = None
    if env_args.observers:
        last_obs, observer_states = reset_features(
            last_obs, env_state, env_args, mode, expert_policy, progress=0.0
        )
        obs_shape = (*obs_shape[:-1], obs_shape[-1] + feature_width(env_args))

    transition = Transition(
        obs=jnp.ones((env_args.n_envs, *obs_shape)),
        action=jnp.ones((env_args.n_envs, *action_shape)),
        raw_action=jnp.ones((env_args.n_envs, *action_shape)),
        next_obs=jnp.ones((env_args.n_envs, *obs_shape)),
        reward=jnp.ones((env_args.n_envs, 1)),
        terminated=jnp.ones((env_args.n_envs, 1)),
        truncated=jnp.ones((env_args.n_envs, 1)),
        log_prob=jnp.ones((env_args.n_envs, *action_shape)),
        raw_obs=jnp.ones((env_args.n_envs, *obs_shape)),
        # The expert action computed with the correct stateful expert
        # state at both s_t and s_{t+1}. The residual-RL TD target reads
        # next_a_expert.
        a_expert=jnp.zeros((env_args.n_envs, *action_shape)),
        next_a_expert=jnp.zeros((env_args.n_envs, *action_shape)),
    )
    episodic_return_state = init_rolling_mean(
        window_size=window_size,
        cumulative_reward=jnp.zeros((env_args.n_envs, 1)),
        last_return=jnp.nan * jnp.zeros((env_args.n_envs, 1)),
    )

    buffer_state = (
        init_buffer(
            buffer,
            env_args,
            include_expert_fields=include_expert_fields,
            actor_carry_dim=actor_carry_dim,
            include_raw_next_obs=include_raw_next_obs,
            include_raw_obs=include_raw_obs,
            include_is_expert=include_is_expert,
            include_return_to_go=include_return_to_go,
            include_next_action=include_next_action,
            include_policy_action=include_policy_action,
            include_seam=include_seam,
            include_behaviour=include_behaviour,
            rows_per_env=replay_rows,
            on_host=replay_on_host,
            final_share=replay_final_share,
            obs_decimals=replay_obs_decimals,
            obs_float16=replay_obs_float16,
            obs_clip=replay_obs_clip,
        )
        if buffer is not None
        else None
    )
    obs_norm_info = None
    if env_args.normalize_obs_in_agent:
        # The span the statistics cover: all but the raw features.
        span = last_obs.shape[-1] - feature_width(env_args, normalised=False)
        obs_norm_info = init_agent_obs_norm(
            span, env_args.observation_clip, swept_obs_normalization
        )
    if env_args.store_normalized_obs:
        last_obs, obs_norm_info = update_obs_norm(
            last_obs, obs_norm_info, raw_obs_columns(env_args.env)
        )

    collector_state = CollectorState(
        rng=rng,
        _env_state=env_state,
        last_obs=last_obs,
        buffer_state=buffer_state,
        timestep=0,
        last_terminated=last_done,
        last_truncated=last_done,
        rollout=transition,
        episodic_return_state=episodic_return_state,
        last_in_box=jnp.zeros((env_args.n_envs, 1), dtype=jnp.float32),
        obs_norm_info=obs_norm_info,
        observer_states=observer_states,
        step_in_episode=(
            jnp.zeros((env_args.n_envs,), dtype=jnp.int32)
            if count_episode_steps
            else None
        ),
        swept_reward_normalization=swept_reward_normalization,
        swept_bootstrap_truncations=swept_bootstrap_truncations,
    )
    return with_expert_state(collector_state, expert_policy, env_args.n_envs)


def should_use_uniform_sampling(timestep: jax.Array, learning_starts: int) -> jax.Array:
    """Whether the collector acts uniformly: before learning_starts."""
    return timestep < learning_starts


def force_reset(
    agent_state: Any,
    env_args: EnvironmentConfig,
    mode: str,
    expert_policy: Any = None,
) -> Any:
    """Reset every env on a key derived from the collection's (brax's
    num_resets_per_eval).

    The reset observations get their features (from fresh observer states)
    and are normalised with the agent's running statistics, which they do
    not count in. A reward normaliser in the env
    stack keeps its running statistics: its reset restarts them, so the
    saved ones are put back, but for the running discounted return of the
    abandoned episodes. The cut episodes are abandoned, not finished:
    the next return starts from zero, and they are flagged truncated, so a
    recurrent actor and critic restart their memory on the reset
    observation, as at any episode start, and so does a stateful tracked
    expert (the features of the reset observations read its initial state).
    """
    # A key derived from the collection's, which neither stream advances:
    # forced resets on or off, every other draw stays.
    reset_key = derive_key(agent_state.collector_state.rng, "forced_reset")
    saved = normalisation_info(agent_state.collector_state.env_state)
    if saved is not None and getattr(saved.reward, "returns", None) is not None:
        # The abandoned episodes' discounted returns end with them, as SB3's
        # VecNormalize.reset zeroes its own: the statistics stay.
        fresh = saved.reward.replace(returns=jnp.zeros_like(saved.reward.returns))
        saved = saved.replace(reward=fresh)
    reset_keys = env_keys(reset_key, mode, env_args.n_envs)
    new_obs, new_env_state = reset(reset_keys, env_args.env, mode, env_args.env_params)
    if saved is not None:
        new_env_state = with_normalisation_info(new_env_state, saved)
    collector = agent_state.collector_state
    if NON_FINITE_STEPS_KEY in getattr(new_env_state, "info", {}):
        # The run's count, not the episode's: the reset restarts it too.
        count = collector.env_state.info[NON_FINITE_STEPS_KEY]
        info = {**new_env_state.info, NON_FINITE_STEPS_KEY: count}
        new_env_state = new_env_state.replace(info=info)
    observer_states = collector.observer_states
    if env_args.observers:
        new_obs, observer_states = reset_features(
            new_obs,
            new_env_state,
            env_args,
            mode,
            expert_policy,
            collector.train_time_fraction,
        )
    if env_args.store_normalized_obs:
        new_obs = normalized_obs(
            new_obs, collector.obs_norm_info, raw_obs_columns(env_args.env)
        )
    returns = agent_state.collector_state.episodic_return_state
    returns = returns.replace(
        cumulative_reward=jnp.zeros_like(returns.cumulative_reward)
    )
    new_collector = collector.replace(
        _env_state=new_env_state,
        last_obs=new_obs,
        observer_states=observer_states,
        episodic_return_state=returns,
        last_truncated=jnp.ones_like(collector.last_truncated),
    )
    return agent_state.replace(collector_state=new_collector)


def __getattr__(name: str) -> Any:
    """collect_experience_from_expert_policy still imports from here: it
    moved to ajax.environments.expert_collection, which imports this module,
    so it is looked up when asked for (CLAUDE.md, refactoring rule 10:
    expand, then contract)."""
    if name == "collect_experience_from_expert_policy":
        from ajax.environments import expert_collection

        return expert_collection.collect_experience_from_expert_policy
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

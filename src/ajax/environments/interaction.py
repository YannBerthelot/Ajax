import inspect
import math
from typing import Any, Callable, NamedTuple, Optional, Tuple

import chex
import distrax
import flashbax as fbx
import jax
import jax.numpy as jnp
from flax.core import FrozenDict
from gymnax.environments.environment import Environment, EnvParams, EnvState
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
    TransformInputs,
    WarmupInputs,
    _observe_inputs,
    acting_state,
    choose_warmup_actions,
    feature_columns,
    feature_width,
    find_expert_action_in_choice_space,
    init_observers,
    memory_tracker_of,
    observe_features,
    read_the_residual,
    restart_observers,
    warmup_expert_flags,
)
from ajax.environments.action_stage import apply_action_extensions
from ajax.environments.obs_norm import (
    apply_obs_norm,
    init_agent_obs_norm,
    mirror_obs_norm,
    normalized_obs,
    update_obs_norm,
)
from ajax.environments.system_class import env_params_is_batched
from ajax.environments.utils import (
    agent_action_to_env,
    check_env_is_playground,
    check_if_environment_has_continuous_actions,
    env_action_to_agent,
    env_keys,
    flatten_action_column,
    get_raw_env,
    get_state_action_shapes,
    raw_obs_columns,
)
from ajax.networks.convolution import one_seed_at_a_time
from ajax.networks.distributions import Squash, latent, sample_with_raw
from ajax.networks.memory import flatten_carry, tree_where_reset
from ajax.random_keys import derive_key, split_carry_first
from ajax.schedule import Schedule, schedule_value_at
from ajax.state import (
    BaseAgentState,
    CollectorState,
    EnvironmentConfig,
    LoadedTrainState,
    RollinEpisodicMeanRewardState,
    Transition,
    zeros_like_abstract_pytree,
)
from ajax.types import BufferType, NormalizationInfo, SweptNormalization
from ajax.wrappers import (
    _FINAL_OBS_KEYS,
    NON_FINITE_STEPS_KEY,
    RAW_FINAL_OBS_KEY,
    RAW_OBS_KEY,
    RAW_REWARD_KEY,
)


@partial(jax.jit, static_argnames=["window_size"])
def init_rolling_mean(
    window_size: int, last_return: jnp.ndarray, cumulative_reward: jnp.ndarray
) -> RollinEpisodicMeanRewardState:
    return RollinEpisodicMeanRewardState(
        buffer=jnp.zeros((window_size, cumulative_reward.shape[0], 1)),
        index=jnp.zeros_like(cumulative_reward).astype("int8"),
        count=jnp.zeros_like(cumulative_reward).astype("int8"),
        sum=jnp.zeros_like(cumulative_reward),
        cumulative_reward=cumulative_reward,
        last_return=last_return,
    )


def get_final_obs(info: Any, fallback: jax.Array) -> jax.Array:
    """Return the transition's pre-reset observation.

    Auto-resetting environments overwrite the returned observation with the
    reset one whenever the episode ends, so the terminal observation has to be
    recovered from ``info`` -- truncation must bootstrap on ``V(s_T)``, not on
    ``V(s_reset)``. Falls back to ``fallback`` (the post-step observation) for
    environments that expose neither key.
    """
    for key in _FINAL_OBS_KEYS:
        if key in info:
            return info[key]
    return fallback


def normalisation_info(env_state: Any, mode: Optional[str] = None) -> Any:
    """The running statistics the env normalisers keep in env_state (None
    without one). A brax state keeps the statistics under a key of its info
    dict, a gymnax state as a field of its own; a gymnax state whose own info
    is a dict without that key still has the statistics read from its field.
    The mode argument is accepted for older callers and not read: the state's
    own layout decides where the statistics live."""
    del mode
    info = getattr(env_state, "info", None)
    if isinstance(info, dict) and "normalization_info" in info:
        return info["normalization_info"]
    return getattr(env_state, "normalization_info", None)


def with_normalisation_info(env_state: Any, stats: Any) -> Any:
    """env_state holding the normaliser statistics stats, in the place
    normalisation_info reads them from: the info dict when the dict already
    holds the key, the state's own field otherwise."""
    info = getattr(env_state, "info", None)
    if isinstance(info, dict) and "normalization_info" in info:
        return env_state.replace(info={**info, "normalization_info": stats})
    return env_state.replace(normalization_info=stats)


def reward_statistics(
    env_state: Any, swept: Optional[jax.Array] = None
) -> Optional[NormalizationInfo]:
    """The env reward normaliser's current statistics (None without one).
    swept, a sweep member's normalize_rewards (CollectorState's), joins them,
    so whatever divides by them reads it."""
    stats = normalisation_info(env_state)
    if stats is None or stats.reward is None or swept is None:
        return None if stats is None else stats.reward
    return stats.reward.replace(swept=SweptNormalization(applied=swept))


def with_reward_statistics(env_state: Any, stats: NormalizationInfo) -> Any:
    """``env_state`` with its reward normaliser's statistics ``stats``,
    where :func:`reward_statistics` reads them."""
    norm = normalisation_info(env_state).replace(reward=stats)
    return with_normalisation_info(env_state, norm)


def non_finite_env_steps(env_state: Any) -> jax.Array:
    """The steps :class:`ajax.wrappers.NonFiniteStepWrapper` ended, over all
    the envs of a brax state; 0 on a registered stack without it."""
    info = getattr(env_state, "info", {})
    return jnp.sum(info.get(NON_FINITE_STEPS_KEY, 0), dtype=jnp.float32)


def get_raw_final_obs(info: Any, fallback: jax.Array) -> jax.Array:
    """:func:`get_final_obs` in the env's own units: an observation
    normaliser normalises the final observation and keeps the raw one."""
    return info.get(RAW_FINAL_OBS_KEY, get_final_obs(info, fallback))


def bootstrap_obs(
    next_obs: jax.Array,
    final_obs: jax.Array,
    terminated: jax.Array,
    truncated: jax.Array,
    keep_terminal: bool = False,
) -> jax.Array:
    """The observation a replayed transition's target bootstraps on.

    ``next_obs`` is the one the agent sees next, the reset observation after
    an end. A time limit is not part of the task: where it alone ended the
    episode, the episode was cut, not finished, so the target bootstraps on
    the final pre-reset observation ``final_obs`` (SB3's
    ``handle_timeout_termination``, CleanRL's ``real_next_obs``). After a
    termination the reset observation stays: a discounted target masks it,
    and ASAC's differential target, which never cuts, continues into the
    next episode from it. ``keep_terminal`` keeps the final observation
    after a termination too (``EnvironmentConfig.keep_terminal_obs``), for
    a target that encodes the state each step reached, as TD-JEPA's latent
    target does. Flags are shaped ``(n,)`` or ``(n, 1)``.
    """
    ended = (truncated > 0) | (terminated > 0)
    kept = ended if keep_terminal else (truncated > 0) & ~(terminated > 0)
    kept = kept.reshape(kept.shape[0], *(1,) * (next_obs.ndim - 1))
    return jnp.where(kept, final_obs, next_obs)


@partial(jax.jit, static_argnames=["mode", "env"])
def reset(
    rng: jax.Array,
    env: Environment,
    mode: str,
    env_params: Optional[EnvParams] = None,
) -> tuple[jax.Array, EnvState]:
    """Reset the environment and return the initial observation and state.

    Args:
        mode: Environment mode ("gymnax" or "brax").
        env_params: Parameters for Gymnax environments.
    """
    if mode == "gymnax":
        # Batched params (one system per env, see ajax.environments.system_class)
        # vmap alongside the keys; unbatched params broadcast.
        params_axis = 0 if env_params_is_batched(env_params) else None
        obsv, env_state = jax.vmap(env.reset, in_axes=(0, params_axis))(rng, env_params)
    else:
        env_state = env.reset(rng)
        obsv = env_state.obs
    # Observations feed neural networks and a float32-schema replay buffer.
    # Some envs (e.g. the discrete probing envs) emit integer observations;
    # coerce to float32 here so every downstream consumer is consistent.
    # No-op for the float-obs envs (gymnax classic control, brax).
    obsv = obsv.astype(jnp.float32)
    return obsv, env_state


def step(
    rng: jax.Array,
    state: jax.Array,
    action: jax.Array,
    env: Environment,
    mode: str,
    env_params: Optional[EnvParams] = None,
) -> Tuple[jax.Array, EnvState, jax.Array, jax.Array, jax.Array, Any]:
    """Perform a step in the environment.

    Args:
        mode: Environment mode ("gymnax" or "brax").
        env_params: Parameters for Gymnax environments.

    Returns:
        The observation, new state, reward, terminated and truncated flags,
        and info.
    """
    if env_params is None and mode == "gymnax":
        env_params = env.default_params

    if mode == "gymnax":
        # Ajax carries actions as float32 end-to-end (the replay buffer uses a
        # float32 schema). Discrete gymnax envs index with the action --
        # e.g. MinAtar's `action_set[action]` -- and JAX rejects a float
        # indexer, so restore the integer dtype at the env boundary. Envs
        # whose dynamics only compare the action (classic control) accepted
        # the float silently, which is why this stayed hidden.
        if not check_if_environment_has_continuous_actions(env, env_params):
            action = action.astype(jnp.int32)

        def step_wrapper(
            rng: jax.Array,
            state: EnvState,
            action: jax.Array,
            env_params: EnvParams,
        ) -> Tuple[jax.Array, EnvState, jax.Array, jax.Array, jax.Array, Any]:
            return env.step(key=rng, state=state, action=action, params=env_params)

        params_axis = 0 if env_params_is_batched(env_params) else None
        if rng.ndim > 1:
            out = jax.vmap(
                step_wrapper,
                in_axes=(0, 0, 0, params_axis),
            )(rng, state, action, env_params)
        else:
            out = step_wrapper(rng, state, action, env_params)
        # Gymnax >= 1.0 reports terminated and truncated apart; an env still
        # folding the time limit into one ``done`` needs
        # :class:`ajax.wrappers.TerminatedTruncatedWrapper`.
        obsv, env_state, reward, terminated, truncated, info = out
        # float32, the replay buffer's schema; jnp.float_ asks for float64,
        # which JAX lacks by default and warns about on every first step.
        terminated = jnp.asarray(terminated, jnp.float32)
        truncated = jnp.asarray(truncated, jnp.float32)
        if "normalization_info" in env_state.__dict__:
            obs_norm_info = jax.tree.map(
                lambda x: jnp.broadcast_to(x.mean(axis=0, keepdims=True), x.shape),
                env_state.normalization_info.obs,
            )
            reward_norm_info = env_state.normalization_info.reward
            if reward_norm_info is not None:
                # One normaliser per env: the statistics are pooled, each
                # env's discounted-return accumulator stays its own.
                reward_norm_info = jax.tree.map(
                    lambda x: jnp.broadcast_to(x.mean(axis=0, keepdims=True), x.shape),
                    reward_norm_info.replace(returns=None),
                ).replace(returns=reward_norm_info.returns)
            env_state = env_state.replace(
                normalization_info=env_state.normalization_info.replace(
                    obs=obs_norm_info, reward=reward_norm_info
                )
            )
    elif mode == "brax":
        env_state = env.step(state=state, action=action)
        obsv, reward, done, info = (
            env_state.obs,
            env_state.reward,
            env_state.done,
            env_state.info,
        )
        truncated = env_state.info["truncation"]
        terminated = done * (1 - truncated)

    else:
        raise ValueError(f"Unrecognized mode for step {mode}")

    # See reset(): keep observations float32 regardless of the env's
    # native obs dtype so networks and the replay buffer stay consistent.
    # The reward is coerced too -- some envs emit integer rewards, which
    # otherwise mismatch the float32 buffer schema and eval scan carry.
    obsv = obsv.astype(jnp.float32)
    reward = reward.astype(jnp.float32)
    return obsv, env_state, reward, terminated, truncated, info


def get_pi(
    actor_state: LoadedTrainState,
    actor_params: FrozenDict,
    obs: jax.Array,
    done: Optional[jax.Array] = None,
    recurrent: bool = False,
    acting: bool = False,
) -> Tuple[distrax.Distribution, LoadedTrainState]:
    """Get the policy distribution for the given observation and actor state.

    Args:
        done: Done flags for recurrent mode.
        acting: the policy acts (nothing differentiates it), so seeds
            batched together run a network with a large convolution one at
            a time (ajax.networks.convolution.one_seed_at_a_time).

    Returns:
        The policy distribution and the updated actor state.
    """
    # Agent-side obs normalisation, applied here rather than by each caller
    # of get_pi. Stats are synced into actor_state.obs_norm_info after every
    # online collection step. None disables normalisation.
    obs = apply_obs_norm(obs, getattr(actor_state, "obs_norm_info", None))
    obs = maybe_add_axis(obs, recurrent)

    def run(network: Callable, *args: Any) -> Any:
        return one_seed_at_a_time(network, *args) if acting else network(*args)

    if recurrent:
        assert done is not None
        done = maybe_add_axis(done, recurrent)
        pi, new_actor_hidden_state = run(
            lambda params, obs, hidden, done: actor_state.apply(
                params, obs, hidden_state=hidden, done=done
            ),
            actor_params,
            obs,
            actor_state.hidden_state,
            done,
        )
    else:
        pi = run(actor_state.apply, actor_params, obs)
        new_actor_hidden_state = None
    return pi, actor_state.replace(hidden_state=new_actor_hidden_state)


def get_pi_sequence(
    actor_state: LoadedTrainState,
    actor_params: FrozenDict,
    obs: jax.Array,
    resets: jax.Array,
    initial_hidden: Any,
) -> Tuple[distrax.Distribution, Any]:
    """Run a recurrent actor over a time-major sequence (training/BPTT path).

    Unlike :func:`get_pi` (single-step path, which reads/advances the live
    carry on ``actor_state``), this takes an explicit initial carry — e.g.
    the rollout-start carry for on-policy updates, or a burned-in carry for
    replayed sequences — and does NOT mutate the actor state.

    Args:
        obs: (T, B, obs_dim) observations.
        resets: (T, B) episode-start flags aligned with ``obs``.
        initial_hidden: carry valid for obs[0].

    Returns:
        (pi, final_hidden): distribution over (T, B, ...) and the carry
        after consuming the sequence.
    """
    obs = apply_obs_norm(obs, getattr(actor_state, "obs_norm_info", None))
    return actor_state.apply(
        actor_params, obs, hidden_state=initial_hidden, done=resets
    )


def maybe_add_axis(arr: jax.Array, recurrent: bool) -> jax.Array:
    """Add an axis to the array if in recurrent mode."""
    return arr[jnp.newaxis, :] if recurrent else arr


def sample_policy(
    rng,
    agent_state: BaseAgentState,
    obs: jnp.ndarray,
    done: Optional[jax.Array] = None,
    recurrent: bool = False,
):
    """The policy at the current observation and a sample of it:
    ``(pi, action, log_probs, raw_action, agent_state)``, those of
    :func:`get_action_and_new_agent_state` after the distribution sampled
    (over a single-step sequence, (1, B, ...), when recurrent)."""
    if recurrent:
        chex.assert_tree_no_nones(done)

    pi, new_actor_state = get_pi(
        actor_state=agent_state.actor_state,
        actor_params=agent_state.actor_state.params,
        obs=obs,
        done=done,
        recurrent=recurrent,
        acting=True,
    )
    # raw_action, the pre-tanh sample, lets PPO/APO recompute the log-prob
    # without arctanh.
    action, log_probs, raw_action = sample_with_raw(pi, rng)
    if recurrent:
        # get_pi ran the actor on a single-step sequence (1, B, ...);
        # drop the time axis so callers (env step, buffer writes) see the
        # same (B, ...) shapes as in the feedforward path.
        action = action.squeeze(0)
        log_probs = log_probs.squeeze(0)
        raw_action = raw_action.squeeze(0)

    return (
        pi,
        action,
        log_probs,
        raw_action,
        agent_state.replace(actor_state=new_actor_state),
    )


@partial(jax.jit, static_argnames=["recurrent"])
def get_action_and_new_agent_state(
    rng,
    agent_state: BaseAgentState,
    obs: jnp.ndarray,
    done: Optional[jax.Array] = None,
    recurrent: bool = False,
):
    """Get the action and updated agent state based on the current observation.

    Args:
        done: Done flags for recurrent mode.

    Returns:
        ``(action, log_probs, raw_action, agent_state)``.
    """
    return sample_policy(rng, agent_state, obs, done, recurrent)[1:]


def update_episodic_return(
    episodic_return_state: RollinEpisodicMeanRewardState,
    reward: jnp.ndarray,
    done: jnp.ndarray,
) -> tuple[RollinEpisodicMeanRewardState, jnp.ndarray]:
    """Advance the per-env rolling mean of episode returns by one step.

    ``reward`` (``[n_envs]``, raw) is added to every env's running return;
    an env whose episode is ``done`` pushes that return into its rolling
    window and restarts at 0. Returns the new state and the mean over envs
    of each env's rolling mean (NaN until every env finished an episode),
    the house ``Train/episodic mean reward``.
    """
    state = episodic_return_state
    done = done.reshape(done.shape[0], 1)
    new_cumulative_reward = state.cumulative_reward + reward.reshape(reward.shape[0], 1)
    # NaN until the env's first episode ends.
    last_return = jnp.where(done, new_cumulative_reward, state.last_return)
    # A done env writes its return over its window's oldest one; the others
    # leave their window, sum, count and index as they are.
    rows, cols = state.index.flatten(), jnp.arange(done.shape[0])
    oldest = state.buffer[rows, cols]
    window = state.buffer.shape[0]
    total = jnp.where(done, state.sum - oldest + last_return, state.sum)
    count = jnp.where(done, jnp.minimum(state.count + 1, window), state.count)
    new_state = state.replace(
        buffer=state.buffer.at[rows, cols].set(jnp.where(done, last_return, oldest)),
        index=jnp.where(done, (state.index + 1) % window, state.index),
        count=count,
        sum=total,
        cumulative_reward=new_cumulative_reward * (1 - done),
        last_return=last_return,
    )
    return new_state, jnp.mean(total / count)


def get_action_and_log_probs(
    action_key: chex.PRNGKey,
    agent_state: BaseAgentState,
    recurrent: bool,
    acting: ActingState,
) -> Tuple[Any, jax.Array, jax.Array, jax.Array, BaseAgentState]:
    """Sample an action from the policy at ``acting``'s observation, from
    its carry.

    Returns (pi, action, log_probs, raw_action, agent_state): pi the
    distribution sampled (:func:`sample_policy`), raw_action the pre-tanh
    sample (PPO/APO recompute log_prob without arctanh).
    The updated agent state must be kept by callers: recurrent actors
    advance their hidden state on every forward pass, and dropping it
    would freeze the policy's memory at zero for the whole collection
    phase.
    """
    actor = agent_state.actor_state.replace(hidden_state=acting.carry)
    return sample_policy(
        action_key,
        agent_state.replace(actor_state=actor),
        acting.obs,
        acting.done,
        recurrent=recurrent,
    )


def maybe_vmap(f, vmap_on, **kwargs):
    if vmap_on:
        return jax.vmap(f, **kwargs)
    return f


def holds_many_envs(env_state: EnvState, mode: str) -> bool:
    """Whether env_state is a batch of env states, read off a field scalar
    per env (gymnax's time, brax's reward): other leaves may hold vectors in
    a single state, as a per-episode key does. A state without that field
    falls back on its leaves' largest rank."""
    field = getattr(env_state, "time" if mode == "gymnax" else "reward", None)
    if field is not None:
        return jnp.ndim(field) > 0
    return max(jnp.ndim(leaf) for leaf in jax.tree.leaves(env_state)) > 0


def get_raw_obs(
    env_state: EnvState,
    env: Environment,
    mode: str,
    env_params: Optional[EnvParams] = None,
) -> jax.Array:
    """The environment's own observation, what an expert reads, under
    env_params (one system per env where they are batched): the run's, or
    the expert reads other sensors than the agent. None: the env's default
    params."""
    vmap_on = holds_many_envs(env_state, mode)
    if mode == "gymnax":
        # gymnax 1.0's signature is `get_obs(state, params, key=None)`, and some
        # envs (e.g. MemoryChain) make `params` required rather than optional.
        if env_params is None:
            env_params = getattr(env, "default_params", None)
        axes = (0, 0 if env_params_is_batched(env_params) else None)
        return maybe_vmap(env.get_obs, vmap_on, in_axes=axes)(env_state, env_params)
    # An observation normaliser overwrites a brax state's obs and keeps the
    # raw one in its info.
    if RAW_OBS_KEY in getattr(env_state, "info", {}):
        return env_state.info[RAW_OBS_KEY]
    if check_env_is_playground(env):
        # env_state.obs is already the post-wrapper observation (e.g. with
        # safety-wrapper augmentations). Recomputing it via the raw env's
        # `_get_obs(env_state.data)` would strip those augmentations and
        # mismatch the buffer schema (which was sized from the wrapped
        # `env.observation_size`). Trust the env's own bookkeeping.
        return env_state.obs
    # Brax: prefer env._get_obs for pre-normalization obs. Some minimal envs
    # (brax `fast`) don't expose `_get_obs`; fall back to env_state.obs.
    raw_env = get_raw_env(env)
    if not hasattr(raw_env, "_get_obs"):
        return env_state.obs
    # Some brax envs (e.g. humanoid) have `_get_obs(pipeline_state, action)`
    # and cannot be recomputed without the action; env_state.obs already
    # holds the correct pre-normalization observation -> trust it.
    try:
        n_obs_params = len(inspect.signature(raw_env._get_obs).parameters)
    except (TypeError, ValueError):
        n_obs_params = 1
    if n_obs_params > 1:
        return env_state.obs
    return maybe_vmap(env._get_obs, vmap_on)(env_state.pipeline_state)


class ActionPipelineResult(NamedTuple):
    """What an ``action_pipeline`` hands :func:`collect_experience`.

    The first two fields are required. The others default to ``None``, and
    ``collect_experience`` then falls back: zero log-probs, no expert acting,
    no value box, the env action stored, no expert state or action
    threaded, and the actor's carry as the pipeline found it.
    """

    # Executed in the environment once agent_action_to_env maps it onto the
    # env's bounds: in agent units, [-1, 1], as every action below.
    env_action: jax.Array
    policy_action: jax.Array  # the actor's action, stored in the transition
    log_probs: Optional[jax.Array] = None
    is_expert_flag: Optional[jax.Array] = None  # 1 where an expert acted
    in_value_box: Optional[jax.Array] = None  # value-box membership
    entry_bonus: Optional[jax.Array] = None  # value-box entry bonus
    # A stateful expert's state after this step (PID integrator, CPG phase).
    new_expert_state: Optional[Any] = None
    # Written to the replay buffer instead of env_action: a gain policy's
    # raw output, a discrete action's (n_envs, 1) column.
    buffer_action: Optional[jax.Array] = None
    # The expert's action this step, computed with its true internal state,
    # so the residual-RL losses need not recompute it from a zero state.
    a_expert: Optional[jax.Array] = None
    # A recurrent actor's advanced carry: a pipeline that runs the policy
    # hands it back, or the actor's memory would stay frozen.
    new_actor_hidden: Optional[Any] = None
    # A stateful expert's state at an episode start (its init_state): the
    # state the next row's observation carries where this step ended one.
    initial_expert_state: Optional[Any] = None
    # The pre-tanh sample PPO/APO recompute a log-prob from. Without it the
    # transition stores the action itself (pipelines act post-tanh, and no
    # agent with a pipeline of its own recomputes log-probs).
    raw_action: Optional[jax.Array] = None
    # 1 where the step entered the value box, which ends the agent's
    # episode whatever the sign of the entry bonus. None: no box.
    box_entry: Optional[jax.Array] = None
    # The policy action at which the step executes the agent's expert's
    # action (a residual's 0), from a pipeline storing its choice apart from
    # the executed action: the replay keeps it where the action stage hands
    # the expert the step. None: the pipeline stores no such choice.
    policy_action_for_expert: Optional[jax.Array] = None
    # The policy action the replay keeps (its policy_action column), where
    # the action stage handed the expert the step; None: policy_action, the
    # choice, which StorePolicyAction and the transition keep.
    stored_policy_action: Optional[jax.Array] = None
    # Q(s, .) at the step's observation, from the acting pass of a greedy
    # Q-network policy (explore_pipeline's keep_q_values): the bootstrap of
    # the step before, which PQN reads instead of a pass on its rollout's
    # next observations. None: no such values kept.
    q_values: Optional[jax.Array] = None
    # The actor's draw and the warm-up's, of which a replay may record the
    # one a row stores (BEHAVIOUR_FIELDS). None: the pipeline keeps none.
    behaviour: Optional["BehaviourDraws"] = None


def policy_pipeline(
    agent_state: BaseAgentState,
    acting: ActingState,
    raw_obs: jax.Array,
    rng: jax.Array,
    uniform: jax.Array,
    mix_key: jax.Array,
    action_key: jax.Array,
    *,
    recurrent: bool,
    n_envs: int,
    transform: Any = None,
    after_choice: bool = False,
    warmups: tuple = (),
) -> ActionPipelineResult:
    """The default action pipeline: the policy's action or, while ``uniform``
    (the warm-up), a uniform one in [-1, 1]. With ``after_choice`` the run's
    residual ``transform`` (its ``transform_action``) acts on the chosen
    action, so the warm-up draws residuals around the expert, and the policy
    action stored is the one chosen. The run's warm-up chooser (warmups:
    ExpertWarmup) may take a warm-up step instead of the uniform action, the
    expert's action entering in the space the warm-up draws, and the replay
    flags the steps the expert took. rng, the collection's carry, is the
    action stage's (apply_action_extensions). The result keeps the actor's
    draw and the warm-up's (behaviour_draws)."""
    del rng
    pi, action, log_probs, raw_action, agent_state = get_action_and_log_probs(
        action_key=action_key,
        agent_state=agent_state,
        recurrent=recurrent,
        acting=acting,
    )
    uniform_action = jax.random.uniform(
        mix_key, minval=-1.0, maxval=1.0, shape=action.shape
    )
    # A discrete policy's action is stepped and stored as a float, the
    # uniform draw's dtype.
    action = action.astype(uniform_action.dtype)
    # Before a warm-up chooser or a residual's choice replaces either draw.
    draws = None
    if not recurrent:
        draws = behaviour_draws(pi, action, log_probs, uniform_action, uniform)
    # Traced only with a warm-up chooser: a run without one is unchanged.
    if warmups:
        expert_action = find_expert_action_in_choice_space(
            transform, after_choice, acting.expert_action, action
        )
        uniform_action, expert_took = choose_warmup_actions(
            warmups, uniform_action, WarmupInputs(expert_action, mix_key)
        )
    no_box = jnp.zeros((n_envs, 1), dtype=jnp.float32)
    # An elementwise choice, as explore_pipeline's.
    if after_choice:
        action = jnp.where(uniform, uniform_action, action)
        env_action = executed_action(transform, action, acting, raw_obs)
    else:
        executed = executed_action(transform, action, acting, raw_obs)
        env_action = jnp.where(uniform, uniform_action, executed)
    if warmups:
        # The warm-up flags the steps the expert took; no later step is.
        took_this_step = jnp.logical_and(uniform, expert_took)
        is_expert_flag = warmup_expert_flags(took_this_step, action)
    else:
        is_expert_flag = jnp.zeros_like(action[..., :1], dtype=jnp.float32)
    # The stored choice is apart from the executed action: where the action
    # stage hands the expert the step, the replay keeps the choice that
    # executes the expert's action.
    policy_action_for_expert = None
    if after_choice:
        policy_action_for_expert = find_expert_action_in_choice_space(
            transform, after_choice, acting.expert_action, action
        )
    return ActionPipelineResult(
        env_action=env_action,
        policy_action=action,
        log_probs=log_probs,
        is_expert_flag=is_expert_flag,
        in_value_box=no_box,
        entry_bonus=no_box,
        new_actor_hidden=agent_state.actor_state.hidden_state,
        raw_action=raw_action,
        policy_action_for_expert=policy_action_for_expert,
        behaviour=draws,
    )


class BehaviourDraws(NamedTuple):
    """The draws a step's stored action may be, per env: the actor's, with
    its tanh-squashed Gaussian's loc and log-scale and its log-prob summed
    over the action's dimensions ([n_envs, 1]), and the warm-up's uniform
    one where ``uniform`` (a step of the warm-up)."""

    action: jax.Array
    loc: jax.Array
    log_scale: jax.Array
    log_prob: jax.Array
    uniform_action: jax.Array
    uniform: jax.Array


def behaviour_draws(
    pi: Any,
    action: jax.Array,
    log_probs: jax.Array,
    uniform_action: jax.Array,
    uniform: jax.Array,
) -> Optional[BehaviourDraws]:
    """The step's draws, the actor ``pi``'s ``action`` (``log_probs`` per
    dimension) and the warm-up's ``uniform_action``; None unless ``pi`` is a
    tanh-squashed diagonal Gaussian, whose replay keeps none."""
    gaussian = latent(pi)
    if not (isinstance(pi, Squash) and isinstance(gaussian, distrax.Normal)):
        return None
    return BehaviourDraws(
        action=action,
        loc=gaussian.loc,
        log_scale=jnp.log(gaussian.scale),
        log_prob=jnp.sum(log_probs, axis=-1, keepdims=True),
        uniform_action=uniform_action,
        uniform=uniform,
    )


def stored_behaviour(draws: BehaviourDraws, stored: jax.Array) -> dict:
    """The BEHAVIOUR_FIELDS of the rows storing ``stored``: the actor's
    values where a row stores its draw, the uniform density where it stores
    the warm-up's, NaN elsewhere. A row stores a draw where its action is
    the draw's to the bit: two continuous draws, or an expert's action and
    a draw, are never equal."""

    def stores(draw: jax.Array) -> jax.Array:
        return jnp.all(stored == draw, axis=-1, keepdims=True)

    by_actor = stores(draws.action)
    by_uniform = jnp.logical_and(draws.uniform, stores(draws.uniform_action))
    # The uniform density on [-1, 1]^d, rounded once to float32.
    uniform_log_prob = -stored.shape[-1] * math.log(2.0)
    log_prob = jnp.where(by_uniform, uniform_log_prob, jnp.nan)
    fields = {
        "behaviour_loc": jnp.where(by_actor, draws.loc, jnp.nan),
        "behaviour_log_scale": jnp.where(by_actor, draws.log_scale, jnp.nan),
        "behaviour_log_prob": jnp.where(by_actor, draws.log_prob, log_prob),
    }
    return {name: value.astype(jnp.float32) for name, value in fields.items()}


#: ``explore(pi, key, step) -> action``: a behaviour policy. From the
#: policy ``pi`` at the last observations (a distribution; DQN's greedy
#: Q-policy), a key of its own and the timestep, the actions to take: in
#: [-1, 1], or a discrete action's index (:func:`explore_pipeline`).
Explore = Callable[[Any, jax.Array, jax.Array], jax.Array]


def acts_on_the_choice(transform: Any) -> bool:
    """Whether transform is a residual one, whose base the warm-up keeps: it
    acts on the chosen action, a uniform one included."""
    return transform is not None and (
        "transform_action" in transform.implemented_phases()
    )


def executed_action(
    transform: Any, action: jax.Array, acting: ActingState, raw_obs: jax.Array
) -> jax.Array:
    """The policy's ``action`` through a residual ``transform`` (its
    ``transform_action``), from the expert's action on ``acting``; the
    action itself otherwise (gain mode's actuation comes after the choice)."""
    if transform is None or "transform_action" not in transform.implemented_phases():
        return action
    inputs = TransformInputs(raw_obs=raw_obs, expert_action=acting.expert_action)
    return transform.transform_action(action, inputs)


def explore_pipeline(
    explore: Explore,
    recurrent: bool,
    n_actions: Optional[int] = None,
    warmup: bool = True,
    transform: Any = None,
    warmups: tuple = (),
    keep_q_values: bool = False,
) -> Callable:
    """The action pipeline of the behaviour policy ``explore`` (``n_actions``:
    a discrete action space's size), or uniform actions, on ``mix_key``,
    during the warm-up; an agent that never warms up (``warmup=False``, an
    on-policy one) draws none. The run's residual ``transform`` acts on
    either, so the warm-up draws residuals around the expert, and the policy
    action stored is the one chosen. The run's warm-up chooser (warmups:
    ExpertWarmup) may take a warm-up step instead of the uniform action,
    the expert's action entering in the space the warm-up draws, and the
    replay flags the steps the expert took.

    A recurrent actor advances its carry, its one-step time axis dropped
    from the action. A discrete action is stored as an ``(n_envs, 1)``
    column. No log-probs or value box. ``keep_q_values``: a greedy
    Q-network policy's Q-values are kept (``ActionPipelineResult.q_values``).
    """

    def pipeline(agent_state, acting, raw_obs, rng, uniform, mix_key, action_key):
        del rng  # the collection's carry, the action stage's
        actor = agent_state.actor_state.replace(hidden_state=acting.carry)
        pi, actor = get_pi(
            actor, actor.params, acting.obs, acting.done, recurrent, acting=True
        )
        action = explore(pi, action_key, acting.timestep)
        action = action.squeeze(0) if recurrent else action
        env_action = executed_action(transform, action, acting, raw_obs)
        discrete = n_actions is not None
        is_expert_flag = None
        after_choice = acts_on_the_choice(transform)
        if warmup:
            if n_actions is None:
                uniform_action = jax.random.uniform(
                    mix_key, minval=-1.0, maxval=1.0, shape=action.shape
                )
            else:
                uniform_action = jax.random.randint(
                    mix_key, action.shape, minval=0, maxval=n_actions
                ).astype(action.dtype)
            # Traced only with a warm-up chooser: a run without one is
            # unchanged.
            if warmups:
                expert_action = find_expert_action_in_choice_space(
                    transform, after_choice, acting.expert_action, action
                )
                # A discrete expert's (n_envs, 1) index column would broadcast
                # against the policy's (n_envs,) indices in the choice.
                if discrete:
                    expert_action = flatten_action_column(expert_action, False)
                    expert_action = expert_action.astype(action.dtype)
                uniform_action, expert_took = choose_warmup_actions(
                    warmups, uniform_action, WarmupInputs(expert_action, mix_key)
                )
                # The warm-up flags the steps the expert took; no later step is.
                took_this_step = jnp.logical_and(uniform, expert_took)
                stored_policy_action = action[:, None] if discrete else action
                is_expert_flag = warmup_expert_flags(
                    took_this_step, stored_policy_action
                )
            # An elementwise choice, not a cond: the same values, but on a GPU
            # a cond in the step is a conditional node of its CUDA graph, far
            # slower than the select XLA fuses with the draws
            # (PERFORMANCE_REPORT.md, DQN's warm-up choice).
            if after_choice:
                action = jnp.where(uniform, uniform_action, action)
                env_action = executed_action(transform, action, acting, raw_obs)
            else:
                env_action = jnp.where(uniform, uniform_action, env_action)
        policy_action_for_expert = None
        if after_choice:
            policy_action_for_expert = find_expert_action_in_choice_space(
                transform, after_choice, acting.expert_action, action
            )
        q_values = None
        if keep_q_values:
            q_values = pi.q_values.squeeze(0) if recurrent else pi.q_values
        return ActionPipelineResult(
            env_action=env_action,
            policy_action=action[:, None] if discrete else action,
            is_expert_flag=is_expert_flag,
            buffer_action=env_action[:, None] if discrete else None,
            new_actor_hidden=actor.hidden_state if recurrent else None,
            policy_action_for_expert=policy_action_for_expert,
            q_values=q_values,
        )

    return pipeline


def epsilon_greedy(epsilon: Schedule, n_actions: int) -> Explore:
    """DQN's behaviour policy: with probability ``epsilon`` (a schedule of
    the timestep) a uniform action, else the greedy one."""

    def explore(pi: Any, key: jax.Array, step: jax.Array) -> jax.Array:
        greedy_action = pi.mode()  # argmax_a Q(s, a)
        explore_key, random_key = jax.random.split(key)
        random_action = jax.random.randint(
            random_key, shape=greedy_action.shape, minval=0, maxval=n_actions
        ).astype(jnp.int32)
        explore = jax.random.uniform(explore_key, shape=greedy_action.shape)
        return jnp.where(
            explore < schedule_value_at(epsilon, step), random_action, greedy_action
        )

    return explore


def with_expert_state(collector_state: Any, expert_policy: Any, n_envs: int) -> Any:
    """``collector_state`` holding a stateful expert's initial state (a PID's
    integrator), so the scan carry keeps one shape; unchanged for no expert
    or a stateless one. Collection resets it per env at episode starts."""
    if expert_policy is None or not hasattr(expert_policy, "init_state"):
        return collector_state
    return collector_state.replace(expert_state=expert_policy.init_state(n_envs))


def expert_state_at_step(expert_policy: Any, acting: ActingState, n_envs: int) -> Any:
    """A stateful expert's state for this step: the tracked one, reset to
    its initial state where the previous step ended an episode (the
    auto-reset has already advanced the observation)."""
    initial = expert_policy.init_state(n_envs)
    current = acting.expert_state if acting.expert_state is not None else initial
    return tree_where_reset(acting.done.astype(jnp.bool_), initial, current)


def expert_step(
    expert_policy: Any,
    acting: ActingState,
    raw_obs: jax.Array,
    n_envs: int,
    stop_gradient: bool = True,
) -> Tuple[jax.Array, Any]:
    """The expert's action at ``raw_obs`` and its state after the call: a
    stateful expert (with ``init_state``) is called from its state for this
    step (:func:`expert_state_at_step`), a stateless one on the observation
    alone (its state ``None``). Both held constant, unless a differentiable
    rollout runs through them (``stop_gradient`` False: APG's)."""
    hold = jax.lax.stop_gradient if stop_gradient else (lambda x: x)
    if hasattr(expert_policy, "init_state"):
        state = expert_state_at_step(expert_policy, acting, n_envs)
        action, new_state = expert_policy(state, raw_obs)
        return hold(action), hold(new_state)
    return hold(expert_policy(raw_obs)), None


def act_through_expert(
    transform: Any,
    expert_policy: Any,
    acting: ActingState,
    raw_obs: jax.Array,
    action: jax.Array,
    n_envs: int,
    stop_gradient: bool = True,
) -> Tuple[jax.Array, jax.Array, Any]:
    """``(env_action, a_expert, expert_state)`` for a policy acting without
    a warm-up (UDRL, APG): its ``action`` through the run's ``transform``
    (residual RL's ``transform_action``, gain mode's ``actuate``), the
    tracked expert called once from its state at this step (its state after
    the actuation under gain mode). APG differentiates through the expert
    (``stop_gradient`` False): it is part of the loop its return's gradient
    runs through."""
    a_expert, new_state = expert_step(
        expert_policy, acting, raw_obs, n_envs, stop_gradient
    )
    if transform is None:
        return action, a_expert, new_state
    if "transform_action" in transform.implemented_phases():
        inputs = TransformInputs(raw_obs=raw_obs, expert_action=a_expert)
        return transform.transform_action(action, inputs), a_expert, new_state
    state = None
    if hasattr(expert_policy, "init_state"):
        state = expert_state_at_step(expert_policy, acting, n_envs)
    inputs = TransformInputs(expert_policy, state, raw_obs, a_expert)
    env_action, new_state = transform.actuate(action, inputs)
    return env_action, a_expert, new_state


def make_next_expert_fn(expert_policy: Any) -> Optional[Callable]:
    """``next_expert_fn(post_step_state, raw_next_obs)``: the expert's action
    at ``s_{t+1}`` from its state after the call at ``s_t``, the action it
    would take next (stored as ``next_a_expert``); None without an expert,
    when collection stores zeros."""
    if expert_policy is None:
        return None
    expert_is_stateful = hasattr(expert_policy, "init_state")

    def next_expert_fn(post_step_expert_state, raw_next_obs):
        if expert_is_stateful and post_step_expert_state is not None:
            a_next, _ = expert_policy(post_step_expert_state, raw_next_obs)
            return a_next
        return expert_policy(raw_next_obs)

    return next_expert_fn


#: Where an env reports what its actuator did with the action it was sent.
APPLIED_ACTION_KEY = "applied_action"


def applied_action(
    info: Any, command: jax.Array, env: Any, env_params: Optional[EnvParams]
) -> jax.Array:
    """What the actuator made of command, in agent units: the env's report
    (info["applied_action"]), else the command."""
    if APPLIED_ACTION_KEY not in info:
        return command
    return env_action_to_agent(info[APPLIED_ACTION_KEY], env, env_params)


def with_action_noise_keys(
    action_pipeline: Optional[Callable], extensions: Any, recurrent: bool, n_envs: int
) -> Optional[Callable]:
    """action_pipeline (the policy's, when None) sampling its policy with
    the key its stack's ``action_noise_key`` phases make of the collector's
    (GSDE: one per exploration period); action_pipeline itself when no
    extension has the phase, decided before tracing."""
    if not any("action_noise_key" in e.implemented_phases() for e in extensions):
        return action_pipeline
    inner = action_pipeline or partial(
        policy_pipeline, recurrent=recurrent, n_envs=n_envs
    )

    def keyed(agent_state, acting, raw_obs, rng, uniform, mix_key, action_key):
        action_key = extensions.apply_action_noise_key(
            agent_state, action_key, acting.timestep
        )
        return inner(agent_state, acting, raw_obs, rng, uniform, mix_key, action_key)

    return keyed


def expert_collect_kwargs(
    expert_policy: Any,
    action_pipeline: Optional[Callable],
    recurrent: bool,
    n_envs: int,
    transform: Any = None,
    warmups: tuple = (),
    extensions: Any = (),
    total_timesteps: int = 1,
) -> dict:
    """collect_experience's action_pipeline and next_expert_fn for an agent
    storing its expert's actions (a_expert at s, next_a_expert at s'), the
    expert called once per step from its state tracked along each
    trajectory (expert_step), before the action is chosen: action_pipeline
    (None: the policy's) reads its action on the acting state
    (expert_action), with the same draws, and the stored action and the
    expert's next state are the call's where the pipeline returns none of
    its own. The run's action extensions act on the pipeline's result (the
    action stage, apply_action_extensions, over total_timesteps). The run's
    transform: a residual one the default pipeline applies to the chosen
    action (a pipeline of the agent's applies it itself); an actuate one (gain
    mode) executes the chosen action through the expert, which that steps,
    and the chosen one is stored. The run's warm-up chooser (warmups) runs
    in the default pipeline; a pipeline of the agent's runs it itself. A
    tracker among extensions (BumplessTracking) gives a track_expert, which
    has the expert's next state follow the action applied, once the env has
    stepped. An actuated expert acts itself: it needs none.
    Without an expert, action_pipeline alone, in the action stage where an
    extension acts there with an expert of its own (IBRL)."""
    if expert_policy is None:
        inner = action_pipeline or partial(
            policy_pipeline, recurrent=recurrent, n_envs=n_envs
        )
        staged = apply_action_extensions(inner, extensions, n_envs, total_timesteps)
        return {"action_pipeline": action_pipeline if staged is inner else staged}
    inner = action_pipeline or partial(
        policy_pipeline,
        recurrent=recurrent,
        n_envs=n_envs,
        transform=transform,
        after_choice=acts_on_the_choice(transform),
        warmups=warmups,
    )
    inner = apply_action_extensions(inner, extensions, n_envs, total_timesteps)
    actuate = None
    if transform is not None and "actuate" in transform.implemented_phases():
        actuate = transform

    def pipeline(agent_state, acting, raw_obs, rng, uniform, mix_key, action_key):
        a_expert, new_state = expert_step(expert_policy, acting, raw_obs, n_envs)
        acting = acting._replace(expert_action=a_expert)
        result = inner(agent_state, acting, raw_obs, rng, uniform, mix_key, action_key)
        if result.a_expert is None:
            result = result._replace(a_expert=a_expert)
        if result.new_expert_state is None:
            result = result._replace(new_expert_state=new_state)
        if actuate is None:
            return result
        state = None
        if hasattr(expert_policy, "init_state"):
            state = expert_state_at_step(expert_policy, acting, n_envs)
        inputs = TransformInputs(expert_policy, state, raw_obs, a_expert)
        env_action, new_state = actuate.actuate(result.env_action, inputs)
        return result._replace(
            env_action=env_action,
            buffer_action=result.env_action,
            new_expert_state=new_state,
        )

    kwargs: dict[str, Any] = {
        "action_pipeline": pipeline,
        "next_expert_fn": make_next_expert_fn(expert_policy),
    }
    tracker = memory_tracker_of(extensions)
    if tracker is not None and actuate is None:

        def track_expert(acting, raw_obs, command, applied):
            state = expert_state_at_step(expert_policy, acting, n_envs)
            tracked = tracker.track_memory(
                expert_policy, state, raw_obs, command, applied
            )
            return jax.lax.stop_gradient(tracked)

        kwargs["track_expert"] = track_expert
    return kwargs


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
    """A step's observation features (``env_args.observers``): those of the
    next row's observation, the reset one where an episode ended, from fresh
    observer and expert states; those of the step's final observation (the
    transition's next) from the continuing ``observer_states``, the expert's
    ``expert_state`` after this step's call; and the observers' states after
    the next observation. ``executed_action`` is the action the envs
    executed this step, in agent units, and ``paid_reward`` what the
    environment paid for it. ``at``: the inputs' timestep and
    horizon, or progress (:class:`ajax.controller.ObserveInputs`)."""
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
    read (env_args.observers).

    Args:
        action_pipeline: Optional callable that handles agent-specific action
            selection (obs augmentation, expert exploration, residual RL, etc.).
            When None, the policy's (:func:`policy_pipeline`): uniform during
            the warm-up, the policy's action after.
            Signature: (agent_state, acting, raw_obs, rng, uniform, mix_key,
                action_key) -> :class:`ActionPipelineResult`, ``acting`` the
                step's :class:`~ajax.controller.ActingState`, ``rng`` the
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
        _, new_obs_norm_info = update_obs_norm(
            agent_state.collector_state.last_obs,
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
    pipeline = action_pipeline or partial(
        policy_pipeline, recurrent=recurrent, n_envs=env_args.n_envs
    )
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
    """``agent_state`` with a zero ``last_rollout`` shaped like one rollout.

    An agent exposing its latest rollout (an extension reading it, or
    ``expose_recent_rollout``) writes
    it on ``agent_state.last_rollout`` every iteration. Allocating it before
    the first one keeps the scan carry's structure fixed (``None`` would
    become a :class:`Transition`). ``collect_kwargs`` are the agent's
    :func:`collect_experience` arguments; ``length`` its steps per rollout.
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
    """Reset observations ``obs`` with their features (``env_args.observers``),
    from fresh observer and expert states at the training ``progress``, and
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
    features (``env_args.observers``) at progress 0; the training loop gives
    it the run's horizon (:func:`ajax.agents.loop.with_horizon`). With the
    agent's ``expert_policy`` the replay keeps the expert's actions
    (``a_expert``, ``next_a_expert``) and the collector holds a stateful
    expert's initial state (:func:`with_expert_state`). With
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
    """Whether the collector acts uniformly: before ``learning_starts``."""
    return timestep < learning_starts


def force_reset(
    agent_state: Any,
    env_args: EnvironmentConfig,
    mode: str,
    expert_policy: Any = None,
) -> Any:
    """Reset every env on a key derived from the collection's (brax's
    ``num_resets_per_eval``).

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

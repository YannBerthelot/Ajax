"""Resetting and stepping an environment, and reading what it reports.

reset and step run every env Ajax supports (gymnax or brax mode) and keep
observations and rewards in float32. The readers below recover what a step's
info and state hold: the final observation before an auto-reset, the raw
observation an expert reads, the normalisers' running statistics, the action
the actuator applied and the steps a non-finite state ended. Look here when
the question is what the env returned, not what the agent chose.
"""

import inspect
from typing import Any, Optional, Tuple

import jax
import jax.numpy as jnp
from gymnax.environments.environment import Environment, EnvParams, EnvState
from jax.tree_util import Partial as partial

from ajax.environments.system_class import env_params_is_batched
from ajax.environments.utils import (
    check_env_is_playground,
    check_if_environment_has_continuous_actions,
    env_action_to_agent,
    get_raw_env,
)
from ajax.state import (
    RollinEpisodicMeanRewardState,
)
from ajax.types import NormalizationInfo, SweptNormalization
from ajax.wrappers import (
    _FINAL_OBS_KEYS,
    NON_FINITE_STEPS_KEY,
    RAW_FINAL_OBS_KEY,
    RAW_OBS_KEY,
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
    recovered from info -- truncation must bootstrap on V(s_T), not on
    V(s_reset). Falls back to fallback (the post-step observation) for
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
    """env_state with its reward normaliser's statistics stats,
    where reward_statistics reads them."""
    norm = normalisation_info(env_state).replace(reward=stats)
    return with_normalisation_info(env_state, norm)


def non_finite_env_steps(env_state: Any) -> jax.Array:
    """The steps ajax.wrappers.NonFiniteStepWrapper ended, over all
    the envs of a brax state; 0 on a registered stack without it."""
    info = getattr(env_state, "info", {})
    return jnp.sum(info.get(NON_FINITE_STEPS_KEY, 0), dtype=jnp.float32)


def get_raw_final_obs(info: Any, fallback: jax.Array) -> jax.Array:
    """get_final_obs in the env's own units: an observation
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

    next_obs is the one the agent sees next, the reset observation after
    an end. A time limit is not part of the task: where it alone ended the
    episode, the episode was cut, not finished, so the target bootstraps on
    the final pre-reset observation final_obs (SB3's
    handle_timeout_termination, CleanRL's real_next_obs). After a
    termination the reset observation stays: a discounted target masks it,
    and ASAC's differential target, which never cuts, continues into the
    next episode from it. keep_terminal keeps the final observation
    after a termination too (EnvironmentConfig.keep_terminal_obs), for
    a target that encodes the state each step reached, as TD-JEPA's latent
    target does. Flags are shaped (n,) or (n, 1).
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
        # e.g. MinAtar's action_set[action] -- and JAX rejects a float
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
        # folding the time limit into one done needs
        # ajax.wrappers.TerminatedTruncatedWrapper.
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


def update_episodic_return(
    episodic_return_state: RollinEpisodicMeanRewardState,
    reward: jnp.ndarray,
    done: jnp.ndarray,
) -> tuple[RollinEpisodicMeanRewardState, jnp.ndarray]:
    """Advance the per-env rolling mean of episode returns by one step.

    reward ([n_envs], raw) is added to every env's running return;
    an env whose episode is done pushes that return into its rolling
    window and restarts at 0. Returns the new state and the mean over envs
    of each env's rolling mean (NaN until every env finished an episode),
    the house Train/episodic mean reward.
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
        # gymnax 1.0's signature is get_obs(state, params, key=None), and some
        # envs (e.g. MemoryChain) make params required rather than optional.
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
        # safety-wrapper augmentations). Recomputing it with the raw env's
        # _get_obs on env_state.data would strip those augmentations and
        # mismatch the buffer schema (which was sized from the wrapped
        # env.observation_size). Trust the env's own bookkeeping.
        return env_state.obs
    # Brax: prefer env._get_obs for pre-normalization obs. Some minimal envs
    # (brax fast) don't expose _get_obs; fall back to env_state.obs.
    raw_env = get_raw_env(env)
    if not hasattr(raw_env, "_get_obs"):
        return env_state.obs
    # Some brax envs (e.g. humanoid) have a _get_obs that takes pipeline_state
    # and action and cannot be recomputed without the action; env_state.obs already
    # holds the correct pre-normalization observation -> trust it.
    try:
        n_obs_params = len(inspect.signature(raw_env._get_obs).parameters)
    except (TypeError, ValueError):
        n_obs_params = 1
    if n_obs_params > 1:
        return env_state.obs
    return maybe_vmap(env._get_obs, vmap_on)(env_state.pipeline_state)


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

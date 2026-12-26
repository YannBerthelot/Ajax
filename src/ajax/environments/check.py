"""check_env: find what in an environment of your own would break training,
before training starts, as Stable-Baselines3's check_env does.

An error deep inside a compiled training step names tracers, not the
environment; this check runs reset and step as Ajax does (compiled, over a
batch of copies, across an episode's end) and says what to change.
"""

from __future__ import annotations

from typing import Any, Optional

import jax
import jax.numpy as jnp
import numpy as np

from ajax.environments.utils import check_env_is_brax
from ajax.random_keys import split_by_index
from ajax.user_warnings import warn_user

# Longer time limits are not rolled out: the end-of-episode checks are skipped.
LONGEST_CHECKED_EPISODE = 5_000


class EnvCheckError(ValueError):
    """An environment Ajax cannot train on; the message lists every problem."""


def check_env(env: Any, env_params: Optional[Any] = None) -> None:
    """Check a gymnax-style environment (reset, step, observation_space and
    action_space, as gymnax's Environment has) before training on it.

    Raises EnvCheckError listing every problem found, each saying what to
    change; issues Ajax works around come as warnings instead. Returns None
    when the environment passes."""
    if check_env_is_brax(env):
        raise TypeError(
            "check_env checks gymnax-style environments; Brax and Playground"
            " environments are built and checked by their own libraries."
        )
    errors: list[str] = []
    missing = [
        name
        for name in ("reset", "step", "observation_space", "action_space")
        if not callable(getattr(env, name, None))
    ]
    if env_params is None and not hasattr(env, "default_params"):
        missing.append("default_params")
    if missing:
        errors.append(
            f"The environment lacks {', '.join(missing)}: subclass gymnax's"
            " environment.Environment and write reset_env, step_env and the two"
            " spaces, or pass env_params."
        )
        raise EnvCheckError(_listed(errors))
    params = env.default_params if env_params is None else env_params
    _check(env, params, errors)
    if errors:
        raise EnvCheckError(_listed(errors))


def _check(env: Any, params: Any, errors: list[str]) -> None:
    observation_space = env.observation_space(params)
    action_space = env.action_space(params)
    discrete = "discrete" in type(action_space).__name__.lower()
    if not discrete and len(action_space.shape) != 1:
        errors.append(
            f"The action space has shape {action_space.shape}: Ajax needs a"
            " Discrete space or a Box of one dimension, (n_actions,)."
        )
    if not discrete and not np.all(np.isfinite([action_space.low, action_space.high])):
        warn_user("The action space has an infinite bound: Ajax acts in [-1, 1] there.")
    key = jax.random.PRNGKey(0)
    try:
        obs, state = jax.jit(env.reset)(key, params)
    except Exception as error:  # the user's code: any error is reported
        errors.append(f"reset failed under jax.jit: {_first_line(error)}. {_COMPILED}")
        return
    _check_observation("reset", obs, observation_space, errors)
    action = action_space.sample(key)
    try:
        out = jax.jit(env.step)(key, state, action, params)
    except Exception as error:
        # gymnax's step fails on a state layout change with an opaque
        # lax.select error; name the cause when step_env shows it.
        if _step_env_changes_layout(env, key, state, action, params):
            errors.append(_LAYOUT_CHANGES)
        else:
            errors.append(
                f"step failed under jax.jit: {_first_line(error)}. {_COMPILED}"
            )
        return
    if len(out) != 6:
        errors.append(
            f"step returns {len(out)} values, not six (obs, state, reward,"
            " terminated, truncated, info): subclass gymnax 1.0's Environment, or"
            " wrap an environment reporting one done flag in"
            " ajax.wrappers.TerminatedTruncatedWrapper."
        )
        return
    next_obs, next_state, reward, terminated, truncated, info = out
    _check_observation("step", next_obs, observation_space, errors)
    for name, value in (
        ("reward", reward),
        ("terminated", terminated),
        ("truncated", truncated),
    ):
        if jnp.shape(value) != ():
            errors.append(
                f"step's {name} has shape {jnp.shape(value)}: return one number."
            )
    if not isinstance(info, dict) or "final_observation" not in info:
        errors.append(
            "step's info lacks final_observation, the last observation of an"
            " episode that ended: Ajax bootstraps time-limit truncations from it."
            " gymnax's Environment.step adds it."
        )
    if _layout(next_state) != _layout(state):
        errors.append(_LAYOUT_CHANGES)
        return
    keys = split_by_index(key, 2)
    try:
        _, batch_state = jax.vmap(env.reset, in_axes=(0, None))(keys, params)
        jax.vmap(env.step, in_axes=(0, 0, 0, None))(
            keys, batch_state, jax.vmap(action_space.sample)(keys), params
        )
    except Exception as error:
        errors.append(
            f"reset or step failed under jax.vmap: {_first_line(error)}. {_COMPILED}"
        )
        return
    _check_episode_end(env, params, state, action_space, errors)


def _check_episode_end(
    env: Any, params: Any, state: Any, action_space: Any, errors: list[str]
) -> None:
    limit = getattr(params, "max_steps_in_episode", None)
    if limit is None or not 1 < int(limit) <= LONGEST_CHECKED_EPISODE:
        return

    def one_step(carry, key):
        _, state, _, terminated, truncated, _ = env.step(
            key, carry, action_space.sample(key), params
        )
        return state, (terminated, truncated)

    keys = split_by_index(jax.random.PRNGKey(1), 2 * int(limit) + 1)
    _, (terminated, truncated) = jax.jit(lambda s: jax.lax.scan(one_step, s, keys))(
        state
    )
    ended = np.asarray(terminated, bool) | np.asarray(truncated, bool)
    if not ended[: int(limit)].any():
        errors.append(
            f"No episode ended within max_steps_in_episode = {int(limit)} steps:"
            " truncated must become true at the time limit."
        )
    truncations = np.asarray(truncated, bool)
    if (truncations[:-1] & truncations[1:]).any():
        errors.append(
            "truncated stayed true on the step after a time limit: step must start"
            " a new episode when one ends, as gymnax's Environment.step does."
        )


def _check_observation(where: str, obs: Any, space: Any, errors: list[str]) -> None:
    if jnp.shape(obs) != tuple(space.shape):
        errors.append(
            f"{where} returns an observation of shape {jnp.shape(obs)}, but the"
            f" observation space has shape {tuple(space.shape)}: make them agree."
        )
        return
    if not bool(jnp.all(jnp.isfinite(obs))):
        errors.append(f"{where} returns an observation with NaN or infinite values.")
    elif not bool(space.contains(obs)):
        warn_user(
            f"{where} returns an observation outside the observation space's bounds."
        )
    if jnp.result_type(obs) != jnp.dtype(space.dtype):
        warn_user(
            f"{where} returns {jnp.result_type(obs)} observations, the space"
            f" declares {jnp.dtype(space.dtype)}; Ajax casts them to float32."
        )


def _step_env_changes_layout(
    env: Any, key: Any, state: Any, action: Any, params: Any
) -> bool:
    if not callable(getattr(env, "step_env", None)):
        return False
    try:
        stepped = jax.eval_shape(env.step_env, key, state, action, params)[1]
    except Exception:  # step_env fails on its own: the jit error says why
        return False
    return _layout(stepped) != _layout(state)


def _layout(tree: Any) -> Any:
    leaves = jax.tree.leaves(jax.eval_shape(lambda: tree))
    return jax.tree.structure(tree), [(leaf.shape, leaf.dtype) for leaf in leaves]


def _first_line(error: Exception) -> str:
    lines = str(error).strip().splitlines() or [""]
    return f"{type(error).__name__}: {lines[0]}"


def _listed(errors: list[str]) -> str:
    return "The environment would fail in Ajax:\n" + "\n".join(
        f"- {error}" for error in errors
    )


_LAYOUT_CHANGES = (
    "step returns a state whose structure, shapes or dtypes differ from"
    " reset's: Ajax carries the state through jax.lax.scan, which needs them"
    " equal. Give every field one dtype, as jnp.float32(0.0) does."
)

_COMPILED = (
    "Ajax compiles reset and step: read randomness from the key, and choose"
    " between values with jnp.where, not a Python if on them"
)

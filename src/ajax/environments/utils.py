import sys
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from gymnax import EnvParams

from ajax.environments.system_class import env_params_is_batched, n_systems
from ajax.types import (
    EnvType,
    GymnaxEnv,
)

if TYPE_CHECKING:  # brax comes with the brax extra
    from brax.envs.base import ObservationSize

    from ajax.types import BraxEnv


def check_if_environment_has_continuous_actions(
    env: EnvType,
    env_params: Optional[EnvParams] = None,
) -> bool:
    env = get_raw_env(env)
    if check_env_is_brax(env):
        return True
    # Discriminate on the space *type*, never on its repr: gymnax>=1.0
    # formats Box bounds with np.asarray in their repr method, which raises
    # when the env builds them with jnp.array under a trace (this
    # check runs inside the jitted init).
    return "discrete" not in type(env.action_space(env_params)).__name__.lower()


def get_action_dim(env: EnvType, env_params: Optional[EnvParams] = None) -> int:
    """Get the action dimension (continuous case) or the number of action (discrete case) of the environment."""
    env = get_raw_env(env)
    if check_env_is_brax(env):
        return env.action_size

    return (
        env.action_space(env_params).n
        if not check_if_environment_has_continuous_actions(env)
        else env.action_space(env_params).shape[0]
    )


def get_state_action_shapes(
    env: EnvType,
) -> Tuple[tuple, tuple]:
    """The (obs_shape, action_shape) of a gymnax or brax env, wrapped or not.

    Discrete action spaces return shape (1,).
    """
    if check_env_is_gymnax(env):
        env_params = env.default_params
        obs_space = env.observation_space(env_params)
        act_space = env.action_space(env_params)
        obs_shape = obs_space.shape
        if hasattr(act_space, "n") and isinstance(act_space.n, int):
            action_shape = (1,)
        else:
            action_shape = act_space.shape
        return obs_shape, action_shape

    if check_env_is_brax(env):
        return (brax_observation_size(env),), (env.action_size,)

    raise ValueError(f"Unsupported environment type: {type(env)}")


def brax_observation_size(env: "BraxEnv") -> "ObservationSize":
    """The width of the observations env emits, off its traced reset (as
    mujoco_playground's MjxEnv defines observation_size; brax's
    PipelineEnv property runs a real reset, seconds of physics on CPU).

    It is the stack's own observation, not the size its wrappers forward:
    the two agree on every env Ajax tests, and a wrapper declaring a size
    other than what it emits gets the width it emits. A dict observation
    gives each entry's per-env shape off the innermost env's reset, as brax
    and playground read observation_size, so a wrapper changing a dict
    observation is not seen; Ajax's networks and buffers take flat array
    observations only."""
    key = jax.random.PRNGKey(0)
    obs = jax.eval_shape(env.reset, key).obs
    if isinstance(obs, Mapping):
        raw_obs = jax.eval_shape(get_raw_env(env).reset, key).obs
        return jax.tree_util.tree_map(lambda x: x.shape, raw_obs)
    return obs.shape[-1]


def wrapper_chain(env: Any):
    """env and every env it wraps, outermost first.

    Follows the attribute each wrapper stores its inner env in (_env for
    gymnax wrappers, env for brax / Ajax brax-stack wrappers), read from
    the instance dict so attribute forwarding (the getattr hook) is never
    mistaken for a wrapped env.
    """
    seen: set = set()
    layer = env
    while layer is not None and id(layer) not in seen:
        seen.add(id(layer))
        yield layer
        attrs = getattr(layer, "__dict__", {})
        layer = attrs.get("_env", attrs.get("env"))


def get_raw_env(env: EnvType) -> EnvType:
    """The env under every wrapper of env."""
    *_, raw = wrapper_chain(env)
    return raw


def env_keys(key: jax.Array, mode: str, n_envs: int) -> jax.Array:
    """One key per env on gymnax (vmapped), a single key on brax / playground."""
    return jax.random.split(key, n_envs) if mode == "gymnax" else key


def per_env(mask: jax.Array, like: jax.Array) -> jax.Array:
    """Reshape an [n_envs] mask to broadcast against the argument like."""
    return mask.reshape(mask.shape + (1,) * (jnp.ndim(like) - mask.ndim))


def check_env_is_playground(env) -> bool:
    # Catch external subclasses of mujoco_playground's MjxEnv that live
    # outside the mujoco_playground package (e.g. SafetyExperiments'
    # AntMjx) by walking the MRO and looking for any class declared in the
    # mujoco_playground namespace.
    return any(
        "mujoco_playground" in cls.__module__ for cls in type(get_raw_env(env)).__mro__
    )


def check_env_is_brax(env) -> bool:
    raw = get_raw_env(env)
    # A gymnax env is gymnax whatever its class or module is named (a port
    # in a module called my_brax_ports): the name test below is a fallback.
    if isinstance(raw, GymnaxEnv):
        return False
    # Only an imported brax can have built a brax env, so brax need not be
    # installed to tell.
    brax_envs = sys.modules.get("brax.envs")
    if (brax_envs is not None and isinstance(raw, brax_envs.Env)) or (
        "brax" in str(type(raw)).lower()
    ):
        return True
    # Treat mujoco_playground envs as brax-compatible: same State API
    # (obs, reward, done, info), same observation_size / action_size, same
    # wrap_for_brax_training stack. The only difference is state.data vs
    # state.pipeline_state, handled where accessed.
    return check_env_is_playground(raw)


def raw_obs_columns(env: EnvType) -> int:
    """How many leading observation columns env declares raw (its
    raw_obs_columns, 0 when undeclared): every observation normaliser
    leaves them in the env's own units."""
    return int(getattr(env, "raw_obs_columns", 0))


def steps_in_python(env: EnvType) -> bool:
    """Whether env (wrapped or not) steps in Python, outside the compiled
    training: a Gymnasium environment
    (ajax.environments.gymnasium.GymnasiumEnv)."""
    return bool(getattr(get_raw_env(env), "steps_in_python", False))


def check_env_is_gymnax(env) -> bool:
    env = get_raw_env(env)
    return isinstance(env, GymnaxEnv) or "gymnax" in str(type(env)).lower()


def get_env_type(env: EnvType) -> str:
    """Get the type of the environment.

    Playground envs return "brax": they share the same State API, wrapper
    stack, and training code path. The only divergence is state.data vs
    state.pipeline_state, branched on via check_env_is_playground where needed.
    """
    if check_env_is_brax(env):
        return "brax"
    if check_env_is_gymnax(env):
        return "gymnax"
    if type(env).__module__.startswith("gymnasium"):
        # Deferred: create imports this module.
        from ajax.environments.create import GYMNASIUM_PREFIX

        env_id = getattr(getattr(env, "spec", None), "id", None) or "CartPole-v1"
        raise ValueError(
            f"{type(env).__name__} is a Gymnasium environment object. Ajax builds"
            " Gymnasium environments itself, from an id with the"
            f" {GYMNASIUM_PREFIX!r} prefix: pass {GYMNASIUM_PREFIX + env_id!r}"
            " instead."
        )
    raise ValueError(f"Unsupported env type: {type(env)}")


def env_action_repeat(env: EnvType) -> int:
    """Simulator steps one env.step runs: the action_repeat of the
    brax EpisodeWrapper in a brax / playground stack (read through the
    wrappers' attribute forwarding), 1 for gymnax envs and for brax stacks
    without an EpisodeWrapper."""
    if not check_env_is_brax(env):
        return 1
    repeat = getattr(env, "action_repeat", None)
    return 1 if repeat is None else int(repeat)


def check_action_repeat(action_repeat: int) -> None:
    if int(action_repeat) != action_repeat or action_repeat < 1:
        raise ValueError(f"action_repeat must be a positive int, got {action_repeat!r}")


def _declared_episode_lengths(
    env: EnvType, env_params: Optional[EnvParams]
) -> Optional[np.ndarray]:
    """The distinct time limits env declares, in simulator steps, shortest
    first (per-env params may differ); None where it declares none."""
    if get_env_type(env) == "brax":
        declared = getattr(env, "episode_length", None)
    else:
        params = env_params if env_params is not None else env.default_params
        declared = getattr(params, "max_steps_in_episode", None)
    return None if declared is None else np.unique(np.asarray(declared))


def shortest_time_limit(env: EnvType, env_params: Optional[EnvParams]) -> Optional[int]:
    """The fewest agent steps after which env's time limit cuts an episode,
    over its envs; None where it declares none."""
    lengths = _declared_episode_lengths(env, env_params)
    return None if lengths is None else int(lengths[0]) // env_action_repeat(env)


def agent_episode_length(
    env: EnvType, env_params: Optional[EnvParams], action_repeat: int = 1
) -> int:
    """Episode length in *agent* steps (the T of fixed-length schedules).

    brax / playground: env.episode_length // action_repeat
    (EpisodeWrapper counts simulator steps, see
    ajax.environments.create); the wrapper's own repeat
    (env_action_repeat) must equal action_repeat. gymnax:
    env_params.max_steps_in_episode // action_repeat (the env's own
    params when env_params is None); per-env (batched) params must
    agree on it, since a fixed-length schedule has one T. The
    simulator-step length must be a multiple of action_repeat,
    otherwise the last agent step of an episode would be cut short; that
    raises.
    """
    check_action_repeat(action_repeat)
    lengths = _declared_episode_lengths(env, env_params)
    if lengths is None:
        raise ValueError(
            "Cannot infer the episode length of this env: it has no"
            " `episode_length` (brax/playground: no brax EpisodeWrapper in its"
            " stack; build it with ajax.environments.create) and no"
            " max_steps_in_episode in its params (gymnax)."
        )
    if get_env_type(env) == "brax":
        env_repeat = env_action_repeat(env)
        if env_repeat != action_repeat:
            raise ValueError(
                f"The env repeats each action {env_repeat} times (its"
                f" EpisodeWrapper), not action_repeat={action_repeat}."
            )
    if lengths.size != 1:
        raise ValueError(
            "The per-env params disagree on max_steps_in_episode"
            f" ({lengths.tolist()}); an episode length in agent steps"
            " needs one value."
        )
    sim_steps = lengths[0]
    sim_steps = int(sim_steps)
    if sim_steps % action_repeat:
        raise ValueError(
            f"The episode length ({sim_steps} simulator steps) is not a multiple"
            f" of action_repeat={action_repeat}."
        )
    return sim_steps // action_repeat


def action_centre_and_half_range(
    env: EnvType, env_params: Optional[EnvParams], n_envs: Optional[int] = None
) -> Optional[tuple[jax.Array, jax.Array]]:
    """The centre (high + low) / 2 and half-range (high - low) / 2
    of env's continuous action box (see the action-box helper), or None for
    discrete actions. A dimension with an infinite bound gets (0, 1),
    as a [-1, 1] one."""
    box = _action_box(env, env_params, n_envs)
    return None if box is None else _centre_and_half_range(*box)


def _action_box(
    env: EnvType, env_params: Optional[EnvParams], n_envs: Optional[int] = None
) -> Optional[tuple[jax.Array, jax.Array]]:
    """(low, high) of env's continuous action box, or None for
    discrete actions.

    brax / playground actions live in [-1, 1], unless the env
    declares its own action_bounds (low, high), as the "mujoco:"
    tasks do with Gymnasium's action space (each motor's ctrlrange).
    Per-env (batched)
    gymnax params (ajax.environments.system_class) give each env its
    own box, an array with n_envs rows; n_envs, the number of actions
    they apply to, must match.
    """
    if not check_if_environment_has_continuous_actions(env, env_params):
        return None
    if check_env_is_brax(env):
        declared = getattr(get_raw_env(env), "action_bounds", None)
        if declared is None:
            n_actions = get_action_dim(env)
            return -jnp.ones(n_actions), jnp.ones(n_actions)
        low, high = (jnp.asarray(bound) for bound in declared)
        return low, high

    def box(params):
        space = env.action_space(params)
        return (
            jnp.broadcast_to(space.low, space.shape),
            jnp.broadcast_to(space.high, space.shape),
        )

    if not env_params_is_batched(env_params):
        low, high = box(env_params)
    elif n_envs is not None and n_systems(env_params) != n_envs:
        raise ValueError(
            f"Per-env params for {n_systems(env_params)} envs, but"
            f" actions for {n_envs}."
        )
    else:
        low, high = jax.vmap(box)(env_params)
    return low, high


def _centre_and_half_range(
    low: jax.Array, high: jax.Array
) -> tuple[jax.Array, jax.Array]:
    finite = jnp.isfinite(low) & jnp.isfinite(high)
    return (
        jnp.where(finite, (high + low) / 2, 0.0),
        jnp.where(finite, (high - low) / 2, 1.0),
    )


#: The units an agent acts in (EnvironmentConfig.action_units): "unit",
#: [-1, 1] mapped onto the env's box; "env", the env's own, clipped to
#: its box.
ACTION_UNITS = ("unit", "env")


def agent_action_to_env(
    action: jax.Array,
    env: EnvType,
    env_params: Optional[EnvParams] = None,
    units: str = "unit",
) -> jax.Array:
    """Map an agent action in [-1, 1] to the env's action bounds.

    Every Ajax env step carrying an agent's or an expert's action calls it:
    every continuous agent acts in [-1, 1] (squashed or not), whatever
    the env's box. action has n_envs rows, one action each. Continuous
    actions are clipped to [-1, 1] and, on every dimension of the Box
    with finite bounds [low, high], mapped affinely onto them: c + h
    * clip(a, -1, 1), with centre c = (high + low) / 2 and half-range
    h = (high - low) / 2 (CleanRL's action_bias and
    action_scale).
    This is DreamerV3's ClipAction + NormalizeAction (a dimension
    with an infinite bound keeps the clipped action) and TD-MPC2's action
    scaling. For [-1, 1] bounds -- brax / playground envs that declare
    no action_bounds, gymnax envs like MountainCarContinuous -- the map
    is exactly the clip, even when the bounds are traced; gymnax Pendulum's
    torque is [-2, 2], "mujoco:Pusher-v5"'s motors [-2, 2].
    Per-env (batched) gymnax params (ajax.environments.system_class)
    give per-env bounds: env e's action is mapped with its own system's
    bounds. Discrete actions pass through. Replay stores the agent's raw
    action, not this one. env_action_to_agent is the inverse.

    With units="env" the action is already in the env's units: it is
    only clipped to the box [low, high], as stable-baselines3 clips an
    unsquashed Gaussian's sample (2.9.2, common/on_policy_algorithm.py:
    213-216); an infinite bound clips nothing.
    """
    if units == "env":
        box = _action_box(env, env_params, action.shape[0])
        if box is None:
            return action
        low, high = (jnp.asarray(x, dtype=action.dtype) for x in box)
        return jnp.clip(action, low, high)
    bounds = action_centre_and_half_range(env, env_params, action.shape[0])
    if bounds is None:
        return action
    centre, half = (jnp.asarray(x, dtype=action.dtype) for x in bounds)
    return centre + half * jnp.clip(action, -1.0, 1.0)


def flatten_action_column(action: jax.Array, continuous: bool) -> jax.Array:
    """The action an env steps with: a discrete action's index, kept as an
    (n_envs, 1) column by a replay and an expert, as the (n_envs,) vector the
    env takes; a continuous action as it is."""
    return action if continuous else action[..., 0]


def critic_action_units(
    env: EnvType, env_params: Optional[EnvParams] = None
) -> Optional[tuple[tuple[float, ...], tuple[float, ...]]]:
    """(offsets, scales) of agent_action_to_env's map without its
    clip, as static tuples for LoadedTrainState.action_units, or None
    where the map is the identity (discrete actions, [-1, 1] boxes).
    Per-env bounds must agree: a critic's batch mixes every env's rows.

    The bounds are read eagerly, so concrete params give static units even
    while a train function is traced (jax.eval_shape); traced params
    cannot fix them, and raise."""
    with jax.ensure_compile_time_eval():
        bounds = action_centre_and_half_range(env, env_params)
    if bounds is None:
        return None
    if any(isinstance(b, jax.core.Tracer) for b in bounds):
        raise ValueError(
            "A critic reading actions in the env's units needs concrete action"
            " bounds; these env params are traced."
        )
    centre, half = (np.asarray(b, np.float64) for b in bounds)
    if env_params_is_batched(env_params):
        if not (np.all(centre == centre[0]) and np.all(half == half[0])):
            raise ValueError(
                "A critic reading actions in the env's units needs one action box;"
                " these per-env params give several."
            )
        centre, half = centre[0], half[0]
    if np.all(centre == 0.0) and np.all(half == 1.0):
        return None
    return tuple(centre.reshape(-1).tolist()), tuple(half.reshape(-1).tolist())


def env_action_to_agent(
    action: jax.Array, env: EnvType, env_params: Optional[EnvParams] = None
) -> jax.Array:
    """Map an action in the env's bounds to agent units, [-1, 1].

    The inverse of agent_action_to_env on the env's box, (a - c)
    / h, with the same layout of the action argument and per-env bounds. It does not
    clip: an action outside the box stays outside [-1, 1]. It is the
    identity on [-1, 1] boxes, on a dimension with an infinite bound
    and on discrete actions.
    """
    return _to_agent_units(
        action, action_centre_and_half_range(env, env_params, action.shape[0])
    )


def _to_agent_units(action: jax.Array, bounds: Optional[tuple[Any, Any]]) -> jax.Array:
    """(action - centre) / half, given the output of the action-bounds helper."""
    if bounds is None:
        return action
    centre, half = (jnp.asarray(x, dtype=action.dtype) for x in bounds)
    return (action - centre) / half


def _checked_expert_action(action: Any, obs: Any, width: int) -> Any:
    """action when its last axis holds the env's width action
    components (one, an index, on a discrete env), as the expert guide asks.
    Without the check an action missing that axis broadcasts against the
    agent's own, and the error names neither the expert nor the axis."""
    shape = jnp.shape(action)
    if len(shape) == 0 or shape[-1] != width:
        seen = getattr(obs, "shape", None)
        raise ValueError(
            f"The expert policy returned an action of shape {shape} for an"
            f" observation of shape {seen}: its last axis must hold the env's"
            f" {width} action component(s). Index the observation's last axis"
            " (obs[..., 0]) and keep the action's (action[..., None] for one"
            " component)."
        )
    return action


class ExpertInAgentUnits:
    """An expert written in env units, read in agent units ([-1, 1]).

    What the expert returns -- expert(obs), a stateful expert(state,
    obs)'s action, step_with_gains's action -- goes through
    env_action_to_agent's map, unclipped. init_state,
    learnable_fields, anchor_gains and step_with_gains exist
    exactly when the expert's do (hasattr still tells a stateful
    expert). It hashes by identity, for jit's static arguments.

    Its bounds are one (A,) box read from concrete params, also inside
    jit (static params): a stateless expert is also vmapped over single
    observations, where per-env bounds would broadcast its action. Per-env
    boxes that differ raise. On a discrete env the expert's index column
    passes through, and action_count (None when continuous) records the
    number of actions, the width of its one-hot.
    """

    __slots__ = ("_bounds", "_width", "action_count", "expert")
    _FORWARDED = frozenset({"init_state", "learnable_fields", "anchor_gains"})

    def __init__(
        self, expert: Any, env: EnvType, env_params: Optional[EnvParams] = None
    ) -> None:
        with jax.ensure_compile_time_eval():
            bounds: Optional[tuple[Any, ...]] = action_centre_and_half_range(
                env, env_params
            )
        if bounds is not None:
            bounds = tuple(np.asarray(x) for x in bounds)
        if bounds is not None and env_params_is_batched(env_params):
            if any(np.any(x != x[0]) for x in bounds):
                raise ValueError(
                    "The per-env params have different action bounds: an"
                    " expert's actions cannot be read in agent units without"
                    " the env each one comes from (a replayed row has none)."
                )
            bounds = tuple(x[0] for x in bounds)
        self.expert = expert
        self._bounds = bounds
        self.action_count: Optional[int] = None
        if bounds is None:
            self.action_count = get_action_dim(env, env_params)
        self._width = 1 if bounds is None else int(np.shape(bounds[0])[-1])

    @classmethod
    def wrap(
        cls, expert: Any, env: EnvType, env_params: Optional[EnvParams] = None
    ) -> Any:
        """expert in agent units; None and a wrapped expert stay as they are."""
        if expert is None or isinstance(expert, cls):
            return expert
        return cls(expert, env, env_params)

    def __call__(self, *args: Any) -> Any:
        out = self.expert(*args)
        # The call, not init_state, says what came back: an expert with a
        # state may also be called on observations alone (expert(obs)).
        if len(args) == 2:  # expert(state, obs) -> (action, state)
            action = _checked_expert_action(out[0], args[1], self._width)
            return _to_agent_units(action, self._bounds), out[1]
        action = _checked_expert_action(out, args[0], self._width)
        return _to_agent_units(action, self._bounds)

    def __getattr__(self, name: str) -> Any:
        if name in ExpertInAgentUnits._FORWARDED:
            return getattr(self.expert, name)
        if name == "step_with_gains":
            step = self.expert.step_with_gains

            def step_with_gains(state: Any, obs: Any, gains: Any) -> Any:
                action, state = step(state, obs, gains)
                action = _checked_expert_action(action, obs, self._width)
                return _to_agent_units(action, self._bounds), state

            return step_with_gains
        raise AttributeError(name)


# The old private name, for downstream projects that import it;
# to be removed in a later release.
_action_bounds = action_centre_and_half_range

"""Wrappers for environment"""

import dataclasses
from functools import cache, cached_property, partial
from typing import TYPE_CHECKING, Any, Callable, Optional, Tuple

import chex
import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from gymnax.environments import environment, spaces

from ajax.environments.utils import (
    get_state_action_shapes,
    per_env,
    raw_obs_columns,
)
from ajax.random_keys import derive_key, fold_index
from ajax.types import EnvNormalizationInfo, NormalizationInfo
from ajax.utils import REWARD_CLIP, online_normalize

if TYPE_CHECKING:  # brax comes with the brax extra
    from brax.envs.base import State

# Return signature of ``Environment.step`` since gymnax 1.0: the single
# pre-1.0 ``done`` flag was split into Gymnasium-style ``terminated`` (the
# episode reached a natural terminal state) and ``truncated`` (the episode
# hit its time limit). Ajax needs the two apart -- a truncated episode must
# still bootstrap on V(s_T), a terminated one must not.
StepReturn = Tuple[
    chex.Array, environment.EnvState, jax.Array, jax.Array, jax.Array, dict
]


class GymnaxWrapper:
    """Base class for Gymnax wrappers."""

    def __init__(self, env: environment.Environment):
        self._env = env

    def __getattr__(self, name):
        # copy and pickle build the instance before ``_env`` is set and then
        # probe protocol dunders (``__setstate__``, ``__deepcopy__``):
        # forwarding ``_env`` would recurse forever, and forwarding a dunder
        # would run the inner env's protocol on the wrapper.
        if name == "_env" or (name.startswith("__") and name.endswith("__")):
            raise AttributeError(name)
        return getattr(self._env, name)

    @property
    def unwrapped(self) -> environment.Environment:
        if "unwrapped" not in dir(self._env):
            return self._env
        return self._env.unwrapped


class BraxWrapper:
    """Base class for the wrappers of a brax or MuJoCo Playground stack.

    A copy of ``brax.envs.base.Wrapper`` (brax 0.14.2, Apache-2.0) without
    its ``Env`` base class, so that Ajax imports brax only to build a brax
    env (brax comes with the ``brax`` extra).
    """

    def __init__(self, env):
        self.env = env

    def reset(self, rng: jax.Array) -> "State":
        return self.env.reset(rng)

    def step(self, state: "State", action: jax.Array) -> "State":
        return self.env.step(state, action)

    @property
    def observation_size(self):
        return self.env.observation_size

    @property
    def action_size(self) -> int:
        return self.env.action_size

    @property
    def unwrapped(self):
        return self.env.unwrapped

    @property
    def backend(self) -> str:
        return self.unwrapped.backend

    def __getattr__(self, name):
        if name == "__setstate__":
            raise AttributeError(name)
        return getattr(self.env, name)


# Keys under which the supported backends expose the pre-reset ("final")
# observation of a transition. Ajax's brax/playground stack writes
# ``final_obs`` (see :class:`FinalObsWrapper`); gymnax >= 1.0 writes
# ``final_observation``.
_FINAL_OBS_KEYS = ("final_obs", "final_observation")
# Where an observation normaliser keeps the pre-reset observation in the
# env's own units once it has normalised the final-observation keys.
RAW_FINAL_OBS_KEY = "raw_final_obs"
# Where an observation normaliser keeps a brax state's observation in the
# env's own units, the state's ``obs`` being the normalised one.
RAW_OBS_KEY = "raw_obs"
# Where a reward normaliser keeps the step's reward in the env's own units.
RAW_REWARD_KEY = "raw_reward"
# Where NonFiniteStepWrapper counts the non-finite steps of each env.
NON_FINITE_STEPS_KEY = "non_finite_steps"


class BinaryObservations(GymnaxWrapper):
    """An env whose observations are 0/1 channels though its space is
    declared float32 (gymnax's MinAtar games: Young and Tian, 2019, binary
    channels; gymnax builds a bool grid and casts it). The space says bool, so
    a replay keeps them in a byte (ajax.buffers.utils.stored_observation_dtype);
    the observations themselves are unchanged."""

    def observation_space(self, params) -> spaces.Box:
        space = self._env.observation_space(params)
        return spaces.Box(space.low, space.high, space.shape, jnp.bool_)


class ObservationWrapper(GymnaxWrapper):
    """A gymnax env whose observations are ``self.observation(obs)``: at
    reset, at every step, and for the pre-reset observation an episode end
    leaves in the info, which the agent reads as that transition's next
    observation. A wrapper changing only what reset and step return leaves
    that one as the env made it, and the agent then learns from two kinds
    of observations, with no error. A subclass that changes the
    observations' shape also defines ``observation_space``."""

    def observation(self, obs: jax.Array) -> jax.Array:
        raise NotImplementedError

    def reset(self, key, params=None):
        obs, state = self._env.reset(key, params)
        return self.observation(obs), state

    def step(self, key, state, action, params=None):
        obs, state, reward, terminated, truncated, info = self._env.step(
            key, state, action, params
        )
        info = {
            name: self.observation(value) if name in _FINAL_OBS_KEYS else value
            for name, value in info.items()
        }
        return self.observation(obs), state, reward, terminated, truncated, info


class FlattenObservationWrapper(GymnaxWrapper):
    """Flatten the observations of the environment."""

    def observation_space(self, params) -> spaces.Box:
        assert isinstance(
            self._env.observation_space(params),
            spaces.Box,
        ), "Only Box spaces are supported for now."
        return spaces.Box(
            low=self._env.observation_space(params).low,
            high=self._env.observation_space(params).high,
            shape=(np.prod(self._env.observation_space(params).shape),),
            dtype=self._env.observation_space(params).dtype,
        )

    @partial(jax.jit, static_argnums=(0,))
    def reset(
        self,
        key: chex.PRNGKey,
        params: Optional[environment.EnvParams] = None,
    ) -> Tuple[chex.Array, environment.EnvState]:
        obs, state = self._env.reset(key, params)
        obs = jnp.reshape(obs, (-1,))
        return obs, state

    @partial(jax.jit, static_argnums=(0,))
    def step(
        self,
        key: chex.PRNGKey,
        state: environment.EnvState,
        action: float,
        params: Optional[environment.EnvParams] = None,
    ) -> StepReturn:
        obs, state, reward, terminated, truncated, info = self._env.step(
            key, state, action, params
        )
        obs = jnp.reshape(obs, (-1,))
        # The pre-reset observation is written to `info` by the *inner* env, so
        # it escapes the flattening above. Ajax reads it back for the
        # truncation value-bootstrap, where an unflattened array would clash
        # with the flat `last_obs` carried through the rollout scan.
        info = {
            k: (jnp.reshape(v, (-1,)) if k in _FINAL_OBS_KEYS else v)
            for k, v in info.items()
        }
        return obs, state, reward, terminated, truncated, info

    def get_obs(
        self,
        state: environment.EnvState,
        params: Optional[environment.EnvParams] = None,
        key: Optional[chex.PRNGKey] = None,  # noqa: ARG002 -- gymnax's get_obs signature
    ) -> chex.Array:
        """Recompute the observation from state, flattened to match `reset`."""
        return jnp.reshape(self._env.get_obs(state, params), (-1,))


class ClipAction(GymnaxWrapper):
    """Clip a continuous action to the env's action space, or to ``[low,
    high]`` when given: gym's ``ClipAction``. PureJaxRL's, which this one
    descends from, clips to ``[-1, 1]`` and leaves reading the space as a
    TODO; ``[-1, 1]`` would make the top of a ``Box(0, 2)`` unreachable.
    Ajax's own steps map agent actions onto the box first
    (:func:`ajax.environments.utils.agent_action_to_env`), so here it is a
    guard for raw stepping (``interaction.step``)."""

    def __init__(self, env, low=None, high=None):
        super().__init__(env)
        self.low = None if low is None else jnp.array(low)
        self.high = None if high is None else jnp.array(high)

    def step(self, key, state, action, params=None):
        space = self._env.action_space(
            self.default_params if params is None else params
        )
        low = space.low if self.low is None else self.low
        high = space.high if self.high is None else self.high
        action = jnp.clip(action, low, high)
        return self._env.step(key=key, state=state, action=action, params=params)


class ClipActionBrax(BraxWrapper):
    """Clip an action to brax's action space, ``[-1, 1]`` (or ``[low, high]``)."""

    def __init__(self, env, low=-1.0, high=1.0):
        super().__init__(env)
        self.low = low
        self.high = high

    def step(self, state, action):
        action = jnp.clip(action, self.low, self.high)
        return self.env.step(state=state, action=action)


class InitialStateWrapper(GymnaxWrapper):
    """Override the plant's state at reset (an initial-condition distribution).

    ``init_state_fn(key, state, params) -> state`` receives the env's own
    reset state and returns the state to start from; the observation is
    recomputed with ``env.get_obs``. Use it to narrow (or fix) the initial
    conditions of a benchmark, e.g. the ``p(O)`` of a control meta-dataset
    (Busetto et al. 2024 keep it fixed at the nominal steady state).

    Every episode starts this way, the auto-reset ones included: gymnax's
    ``step`` auto-resets with the inner env's ``reset_env``, so ``step``
    applies ``init_state_fn`` to that reset state too (fields the inner step
    carries across its auto-reset stay as it left them). Under resets keyed
    by episode its key derives from the episode's start key
    (episode_draws_key).
    """

    def __init__(self, env, init_state_fn):
        super().__init__(env)
        self.init_state_fn = init_state_fn

    def reset(self, key, params=None):
        """Reset the inner env, then replace its state. The inner env gets
        the key whole, the initial state one derived from it, so the
        wrapper leaves the env's own draws as they were."""
        _, state = self._env.reset(key, params)
        start_key = derive_key(episode_draws_key(state, key), "initial_state")
        state = self.init_state_fn(start_key, state, params)
        return self._env.get_obs(state, params), state

    def step(self, key, state, action, params=None):
        """Step the inner env; where it auto-reset, replace the reset state."""
        obs, state, reward, terminated, truncated, info = self._env.step(
            key, state, action, params
        )
        done = jnp.logical_or(terminated, truncated)
        start_key = derive_key(episode_draws_key(state, key), "initial_state")
        start = self.init_state_fn(start_key, state, params)
        state = jax.tree.map(lambda s, x: jnp.where(done, s, x), start, state)
        obs = jnp.where(done, self._env.get_obs(start, params), obs)
        return obs, state, reward, terminated, truncated, info


def init_norm_info(
    batch_size: int, obs_shape: tuple, returns: bool = False
) -> NormalizationInfo:
    """Initialise running stats with leading axis ``batch_size``.

    The leading axis is *redundant* (online_normalize collapses it on
    every update, so rows carry identical values) but it is load-bearing
    for env-side callers: env-side stats live inside the env state
    pytree, which Brax's ``VmapWrapper`` vmaps over the n_envs axis.
    Shrinking the stats to ``(1, *)`` would break that vmap with a
    mismatched-axis error. Agent-side callers should pass
    ``batch_size=1`` instead (see ``init_agent_obs_norm``).
    """
    count = jnp.zeros((batch_size, 1))
    mean = jnp.zeros((batch_size, *obs_shape))
    mean_2 = jnp.zeros((batch_size, *obs_shape))
    var = jnp.zeros((batch_size, *obs_shape))
    return NormalizationInfo(
        var,
        count,
        mean,
        mean_2,
        returns=jnp.zeros((batch_size, 1)) if returns else None,
    )


def _fields(state: Any) -> dict:
    """A state's fields one level deep. A wrapper's nested env state stays
    a state; ``to_state_dict`` would turn it into a dict the inner env
    cannot step."""
    return {f.name: getattr(state, f.name) for f in dataclasses.fields(state)}


class _OnlineNormalization:
    """Online normalisation of an env's observations and rewards, the
    arithmetic the brax and gymnax normalisers below share; each says where
    its backend's reset and step keep the observation, the reward, the info
    and the statistics (``normalization_info``)."""

    mode: str

    def __init__(
        self,
        env: Any,
        train: bool = True,
        norm_info: Optional[EnvNormalizationInfo] = None,
        normalize_obs: bool = True,
        normalize_reward: bool = True,
        gamma: Optional[float] = None,
    ):
        super().__init__(env)  # type: ignore[call-arg]
        self.raw_columns = raw_obs_columns(env)
        self.train = train
        self.normalize_obs = normalize_obs
        self.normalize_reward = normalize_reward
        self.norm_info = norm_info
        self.gamma = gamma
        traced = self._trace_reset().shape
        # A brax stack's width is read off a traced reset
        # (get_state_action_shapes): the one trace serves both, since an MJX
        # reset takes about 0.7 s to trace, paid at every agent built on a
        # normalised env.
        self.obs_shape = (
            (traced[-1],) if self.mode == "brax" else get_state_action_shapes(env)[0]
        )
        self.batch_size = traced[0] if len(traced) > 1 else 1

    def _trace_reset(self) -> Any:
        """The inner reset's observation, traced, not run (shapes only)."""
        raise NotImplementedError

    def _initial_stats(self) -> EnvNormalizationInfo:
        """The statistics a reset starts from: the given ones (an
        observation's carry no discounted return), else zeros."""
        given: Any = self.norm_info
        if given is not None:
            return EnvNormalizationInfo(
                reward=given.reward if self.normalize_reward else None,
                obs=given.obs.replace(returns=None) if self.normalize_obs else None,
            )
        return EnvNormalizationInfo(
            reward=(
                init_norm_info(self.batch_size, (1,), returns=True)
                if self.normalize_reward
                else None
            ),
            obs=(
                init_norm_info(self.batch_size, self.obs_shape)
                if self.normalize_obs
                else None
            ),
        )

    def _normalize_obs(
        self, raw_obs: jax.Array, stats: Optional[NormalizationInfo], info: dict
    ) -> Tuple[jax.Array, Optional[NormalizationInfo], dict]:
        """The observation the agent sees, the updated statistics and the
        info entries normalising adds (see :meth:`_normalized_info`)."""
        if not self.normalize_obs:
            return raw_obs, stats, {}
        assert stats is not None
        obs, count, mean, mean_2, var = online_normalize(
            raw_obs,
            stats.count,
            stats.mean,
            stats.mean_2,
            train=self.train,
            raw_columns=self.raw_columns,
        )
        stats = NormalizationInfo(count=count, mean=mean, mean_2=mean_2, var=var)
        return obs, stats, self._normalized_info(info, stats)

    def _normalized_info(self, info: dict, stats: NormalizationInfo) -> dict:
        """The pre-reset observations an auto-reset stack leaves in its
        info, normalised as the step's observation was (they are the
        transition's next observation), and the raw one under
        ``RAW_FINAL_OBS_KEY`` for readers of the env's own units (a
        stateful expert)."""
        keys = [k for k in _FINAL_OBS_KEYS if k in info]
        out = {
            k: online_normalize(
                info[k],
                stats.count,
                stats.mean,
                stats.mean_2,
                train=False,
                raw_columns=self.raw_columns,
            )[0]
            for k in keys
        }
        if keys:
            out.update({RAW_FINAL_OBS_KEY: info[keys[0]]})
        return out

    def _normalize_reward(
        self, reward: jax.Array, done: jax.Array, stats: NormalizationInfo
    ) -> Tuple[jax.Array, NormalizationInfo]:
        """The reward divided by the running statistics, clipped to
        +-REWARD_CLIP, and those updated: the single-step reward's (gamma
        None), or SB3 VecNormalize's discounted return of the episode so
        far, R = r + gamma R, restarted after the episode's end (gymnasium's
        NormalizeReward restarts it at the end step instead)."""
        returns = reward.reshape(-1, 1)
        if self.gamma is not None:
            assert stats.returns is not None  # init_norm_info(returns=True)
            returns = returns + self.gamma * stats.returns
        normed, count, mean, mean_2, var = online_normalize(
            reward,
            stats.count,
            stats.mean,
            stats.mean_2,
            train=self.train,
            shift=False,  # Important: rewards shouldn't be mean-shifted
            returns=returns,
        )
        normed = jnp.clip(normed, -REWARD_CLIP, REWARD_CLIP)
        if jnp.ndim(normed) > 1 and normed.shape[-1] == 1:
            normed = normed.squeeze(-1)
        elif np.ndim(normed) > 1 and normed.shape[0] == 1:
            normed = normed.squeeze(0)
        stats = NormalizationInfo(
            count=count,
            mean=mean,
            mean_2=mean_2,
            var=var,
            returns=returns * (1 - done.reshape(-1, 1)),
        )
        return normed, stats

    def _normalize(
        self,
        raw_obs: jax.Array,
        info: dict,
        stats: EnvNormalizationInfo,
        reward: Optional[jax.Array] = None,
        done: Optional[jax.Array] = None,
    ) -> Tuple[jax.Array, Optional[jax.Array], EnvNormalizationInfo, dict]:
        """A reset's (no ``reward``) or a step's observation and reward
        normalised, the statistics updated and the info entries added."""
        obs, obs_stats, extra = self._normalize_obs(raw_obs, stats.obs, info)
        reward_stats = stats.reward
        if self.normalize_reward and reward is not None:
            extra.update({RAW_REWARD_KEY: reward})
            assert reward_stats is not None and done is not None
            reward, reward_stats = self._normalize_reward(reward, done, reward_stats)
        return (
            obs,
            reward,
            EnvNormalizationInfo(reward=reward_stats, obs=obs_stats),
            extra,
        )


class NormalizeVecObservationBrax(_OnlineNormalization, BraxWrapper):
    """Online normalisation of a brax / playground stack's observations and
    rewards. The statistics live in ``state.info["normalization_info"]``,
    and the info keeps the raw observation and reward (``RAW_OBS_KEY``,
    ``RAW_REWARD_KEY``): the state's own are the normalised ones."""

    mode = "brax"

    def _trace_reset(self) -> Any:
        return jax.eval_shape(self.env.reset, jax.random.PRNGKey(0)).obs

    def _with_stats(self, state: "State", norm_info, extra: dict, **fields) -> "State":
        info = {**state.info, **extra, "normalization_info": norm_info}
        return state.replace(info=info, **fields)

    def _normalize_obs(self, raw_obs, stats, info):
        obs, stats, extra = super()._normalize_obs(raw_obs, stats, info)
        if self.normalize_obs:
            # The state's obs is the normalised one, and an expert reads the
            # env's own units (interaction.get_raw_obs). A gymnax state
            # recomputes its observation from the env instead.
            extra = dict(extra)
            extra.update({RAW_OBS_KEY: raw_obs})
        return obs, stats, extra

    def reset(self, rng: jax.Array) -> "State":
        state = self.env.reset(rng)
        obs, _, norm_info, extra = self._normalize(
            state.obs, state.info, self._initial_stats()
        )
        if self.normalize_reward:
            # A brax state carries its info: the key exists from the reset.
            extra.update({RAW_REWARD_KEY: state.reward})
        return self._with_stats(state, norm_info, extra, obs=obs)

    def step(self, state: "State", action: jax.Array) -> "State":
        stats = state.info["normalization_info"]
        state = self.env.step(state, action)
        obs, reward, norm_info, extra = self._normalize(
            state.obs, state.info, stats, state.reward, state.done
        )
        return self._with_stats(state, norm_info, extra, obs=obs, reward=reward)


@cache
def _with_statistics(raw_state: type) -> type:
    """``raw_state`` with a ``normalization_info`` field, the state of an
    env under :class:`NormalizeVecObservationGymnax`: one class per inner
    state class. Built here, not kept on the wrapper, which pickle could
    then not save (it cannot name a class built inside a function)."""

    @struct.dataclass
    class NormalizedEnvState(raw_state):  # type: ignore[valid-type, misc]
        normalization_info: Optional[NormalizationInfo] = None

    return NormalizedEnvState


class NormalizeVecObservationGymnax(_OnlineNormalization, GymnaxWrapper):
    """Online normalisation of a gymnax env's observations and rewards. The
    statistics live in the env state, a subclass of the inner env's state
    class with a ``normalization_info`` field."""

    mode = "gymnax"

    def _trace_reset(self) -> Any:
        """Also the state class the statistics extend."""
        obs, state = jax.eval_shape(
            lambda key: self._env.reset(key, params=self._env.default_params),
            jax.random.PRNGKey(0),
        )
        self._raw_state: Any = type(state)
        return obs

    def _with_stats(self, env_state: Any, norm_info) -> Any:
        state_class = _with_statistics(self._raw_state)
        return state_class(**_fields(env_state), normalization_info=norm_info)

    def reset(self, key, params=None):
        obs, env_state = self._env.reset(key, params)
        obs, _, norm_info, _ = self._normalize(obs, {}, self._initial_stats())
        return obs, self._with_stats(env_state, norm_info)

    def step(self, *, state, action, params=None, key=None):
        if params is None:
            params = self._env.default_params
        raw_fields = dataclasses.fields(self._raw_state)
        raw_state = self._raw_state(
            **{f.name: getattr(state, f.name) for f in raw_fields}
        )
        obs, env_state, reward, terminated, truncated, info = self._env.step(
            key=key, state=raw_state, action=action, params=params
        )
        obs, reward, norm_info, extra = self._normalize(
            obs,
            info,
            state.normalization_info,
            reward,
            jnp.logical_or(terminated, truncated),
        )
        env_state = self._with_stats(env_state, norm_info)
        return obs, env_state, reward, terminated, truncated, {**info, **extra}


#: Where an env whose resets are keyed by episode keeps each env's episode
#: root key and its episode's index: fields of a gymnax env's state
#: (EpisodeKeyedAutoResetWrapper), entries of a brax state's info
#: (FreshAutoResetWrapper). A checkpoint holding them was saved with them.
EPISODE_ROOT_KEY, EPISODE_INDEX_KEY = "episode_root", "episode_index"


def episode_start_key(root: jax.Array, index: jax.Array) -> jax.Array:
    """The key episode index of an env starts on (PEGASUS's fixed scenarios,
    Ng and Jordan 2000): the same whatever came before it. The episode's
    step t draws on fold_index(fold_index(root, index), t)."""
    return derive_key(fold_index(root, index), "episode_start")


def episode_draws_key(state: Any, key: jax.Array) -> jax.Array:
    """The key a wrapper's own draws at an episode's start derive from: the
    episode's start key where the state's env keys its resets by episode,
    so they too are the same whatever came before; else the call's key."""
    root = getattr(state, EPISODE_ROOT_KEY, None)
    if root is None:
        return key
    return episode_start_key(root, getattr(state, EPISODE_INDEX_KEY))


@cache
def _with_episode_counters(raw_state: type) -> type:
    """raw_state with its episode's root key, index and step; a subclass, so
    the env's own fields read as before (built here for pickle, as
    _with_statistics)."""

    @struct.dataclass
    class EpisodeKeyedEnvState(raw_state):  # type: ignore[valid-type, misc]
        episode_root: Optional[jax.Array] = None
        episode_index: Optional[jax.Array] = None
        episode_step: Optional[jax.Array] = None

    return EpisodeKeyedEnvState


class EpisodeKeyedAutoResetWrapper(GymnaxWrapper):
    """gymnax's auto-reset keyed by episode, directly over a gymnax env. A
    reset derives the env's episode root from its key ("episodes"); episode
    k starts on episode_start_key(root, k) and its step t draws on
    fold_index(fold_index(root, k), t), so it starts and draws alike
    whatever the actions, updates and extensions before it (PEGASUS, Ng and
    Jordan 2000). The step's own key reaches only the wrappers above.

    step is gymnax 1.0.1's Environment.step but for the split of its key:
    the next start, evaluated at every step as gymnax's is, draws on one key
    per episode. An env with its own step or reset is refused, since this
    wrapper would bypass it."""

    def __init__(self, env: environment.Environment):
        super().__init__(env)
        for method in ("step", "reset"):
            if getattr(type(env), method) is not getattr(
                environment.Environment, method
            ):
                raise ValueError(
                    f"{type(env).__name__} has a {method} of its own, which"
                    " Ajax's episode-keyed resets would bypass. Build it"
                    " without them and pass the agent that environment: env,"
                    " env_params = build_env_from_id(env_id, n_envs=...,"
                    " episode_keys=False) (ajax.environments.create), then"
                    " Agent(env, env_params=env_params, n_envs=...); for an"
                    " env you built, with_episode_keys(env, on=False). Its"
                    " episodes then start on gymnax's own keys (see"
                    " 'Episode keys' in the environments guide)."
                )
        _, state = jax.eval_shape(
            lambda key: env.reset_env(key, env.default_params), jax.random.PRNGKey(0)
        )
        self._raw_state: Any = type(state)

    def _keyed(self, state: Any, root: jax.Array, index: Any, step: Any) -> Any:
        keyed_class = _with_episode_counters(self._raw_state)
        return keyed_class(
            **_fields(state),
            episode_root=root,
            episode_index=jnp.asarray(index, jnp.int32),
            episode_step=jnp.asarray(step, jnp.int32),
        )

    def _unkeyed(self, state: Any) -> Any:
        raw_fields = dataclasses.fields(self._raw_state)
        return self._raw_state(**{f.name: getattr(state, f.name) for f in raw_fields})

    # Jitted, as gymnax's step and reset are: compiled alike, the env's
    # dynamics round alike.
    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key, params=None):
        if params is None:
            params = self._env.default_params
        root = derive_key(key, "episodes")
        obs, state = self._env.reset_env(episode_start_key(root, 0), params)
        return obs, self._keyed(state, root, 0, 0)

    @partial(jax.jit, static_argnums=(0,))
    def step(self, key, state, action, params=None):
        del key  # the dynamics draw on the episode's keys
        if params is None:
            params = self._env.default_params
        root, index = state.episode_root, state.episode_index
        step_key = fold_index(fold_index(root, index), state.episode_step)
        obs_stepped, stepped, reward, terminated, info = self._env.step_env(
            step_key, self._unkeyed(state), action, params
        )
        truncated = self._env.is_truncated(stepped, params)
        done = jnp.logical_or(terminated, truncated)
        # A deliberate workaround for XLA's GPU fusion, not a change of maths.
        # The barrier makes the next start's key a value of its own. Without
        # it, XLA hashed the key inside the fusion that writes the next
        # state, so the fusion that builds the next observation had to wait
        # for that write while still reading the old state. Each step of a
        # rollout scan then copied the env state and its episode index (six
        # copies on CartPole). XLA's CPU programs had no such copies.
        next_start = jax.lax.optimization_barrier(episode_start_key(root, index + 1))
        obs_reset, reset = self._env.reset_env(next_start, params)
        stepped = self._keyed(stepped, root, index, state.episode_step + 1)
        reset = self._keyed(reset, root, index + 1, 0)
        next_state = jax.tree.map(
            lambda x, y: jax.lax.select(done, x, y), reset, stepped
        )
        obs = jax.tree.map(
            lambda x, y: jax.lax.select(done, x, y), obs_reset, obs_stepped
        )
        info = {
            **info,
            "terminated": terminated,
            "truncated": truncated,
            "final_observation": obs_stepped,
        }
        return obs, next_state, reward, terminated, truncated, info


def get_wrappers(mode: str = "gymnax"):
    if mode == "gymnax":
        return ClipAction, NormalizeVecObservationGymnax
    return ClipActionBrax, NormalizeVecObservationBrax


def split(x):
    return jax.random.split(x)[0]


class AutoResetWrapper(BraxWrapper):
    """Automatically resets Brax envs that are done, sampling a new random seed for initialization at each reset. This seed is propagated through info["rng"]

    Ajax's brax stack with episode_keys=False, as before episode keys
    (FreshAutoResetWrapper keys them).

    By default the reset is evaluated only on steps where some env is done,
    inside a ``lax.while_loop`` (see :func:`_call_if_any`), and skipped on
    the others. Rollouts stay differentiable with respect to the actions,
    the policy parameters and the env state, none of which the reset depends
    on, and forward mode (``jax.jvp``) works with respect to anything. What
    reverse mode cannot do is differentiate *through the reset itself*, with
    respect to something it depends on (e.g. physics parameters of the env):
    ``jax.grad`` then raises "Reverse-mode differentiation does not work for
    lax.while_loop" at trace time. ``differentiable_reset=True`` evaluates
    the reset on every step instead and keeps the result only for done envs,
    which reverse mode can cross, at the cost of a reset per step.
    """

    def __init__(self, env: BraxWrapper, differentiable_reset: bool = False):
        super().__init__(env)
        self.differentiable_reset = differentiable_reset
        self.n_envs = jax.eval_shape(env.reset, jax.random.PRNGKey(0)).obs.shape[0]

    def reset(self, rng: jax.Array) -> "State":
        state = self.env.reset(rng)
        state.info["rng"] = jnp.tile(rng, (self.n_envs, 1))
        return state

    def _initial_state(self, rng: jax.Array):
        """Pipeline state and observation of every env after a reset keyed by
        ``rng``."""
        state = self.env.reset(rng)
        return state.pipeline_state, state.obs

    @staticmethod
    def _advance(rng: jax.Array) -> Tuple[jax.Array, jax.Array]:
        """``_call_if_any``'s key advance: the reset is keyed by the seed's
        next value itself, as ``step`` stores it."""
        rng = split(rng)
        return rng, rng

    def step(self, state: "State", action: jax.Array) -> "State":
        if "steps" in state.info:
            steps = state.info["steps"]
            steps = jnp.where(state.done, jnp.zeros_like(steps), steps)
            state.info.update(steps=steps)

        state = state.replace(done=jnp.zeros_like(state.done))
        state = self.env.step(state, action)
        # The seed advances only on steps where at least one env is done. The
        # done envs restart from a batched reset keyed by the new seed, in
        # which VmapWrapper gives every env its own sub-key.
        rng = state.info["rng"][0]
        new_rng = jnp.where(state.done.any(), split(rng), rng)
        if self.differentiable_reset:
            first_pipeline_state, first_obs = self._initial_state(new_rng)
        else:
            # The same reset, keyed by new_rng too: the loop advances rng to
            # it (see _advance and _call_if_any on why the loop must).
            first_pipeline_state, first_obs = _call_if_any(
                state.done, self._initial_state, rng, advance=self._advance
            )
        # The seed is tiled to the batch size so that info entries keep a
        # leading env axis; only row 0 is read.
        state.info["rng"] = jnp.tile(new_rng, (self.n_envs, 1))

        def where_done(x, y):
            return jnp.where(per_env(state.done, x), x, y)

        pipeline_state = jax.tree.map(
            where_done, first_pipeline_state, state.pipeline_state
        )
        obs = where_done(first_obs, state.obs)
        return state.replace(pipeline_state=pipeline_state, obs=obs)


class BatchRngWrapper(BraxWrapper):
    """Splits an unbatched PRNG key into n_envs keys on reset.

    Playground's `BraxAutoResetWrapper.reset` (and `FreshAutoResetWrapper.reset`)
    assumes `rng` is already shape (n_envs, 2) so it can
    `jax.vmap(jax.random.split)(rng)`. Ajax callers pass a single unbatched
    key, so this adapter bridges the two conventions.
    """

    def __init__(self, env, n_envs: int):
        super().__init__(env)
        self.n_envs = n_envs

    def reset(self, rng):
        if rng.ndim == 1:
            rng = jax.random.split(rng, self.n_envs)
        return self.env.reset(rng)


class WarpCapacityWrapper(BraxWrapper):
    """Stops a run whose MuJoCo Warp physics ran out of room.

    MuJoCo Warp keeps one contact buffer for every world of a batch (all the
    seeds and envs stepped at once), sized when the task makes its data
    (``naconmax``), one buffer for the geom pairs its convex (GJK/EPA)
    collision code handles (``naccdmax``), and room for ``njmax`` constraint
    rows in each world. A step needing more drops the rest, prints a warning
    and goes on with wrong physics: a body sinks through the floor. This
    raises instead, after each reset and step, from Warp's own counters,
    which describe the step's last physics substep, and from its convex
    overflow flag, which no counter shows. Goes directly over a raw Warp env.
    """

    def reset(self, rng: jax.Array) -> "State":
        state = self.env.reset(rng)
        _check_warp_capacity(state.data)
        return state

    def step(self, state: "State", action: jax.Array) -> "State":
        next_state = self.env.step(state, action)
        _check_warp_capacity(next_state.data)
        return next_state


def _check_warp_capacity(data: Any) -> None:
    from mujoco.mjx.third_party.mujoco_warp import OverflowType

    warp = data._impl  # MJX's MuJoCo Warp fields: its counters and capacities
    contacts = jnp.maximum(warp.nacon, warp.ncollision)
    # Each world's overflow flags last until its next reset.
    convex_dropped = jnp.any(warp.overflow & int(OverflowType.CCD))
    over = (
        (jnp.max(contacts) > warp.naconmax)
        | (jnp.max(warp.nefc) > warp.njmax)
        | convex_dropped
    )

    def report(pending: jax.Array) -> jax.Array:
        jax.debug.callback(
            _raise_on_overflow,
            contacts,
            warp.naconmax,
            warp.nefc,
            warp.njmax,
            convex_dropped,
            warp.naccdmax,
        )
        return jnp.zeros_like(pending)

    # A host callback on every step cost SAC 38% of its speed and PPO 63%.
    # Its while_loop runs it only on a step that overflowed: batched, a
    # while_loop iterates while any element's predicate holds (_call_if_any).
    jax.lax.while_loop(lambda pending: pending, report, over)


def _raise_on_overflow(
    contacts, contact_room, rows, row_room, convex_dropped, convex_room
) -> None:
    if np.any(convex_dropped):
        raise ValueError(
            "MuJoCo Warp dropped convex collisions: a step had more geom pairs"
            " for its convex (GJK/EPA) collision code than the"
            f" {np.min(convex_room)} slots every world of the batch shares."
            " Step fewer seeds and envs at once, or use physics='jax'."
        )
    if np.max(contacts) > np.min(contact_room):
        raise ValueError(
            f"MuJoCo Warp dropped contacts: a step needed {np.max(contacts)}"
            f" contact slots, and the buffer every world of the batch shares"
            f" holds {np.min(contact_room)}. Step fewer seeds and envs at"
            " once, or use physics='jax'."
        )
    if np.max(rows) > np.min(row_room):
        raise ValueError(
            f"MuJoCo Warp dropped constraints: a world needed {np.max(rows)}"
            f" constraint rows and has room for {np.min(row_room)}. Use"
            " physics='jax'."
        )


class NonFiniteStepWrapper(BraxWrapper):
    """Ends the episode of a step that left the simulator non-finite.

    A deliberate workaround for a physics bug, not a fix of it. On Playground's
    humanoid (5 ms steps, eulerdamp off), a hard impact can push a hip to gimbal
    lock, where explicit joint damping multiplies a speed by -1.5 per step and
    the state runs away to NaN. C MuJoCo catches this and resets; MJX does not,
    and one NaN reward or final observation then turns every parameter NaN: a
    value dropped at an episode's end is multiplied by 0, and NaN times 0 is NaN.

    Such a step ends as a termination: reward 0, the observation its action was
    taken from as the final one (only ever multiplied by 0), metrics 0. The
    auto-reset restarts the physics, and each env counts these steps over the
    run. Goes directly over the raw env: EpisodeWrapper then reads this ``done``
    for its time limit, and its ``*= (1 - done)`` would keep a NaN metric for
    ever.
    """

    def reset(self, rng: jax.Array) -> "State":
        state = self.env.reset(rng)
        state.info[NON_FINITE_STEPS_KEY] = jnp.zeros((), jnp.int32)
        return state

    def step(self, state: "State", action: jax.Array) -> "State":
        next_state = self.env.step(state, action)
        finite = jnp.isfinite(next_state.obs).all() & jnp.isfinite(next_state.reward)
        count = state.info[NON_FINITE_STEPS_KEY] + (~finite).astype(jnp.int32)
        return next_state.replace(
            obs=jnp.where(finite, next_state.obs, state.obs),
            reward=jnp.where(finite, next_state.reward, 0.0),
            done=jnp.where(finite, next_state.done, 1.0),
            metrics=jax.tree.map(
                lambda metric: jnp.where(finite, metric, 0), next_state.metrics
            ),
            info={**next_state.info, NON_FINITE_STEPS_KEY: count},
        )


class FinalObsWrapper(BraxWrapper):
    """Stashes state.obs in state.info['final_obs'] on every reset/step.

    Place this directly below an auto-reset wrapper in the stack. The auto-reset
    wrapper overwrites state.obs with the reset observation on `done`, so
    without this the pre-reset observation is lost — breaking correct value
    bootstrapping on truncation (PPO/SAC need V(s_T) at truncation, not
    V(s_reset)). With this wrapper, downstream code can read
    state.info['final_obs'] to recover the terminal observation.

    Backend-agnostic: duck-typed passthrough that works for both brax State
    and mujoco_playground State (both expose `.obs` and `.info`).
    """

    def reset(self, rng):
        state = self.env.reset(rng)
        state.info["final_obs"] = state.obs
        return state

    def step(self, state, action):
        state = self.env.step(state, action)
        state.info["final_obs"] = state.obs
        return state


def _split_each(keys: jax.Array) -> Tuple[jax.Array, jax.Array]:
    """Split every key of an ``(n, 2)`` batch; returns two ``(n, 2)`` batches."""
    pairs = jax.vmap(jax.random.split)(keys)
    return pairs[:, 0], pairs[:, 1]


def _call_if_any(
    pred: jax.Array,
    fn: Callable[[jax.Array], Any],
    keys: jax.Array,
    advance: Callable[[jax.Array], Tuple[jax.Array, jax.Array]] = _split_each,
):
    """Return ``fn(subkeys)`` if any element of ``pred`` is set, else zeros of
    the same structure -- evaluating ``fn`` at most once, and not at all when
    no element is set, including under ``jax.vmap``.

    ``advance(keys)`` returns ``(next_keys, subkeys)``. By default ``keys`` is
    an ``(n, 2)`` batch of PRNG keys and ``advance`` splits each of them.

    Why a ``while_loop`` and not a ``lax.cond``: Ajax always vmaps training
    over seeds, so a predicate computed from the env state is batched, and a
    ``cond`` with a batched predicate lowers to ``select``, which evaluates
    the branch on every call. A batched ``while_loop`` instead keeps
    iterating while *any* element's predicate holds, so here it runs its
    body once when some element needs it and skips it otherwise; elements
    whose own predicate is false keep the zeros.

    The keys travel in the loop carry and the body advances them. This is
    load-bearing: were ``fn`` to close over constant keys, its whole
    computation would be loop-invariant and XLA's while-loop invariant code
    motion would hoist it out of the loop, evaluating it unconditionally
    again (measured on CheetahRun: the same cost as resetting every step).
    So ``next_keys`` must differ from ``keys``, as any split's output does.
    """
    zeros = jax.tree.map(
        lambda s: jnp.zeros(s.shape, s.dtype),
        jax.eval_shape(lambda k: fn(advance(k)[1]), keys),
    )

    def body(carry):
        _, loop_keys, _ = carry
        loop_keys, subkeys = advance(loop_keys)
        return jnp.zeros((), dtype=bool), loop_keys, fn(subkeys)

    _, _, out = jax.lax.while_loop(
        lambda carry: carry[0], body, (jnp.any(pred), keys, zeros)
    )
    return out


class FreshAutoResetWrapper(BraxWrapper):
    """Auto-resets a batched mujoco_playground or brax env to a *fresh*
    initial state.

    Drop-in replacement for playground's ``BraxAutoResetWrapper`` in Ajax's
    playground stack (EpisodeWrapper, VmapWrapper, FinalObsWrapper, this,
    BatchRngWrapper; see ``ajax.environments.create``), and for
    AutoResetWrapper in its brax stack under episode keys. With its default
    ``full_reset=False``, upstream caches each env's first reset and restarts
    every later episode from it, so a whole run sees only ``n_envs`` initial
    conditions, whereas dm_control draws a new one per episode. Upstream's
    ``full_reset=True`` does draw new ones, but it (a) evaluates a full reset
    on every step (on CheetahRun, whose reset runs a 200-step stabilisation,
    ~180x the cost of a step) and (b) replaces the whole ``info`` of done
    envs with the reset's, which zeroes ``truncation``, ``episode_done`` and
    ``episode_metrics`` and overwrites ``final_obs`` with the reset
    observation, breaking the V(s_T) bootstrap at truncation.

    On a step where some env is done, this wrapper draws a fresh batched
    reset (computed only on such steps, see :func:`_call_if_any`) and gives
    each done env, from it:

    * ``data`` (a brax state's ``pipeline_state``) and ``obs``, but for the
      arrays the physics keeps for the whole batch of envs (MuJoCo Warp's
      contact buffer and counters), which belong to no env and pass through;
    * the ``info`` entries produced by the base environment's own ``reset``,
      i.e. its per-episode state (its rng, task targets, ...).

    Everything else describes the transition just taken and passes through:
    ``reward``, ``done``, ``metrics``, and the bookkeeping that the wrappers
    below write into ``info`` on every step (EpisodeWrapper's ``steps``,
    ``truncation`` and ``episode_*``; FinalObsWrapper's ``final_obs``).

    With ``episode_keys`` (the default) env i's k-th episode starts on
    episode_start_key(root_i, k), as under EpisodeKeyedAutoResetWrapper;
    without, on its key split at every step, as before them.

    ``differentiable_reset=True`` evaluates the reset on every step instead,
    for reverse-mode gradients through the reset itself; see
    :class:`AutoResetWrapper`.
    """

    _RNG_KEY = "fresh_auto_reset_rng"

    def __init__(
        self, env, differentiable_reset: bool = False, episode_keys: bool = True
    ):
        super().__init__(env)
        self.differentiable_reset = differentiable_reset
        self.episode_keys = episode_keys

    @cached_property
    def _base_reset(self) -> Any:
        """The base environment's own reset of one env (shape-only).

        Its key is made inside eval_shape. The step reads this first while
        it is traced, and a key made outside would leave its ops in that
        trace only: the first program traced would differ from the later
        ones, and the one-program sweep's check, which compares two traces,
        refused every field."""
        return jax.eval_shape(lambda: self.unwrapped.reset(jax.random.PRNGKey(0)))

    @cached_property
    def _episode_info_keys(self) -> Tuple[str, ...]:
        """``info`` keys of the base environment's own reset."""
        return tuple(self._base_reset.info)

    def reset(self, rng: jax.Array):
        """``rng``: one key per env, shape ``(n_envs, 2)``."""
        if not self.episode_keys:
            rng, key = _split_each(rng)
            state = self.env.reset(key)
            state.info[self._RNG_KEY] = rng
            return state
        roots = jax.vmap(lambda key: derive_key(key, "episodes"))(rng)
        first = jnp.zeros(rng.shape[:1], jnp.int32)
        state = self.env.reset(_episode_start_keys(roots, first))
        state.info[EPISODE_ROOT_KEY] = roots
        state.info[EPISODE_INDEX_KEY] = first
        return state

    def step(self, state, action: jax.Array):
        if "steps" in state.info:
            # EpisodeWrapper's step counter restarts with the new episode.
            steps = jnp.where(state.done, 0, state.info["steps"])
            state = state.replace(info={**state.info, "steps": steps})
        state = state.replace(done=jnp.zeros_like(state.done))
        state = self.env.step(state, action)

        done = state.done.astype(bool)
        info = dict(state.info)
        if self.episode_keys:
            roots, index = info[EPISODE_ROOT_KEY], info[EPISODE_INDEX_KEY]
            info[EPISODE_INDEX_KEY] = jnp.where(done, index + 1, index)

            def next_starts(indices: jax.Array) -> Tuple[jax.Array, jax.Array]:
                # The loop carries the indices and advances them, so the
                # reset depends on its carry and is not hoisted out of it.
                return indices + 1, _episode_start_keys(roots, indices + 1)

            if self.differentiable_reset:
                fresh = self.env.reset(next_starts(index)[1])
            else:
                fresh = _call_if_any(done, self.env.reset, index, next_starts)
        else:
            rng, key = _split_each(info[self._RNG_KEY])
            info[self._RNG_KEY] = rng
            if self.differentiable_reset:
                fresh = self.env.reset(_split_each(key)[1])
            else:
                fresh = _call_if_any(done, self.env.reset, key)

        def where_done(new, old):
            return jnp.where(per_env(done, old), new, old)

        for name in self._episode_info_keys:
            info[name] = jax.tree.map(where_done, fresh.info[name], info[name])

        def where_done_per_env(new, old, one_env):
            # MuJoCo Warp keeps its contact buffer and counters for the whole
            # batch of envs, not one per env: such an array has the rank it
            # has for one env. The next step recomputes them before reading
            # them, so the stepped state's pass through.
            if old.ndim == one_env.ndim:
                return old
            return where_done(new, old)

        field = "data" if hasattr(state, "data") else "pipeline_state"  # brax's
        physics = jax.tree.map(
            where_done_per_env,
            getattr(fresh, field),
            getattr(state, field),
            getattr(self._base_reset, field),
        )
        return state.replace(
            obs=jax.tree.map(where_done, fresh.obs, state.obs),
            info=info,
            **{field: physics},
        )


_episode_start_keys = jax.vmap(episode_start_key)


class TerminatedTruncatedWrapper(GymnaxWrapper):
    """Split a time-limit-inclusive terminal flag back into terminated/truncated.

    Stock gymnax >= 1.0 environments already return the two flags apart, so
    they do **not** need this wrapper. It is for third-party environments that
    subclass gymnax's ``Environment`` but whose ``step_env`` still reports the
    pre-1.0 ``done = terminated | truncated``, which gymnax's base ``step``
    hands back in the ``terminated`` slot. Left unwrapped, such an env makes
    every time-limit truncation look like a natural termination, so PPO/SAC
    drop the ``V(s_T)`` bootstrap and silently underestimate the value of
    long-running states.

    The time limit is the ``truncated`` flag gymnax's base ``step`` reports:
    it is computed from the pre-reset state, whereas the returned state has
    already been auto-reset (``time == 0``) at the limit.
    """

    def __init__(self, env):
        super().__init__(env)

    def step(
        self,
        key,
        state: environment.EnvState,
        action,
        params: environment.EnvParams = None,
    ) -> StepReturn:
        if params is None:
            params = self._env.default_params
        obs, state, reward, done, truncated, info = self._env.step(
            key, state, action, params
        )
        terminated = jnp.logical_and(
            jnp.asarray(done, dtype=bool), jnp.logical_not(truncated)
        )
        return obs, state, reward, terminated, truncated, info


#: Where an env reports the reward its own sensors give (MeasuredRewardWrapper).
MEASURED_REWARD_KEY = "measured_reward"


def _reports_measured_reward(env: Any) -> bool:
    """Whether a step of the gymnax env env reports it, read without running."""
    params = getattr(env, "default_params", None)
    if params is None:
        return False

    def info(key: jax.Array) -> dict:
        _, state = env.reset(key, params)
        return env.step(key, state, env.action_space(params).sample(key), params)[-1]

    return MEASURED_REWARD_KEY in jax.eval_shape(info, jax.random.PRNGKey(0))


class MeasuredRewardWrapper(GymnaxWrapper):
    """Trains on what a plant can compute from its own sensors: each step's
    reward is the env's ``info["measured_reward"]``, so the replay, every
    rollout before training and any reward normaliser read it. Keep it over
    any wrappers of yours: evaluation strips it with Ajax's own layers
    (strip_ajax_wrappers), which stop at the first of yours, and so reports
    the true reward. An env that reports no measured reward is refused."""

    def __init__(self, env: Any):
        super().__init__(env)
        if not _reports_measured_reward(env):
            raise ValueError(
                f"{type(env).__name__} reports no"
                f' info["{MEASURED_REWARD_KEY}"] to train on.'
            )

    def step(self, key, state, action, params=None):
        obs, state, _, terminated, truncated, info = self._env.step(
            key, state, action, params
        )
        reward = info[MEASURED_REWARD_KEY]
        return obs, state, reward, terminated, truncated, info


class ObservationNoiseWrapper(GymnaxWrapper):
    """Sensor noise on a gymnax env's observations, ``obs + sigma * scale *
    N(0, I)``, drawn afresh at every reset and step from a key folded off
    the call's own (the env's own draws are unchanged).

    The pre-reset observation an episode end leaves in the info gets the
    step's draw, so a transition's next observation is the one the agent
    then sees. ``scale`` is a scalar or one value per dimension (e.g. the
    observations' standard deviations). ``get_obs`` stays the state's
    noiseless observation, which an expert reads
    (``interaction.get_raw_obs``).
    """

    def __init__(self, env, sigma: float, scale: Any = 1.0):
        super().__init__(env)
        self.sigma = sigma
        self.scale = scale

    def _noise(self, key: jax.Array, obs: jax.Array) -> jax.Array:
        draw = jax.random.normal(derive_key(key, "observation_noise"), jnp.shape(obs))
        return self.sigma * jnp.asarray(self.scale) * draw

    def reset(self, key, params=None):
        obs, state = self._env.reset(key, params)
        return obs + self._noise(key, obs), state

    def step(self, key, state, action, params=None):
        obs, state, reward, terminated, truncated, info = self._env.step(
            key, state, action, params
        )
        noise = self._noise(key, obs)
        info = {k: v + noise if k in _FINAL_OBS_KEYS else v for k, v in info.items()}
        return obs + noise, state, reward, terminated, truncated, info


class ObservationNoiseWrapperBrax(BraxWrapper):
    """:class:`ObservationNoiseWrapper` for a batched brax / playground stack
    (above its ``VmapWrapper``, as ``build_env_from_id`` builds it). Its
    step takes no key: the wrapper's own lives in the state's info, tiled
    over the envs (row 0 is read), and is split at every reset and step."""

    _RNG_KEY = "obs_noise_rng"

    def __init__(self, env, sigma: float, scale: Any = 1.0):
        super().__init__(env)
        self.sigma = sigma
        self.scale = scale

    def _noisy(self, state: "State", key: jax.Array) -> "State":
        key, draw = jax.random.split(key)
        noise = jax.random.normal(draw, state.obs.shape)
        noise = self.sigma * jnp.asarray(self.scale) * noise
        info = {
            k: v + noise if k in _FINAL_OBS_KEYS else v for k, v in state.info.items()
        }
        info[self._RNG_KEY] = jnp.tile(key, (state.obs.shape[0], 1))
        return state.replace(obs=state.obs + noise, info=info)

    def reset(self, rng: jax.Array) -> "State":
        return self._noisy(self.env.reset(rng), derive_key(rng, "observation_noise"))

    def step(self, state: "State", action: jax.Array) -> "State":
        key = state.info[self._RNG_KEY][0]
        return self._noisy(self.env.step(state, action), key)

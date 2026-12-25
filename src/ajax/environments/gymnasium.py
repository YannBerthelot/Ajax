"""Gymnasium environments, stepped in Python from Ajax's compiled training.

Ajax compiles the environment and the agent into one program, which is why it
trains on JAX environments. A Gymnasium environment steps in Python instead:
``GymnasiumEnv`` gives it gymnax's interface, so every agent trains on it
unchanged, and its ``reset`` and ``step`` leave the compiled program through
``jax.experimental.io_callback`` (JAX's callback for code with side effects,
which the compiler never skips, merges or repeats). EnvPool's XLA interface
steps its C++ environments from compiled code the same way.

One Python call steps every copy: a ``custom_vmap`` rule flattens each
``vmap`` around the callback into one batch, and a copy's place in that batch
is its slot in the pool of Gymnasium environments. JAX cannot batch such a
callback inside a ``lax.cond``, where Ajax's training runs its evaluations, so
the seeds of a run train one after another (``ajax.agents.base``).

The pool lives in Python, outside the JAX state: evaluation steps copies of
its own (:func:`with_own_copies`), gradients cannot flow through a step, and
resets follow each copy's own Gymnasium generator, seeded at its reset from
the run's key, rather than Ajax's episode keys. A train call ends by saving
what each training copy's next step reads into its state's ``saved`` bytes
(:func:`with_copies_saved`), and a resume puts it back first
(:func:`restore_copies`), so a run cut, saved and resumed computes the uncut
run: its wrappers' counters (TimeLimit's elapsed steps), its generator, the
MuJoCo model's numbers that differ from the model ``make`` builds (Meta-World's
resets move bodies and sites in the model), and the MuJoCo simulator's
integration state with the step that led there, replayed so that the
quantities MuJoCo derives from it are the uncut run's too (Ant's reward reads
its torso position before stepping).
"""

import copy
import dataclasses
import pickle
from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, Optional

import gymnasium
import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from gymnax.environments import environment, spaces
from jax.custom_batching import custom_vmap
from jax.experimental import io_callback

from ajax.environments.create import _EnvBuild
from ajax.environments.utils import get_raw_env
from ajax.user_warnings import warn_user


class PythonEnvironmentWarning(UserWarning):
    """A Gymnasium environment steps in Python, outside the compiled training."""


@dataclass(frozen=True)
class JaxCounterpart:
    """A JAX task close to a Gymnasium one, and what differs between them."""

    backend: str
    env_ids: tuple[str, ...]
    differences: str


_BRAX_PHYSICS = "Brax's own physics (Euler steps, fewer colliding bodies)"
_SAME_ON_MJX = "the same task, model and rules, stepped by MJX in JAX"
_SAME_ON_MJX_NEWTON = (
    f"{_SAME_ON_MJX}, with the Newton solver where the model asks for PGS,"
    " which MJX lacks"
)
_DM_CONTROL = (
    "a DeepMind Control task: another model, a reward between 0 and 1, no early"
    " termination"
)
# The Gymnasium task each entry was compared with, and its closest JAX tasks.
# Read in the source of Gymnasium 1.2.0, Brax 0.14.2, MuJoCo Playground 0.2 and
# gymnax 1.0.1: tasks of the same name do not share the same rules.
# fmt: off
COUNTERPARTS: dict[str, tuple[str, tuple[JaxCounterpart, ...]]] = {
    "HalfCheetah": ("HalfCheetah-v5", (
        JaxCounterpart("Ajax", ("mujoco:HalfCheetah-v5",), _SAME_ON_MJX),
        JaxCounterpart("Brax", ("halfcheetah",), f"same reward, observation and reset; {_BRAX_PHYSICS}"),
        JaxCounterpart("MuJoCo Playground", ("CheetahRun",), _DM_CONTROL),
    )),
    "Hopper": ("Hopper-v5", (
        JaxCounterpart("Ajax", ("mujoco:Hopper-v5",), _SAME_ON_MJX),
        JaxCounterpart("Brax", ("hopper",), f"same reward weights and health ranges; {_BRAX_PHYSICS}; the healthy reward is also paid on the step that ends the episode"),
        JaxCounterpart("MuJoCo Playground", ("HopperHop", "HopperStand"), _DM_CONTROL),
    )),
    "Walker2d": ("Walker2d-v5", (
        JaxCounterpart("Ajax", ("mujoco:Walker2d-v5",), _SAME_ON_MJX),
        JaxCounterpart("Brax", ("walker2d",), f"same reward weights and health ranges; {_BRAX_PHYSICS}; the healthy reward is also paid on the step that ends the episode"),
        JaxCounterpart("MuJoCo Playground", ("WalkerWalk", "WalkerRun"), _DM_CONTROL),
    )),
    "Ant": ("Ant-v5", (
        JaxCounterpart("Ajax", ("mujoco:Ant-v5",), _SAME_ON_MJX),
        JaxCounterpart("Brax", ("ant",), f"no contact cost; 27 observations instead of 105; {_BRAX_PHYSICS}"),
    )),
    "Humanoid": ("Humanoid-v5", (
        JaxCounterpart("Ajax", ("mujoco:Humanoid-v5",), _SAME_ON_MJX_NEWTON),
        JaxCounterpart("Brax", ("humanoid",), f"no contact cost; other observations (244 instead of 348); {_BRAX_PHYSICS}"),
        JaxCounterpart("MuJoCo Playground", ("HumanoidWalk", "HumanoidRun"), _DM_CONTROL),
    )),
    "HumanoidStandup": ("HumanoidStandup-v5", (
        JaxCounterpart("Ajax", ("mujoco:HumanoidStandup-v5",), _SAME_ON_MJX_NEWTON),
        JaxCounterpart("Brax", ("humanoidstandup",), "a height reward 5 times smaller, another control cost, no impact cost, other observations"),
        JaxCounterpart("MuJoCo Playground", ("HumanoidStand",), _DM_CONTROL),
    )),
    "InvertedPendulum": ("InvertedPendulum-v5", (
        JaxCounterpart("Ajax", ("mujoco:InvertedPendulum-v5",), _SAME_ON_MJX),
        JaxCounterpart("Brax", ("inverted_pendulum",), f"the reward is also paid on the step that ends the episode; {_BRAX_PHYSICS}"),
        JaxCounterpart("MuJoCo Playground", ("CartpoleBalance",), _DM_CONTROL),
    )),
    "InvertedDoublePendulum": ("InvertedDoublePendulum-v5", (
        JaxCounterpart("Ajax", ("mujoco:InvertedDoublePendulum-v5",), _SAME_ON_MJX),
        JaxCounterpart("Brax", ("inverted_double_pendulum",), "a control step of 0.02 s instead of 0.05 s; reset noise 10 times smaller; 8 observations instead of 9"),
    )),
    "Reacher": ("Reacher-v5", (
        JaxCounterpart("Ajax", ("mujoco:Reacher-v5",), _SAME_ON_MJX),
        JaxCounterpart("Brax", ("reacher",), "1,000-step episodes by default instead of 50 (episode_length=50 matches); other target placement and observations"),
        JaxCounterpart("MuJoCo Playground", ("ReacherEasy", "ReacherHard"), f"{_DM_CONTROL}; the reward is 0 or 1"),
    )),
    "Pusher": ("Pusher-v5", (
        JaxCounterpart("Ajax", ("mujoco:Pusher-v5",), _SAME_ON_MJX),
        JaxCounterpart("Brax", ("pusher",), "the reward is computed from the state before the step; another fingertip point and object placement"),
    )),
    "Swimmer": ("Swimmer-v5", (
        JaxCounterpart("Ajax", ("mujoco:Swimmer-v5",), _SAME_ON_MJX),
        JaxCounterpart("Brax", ("swimmer",), f"same reward, observation and termination; {_BRAX_PHYSICS}"),
        JaxCounterpart("MuJoCo Playground", ("SwimmerSwimmer6",), f"{_DM_CONTROL}; reach a target with 6 links"),
    )),
    "CartPole": ("CartPole-v1", (JaxCounterpart("gymnax", ("CartPole-v1",), "the same task, in float32"),)),
    "Pendulum": ("Pendulum-v1", (JaxCounterpart("gymnax", ("Pendulum-v1",), "the same task, in float32"),)),
    "Acrobot": ("Acrobot-v1", (JaxCounterpart("gymnax", ("Acrobot-v1",), "the same task, in float32"),)),
    "MountainCar": ("MountainCar-v0", (JaxCounterpart("gymnax", ("MountainCar-v0",), "the same task, in float32"),)),
    "MountainCarContinuous": ("MountainCarContinuous-v0", (
        JaxCounterpart("gymnax", ("MountainCarContinuous-v0",), "the car is not stopped at the left wall, and the goal also counts when reached moving left"),
    )),
}
# fmt: on
_EXTRAS = {
    "Ajax": " (ajax-rl[gymnasium-mjx])",
    "Brax": " (ajax-rl[brax])",
    "MuJoCo Playground": " (ajax-rl[playground])",
}


def warning_text(env_id: str) -> str:
    """What :class:`PythonEnvironmentWarning` says for ``env_id``."""
    text = (
        f"Gymnasium's {env_id} runs in Python, outside Ajax's compiled training"
        " program. Every step goes from the compiled program to Python and"
        " back, so training is slower than on a JAX environment and gains"
        " nothing from a GPU, and seeds train one after another. Episode keys"
        " do not apply."
    )
    _, name, _ = gymnasium.envs.registration.parse_env_id(env_id.rpartition(":")[2])
    if name not in COUNTERPARTS:
        return text
    compared_with, counterparts = COUNTERPARTS[name]
    lines = [f"\nClosest JAX tasks, compared with {compared_with}:"]
    for counterpart in counterparts:
        ids = ", ".join(f'"{task_id}"' for task_id in counterpart.env_ids)
        extra = _EXTRAS.get(counterpart.backend, "")
        lines.append(
            f"- {counterpart.backend} {ids}{extra}: {counterpart.differences}."
        )
    return text + "\n".join(lines)


@struct.dataclass
class GymnasiumState:
    slot: jax.Array  # the copy's place in the pool
    obs: jax.Array  # its last observation, which get_obs returns
    # What the copy's next step reads, as a train call left it (_Copies.save):
    # zeros while the call runs.
    saved: jax.Array


@struct.dataclass
class GymnasiumParams(environment.EnvParams):
    max_steps_in_episode: int = 1000


def _one_call_per_batch(host_call: Callable, result_shapes: Callable) -> Callable:
    """``host_call`` on a batch (a leading axis on every argument), as a
    function whose every ``vmap`` level reaches it as that one batch, flattened.
    ``result_shapes(batch_size)`` gives its results' shapes and dtypes."""

    @custom_vmap
    def call(*args):
        return io_callback(host_call, result_shapes(args[0].shape[0]), *args)

    @call.def_vmap
    def batched(axis_size, in_batched, *args):
        args = [
            arg if is_batched else jnp.broadcast_to(arg, (axis_size, *arg.shape))
            for arg, is_batched in zip(args, in_batched, strict=True)
        ]
        flat = call(*[arg.reshape((-1, *arg.shape[2:])) for arg in args])
        out = tuple(x.reshape((axis_size, -1, *x.shape[1:])) for x in flat)
        return out, (True,) * len(out)

    return call


def _is_mujoco(value: Any, name: str) -> bool:
    return type(value).__name__ == name and type(value).__module__.startswith("mujoco")


def _integration(model: Any, data: Any) -> np.ndarray:
    """MuJoCo's integration state of ``data``: everything ``mj_step`` reads
    that it does not derive (time, positions, velocities, actuator states,
    warm start, controls, applied forces, mocap bodies, user data)."""
    import mujoco

    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(model, spec))
    mujoco.mj_getState(model, data, state, spec)
    return state


def _set_integration(model: Any, data: Any, state: np.ndarray) -> None:
    import mujoco

    mujoco.mj_setState(model, data, state, mujoco.mjtState.mjSTATE_INTEGRATION)


def _model_of(owner: Any) -> Any:
    return next(v for v in vars(owner).values() if _is_mujoco(v, "MjModel"))


def _model_fields(model: Any) -> dict[str, Any]:
    """The numbers of a MuJoCo ``model`` a step reads, by name: its arrays
    (views into it), and its options and statistics (the solver scales its
    tolerance by ``stat.meaninertia``). Its sizes cannot change; ``vis``
    only draws."""
    fields: dict[str, Any] = {
        name: value
        for name in dir(model)
        if not name.startswith("_")
        and isinstance(value := getattr(model, name), np.ndarray)
    }
    for part in ("opt", "stat"):
        struct = getattr(model, part)
        for name in dir(struct):
            value = getattr(struct, name)
            if not name.startswith("_") and isinstance(value, (np.ndarray, float, int)):
                fields[f"{part}.{name}"] = value
    return fields


def _same(a: Any, b: Any) -> bool:
    """Bit for bit, as a resumed run equals the uncut one."""
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.tobytes() == b.tobytes()


def _copied_fields(model: Any, baseline: Optional[dict] = None) -> dict:
    """Copies of ``model``'s fields, or of those that differ from ``baseline``."""
    return {
        name: np.copy(value) if isinstance(value, np.ndarray) else value
        for name, value in _model_fields(model).items()
        if baseline is None or not _same(value, baseline[name])
    }


def _baselines(env: Any) -> dict[int, dict]:
    """The fields of each MuJoCo model of ``env`` as ``make`` built it
    (before any reset), by its signature, which models of other sizes do not
    share. A saved copy keeps only its model's fields that differ from these."""
    found: dict[int, dict] = {}
    for layer in _layers(env):
        for owner in (layer, *vars(layer).values()):
            for value in getattr(owner, "__dict__", {}).values():
                if _is_mujoco(value, "MjModel") and value.signature not in found:
                    found[value.signature] = _copied_fields(value)
    return found


def _restore_model(
    model: Any, signature: int, changes: Optional[dict], baselines: dict
) -> None:
    """Put back the fields a copy saved (its model's ``changes`` from its
    baseline), and the baseline's in every other field the restored copy's
    own resets changed."""
    baseline = baselines.get(signature)
    if changes is None or baseline is None or model.signature != signature:
        raise ValueError(
            "A saved Gymnasium copy's MuJoCo model has other sizes than the model"
            " its environment builds: Ajax puts a model's numbers back in place,"
            " so it cannot resume this copy."
        )
    for name, value in _model_fields(model).items():
        target = changes.get(name, baseline[name])
        if _same(value, target):
            continue
        if isinstance(value, np.ndarray):
            value[...] = target
        else:
            part, field = name.split(".")
            setattr(getattr(model, part), field, target)


def _object_state(owner: Any, seen: set, baselines: dict, nested: bool = True) -> dict:
    """The attributes of ``owner`` a step may read and change: numbers,
    flags, None, arrays, NumPy generators, and MuJoCo data (its integration
    state, with its model's changes from ``baselines``), also on an attribute
    holding MuJoCo data of its own (``DMCEnv.simulation``). Other objects are
    rebuilt alike by ``make``."""
    out: dict = {}
    for name, value in vars(owner).items():
        if value is None or isinstance(value, (bool, int, float, np.generic)):
            out[name] = value
        elif isinstance(value, np.ndarray):
            out[name] = value.copy()
        elif isinstance(value, np.random.Generator):
            out[name] = ("generator", value.bit_generator.state)
        elif isinstance(value, np.random.RandomState):
            out[name] = ("random_state", value.get_state())
        elif _is_mujoco(value, "MjData"):
            if id(value) not in seen:
                seen.add(id(value))
                model = _model_of(owner)
                baseline = baselines.get(model.signature)
                # None: the env replaced its model by one of other sizes.
                changes = None if baseline is None else _copied_fields(model, baseline)
                state = (_integration(model, value), model.signature, changes)
                out[name] = ("mujoco", state)
        elif nested and any(
            _is_mujoco(v, "MjData") and id(v) not in seen
            for v in getattr(value, "__dict__", {}).values()
        ):
            out[name] = ("object", _object_state(value, seen, baselines, False))
    return out


def _restore_object(owner: Any, saved: dict, baselines: dict) -> None:
    """Put back what :func:`_object_state` took, arrays and generators in
    place (another attribute may view them), a MuJoCo model before its data
    (``mj_forward`` reads it)."""
    fields = vars(owner)
    for name, value in saved.items():
        current = fields.get(name)
        if isinstance(value, tuple):
            kind, payload = value
            if kind == "generator":
                if not isinstance(current, np.random.Generator):
                    bits = getattr(np.random, payload["bit_generator"])()
                    current = np.random.Generator(bits)
                    setattr(owner, name, current)
                current.bit_generator.state = payload
            elif kind == "random_state":
                if not isinstance(current, np.random.RandomState):
                    current = np.random.RandomState()
                    setattr(owner, name, current)
                current.set_state(payload)
            elif kind == "mujoco":
                import mujoco

                integration, signature, changes = payload
                model = _model_of(owner)
                _restore_model(model, signature, changes, baselines)
                _set_integration(model, current, integration)
                mujoco.mj_forward(model, current)
            else:
                _restore_object(current, payload, baselines)
        elif (
            isinstance(value, np.ndarray)
            and isinstance(current, np.ndarray)
            and current.shape == value.shape
            and current.dtype == value.dtype
            and current.flags.writeable
        ):
            current[...] = value
        elif value is not None or current is None or np.isscalar(current):
            setattr(owner, name, value)


def _layers(env: Any) -> list:
    """``env``'s wrappers, outermost first, then the environment under them."""
    layers = [env]
    while isinstance(layers[-1], gymnasium.Wrapper):
        layers.append(layers[-1].env)
    return layers


def _gymnasium_mujoco(env: Any) -> Any:
    """``env``'s Gymnasium MuJoCo environment (MujocoEnv), or None."""
    base = env.unwrapped
    if not all(hasattr(base, name) for name in ("model", "data", "frame_skip")):
        return None
    if _is_mujoco(base.model, "MjModel") and _is_mujoco(base.data, "MjData"):
        return base
    return None


class _Copies:
    """The Gymnasium environments one :class:`GymnasiumEnv` steps, by slot.
    For a Gymnasium MuJoCo copy it keeps the integration state before its
    last step (None after a reset), so that a restore replays that step.
    ``baselines`` (:func:`_baselines`) are the MuJoCo models ``make`` builds,
    which a copy saves its model's differences from."""

    def __init__(
        self, make: Callable[[], gymnasium.Env], discrete: bool, baselines: dict
    ):
        self.make = make
        self.discrete = discrete
        self.baselines = baselines
        self.envs: list = []
        self.before: list = []

    def _grow(self, n: int) -> None:
        while len(self.envs) < n:
            self.envs.append(self.make())
            self.before.append(None)

    def reset(self, seeds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self._grow(len(seeds))
        envs = self.envs[: len(seeds)]
        obs = [
            env.reset(seed=int(seed))[0] for env, seed in zip(envs, seeds, strict=True)
        ]
        self.before[: len(seeds)] = [None] * len(seeds)
        return np.arange(len(seeds), dtype=np.int32), _flat(obs)

    def step(self, slots: np.ndarray, actions: np.ndarray) -> tuple:
        if np.max(slots) >= len(self.envs):
            raise RuntimeError("A Gymnasium environment was stepped before its reset.")
        obs, rewards, terminated, truncated, final_obs = [], [], [], [], []
        for slot, action in zip(slots, actions, strict=True):
            env = self.envs[slot]
            base = _gymnasium_mujoco(env)
            if base is not None:
                self.before[slot] = _integration(base.model, base.data)
            action = int(action) if self.discrete else np.asarray(action)
            step_obs, reward, step_terminated, step_truncated, _ = env.step(action)
            final_obs.append(step_obs)
            # Gymnasium's own auto-reset happens a step later; Ajax's (and
            # gymnax's) returns the next episode's first observation at once.
            if step_terminated or step_truncated:
                step_obs, _ = env.reset()
                self.before[slot] = None
            obs.append(step_obs)
            rewards.append(reward)
            terminated.append(step_terminated)
            truncated.append(step_truncated)
        return (
            _flat(obs),
            np.asarray(rewards, np.float32),
            np.asarray(terminated, bool),
            np.asarray(truncated, bool),
            _flat(final_obs),
        )

    def save_one(self, slot: int) -> bytes:
        """What copy ``slot``'s next step reads, pickled."""
        env = self.envs[slot]
        seen: set = set()
        layers = [_object_state(layer, seen, self.baselines) for layer in _layers(env)]
        return pickle.dumps((layers, self.before[slot]), protocol=5)

    def restore_one(self, slot: int, blob: bytes) -> None:
        """Copy ``slot`` as :meth:`save_one` found it; a copy made here is
        reset first, so that its wrappers let it step."""
        if slot >= len(self.envs):
            self._grow(slot + 1)
            self.envs[slot].reset(seed=0)
        env = self.envs[slot]
        layers, before = pickle.loads(blob)
        for layer, saved in zip(_layers(env), layers, strict=True):
            _restore_object(layer, saved, self.baselines)
        self.before[slot] = before
        base = _gymnasium_mujoco(env)
        if base is not None:
            _replay_last_step(base, before)

    def save(self, slots: np.ndarray, capacity: int) -> np.ndarray:
        out = np.zeros((len(slots), capacity), np.uint8)
        for row, slot in enumerate(slots):
            blob = self.save_one(int(slot))
            if len(blob) + 4 > capacity:
                raise RuntimeError(
                    f"A Gymnasium copy's saved state takes {len(blob)} bytes,"
                    f" more than the {capacity - 4} its state holds."
                )
            out[row, :4] = np.frombuffer(np.uint32(len(blob)).tobytes(), np.uint8)
            out[row, 4 : 4 + len(blob)] = np.frombuffer(blob, np.uint8)
        return out

    def restore(self, slots: np.ndarray, saved: np.ndarray) -> None:
        for slot, row in zip(slots, saved, strict=True):
            size = int(np.frombuffer(row[:4].tobytes(), np.uint32)[0])
            if size == 0:
                raise ValueError(
                    "This state holds no saved Gymnasium copies: resume a state"
                    " a train call returned (or a checkpoint of one)."
                )
            self.restore_one(int(slot), row[4 : 4 + size].tobytes())


def _replay_last_step(base: Any, before: Optional[np.ndarray]) -> None:
    """Leave ``base``'s MuJoCo data as its last reset or step left it, not
    only its integration state: MuJoCo derives the rest (body positions,
    contact forces) from the state before the step, which Gymnasium's
    rewards read before stepping again. The step is MujocoEnv's own
    (``_step_mujoco_simulation``): frame_skip physics steps, then the
    constraint forces."""
    import mujoco

    model, data = base.model, base.data
    now = _integration(model, data)
    mujoco.mj_resetData(model, data)
    if before is None:  # a reset ends in mj_forward (MujocoEnv.set_state)
        _set_integration(model, data, now)
        mujoco.mj_forward(model, data)
        return
    _set_integration(model, data, now)
    ctrl = data.ctrl.copy()  # the step's control, set after `before` was taken
    _set_integration(model, data, before)
    data.ctrl[:] = ctrl
    mujoco.mj_step(model, data, nstep=base.frame_skip)
    mujoco.mj_rnePostConstraint(model, data)
    _set_integration(model, data, now)


def _flat(observations: list) -> np.ndarray:
    return np.stack([np.asarray(obs, np.float32).reshape(-1) for obs in observations])


def _missing_dependency(env_id: str, error: Exception) -> str:
    """What to install for a Gymnasium environment whose package is missing.
    Ajax's gymnasium extra holds Gymnasium's MuJoCo tasks only: the others
    (Box2D's, Atari's) name their own install in Gymnasium's message."""
    if "mujoco" in str(error).lower() or "imageio" in str(error).lower():
        return (
            f"{env_id} needs Ajax's gymnasium extra: pip install"
            f" 'ajax-rl[gymnasium]' ({error})"
        )
    return (
        f"{env_id} needs a package that Ajax's gymnasium extra does not"
        f" install (it holds Gymnasium's MuJoCo tasks only). Gymnasium says:"
        f" {error}"
    )


class GymnasiumEnv(environment.Environment):
    """A Gymnasium environment, ``gymnasium.make(env_id, **make_kwargs)``,
    with gymnax's interface. ``"gymnasium:<env_id>"`` builds one by id.

    It needs a time limit (``max_episode_steps``), a Box observation space
    (flattened) and a Discrete or one-dimensional Box action space.
    """

    steps_in_python = True
    # Its resets happen in Python: Ajax's episode keys cannot key them.
    _ajax_build = _EnvBuild(episode_keys=False)

    def __init__(self, env_id: str, **make_kwargs: Any):
        super().__init__()
        self.env_id = env_id

        def make(**overrides: Any) -> gymnasium.Env:
            """A copy; ``overrides`` replace this env's own make arguments
            (rendering asks for ``render_mode``)."""
            arguments = dict(make_kwargs)
            arguments.update(overrides)
            try:
                return gymnasium.make(env_id, **arguments)
            except (
                gymnasium.error.DependencyNotInstalled,
                ModuleNotFoundError,
            ) as error:
                raise ImportError(_missing_dependency(env_id, error)) from error

        sample = make()
        max_steps = sample.spec.max_episode_steps if sample.spec else None
        observation_space, action_space = sample.observation_space, sample.action_space
        try:
            self._check_spaces(env_id, max_steps, observation_space, action_space)
            baselines = _baselines(sample)  # before the probe resets it
            # Probed once the spaces are known good: it resets and steps.
            self.saved_bytes = _saved_capacity(sample, action_space, baselines)
        finally:
            sample.close()
        discrete = isinstance(self._action_space, spaces.Discrete)
        self._copies = _Copies(make, discrete, baselines)
        warn_user(warning_text(env_id), PythonEnvironmentWarning)

    def _check_spaces(
        self, env_id: str, max_steps: Any, observation_space: Any, action_space: Any
    ) -> None:
        """Refuse what Ajax cannot train on; keep the spaces it can."""
        if max_steps is None:
            raise ValueError(
                f"{env_id} has no time limit; evaluation runs a fixed number of"
                f" steps. Pass one: GymnasiumEnv({env_id!r}, max_episode_steps=...)"
            )
        self.max_steps = int(max_steps)
        if not isinstance(observation_space, gymnasium.spaces.Box):
            raise ValueError(
                f"{env_id}'s observations are {observation_space}; Ajax's"
                " networks take a Box of numbers."
            )
        self.obs_size = int(np.prod(observation_space.shape))
        self._observation_space = spaces.Box(
            np.asarray(observation_space.low, np.float32).reshape(-1),
            np.asarray(observation_space.high, np.float32).reshape(-1),
            (self.obs_size,),
        )
        if (
            isinstance(action_space, gymnasium.spaces.Discrete)
            and action_space.start == 0
        ):
            self._action_space: Any = spaces.Discrete(int(action_space.n))
        elif (
            isinstance(action_space, gymnasium.spaces.Box)
            and len(action_space.shape) == 1
        ):
            self._action_space = spaces.Box(
                np.asarray(action_space.low, np.float32),
                np.asarray(action_space.high, np.float32),
                action_space.shape,
            )
        else:
            raise ValueError(
                f"{env_id}'s actions are {action_space}; Ajax acts in a Discrete"
                " space starting at 0 or a one-dimensional Box."
            )

    @property
    def default_params(self) -> GymnasiumParams:
        return GymnasiumParams(max_steps_in_episode=self.max_steps)

    @property
    def name(self) -> str:
        return self.env_id

    # The methods below take gymnax's signatures; the Gymnasium environment
    # has no gymnax params and draws its own randomness.
    def observation_space(
        self,
        params: Optional[GymnasiumParams] = None,  # noqa: ARG002
    ) -> spaces.Box:
        return self._observation_space

    def action_space(self, params: Optional[GymnasiumParams] = None) -> Any:  # noqa: ARG002
        return self._action_space

    def get_obs(self, state: GymnasiumState, params=None, key=None) -> jax.Array:  # noqa: ARG002
        return state.obs

    def reset(self, key: jax.Array, params=None) -> tuple[jax.Array, GymnasiumState]:  # noqa: ARG002
        # Built at each trace from this env's pool, which with_own_copies
        # replaces on a copy.
        reset_copies = _one_call_per_batch(
            self._copies.reset,
            lambda n: (
                jax.ShapeDtypeStruct((n,), jnp.int32),
                jax.ShapeDtypeStruct((n, self.obs_size), jnp.float32),
            ),
        )
        seed = jax.random.bits(key, dtype=jnp.uint32)
        slots, obs = reset_copies(seed[None])
        saved = jnp.zeros(self.saved_bytes, jnp.uint8)
        return obs[0], GymnasiumState(slot=slots[0], obs=obs[0], saved=saved)

    def step(
        self,
        key: jax.Array,  # noqa: ARG002
        state: GymnasiumState,
        action: jax.Array,
        params=None,  # noqa: ARG002
    ):
        def shapes(n: int) -> tuple:
            obs = jax.ShapeDtypeStruct((n, self.obs_size), jnp.float32)
            flag = jax.ShapeDtypeStruct((n,), jnp.bool_)
            return obs, jax.ShapeDtypeStruct((n,), jnp.float32), flag, flag, obs

        step_copies = _one_call_per_batch(self._copies.step, shapes)
        out = step_copies(state.slot[None], jnp.asarray(action)[None])
        obs, reward, terminated, truncated, final_obs = (x[0] for x in out)
        info = {
            "terminated": terminated,
            "truncated": truncated,
            "final_observation": final_obs,
        }
        next_state = GymnasiumState(slot=state.slot, obs=obs, saved=state.saved)
        return obs, next_state, reward, terminated, truncated, info


def _saved_capacity(sample: Any, action_space: Any, baselines: dict) -> int:
    """The bytes a copy's saved state takes, with room to spare: a sample
    copy's after a reset (which may change its MuJoCo model) and a step
    (which adds MuJoCo's state before it), plus 1 KiB for numbers that grow
    (counters, generator words)."""
    discrete = isinstance(action_space, gymnasium.spaces.Discrete)
    probe = _Copies(lambda: sample, discrete, baselines)
    probe.reset(np.zeros(1, np.uint32))
    probe.step(np.zeros(1, np.int32), np.asarray([action_space.sample()]))
    return 4 + len(probe.save_one(0)) + 1024


def _states(tree: Any) -> list:
    return [
        x
        for x in jax.tree.leaves(tree, is_leaf=lambda x: isinstance(x, GymnasiumState))
        if isinstance(x, GymnasiumState)
    ]


def with_copies_saved(env: Any, tree: Any) -> Any:
    """``tree`` (one seed's state, as a train call returns it) with each
    Gymnasium state's ``saved`` bytes what ``env``'s copies would read next,
    once the call has run to its end."""
    raw = get_raw_env(env)
    copies, capacity = raw._copies, raw.saved_bytes

    def save(x: Any) -> Any:
        if not isinstance(x, GymnasiumState):
            return x
        slots = np.asarray(x.slot).reshape(-1)
        saved = copies.save(slots, capacity).reshape(np.shape(x.saved))
        return dataclasses.replace(x, saved=jnp.asarray(saved))

    return jax.tree.map(save, tree, is_leaf=lambda x: isinstance(x, GymnasiumState))


def restore_copies(env: Any, tree: Any) -> None:
    """Put ``env``'s copies back where ``tree`` (one seed's state) saved
    them (:func:`with_copies_saved`), before a train call resumes it."""
    copies = get_raw_env(env)._copies
    for state in _states(tree):
        saved = np.asarray(state.saved)
        copies.restore(
            np.asarray(state.slot).reshape(-1), saved.reshape(-1, saved.shape[-1])
        )


def with_own_copies(env: Any, **make_overrides: Any) -> Any:
    """``env`` with every :class:`GymnasiumEnv` under its wrappers given a
    pool of its own, so that stepping it (evaluation does) leaves ``env``'s
    episodes where they are. Other environments come back as they are.
    ``make_overrides`` replace the make arguments of the pool's copies
    (``render_mode="rgb_array"``, to draw them)."""
    if isinstance(env, GymnasiumEnv):
        separate = copy.copy(env)
        pool = env._copies
        separate._copies = _Copies(pool.make, pool.discrete, pool.baselines)
        if make_overrides:
            separate._copies.make = partial(env._copies.make, **make_overrides)
        return separate
    inner = getattr(env, "__dict__", {}).get("_env")
    if inner is None:
        return env
    rewrapped = copy.copy(env)
    rewrapped._env = with_own_copies(inner, **make_overrides)
    return rewrapped


def rendered_frame(env: GymnasiumEnv) -> np.ndarray:
    """The picture of ``env``'s first copy where it stands, for a pool built
    with ``render_mode="rgb_array"``."""
    copy_ = env._copies.envs[0]
    frame = copy_.render()
    if frame is None:
        raise ValueError(
            f"{env.env_id} returned no picture with render_mode='rgb_array'."
        )
    return np.asarray(frame)


def frames_per_second(env: GymnasiumEnv, default: float = 30.0) -> float:
    """The speed ``env``'s copies say they are drawn at (``render_fps``)."""
    return float(env._copies.envs[0].metadata.get("render_fps", default))


class DMCEnv(gymnasium.Env):
    """A walker or cheetah task of :mod:`ajax.environments.dmc` as a
    Gymnasium environment, ``"gymnasium:dmc/<domain>-<task>-v0"``. Its
    observations are float32, as TD-JEPA's evaluation casts them, and its
    actions lie in the actuators' range [-1, 1]. A seeded reset seeds the
    numpy RandomState its episode starts draw from, as dm_control's tasks
    draw from theirs."""

    def __init__(self, domain: str, task: str):
        from ajax.environments.dmc import TASKS, Simulation

        if task not in TASKS.get(domain, ()):
            raise ValueError(f"unknown task {domain} {task}: one of {TASKS}")
        self.simulation, self.task = Simulation(domain), task
        size = len(self.simulation.observation())
        self.observation_space = gymnasium.spaces.Box(
            -np.inf, np.inf, (size,), np.float32
        )
        low, high = self.simulation.model.actuator_ctrlrange.T.astype(np.float32)
        self.action_space = gymnasium.spaces.Box(low, high, dtype=np.float32)
        self._random = np.random.RandomState()

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[dict] = None
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed, options=options)
        if seed is not None:
            self._random = np.random.RandomState(seed)
        self.simulation.reset(self._random)
        return self.simulation.observation().astype(np.float32), {}

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict]:
        self.simulation.step(np.asarray(action, np.float64))
        observation = self.simulation.observation().astype(np.float32)
        return observation, self.simulation.reward(self.task), False, False, {}


def _register_dmc_tasks() -> None:
    """``dmc/<domain>-<task>-v0`` for every task of ajax.environments.dmc,
    ending at its step limit; MuJoCo is imported when one is made."""
    from ajax.environments.dmc import EPISODE_STEPS, TASKS

    for domain, tasks in TASKS.items():
        for task in tasks:
            env_id = f"dmc/{domain}-{task}-v0"
            if env_id not in gymnasium.registry:
                gymnasium.register(
                    env_id,
                    entry_point="ajax.environments.gymnasium:DMCEnv",
                    max_episode_steps=EPISODE_STEPS,
                    kwargs={"domain": domain, "task": task},
                )


_register_dmc_tasks()

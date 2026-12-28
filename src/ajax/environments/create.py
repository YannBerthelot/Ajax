import copy
import dataclasses
import difflib
import importlib
import importlib.metadata
import importlib.util
import inspect
from types import ModuleType
from typing import Any, Callable, Optional, Tuple, Union

import gymnax
import jax
from gymnax import EnvParams

from ajax.environments.utils import (
    EnvType,
    check_action_repeat,
    check_env_is_playground,
    check_if_environment_has_continuous_actions,
    env_action_repeat,
    get_env_type,
    get_raw_env,
    wrapper_chain,
)
from ajax.networks.networks import MINATAR_CNN, ReferenceNetwork, ReferenceNetworks
from ajax.types import EnvNormalizationInfo
from ajax.wrappers import (
    AutoResetWrapper,
    BatchRngWrapper,
    BinaryObservations,
    ClipAction,
    ClipActionBrax,
    EpisodeKeyedAutoResetWrapper,
    FinalObsWrapper,
    FlattenObservationWrapper,
    FreshAutoResetWrapper,
    MeasuredRewardWrapper,
    NonFiniteStepWrapper,
    NormalizeVecObservationBrax,
    NormalizeVecObservationGymnax,
    WarpCapacityWrapper,
    get_wrappers,
)

# The opt-in for a Gymnasium environment, which steps in Python.
GYMNASIUM_PREFIX = "gymnasium:"
#: Gymnasium's MuJoCo tasks stepped by MJX (the gymnasium-mjx package).
MUJOCO_PREFIX = "mujoco:"
#: octax's arcade games, CHIP-8 programs emulated in JAX (the octax package).
OCTAX_PREFIX = "octax:"
#: Craftax's symbolic tasks, Crafter's open world in JAX (the craftax package).
CRAFTAX_PREFIX = "craftax:"
#: Navix's MiniGrid tasks in JAX (the navix package).
NAVIX_PREFIX = "navix:"


class MinAtarGame(BinaryObservations):
    """gymnax's MinAtar game as Ajax builds it: its binary channels declared
    bool (BinaryObservations), and its image and MinAtar's network declared
    (reference_networks): one 3 x 3 convolution of 16 channels, then 128
    units (MINATAR_CNN; Young and Tian, 2019), which MinAtar's DQN and
    actor-critic baselines and purejaxql's PQN build. DQN and PQN keep
    their references' (reference_cnn: MinAtar's network at their own
    initialisation). The channels are the game's: 4 for Breakout, 7 for
    Freeway."""

    @property
    def reference_networks(self) -> ReferenceNetworks:
        image = self._env.observation_space(self._env.default_params).shape
        return ReferenceNetworks(
            image_shape=tuple(image),
            default=ReferenceNetwork(cnn_spec=MINATAR_CNN),
            by_agent=(("DQN", ReferenceNetwork()), ("PQN", ReferenceNetwork())),
        )


def declared_networks(env: Union[str, EnvType]) -> Optional[ReferenceNetworks]:
    """The networks env, an id or an environment, declares: an
    "octax:" id's and a MinAtar id's (read from the id, before any
    environment is built, as an agent's defaults need them first), else
    the reference_networks of the first layer of an environment's
    wrappers that has one; None when it declares none."""
    if isinstance(env, str):
        if env.startswith(OCTAX_PREFIX):
            from ajax.environments.octax import OctaxGame

            return OctaxGame.reference_networks
        if env.endswith("-MinAtar") and env in gymnax.registered_envs:
            return MinAtarGame(gymnax.make(env)[0]).reference_networks
        return None
    for layer in wrapper_chain(env):
        # The class's attribute or the layer's own, not one a wrapper's
        # __getattr__ forwards from the layers under it.
        if hasattr(type(layer), "reference_networks") or (
            "reference_networks" in getattr(layer, "__dict__", {})
        ):
            return layer.reference_networks
    return None


def _gymnasium_mjx() -> Any:
    """The gymnasium-mjx package, which holds the "mujoco:" tasks; an
    ImportError naming the extra to install when it is missing."""
    try:
        import gymnasium_mjx
        import gymnasium_mjx.playground
    except ImportError as error:
        raise ImportError(
            'The "mujoco:" tasks (Gymnasium\'s MuJoCo tasks on MJX) come from the'
            " gymnasium-mjx package. Install it with: pip install"
            ' "ajax-rl[gymnasium-mjx]"'
        ) from error
    return gymnasium_mjx


# Code outside Ajax can register a custom builder for a playground or brax env
# id here, in place of the default wrapper stack below. A builder takes
# (n_envs, episode_length) and returns an env whose _ajax_env_id is the id.
# It serves callers that need extra wrappers (a safety termination, extra
# observations, a narrower reset distribution) which must survive the env
# rebuild evaluation does from the id. A builder that supports action repeat
# also accepts an action_repeat keyword. That keyword is passed only when the
# repeat is above 1, so builders that take only (n_envs, episode_length)
# keep working.
_PLAYGROUND_BUILDERS: dict = {}
_BRAX_BUILDERS: dict = {}
#: The MJX implementations a Playground task can run on.
PLAYGROUND_PHYSICS = ("jax", "warp")
# The optional environment packages: their extra and their name.
_EXTRAS = {
    "brax": ("brax", "Brax"),
    "mujoco_playground": ("playground", "MuJoCo Playground"),
}


def _installed(module: str) -> Optional[ModuleType]:
    """module, or None when its package is not installed (Brax and MuJoCo
    Playground come with Ajax's brax and playground extras). A
    package that is installed but fails to import raises."""
    try:
        return importlib.import_module(module)
    except ModuleNotFoundError as error:
        if error.name != module.partition(".")[0]:
            raise
        return None


def _known_ids() -> list[str]:
    """The ids an unknown one is compared with: gymnax's, the registered
    builders' and, when installed, MuJoCo Playground's (brax lists its own
    only privately)."""
    known = [*gymnax.registered_envs, *_PLAYGROUND_BUILDERS, *_BRAX_BUILDERS]
    playground = _installed("mujoco_playground")
    if playground is not None:
        known.extend(playground.registry.ALL_ENVS)
    return known


def _unknown_env(env_id: str) -> ValueError:
    by_lower_case = {known.lower(): known for known in _known_ids()}
    close = difflib.get_close_matches(env_id.lower(), list(by_lower_case), n=3)
    message = f"Environment {env_id} not found in gymnax, brax or MuJoCo Playground."
    if close:
        names = ", ".join(repr(by_lower_case[name]) for name in close)
        message += f" Did you mean {names}?"
    # A Gymnasium MuJoCo id such as HalfCheetah-v4 most likely wants the JAX
    # version of the task, so that suggestion comes before the Python one.
    jax_ids = _jax_mujoco_ids(env_id)
    if jax_ids:
        message += f" For JAX physics use {' or '.join(map(repr, jax_ids))}."
    # An id copied from Gymnasium (HalfCheetah-v4, ALE/Pong-v5) needs a prefix,
    # whichever ids its spelling resembles.
    example = "CartPole-v1" if ":" in env_id else env_id
    message += (
        f"\nThe prefixes are {GYMNASIUM_PREFIX!r} for a Gymnasium environment,"
        f" stepped in Python ({GYMNASIUM_PREFIX + example!r}),"
        f" {MUJOCO_PREFIX!r} for Gymnasium's MuJoCo tasks in JAX, and"
        f" {OCTAX_PREFIX!r} for octax's arcade games ({OCTAX_PREFIX + 'brix'!r}),"
        f" {CRAFTAX_PREFIX!r} for Craftax's symbolic tasks"
        f" ({CRAFTAX_PREFIX + 'Craftax-Symbolic-v1'!r}) and {NAVIX_PREFIX!r} for"
        f" Navix's MiniGrid tasks ({NAVIX_PREFIX + 'Navix-Empty-5x5-v0'!r})."
    )
    missing = [
        f"{name} (ajax-rl[{extra}])"
        for package, (extra, name) in _EXTRAS.items()
        if _installed(package) is None
    ]
    if missing:
        message += f"\nNot installed: {', '.join(missing)}."
    return ValueError(message)


def _jax_mujoco_ids(env_id: str) -> tuple[str, ...]:
    """The mujoco: ids that run the Gymnasium MuJoCo task env_id names in
    JAX, read from the comparison table in ajax.environments.gymnasium; empty
    when env_id names no such task or Gymnasium is not installed (the table's
    module imports Gymnasium)."""
    try:
        from ajax.environments.gymnasium import COUNTERPARTS
    except ImportError:
        return ()
    # The base name, without a prefix, a namespace or a version:
    # HalfCheetah-v4 and gymnasium:HalfCheetah-v5 both give HalfCheetah.
    name = env_id.rpartition(":")[2].rpartition("/")[2]
    base, separator, version = name.rpartition("-v")
    if separator and version.isdigit():
        name = base
    if name not in COUNTERPARTS:
        return ()
    _, counterparts = COUNTERPARTS[name]
    return tuple(
        task_id
        for counterpart in counterparts
        if counterpart.backend == "Ajax"
        for task_id in counterpart.env_ids
    )


def _builder_accepts_action_repeat(builder: Callable) -> bool:
    try:
        params = inspect.signature(builder).parameters
    except (TypeError, ValueError):  # builtins / C callables: no signature
        return False
    return "action_repeat" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def _call_registered_builder(
    kind: str,
    builder: Callable,
    env_id: str,
    n_envs: int,
    episode_length: int,
    action_repeat: int,
):
    """Call a registered (n_envs, episode_length) builder.

    At action_repeat == 1 the builder is called with two arguments.
    Above 1, action_repeat is forwarded as a keyword when the
    builder's signature takes it (by name or as variable keywords), and the built
    env -- not the signature -- decides: it must repeat each action
    action_repeat times (env_action_repeat), otherwise this
    raises. A two-argument builder is accepted only when its env already
    repeats that many times (a repeat hardcoded in its EpisodeWrapper).
    """
    if action_repeat == 1:
        return builder(n_envs, episode_length)
    accepts = _builder_accepts_action_repeat(builder)
    env = (
        builder(n_envs, episode_length, action_repeat=action_repeat)
        if accepts
        else builder(n_envs, episode_length)
    )
    built = env_action_repeat(env)
    if built == action_repeat:
        return env
    if not accepts:
        raise ValueError(
            f"The {kind} builder registered for {env_id!r} does not accept an"
            f" `action_repeat` keyword and its env repeats each action {built}"
            f" times, so action_repeat={action_repeat} cannot be applied. Add"
            " `action_repeat` to the builder's signature (and pass it to its"
            " EpisodeWrapper) to use action repeat with this env."
        )
    raise ValueError(
        f"The {kind} builder registered for {env_id!r} accepted"
        f" action_repeat={action_repeat} but returned an env that repeats each"
        f" action {built} times. Pass `action_repeat` to the builder's"
        " EpisodeWrapper."
    )


def register_brax_builder(env_id: str, builder) -> None:
    """Register a custom brax env builder for env_id.

    The brax counterpart of register_playground_builder. The builder takes
    (n_envs, episode_length) and returns a fully wrapped env whose
    _ajax_env_id attribute equals env_id. Every build from env_id (an agent
    given the id, build_env_from_id, and evaluation's rebuild) uses this
    builder. A typical use is an env that wraps a stock brax robot with
    custom layers, such as an extra termination or extra observations, which
    must survive evaluation's rebuild. To support an action repeat above 1,
    the builder also accepts an action_repeat keyword, which is passed only
    when the repeat is above 1.
    """
    _BRAX_BUILDERS[env_id] = builder


def register_playground_builder(env_id: str, builder) -> None:
    """Register a custom MuJoCo Playground env builder for env_id.

    The builder takes (n_envs, episode_length) and returns a fully wrapped
    env whose _ajax_env_id attribute equals env_id. Every build from env_id
    (an agent given the id, build_env_from_id, and evaluation's rebuild)
    uses this builder. To support an action repeat above 1, the builder also
    accepts an action_repeat keyword, which is passed only when the repeat
    is above 1.
    """
    _PLAYGROUND_BUILDERS[env_id] = builder


#: Deliberate workaround. Playground 0.2's DeepMind Control Reacher model
#: builder (dm_control_suite/reacher.py, _make_model) compares MuJoCo versions
#: as strings: "3.10.0" sorts before "3.3.0", so from MuJoCo 3.10 it calls
#: MjSpec.find_body, which MuJoCo removed, and ReacherEasy and ReacherHard
#: fail to build. Playground's fix compares mj_version() as a number, and it
#: is in no 0.x release yet (docs/guide/environments.md names the upstream
#: change). Until a release holds it, the builder is replaced by a copy with
#: that fix, only while the installed Playground still compares strings;
#: remove this once it does not.
_PLAYGROUND_STRING_VERSION_CHECK = 'mujoco.__version__ >= "3.3.0"'


def _make_reacher_model(xml_path: Any, target_size: float, assets: dict) -> Any:
    """Playground's reacher._make_model with upstream's fix, which compares
    MuJoCo versions as numbers."""
    import mujoco

    spec = mujoco.MjSpec.from_string(xml_path.read_text(), assets)
    if mujoco.mj_version() >= 3_003_000:
        target_body = spec.body("target")
    else:
        target_body = spec.find_body("target")
    target_body.first_geom().size[0] = target_size
    return spec.compile()


def _patch_playground_reacher(reacher: Any) -> bool:
    """Gives Playground's Reacher module the fixed model builder if its own
    still compares versions as strings. Returns whether it patched."""
    import inspect

    if _PLAYGROUND_STRING_VERSION_CHECK not in inspect.getsource(reacher._make_model):
        return False
    reacher._make_model = _make_reacher_model
    return True


@dataclasses.dataclass(frozen=True)
class EnvBuild:
    """How Ajax built an env's stack, which rebuild_for_evaluation repeats: its
    id, the MuJoCo physics, the auto-reset (fresh_reset, episode_keys), a
    bare env object given in place of an id and the seed its task env was
    given (with_seed). The builders record it on the stack's outermost
    layer; the defaults describe an env none built."""

    env_id: Optional[str] = None
    physics: str = "jax"
    fresh_reset: bool = True
    episode_keys: bool = True
    prebuilt: Any = None
    seed: Any = None


def _record_build(env: Any, build: EnvBuild) -> Any:
    env._ajax_build = build
    return env


def build_record_of(env: Any) -> EnvBuild:
    """How env's stack was built (EnvBuild), read through the wrappers over
    it. A registered builder's stack names its id in an _ajax_env_id
    attribute of its own (register_brax_builder), which comes first."""
    build = getattr(env, "_ajax_build", None)
    if build is None:
        build = EnvBuild()
    env_id = getattr(env, "_ajax_env_id", None)
    if env_id is None:
        return build
    return dataclasses.replace(build, env_id=env_id)


def _native_episode_length(env: Any) -> int:
    """The episode length (simulator steps) env's task sets itself: the
    outermost _config.episode_length (the playground convention), else 1000."""
    for layer in wrapper_chain(env):
        length = getattr(getattr(layer, "_config", None), "episode_length", None)
        if length is not None:
            return int(length)
    return 1000


def _build_playground_env(
    env_id: str,
    n_envs: int,
    episode_length: int,
    action_repeat: int = 1,
    fresh_reset: bool = True,
    differentiable_reset: bool = False,
    episode_keys: bool = True,
    physics: str = "jax",
):
    """Compose a mujoco_playground env with the same wrapper stack as
    wrap_for_brax_training, but inject FinalObsWrapper between the
    episode wrapper and the auto-reset wrapper so the terminal observation
    is preserved in info['final_obs'] for correct truncation bootstrapping.

    BatchRngWrapper sits at the top: the auto-reset wrapper expects an
    already-batched rng (calls jax.vmap(jax.random.split)(rng)), so we
    split the caller's single key into n_envs keys on reset to keep Ajax's
    unbatched-rng convention intact.

    action_repeat goes to brax's EpisodeWrapper: one agent step runs
    the simulator action_repeat times and returns the summed reward.
    episode_length counts *simulator* steps (the episode lasts
    episode_length // action_repeat agent steps), and the repeat does
    not stop early on termination (brax's behaviour; the DMC tasks never
    terminate -- deviation E19 in docs/world_models/deviations.md).

    fresh_reset selects the auto-reset. True (the default) uses
    FreshAutoResetWrapper, which draws a new initial state for every
    episode, as dm_control does. False keeps playground's
    BraxAutoResetWrapper, which restarts every episode of env i from the
    same cached first state (a run sees only n_envs initial conditions);
    that was Ajax's behaviour before fresh resets became the default, so it
    reproduces playground results produced earlier. differentiable_reset and
    episode_keys are passed to FreshAutoResetWrapper (see
    build_env_from_id); the cached auto-reset computes no reset in step
    and needs neither. Registered builders own their whole stack, auto-reset
    included, and are not affected by these flags.
    """
    check_action_repeat(action_repeat)
    if env_id in _PLAYGROUND_BUILDERS:
        return _call_registered_builder(
            "playground",
            _PLAYGROUND_BUILDERS[env_id],
            env_id,
            n_envs,
            episode_length,
            action_repeat,
        )

    from mujoco_playground import registry

    raw: Any
    if env_id.startswith(MUJOCO_PREFIX):
        gymnasium_mjx = _gymnasium_mjx()
        task = gymnasium_mjx.make(env_id.removeprefix(MUJOCO_PREFIX), physics=physics)
        raw = gymnasium_mjx.playground.PlaygroundTask(task)
    else:
        from mujoco_playground._src.dm_control_suite import reacher

        _patch_playground_reacher(reacher)
        raw = registry.load(env_id, config_overrides={"impl": physics})
    if physics == "warp":
        raw = WarpCapacityWrapper(raw)
    env = wrap_playground_env(
        raw,
        n_envs,
        episode_length,
        action_repeat=action_repeat,
        fresh_reset=fresh_reset,
        differentiable_reset=differentiable_reset,
        episode_keys=episode_keys,
    )
    build = EnvBuild(env_id, physics, fresh_reset, episode_keys)
    return _record_build(env, build)


def wrap_playground_env(
    env: Any,
    n_envs: int,
    episode_length: int,
    action_repeat: int = 1,
    fresh_reset: bool = True,
    differentiable_reset: bool = False,
    episode_keys: bool = True,
):
    """Ajax's wrapper stack (see the playground builder) over a bare
    mujoco_playground env object."""
    from brax.envs.wrappers import training as brax_training
    from mujoco_playground._src.wrapper import BraxAutoResetWrapper

    env = NonFiniteStepWrapper(env)
    env = brax_training.EpisodeWrapper(env, episode_length, action_repeat=action_repeat)
    env = brax_training.VmapWrapper(env)
    env = FinalObsWrapper(env)
    if fresh_reset:
        env = FreshAutoResetWrapper(
            env, differentiable_reset=differentiable_reset, episode_keys=episode_keys
        )
    else:
        env = BraxAutoResetWrapper(env)
    env = BatchRngWrapper(env, n_envs=n_envs)
    # The evaluation's rebuild keeps training's auto-reset.
    return _record_build(
        env, EnvBuild(fresh_reset=fresh_reset, episode_keys=episode_keys)
    )


def wrap_prebuilt_playground_env(
    raw: Any, n_envs: int, episode_length: Optional[int], action_repeat: int = 1
):
    """A bare mujoco_playground env object, such as gymnasium-mjx's
    PlaygroundTask, wrapped as one built from an id. It has no id to be
    rebuilt from, so the stack keeps the object, and evaluation wraps it
    again (rebuild_for_evaluation). The episode length defaults to the
    env's own (_native_episode_length)."""
    if episode_length is None:
        episode_length = _native_episode_length(raw)
    env = wrap_playground_env(raw, n_envs, int(episode_length), action_repeat)
    return _record_build(env, EnvBuild(env_id=type(raw).__name__, prebuilt=raw))


def _build_brax_env(
    env_id: str,
    n_envs: int,
    episode_length: int,
    action_repeat: int = 1,
    differentiable_reset: bool = False,
    episode_keys: bool = True,
):
    """Build a brax env with the same stack Ajax uses for playground:
    Ajax owns vectorization via VmapWrapper (not brax's native batch_size
    argument to brax.envs.create, which composes a different wrapper order
    and has been implicated in the Ant GPU double-free crash). EpisodeWrapper
    exposes truncation in info, FinalObsWrapper preserves the pre-reset
    observation, and FreshAutoResetWrapper starts each episode on its key
    (episode_keys); with episode_keys=False, AutoResetWrapper re-samples one
    reset seed for the batch, as before episode keys.

    action_repeat is handled by EpisodeWrapper exactly as in
    the playground builder (episode_length in simulator steps,
    summed reward, no early stop on termination). differentiable_reset is
    passed to the auto-reset (see build_env_from_id); registered builders
    are not affected by it.
    """
    check_action_repeat(action_repeat)
    if env_id in _BRAX_BUILDERS:
        return _call_registered_builder(
            "brax",
            _BRAX_BUILDERS[env_id],
            env_id,
            n_envs,
            episode_length,
            action_repeat,
        )

    import brax.envs

    try:
        env = brax.envs.get_environment(env_id)
    except KeyError as error:
        # brax lists its envs only privately, so an unknown id shows as the
        # KeyError of its lookup; one raised inside the env's own
        # constructor carries another key and propagates.
        if error.args != (env_id,):
            raise
        raise _unknown_env(env_id) from None
    env = _wrap_brax_task(
        env, n_envs, episode_length, action_repeat, differentiable_reset, episode_keys
    )
    return _record_build(env, EnvBuild(env_id=env_id, episode_keys=episode_keys))


def _wrap_brax_task(
    env: Any,
    n_envs: int,
    episode_length: int,
    action_repeat: int = 1,
    differentiable_reset: bool = False,
    episode_keys: bool = True,
) -> Any:
    """Ajax's brax stack (_build_brax_env) over a bare brax task env."""
    from brax.envs.wrappers import training as brax_training

    env = NonFiniteStepWrapper(env)
    env = brax_training.EpisodeWrapper(env, episode_length, action_repeat=action_repeat)
    if episode_keys:
        env = FinalObsWrapper(brax_training.VmapWrapper(env))
        env = FreshAutoResetWrapper(env, differentiable_reset=differentiable_reset)
        return BatchRngWrapper(env, n_envs=n_envs)
    env = brax_training.VmapWrapper(env, batch_size=n_envs)
    env = FinalObsWrapper(env)
    return AutoResetWrapper(env, differentiable_reset=differentiable_reset)


#: The first MuJoCo whose Warp exports the flag for dropped convex collisions
#: (OverflowType; the flag itself dates from 3.11, no counter shows them).
WARP_MIN_MUJOCO = (3, 13)


def warp_supported(mjx_version: str) -> bool:
    """Whether this mujoco-mjx version's Warp can tell Ajax it dropped
    convex collisions, without which a run would go on with wrong physics."""
    major, minor = (int(part) for part in mjx_version.split(".")[:2])
    return (major, minor) >= WARP_MIN_MUJOCO


def _check_warp_physics(differentiable_reset: bool = False) -> None:
    """Refuse MuJoCo Warp physics where it cannot run: on a MuJoCo too old to
    report dropped convex collisions, without a GPU (its kernels are CUDA
    only; on a CPU MJX fails with "Unknown backend cuda"), and with gradients
    through the physics, for which MJX gives its Warp kernels no rule."""
    installed = importlib.metadata.version("mujoco-mjx")
    if not warp_supported(installed):
        wanted = ".".join(str(part) for part in WARP_MIN_MUJOCO)
        raise ValueError(
            f"physics='warp' needs MuJoCo {wanted} or newer, the first whose"
            " Warp reports the convex collisions it drops, and mujoco-mjx"
            f" {installed} is installed. Upgrade mujoco and mujoco-mjx, or use"
            " physics='jax'."
        )
    backend = jax.default_backend()
    if backend != "gpu":
        raise ValueError(
            "physics='warp' runs MuJoCo Warp, which needs an NVIDIA GPU, and"
            f" JAX runs on {backend!r} here. physics='jax' runs the same"
            " tasks on any device."
        )
    if differentiable_reset:
        raise ValueError(
            "differentiable_reset=True is for gradients through the reset,"
            " and MuJoCo Warp cannot be differentiated through. Use"
            " physics='jax'."
        )


def default_physics(
    on_gpu: bool, mjx_version: str, warp_installed: bool, differentiable_reset: bool
) -> str:
    """The physics physics="auto" runs: MuJoCo Warp wherever it can run, as
    it is much faster on a GPU (an L40S stepped 50 HalfCheetah-v5 environments
    15 times faster on it than on pure JAX), else MJX's pure JAX: on a CPU, on
    a MuJoCo before 3.13, without the warp package, and with gradients through
    the reset."""
    usable = on_gpu and warp_supported(mjx_version) and warp_installed
    return "warp" if usable and not differentiable_reset else "jax"


def _on_playground(env_id: str) -> bool:
    """Whether env_id builds a MuJoCo Playground env, the only kind physics
    chooses an implementation of."""
    if env_id.startswith(MUJOCO_PREFIX) or env_id in _PLAYGROUND_BUILDERS:
        return True
    playground = _installed("mujoco_playground")
    return playground is not None and env_id in playground.registry.ALL_ENVS


def _resolve_physics(physics: str, differentiable_reset: bool) -> str:
    if physics == "warp":
        _check_warp_physics(differentiable_reset)
    if physics != "auto":
        return physics
    return default_physics(
        jax.default_backend() == "gpu",
        importlib.metadata.version("mujoco-mjx"),
        importlib.util.find_spec("warp") is not None,
        differentiable_reset,
    )


def build_env_from_id(
    env_id: str,
    n_envs: int = 1,
    fresh_reset: bool = True,
    *,
    episode_length: Optional[int] = None,
    action_repeat: int = 1,
    differentiable_reset: bool = False,
    episode_keys: bool = True,
    physics: str = "auto",
) -> tuple[EnvType, Optional[EnvParams]]:
    """Build a wrapped env from its id (gymnax, Brax, MuJoCo Playground,
    mujoco:, octax:, craftax:, navix: or gymnasium:).

    The id "mujoco:" followed by ID builds Gymnasium's MuJoCo task ID (such as
    "mujoco:Reacher-v5") on MJX, from the gymnasium-mjx package (the
    gymnasium-mjx extra), with the playground stack; episode_length
    defaults to the task's time limit in Gymnasium's registry, and to 1000
    for every other id.

    The id "gymnasium:" followed by ID builds the Gymnasium environment ID, which
    steps in Python (ajax.environments.gymnasium.GymnasiumEnv); the
    keywords below other than action_repeat do not concern it.

    The id "octax:" followed by GAME builds octax's arcade game GAME (such as
    "octax:brix") as a gymnax env
    (ajax.environments.octax.OctaxGame), from the octax package
    (the octax extra); episode_length defaults to octax's 4,500
    steps, and action_repeat is refused, octax's own frame skip being
    one already.

    The ids "craftax:" followed by TASK and "navix:" followed by TASK build
    Craftax's symbolic task TASK (such as "craftax:Craftax-Symbolic-v1",
    ajax.environments.craftax.CraftaxTask) and Navix's task TASK (such as
    "navix:Navix-Empty-5x5-v0", ajax.environments.navix.NavixTask), each
    from its package (the craftax and navix extras), with a flat
    observation; episode_length defaults to the task's own time limit, and
    action_repeat is refused.

    fresh_reset only concerns mujoco_playground envs (see
    the playground builder); gymnax and Ajax's brax stack already draw a
    new initial state for every episode.

    action_repeat (default 1) repeats each agent action for that many
    simulator steps on brax / playground envs (see
    the playground builder); episode_length (a keyword, default
    1000) then counts simulator steps. gymnax envs do not support it.

    differentiable_reset concerns the auto-resets that compute a fresh
    reset inside step: brax envs, and playground envs with
    fresh_reset=True (the default). With differentiable_reset=False
    (the default) they evaluate the reset only on steps where some env is
    done, inside a lax.while_loop, because the reset can cost as much as
    many env steps. Gradients through such an env still flow with respect
    to the actions, the policy parameters and the env state, and forward
    mode (jax.jvp) works with respect to anything.
    Only reverse mode *through the reset itself* -- jax.grad with
    respect to something the reset depends on, such as physics parameters
    of the env -- fails, loudly, at trace time: "Reverse-mode
    differentiation does not work for lax.while_loop". Pass
    differentiable_reset=True for that case: the reset is then evaluated
    on every step and kept only for done envs, which reverse mode can cross,
    at the cost of a reset per step. Transitions are the same either way,
    up to float rounding. Gymnax envs (whose auto-reset is always computed)
    and playground's cached auto-reset ignore the flag, and evaluation
    (evaluate.setup_environment), which never differentiates, rebuilds
    the env with the default.

    episode_keys (default True) keys every env's resets by episode: env
    i's k-th episode starts, and on gymnax draws its dynamics, on keys of
    (i, k) alone, the same whatever the actions, updates and extensions
    before it (with_episode_keys). False keeps each backend's own
    auto-reset, which reproduces runs from before episode keys.
    playground's cached auto-reset (fresh_reset=False) ignores it.

    physics only concerns mujoco_playground envs, "mujoco:" ones
    included, and any other env refuses a value but "auto". "auto" (the
    default) is MuJoCo Warp on an NVIDIA GPU where it can run and MJX's
    pure JAX elsewhere (default_physics);
    "jax" is MJX's pure-JAX implementation on any device; "warp" is
    MuJoCo Warp, Playground's own default, which needs an NVIDIA GPU and
    cannot be differentiated through, so it refuses
    differentiable_reset=True.
    """
    check_action_repeat(action_repeat)
    if physics != "auto" and physics not in PLAYGROUND_PHYSICS:
        raise ValueError(
            f"physics={physics!r}: expected 'auto' or one of {PLAYGROUND_PHYSICS}."
        )
    if physics != "auto" and not _on_playground(env_id):
        # Every other source has one implementation, so physics changed nothing.
        raise ValueError(
            f"physics={physics!r} picks a MuJoCo Playground env's implementation,"
            f" and {env_id!r} is not one: leave physics='auto'."
        )
    if env_id.startswith(MUJOCO_PREFIX):
        tasks = _gymnasium_mjx().TASKS
        task_id = env_id.removeprefix(MUJOCO_PREFIX)
        if task_id not in tasks:
            raise ValueError(f"No MuJoCo task {task_id!r}; known: {sorted(tasks)}.")
        return _build_playground_env(
            env_id,
            n_envs=n_envs,
            episode_length=episode_length or tasks[task_id].episode_length,
            action_repeat=action_repeat,
            fresh_reset=fresh_reset,
            differentiable_reset=differentiable_reset,
            episode_keys=episode_keys,
            physics=_resolve_physics(physics, differentiable_reset),
        ), None
    if env_id.startswith(OCTAX_PREFIX):
        if action_repeat > 1:
            raise NotImplementedError(
                f"action_repeat={action_repeat} is not supported on octax games"
                f" ({env_id!r}): each step already holds the action for octax's"
                " 4 frames."
            )
        from ajax.environments.octax import OctaxGame

        game = OctaxGame(env_id.removeprefix(OCTAX_PREFIX), episode_length)
        # Flat, as every gymnax image env (below): cnn_image_shape rebuilds it.
        return with_episode_keys(
            FlattenObservationWrapper(game), episode_keys
        ), game.default_params
    if env_id.startswith((CRAFTAX_PREFIX, NAVIX_PREFIX)):
        return _build_craftax_or_navix(
            env_id, episode_length, action_repeat, episode_keys
        )
    episode_length = episode_length or 1000
    if env_id.startswith(GYMNASIUM_PREFIX):
        # Opt-in only: an id without the prefix never falls back to Gymnasium.
        if action_repeat > 1:
            raise NotImplementedError(
                f"action_repeat={action_repeat} is not supported on Gymnasium envs"
                f" ({env_id!r})."
            )
        from ajax.environments.gymnasium import GymnasiumEnv

        gymnasium_env = GymnasiumEnv(env_id.removeprefix(GYMNASIUM_PREFIX))
        return gymnasium_env, gymnasium_env.default_params

    if env_id in gymnax.registered_envs:
        if action_repeat > 1:
            raise NotImplementedError(
                f"action_repeat={action_repeat} is not supported on gymnax envs"
                f" ({env_id!r}); it is implemented for brax / mujoco_playground"
                " envs only (no gymnax task in the reproduced papers uses it)."
            )
        env, env_params = gymnax.make(env_id)
        if env_id.endswith("-MinAtar"):
            env = MinAtarGame(env)
        # Ajax's actor/critic heads consume a flat observation vector: a Dense
        # layer applied to an unflattened (H, W, C) observation produces one
        # action distribution *per spatial cell* instead of one per env. That
        # silently yields (n_envs, H, W)-shaped actions, which classic-control
        # envs absorb by broadcasting but grid envs reject when indexing
        # (e.g. MinAtar's action_set[action]). Flatten here so every gymnax
        # env presents a 1-D observation; the optional CNN encoder re-forms
        # (H, W, C) from the flat vector via cnn_image_shape.
        if len(env.observation_space(env_params).shape) > 1:
            env = FlattenObservationWrapper(env)
        return with_episode_keys(env, episode_keys), env_params

    # External callers (e.g. SafetyExperiments) may register a playground
    # builder for an env id that is not part of mp_registry.ALL_ENVS
    # (e.g. a custom MJX env composed from our own MJCF); a registered
    # builder owns its stack and ignores the auto-reset flags.
    if _on_playground(env_id):
        return _build_playground_env(
            env_id,
            n_envs=n_envs,
            episode_length=episode_length,
            action_repeat=action_repeat,
            fresh_reset=fresh_reset,
            differentiable_reset=differentiable_reset,
            episode_keys=episode_keys,
            physics=_resolve_physics(physics, differentiable_reset),
        ), None

    if env_id not in _BRAX_BUILDERS and _installed("brax.envs") is None:
        raise _unknown_env(env_id)
    return _build_brax_env(
        env_id,
        n_envs=n_envs,
        episode_length=episode_length,
        action_repeat=action_repeat,
        differentiable_reset=differentiable_reset,
        episode_keys=episode_keys,
    ), None


def _build_craftax_or_navix(
    env_id: str, episode_length: Optional[int], action_repeat: int, episode_keys: bool
) -> tuple[EnvType, EnvParams]:
    """A "craftax:" or "navix:" id's task, its resets keyed by episode."""
    craftax = env_id.startswith(CRAFTAX_PREFIX)
    if action_repeat > 1:
        raise NotImplementedError(
            f"action_repeat={action_repeat} is not supported on"
            f" {'Craftax' if craftax else 'Navix'} tasks ({env_id!r})."
        )
    task_id = env_id.partition(":")[2]
    task: gymnax.environments.environment.Environment
    if craftax:
        from ajax.environments.craftax import CraftaxTask

        task = CraftaxTask(task_id, episode_length)
    else:
        from ajax.environments.navix import NavixTask

        task = NavixTask(task_id, episode_length)
    return with_episode_keys(task, episode_keys), task.default_params


def with_episode_keys(env: EnvType, on: bool = True) -> EnvType:
    """A gymnax env with its resets keyed by episode: an
    EpisodeKeyedAutoResetWrapper directly over the env, under the task's
    own wrappers, each copied onto the keyed env. With on=False, a copy
    marked to keep the env's own auto-reset, which prepare_env then leaves
    as it is. A brax or playground stack keys its resets in its auto-reset
    wrapper instead (build_env_from_id's episode_keys)."""
    if get_env_type(env) != "gymnax":
        raise ValueError(
            "with_episode_keys keys a gymnax env's resets; a brax or playground"
            " stack keys them in its auto-reset: build_env_from_id(env_id, ...,"
            " episode_keys=...)"
        )
    if not on:
        return _record_build(copy.copy(env), EnvBuild(episode_keys=False))
    if any(
        isinstance(layer, EpisodeKeyedAutoResetWrapper) for layer in wrapper_chain(env)
    ):
        return env
    return _keyed_under(env)


def _keyed_under(env: EnvType) -> EnvType:
    inner = getattr(env, "__dict__", {}).get("_env")
    if inner is None:
        return EpisodeKeyedAutoResetWrapper(env)
    rewrapped = copy.copy(env)
    rewrapped._env = _keyed_under(inner)
    if isinstance(rewrapped, NormalizeVecObservationGymnax):
        rewrapped._trace_reset()  # the state class it extends is now keyed
    return rewrapped


def add_ajax_wrappers(
    env: EnvType,
    *,
    normalize_obs: bool = False,
    normalize_reward: bool = False,
    gamma: Optional[float] = None,
    train: bool = True,
    norm_info: Optional[EnvNormalizationInfo] = None,
) -> EnvType:
    """Ajax's own layers over a task env: the observation / reward
    normaliser (train=False with norm_info freezes its statistics),
    then, on a continuous action space only, the clip to its bounds. The
    one place they are composed."""
    ClipAction, NormalizeVecObservation = get_wrappers(get_env_type(env))
    if normalize_obs or normalize_reward:
        env = NormalizeVecObservation(
            env,
            train=train,
            norm_info=norm_info,
            normalize_obs=normalize_obs,
            normalize_reward=normalize_reward,
            gamma=gamma if normalize_reward else None,
        )
    if check_if_environment_has_continuous_actions(env):
        env = ClipAction(env)
    return env


_CLIPS = (ClipAction, ClipActionBrax)
_NORMALISERS = (NormalizeVecObservationGymnax, NormalizeVecObservationBrax)


def strip_ajax_wrappers(env: EnvType) -> tuple[EnvType, dict]:
    """The task env under Ajax's own layers, and the keywords that rebuild
    those layers with add_ajax_wrappers. Everything under them is
    the task: the user's wrappers, the flattening of
    build_env_from_id, a brax stack's time limit. A
    MeasuredRewardWrapper comes off and stays off: it is what training reads,
    and an evaluation reports the true reward."""
    layers: dict = {}
    for layer in wrapper_chain(env):
        if isinstance(layer, _NORMALISERS):
            layers.update(
                {
                    "normalize_obs": layer.normalize_obs,
                    "normalize_reward": layer.normalize_reward,
                    "gamma": layer.gamma,
                }
            )
        elif not isinstance(layer, (*_CLIPS, MeasuredRewardWrapper)):
            return layer, layers
    raise ValueError(f"No task env under the Ajax wrappers of {env!r}")


def rebuild_for_evaluation(
    env: Any,
    n_envs: int,
    episode_length: Optional[int],
    action_repeat: int,
    physics: str,
) -> Any:
    """A brax or playground task env (Ajax's own layers off) built again
    with n_envs envs, as its build record says (build_record_of): from its id, a
    playground task on physics, or a bare env object wrapped again, with
    training's auto-reset; the wrappers over the stack its builder returned
    go back over it. episode_length counts simulator steps; None is the
    task's own (_native_episode_length), not 1000, which would run past a
    shorter time limit (150 on Playground's manipulation tasks)."""
    users = _over_the_built_stack(env)
    build = build_record_of(env)
    env_id = build.env_id
    if env_id is None:
        env_id = type(get_raw_env(env)).__name__.lower()
    if episode_length is None:
        episode_length = _native_episode_length(env)
    shared: dict[str, Any] = {
        "n_envs": n_envs,
        "episode_length": int(episode_length),
        "action_repeat": action_repeat,
        "episode_keys": build.episode_keys,
    }
    if build.prebuilt is not None and check_env_is_playground(env):
        rebuilt = wrap_playground_env(
            build.prebuilt, fresh_reset=build.fresh_reset, **shared
        )
    elif build.prebuilt is not None:
        rebuilt = _wrap_brax_task(build.prebuilt, **shared)
    elif check_env_is_playground(env):
        rebuilt = _build_playground_env(
            env_id, fresh_reset=build.fresh_reset, physics=physics, **shared
        )
    else:
        rebuilt = _build_brax_env(env_id, **shared)
    if build.seed is not None:
        rebuilt = with_seed(rebuilt, build.seed)
    for layer in reversed(users):
        user_layer = copy.copy(layer)
        user_layer.env = rebuilt
        rebuilt = user_layer
    return rebuilt


def takes_seed(env: EnvType) -> bool:
    """Whether env's task env (under every wrapper) varies with the run's
    seed: it defines for_seed (with_seed)."""
    return callable(getattr(get_raw_env(env), "for_seed", None))


def with_seed(env: EnvType, seed: Any) -> EnvType:
    """env for the run with the given seed: its task env (under every wrapper)
    replaced by task.for_seed(seed), each wrapper over it copied onto the
    new one. The train function calls it once per member, inside the member's
    program: seed is the integer the member trains with (train(seed=[0, 3])
    gives 0 and 3), a scalar int32 array, traced under the seed vmap.

    Under the seed vmap an env receives only PRNG keys, which cannot say
    which seed a member is. A task whose episodes depend on the seed
    (Meta-World's MT1(task, seed) gives each seed its own goals) defines
    for_seed(self, seed), returning a copy of itself whose reset and
    step read seed as an array (to pick its row of a table of task
    parameters, say), never as a Python int. The seed, not the member's
    index: the index depends on how the members are packed (the seeds of a
    call, a sweep's configurations), while seed 3 is seed 3 alone or with
    others, and two configurations of a sweep on one seed share its tasks.

    A brax or playground stack's build record keeps the seed, so the
    evaluation's rebuild (rebuild_for_evaluation) seeds the env it builds;
    a gymnax evaluation keeps the training env's task."""
    layers = list(wrapper_chain(env))
    seeded = layers[-1].for_seed(seed)
    copies = []
    for layer in reversed(layers[:-1]):
        layer_copy = copy.copy(layer)
        held = layer_copy.__dict__
        held["_env" if "_env" in held else "env"] = seeded
        copies.append(layer_copy)
        seeded = layer_copy
    if get_env_type(env) == "brax":
        # The record on its own layer, or a new one on the outermost when no
        # layer holds one (a deeper record would be shadowed).
        recorded = [c for c in copies if "_ajax_build" in c.__dict__] or [seeded]
        build = recorded[-1].__dict__.get("_ajax_build", EnvBuild())
        recorded[-1].__dict__["_ajax_build"] = dataclasses.replace(build, seed=seed)
    return seeded


def _over_the_built_stack(env: Any) -> list:
    """The wrappers over the stack a builder returned, outermost first: those
    over the layer naming its id (a build record's or _ajax_env_id), none
    when no layer names one (the whole env is built again from its id)."""
    over: list = []
    for layer in wrapper_chain(env):
        attributes = getattr(layer, "__dict__", {})
        build = attributes.get("_ajax_build")
        if "_ajax_env_id" in attributes or getattr(build, "env_id", None) is not None:
            return over
        over.append(layer)
    return []


def prepare_env(
    env_id: Union[str, EnvType],
    episode_length: Optional[int] = None,
    env_params: Optional[EnvParams] = None,
    n_envs: int = 1,
    normalize_obs: bool = False,
    normalize_reward: bool = False,
    gamma: Optional[float] = None,  # Discount factor for reward normalization
    action_repeat: int = 1,
) -> Tuple[EnvType, Optional[EnvParams], Union[str, EnvType], bool]:
    """The env an agent trains on, with Ajax's wrappers on top.

    The env_id parameter takes either an id or an env object, despite its
    name. An id is built with build_env_from_id, at its default physics,
    fresh_reset, episode_keys and differentiable_reset; to set those, build
    the env yourself and pass the object. Given env_params with a gymnax id
    are kept, and the id's defaults fill in when none are given; given
    env_params with a Brax or Playground id are refused, because those envs
    are configured by their builders. Given env_params with an env object
    are returned unchanged. An env object that is a bare MuJoCo Playground
    env is wrapped as one built from an id would be. Any other env object is
    used as it is, and refuses an action repeat, because evaluation's
    rebuild could not keep that repeat. A Brax or Playground stack built by
    hand has no id to rebuild from: evaluation wraps its task object again
    in Ajax's stack, keeping the task's constructor arguments but not the
    wrappers it was trained under.

    Every env then gets Ajax's own layers (add_ajax_wrappers): the
    normaliser that normalize_obs, normalize_reward and gamma configure, and
    on a continuous action space the clip to the action bounds.

    Returns the tuple (env, env_params, env_id, continuous): the wrapped env,
    its params (the given ones, else a gymnax id's defaults; None for a Brax
    or Playground id, and whatever was given for an env object), env_id as
    given, and whether the actions are continuous.
    """
    check_action_repeat(action_repeat)
    if isinstance(env_id, str):
        env, default_params = build_env_from_id(
            env_id,
            episode_length=episode_length,
            n_envs=n_envs,
            action_repeat=action_repeat,
        )
        # Params given with a gymnax id are the env's: the defaults only
        # fill in for none. brax / playground ids are configured by their
        # builders and take no params, so given ones would be ignored.
        if env_params is None:
            env_params = default_params
        elif default_params is None:
            raise ValueError(
                f"env_params are gymnax params, but {env_id!r} is a brax /"
                " mujoco_playground env, configured by its builder: pass"
                " env_params=None"
            )
    elif check_env_is_playground(env_id) and get_raw_env(env_id) is env_id:
        env = wrap_prebuilt_playground_env(
            env_id, n_envs, episode_length, action_repeat
        )
    else:
        env = env_id  # Assume prebuilt env
        # Action repeat lives in the EpisodeWrapper Ajax composes when it
        # builds an env from its id, and the eval rebuild
        # (evaluate.setup_environment) rebuilds from that id. A prebuilt
        # env carries its own wrapper stack, so neither a requested repeat
        # nor one the env already carries can be kept consistent between
        # the env, EnvironmentConfig.action_repeat and the eval rebuild:
        # both raise. The check reads the env itself, not only the argument.
        env_repeat = env_action_repeat(env)
        if action_repeat > 1 or env_repeat != 1:
            raise ValueError(
                f"Action repeat (action_repeat={action_repeat}, the prebuilt env"
                f" repeats each action {env_repeat} times) is only supported for"
                " envs built from an id. Pass the env id and action_repeat, or"
                " register a builder that accepts `action_repeat`"
                " (register_brax_builder / register_playground_builder) and pass"
                " its id."
            )
        build = build_record_of(env)
        if (
            get_env_type(env) == "brax"
            and build.env_id is None
            and build.prebuilt is None
        ):
            # A stack built by hand has no id to rebuild evaluation's from (its
            # class name is not one: InvertedPendulum's id is
            # inverted_pendulum), so evaluation wraps its task object again.
            raw = get_raw_env(env)
            env = _record_build(env, EnvBuild(env_id=type(raw).__name__, prebuilt=raw))
    if get_env_type(env) == "gymnax" and build_record_of(env).episode_keys:
        env = with_episode_keys(env)
    continuous = check_if_environment_has_continuous_actions(env)
    env = add_ajax_wrappers(
        env,
        normalize_obs=normalize_obs,
        normalize_reward=normalize_reward,
        gamma=gamma,
    )
    return env, env_params, env_id, continuous


# The old private names, for downstream projects that import them;
# to be removed in a later release.
_EnvBuild = EnvBuild
_build_of = build_record_of
_rebuild_for_evaluation = rebuild_for_evaluation

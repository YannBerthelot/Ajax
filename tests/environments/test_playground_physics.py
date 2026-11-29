"""Which physics a Playground task runs on.

Contract (from the task: Ajax crashed on a GPU, and the CPU benchmark's
numbers all come from MJX's pure-JAX physics; since 2026-11-28 the owner's
"Make Warp the default physics on NVIDIA GPUs", falling back to pure JAX
where Warp cannot run):

- by default, an NVIDIA GPU gets Warp wherever Warp can run, and every
  other case pure JAX; ``physics="jax"`` keeps pure JAX on a GPU;
- ``physics="warp"`` reaches Playground;
- the evaluation rebuild keeps the training environment's physics;
- an unknown name is refused rather than passed on to Playground;
- Warp is refused, with its reason, where it cannot run: on a MuJoCo before
  3.13, whose Warp does not export the flag for dropped convex collisions
  (checked in the mujoco-mjx 3.6 to 3.15 wheels: the flag appears in 3.11,
  its export in 3.13), without a GPU (its kernels are CUDA only), and
  wherever gradients must cross the physics (``differentiable_reset``, APG),
  as MJX gives Warp no gradient rule;
- a Warp step that ran out of contact, convex-collision or constraint room
  stops the run rather than going on with dropped contacts.

How much convex-collision scratch a ``"mujoco:"`` task's physics call
allocates is the gymnasium-mjx package's contract, tested there.
"""

import importlib.metadata
import importlib.util

import jax
import jax.numpy as jnp
import pytest
from flax import struct

from ajax.environments.create import (
    build_env_from_id,
    default_physics,
    warp_supported,
)
from ajax.evaluate import setup_environment

registry = pytest.importorskip("mujoco_playground").registry

TASK = "CartpoleBalance"

WARP_SUPPORTED = warp_supported(importlib.metadata.version("mujoco-mjx"))
needs_warp = pytest.mark.skipif(
    not WARP_SUPPORTED, reason="Warp is refused on a MuJoCo before 3.13"
)


@pytest.mark.parametrize(
    "version, supported",
    [("3.6.0", False), ("3.12.0", False), ("3.13.0", True), ("3.15.0", True)],
)
def test_warp_is_supported_from_mujoco_3_13(version, supported):
    assert warp_supported(version) is supported


def test_warp_on_this_mujoco_is_built_or_refused_by_its_version(monkeypatch):
    """Catches an old MuJoCo reaching Warp, whose dropped convex collisions
    Ajax could not see: the build is refused there, naming the version needed,
    before anything else is asked of the machine."""
    monkeypatch.setattr(jax, "default_backend", lambda: "cpu")
    reason = "needs an NVIDIA GPU" if WARP_SUPPORTED else "needs MuJoCo 3.13"

    with pytest.raises(ValueError, match=reason):
        build_env_from_id(TASK, physics="warp")


def physics_of(env) -> str:
    return env.unwrapped.mjx_model.impl.value


@pytest.mark.parametrize(
    "on_gpu, version, installed, differentiable, expected",
    [
        (True, "3.15.0", True, False, "warp"),
        (False, "3.15.0", True, False, "jax"),  # Warp's kernels are CUDA only
        (True, "3.12.0", True, False, "jax"),  # dropped convex collisions unseen
        (True, "3.15.0", False, False, "jax"),  # no warp package
        (True, "3.15.0", True, True, "jax"),  # no gradient rule for Warp
    ],
)
def test_the_default_is_warp_only_where_warp_can_run(
    on_gpu, version, installed, differentiable, expected
):
    """Catches the default sending a run to Warp where it fails or drops
    collisions unseen, or leaving a GPU on pure JAX, which stepped 50
    HalfCheetah-v5 environments 15 times slower on an L40S."""
    assert default_physics(on_gpu, version, installed, differentiable) == expected


def test_physics_jax_keeps_pure_jax_on_a_gpu(monkeypatch):
    """Catches the crash on GPU, now for the opt-out: choosing pure JAX must not
    leave a GPU on Playground's Warp default. No test machine has a GPU, so the
    backend query is stubbed to reach that path."""
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")

    env, _ = build_env_from_id(TASK, physics="jax")

    assert physics_of(env) == "jax"


def test_the_default_on_a_cpu_is_pure_jax(monkeypatch):
    """Catches the default reaching Warp on a CPU, where MJX fails deep in
    tracing with "Unknown backend cuda"."""
    monkeypatch.setattr(jax, "default_backend", lambda: "cpu")

    env, _ = build_env_from_id(TASK)

    assert physics_of(env) == "jax"


@pytest.fixture
def physics_requested(monkeypatch):
    """Records the physics each build asks Playground for. Warp needs a GPU to
    build and no test machine has one, so the backend query is stubbed to pass
    the GPU check and the request is what can be observed: every build
    underneath stays pure JAX."""
    if not WARP_SUPPORTED:
        pytest.skip("Warp is refused on a MuJoCo before 3.13")
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    requested = []
    load = registry.load

    def recording_load(env_id, config_overrides):
        requested.append(config_overrides["impl"])
        return load(env_id, config_overrides={"impl": "jax"})

    monkeypatch.setattr(registry, "load", recording_load)
    return requested


def test_the_default_on_a_gpu_reaches_playground_as_warp(physics_requested):
    """Catches a default that resolves to Warp and then builds pure JAX."""
    if importlib.util.find_spec("warp") is None:
        pytest.skip("the default needs the warp package to choose Warp")

    build_env_from_id(TASK)

    assert physics_requested == ["warp"]


def test_the_default_with_gradients_through_the_reset_is_pure_jax(
    physics_requested,
):
    """Catches the default refusing a differentiable reset on a GPU, which pure
    JAX runs, rather than falling back to it."""
    build_env_from_id(TASK, differentiable_reset=True)

    assert physics_requested == ["jax"]


def test_physics_warp_reaches_playground(physics_requested):
    """Catches an option that is accepted and then ignored."""
    build_env_from_id(TASK, physics="warp")

    assert physics_requested == ["warp"]


@pytest.mark.parametrize("physics", ["warp", "auto"])
def test_evaluation_keeps_the_training_physics(physics_requested, physics):
    """Catches evaluating on other physics than the agent trained on: the
    rebuild starts again from the task's id, and must not resolve the
    default anew."""
    if physics == "auto" and importlib.util.find_spec("warp") is None:
        pytest.skip("the default needs the warp package to choose Warp")
    env, env_params = build_env_from_id(TASK, physics=physics)

    setup_environment(env, env_params, num_episodes=2, norm_info=None)

    assert physics_requested == ["warp", "warp"]


def test_an_unknown_physics_is_refused():
    """Catches a misspelt name reaching Playground, whose error names neither
    the option nor the choices."""
    with pytest.raises(ValueError, match="physics"):
        build_env_from_id(TASK, physics="mujoco")


@needs_warp
def test_warp_without_a_gpu_is_refused_with_the_reason(monkeypatch):
    """Catches Warp reaching MJX on a CPU, which fails deep in tracing with
    "Unknown backend cuda", naming neither the option nor a way out."""
    monkeypatch.setattr(jax, "default_backend", lambda: "cpu")

    with pytest.raises(ValueError, match="needs an NVIDIA GPU"):
        build_env_from_id(TASK, physics="warp")


def test_warp_with_gradients_through_the_reset_is_refused(physics_requested):
    """Catches a differentiable reset accepted on Warp, which has no gradient
    rule: the request fails before any build."""
    with pytest.raises(ValueError, match="cannot be differentiated through"):
        build_env_from_id(TASK, physics="warp", differentiable_reset=True)

    assert physics_requested == []


def test_apg_refuses_warp_physics_with_the_reason(physics_requested):
    """Catches APG, which back-propagates through the simulator, taking Warp
    physics without saying that Warp is why."""
    from ajax.agents.APG.APG import APG

    env, _ = build_env_from_id(TASK, n_envs=2, physics="warp")

    with pytest.raises(ValueError, match="cannot be differentiated through"):
        APG(env, n_envs=2)


@struct.dataclass
class _WarpCounters:
    """MuJoCo Warp's counters and capacities, as MJX keeps them in Data._impl."""

    nacon: jax.Array
    ncollision: jax.Array
    naconmax: jax.Array
    nefc: jax.Array
    njmax: jax.Array
    overflow: jax.Array
    naccdmax: jax.Array


@struct.dataclass
class _WarpData:
    _impl: _WarpCounters


@struct.dataclass
class _CountingState:
    data: _WarpData


class _CountingEnv:
    """A stand-in Warp env whose step reports the counts it is given: the
    batch's contacts and broadphase pairs, each world's constraint rows, and
    each world's overflow flags (MuJoCo Warp's OverflowType bits)."""

    def reset(self, rng):
        return self.step(None, (0, 0, 0, 0))

    def step(self, state, counts):
        contacts, pairs, rows, flags = counts
        warp = _WarpCounters(
            nacon=jnp.array([contacts]),
            ncollision=jnp.array([pairs]),
            naconmax=jnp.array(48),
            nefc=jnp.full(3, rows),
            njmax=jnp.array(64),
            overflow=jnp.array([0, flags, 0]),
            naccdmax=jnp.array(21),
        )
        return _CountingState(_WarpData(warp))


def _overflow_bits() -> tuple[int, int]:
    """MuJoCo Warp's flags for a convex (CCD) buffer that ran out, and for a
    solver that hit its iteration limit, which drops nothing."""
    from mujoco.mjx.third_party.mujoco_warp import OverflowType

    return int(OverflowType.CCD), int(OverflowType.ITERATIONS)


CONVEX, ITERATIONS = _overflow_bits() if WARP_SUPPORTED else (None, None)


@pytest.mark.parametrize(
    "counts, dropped",
    [
        ((49, 0, 0, 0), "contacts"),
        ((0, 49, 0, 0), "contacts"),
        ((0, 0, 65, 0), "constraints"),
        ((0, 0, 0, CONVEX), "convex collisions"),
    ],
)
@needs_warp
def test_a_warp_step_that_ran_out_of_room_stops_the_run(counts, dropped):
    """Catches Warp dropping contacts, constraints or convex collisions with
    only a printed warning: with too many worlds for its contact buffer the
    physics went on wrong (47 Hopper worlds overflowed the default 48
    contacts). Convex collisions have no counter, only a per-world flag."""
    from ajax.wrappers import WarpCapacityWrapper

    env = WarpCapacityWrapper(_CountingEnv())
    step = jax.jit(env.step, static_argnums=1)
    jax.block_until_ready(step(None, (48, 48, 64, ITERATIONS)))  # full, not over

    with pytest.raises(jax.errors.JaxRuntimeError, match=f"Warp dropped {dropped}"):
        jax.block_until_ready(step(None, counts))


def test_only_a_warp_stack_checks_its_room(physics_requested):
    """Catches the check missing from the Warp stack, or costing pure JAX a
    host callback on every step."""
    from ajax.environments.utils import wrapper_chain
    from ajax.wrappers import WarpCapacityWrapper

    def checks(env) -> bool:
        return any(
            isinstance(layer, WarpCapacityWrapper) for layer in wrapper_chain(env)
        )

    assert checks(build_env_from_id(TASK, physics="warp")[0])
    assert not checks(build_env_from_id(TASK, physics="jax")[0])


#: A Pusher state whose forearm and wrist touch the object (5 contacts, among
#: them capsule-on-cylinder ones that MuJoCo Warp's convex code handles),
#: found by sampling arm poses in C MuJoCo with the object under the tip.
PUSHER_ARM_ON_OBJECT = [0.633, 0.52, 1.492, -0.427, -1.492, -0.156, -1.399]
PUSHER_OBJECT_UNDER_TIP = [-0.24, 0.198]


@needs_warp
def test_a_batch_beyond_the_convex_room_stops_the_run(monkeypatch):
    """Catches convex collisions dropped unnoticed, which no counter shows:
    with no room for them, Pusher's arm pressed on its object must stop
    the run, read from the overflow flag MuJoCo Warp itself sets."""
    gymnasium_mjx = pytest.importorskip("gymnasium_mjx")
    from gymnasium_mjx.playground import PlaygroundTask

    from ajax.wrappers import WarpCapacityWrapper

    monkeypatch.setattr(gymnasium_mjx.base, "WARP_WORLDS", 0)
    task = PlaygroundTask(gymnasium_mjx.make("Pusher-v5", physics="warp"))
    env = WarpCapacityWrapper(task)
    qpos = jnp.array(PUSHER_ARM_ON_OBJECT + PUSHER_OBJECT_UNDER_TIP + [0.0, 0.0])

    def touching_step(key: jax.Array):
        state = task.reset(key)
        state = state.replace(data=task.task.set_state(qpos, task.task.init_qvel))
        return env.step(state, jnp.zeros(task.action_size))

    keys = jax.random.split(jax.random.PRNGKey(0), 2)
    with pytest.raises(
        jax.errors.JaxRuntimeError, match="Warp dropped convex collisions"
    ):
        jax.block_until_ready(jax.jit(jax.vmap(touching_step))(keys))

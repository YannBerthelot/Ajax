"""A packed run whose state holds leaves every member shares.

MuJoCo Warp's DataWarp registers its own vmap rule, under which a few of its
fields (one contact buffer and its counters for all worlds, some of them
zero-size: mujoco.mjx.warp.types.DATA_NON_VMAP) are never batched, so the
state train returns holds leaves without a row per seed.

Contract (ajax.agents.devices.member_batched, ActorCritic.train, policy):

- a packed run on such an env resumes: seed_shared_leaves took row 0 of every
  leaf, an IndexError on a zero-size one (5 packed Meta-World seeds on bob);
- a run in parts (runs_at_once, devices) returns a state shaped as the run of
  every member at once, one shared buffer whole, and resumes in parts;
- policy(state, seed_index) acts with that seed's rows, the shared leaves
  whole;
- a resume hands back unbatched only the leaves equal on every seed that its
  program keeps unbatched (ActorCritic.train, kept_unbatched), so a leaf
  equal by chance does not change the program it compiles.

The env is the real one, gymnasium-mjx's Reacher on MuJoCo Warp, on the CPU;
gymnax's Pendulum for the last.
"""

import importlib.metadata
import logging
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ajax import PPO, SAC
from ajax.environments.create import WARP_MIN_MUJOCO, warp_supported

SEEDS = [0, 1]
CPU = jax.devices("cpu")[0]


@pytest.fixture(scope="module")
def warp_reacher_ppo():
    gymnasium_mjx = pytest.importorskip("gymnasium_mjx")
    playground = pytest.importorskip("gymnasium_mjx.playground")
    installed = importlib.metadata.version("mujoco-mjx")
    if not warp_supported(installed):
        wanted = ".".join(str(part) for part in WARP_MIN_MUJOCO)
        pytest.skip(f"Warp needs MuJoCo {wanted}; mujoco-mjx {installed} is here")
    env = playground.PlaygroundTask(gymnasium_mjx.make("Reacher-v5", physics="warp"))
    return PPO(
        env,
        n_envs=2,
        n_steps=4,
        batch_size=8,
        n_epochs=1,
        actor_architecture=("8", "tanh"),
        critic_architecture=("8", "tanh"),
    )


def trained(agent):
    state, _ = agent.train(seed=SEEDS, n_timesteps=8, logging_config=None)
    contacts = state.collector_state.env_state.data._impl.contact__elem
    assert contacts.shape[:1] != (len(SEEDS),)  # no seed axis: the case tested
    return state


def shapes(state) -> dict[str, tuple]:
    leaves = jax.tree_util.tree_flatten_with_path(state)[0]
    return {jax.tree_util.keystr(path): np.shape(leaf) for path, leaf in leaves}


def test_a_packed_warp_run_resumes(warp_reacher_ppo):
    first = trained(warp_reacher_ppo)

    state, _ = warp_reacher_ppo.train(
        seed=SEEDS, n_timesteps=8, logging_config=None, initial_state=first
    )

    np.testing.assert_array_equal(state.collector_state.timestep, [16, 16])


@pytest.mark.parametrize(
    "parts", [{"runs_at_once": 1}, {"devices": [CPU, CPU]}], ids=["groups", "devices"]
)
def test_a_warp_run_in_parts_holds_one_shared_buffer_and_resumes(
    warp_reacher_ppo, parts
):
    """Catches the parts' results joined leaf by leaf, and the members cut
    row by row: two parts of one seed stacked the contact buffer every world
    shares into one twice its size, and the resume cut it by seed, which
    MuJoCo Warp refused ("does not match naconmax"; SAC on Hopper on bob)."""
    packed = trained(warp_reacher_ppo)

    first, _ = warp_reacher_ppo.train(
        seed=SEEDS, n_timesteps=8, logging_config=None, **parts
    )
    state, _ = warp_reacher_ppo.train(
        seed=SEEDS, n_timesteps=8, logging_config=None, initial_state=first, **parts
    )

    assert shapes(first) == shapes(packed)
    np.testing.assert_array_equal(state.collector_state.timestep, [16, 16])


def test_a_seeds_policy_takes_its_rows_and_the_shared_leaves_whole(warp_reacher_ppo):
    state = trained(warp_reacher_ppo)

    policy = warp_reacher_ppo.policy(state, 1)

    kept = policy.agent_state
    contacts = state.collector_state.env_state.data._impl.contact__elem
    assert (
        kept.collector_state.env_state.data._impl.contact__elem.shape == contacts.shape
    )
    jax.tree.map(
        lambda own, packed: np.testing.assert_array_equal(own, packed[1]),
        kept.actor_state.params,
        state.actor_state.params,
    )


def program_keys(run, caplog: pytest.LogCaptureFixture) -> set[str]:
    """The persistent compile cache's keys of the programs run() handed XLA,
    each a hash of its program: compiled or read back from the cache, two
    programs alike have one key, however warm the cache is."""
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="jax._src.compiler"):
        run()
    messages = [record.getMessage() for record in caplog.records]
    return {m.split(" with key ")[1].strip("'") for m in messages if " with key " in m}


#: A gymnax SAC run of two seeds, in calls of 16 steps.
SEGMENT: dict[str, Any] = {"seed": SEEDS, "logging_config": None, "total_timesteps": 48}


def pendulum_sac() -> SAC:
    return SAC(
        "Pendulum-v1",
        n_envs=2,
        actor_architecture=("8", "relu"),
        critic_architecture=("8", "relu"),
        learning_starts=8,
        batch_size=8,
        buffer_size=64,
    )


def resumes_alike(agent: SAC, state, changed, caplog) -> bool:
    """Whether resuming ``changed`` (``state`` made otherwise), after
    resuming ``state``, runs only programs that resuming ``state`` ran."""
    as_trained = program_keys(
        lambda: agent.train(n_timesteps=16, initial_state=state, **SEGMENT), caplog
    )
    resumed = program_keys(
        lambda: agent.train(n_timesteps=16, initial_state=changed, **SEGMENT), caplog
    )
    assert as_trained  # the cache is on: the keys name the programs
    return resumed <= as_trained


def test_a_leaf_equal_on_every_seed_by_chance_resumes_in_the_same_program(caplog):
    """Seed 1's actor set to seed 0's: equal by chance, trained per seed. The
    resume runs the programs the resume of the state as trained ran, and
    compiles none of its own. Catches a resume handing back unbatched every
    leaf equal on every seed: its program then followed the values, and every
    segment of a SAC run on MuJoCo Warp, whose constraint solver's buffers are
    often equal on both seeds, compiled its program anew (8.6 s a call)."""
    agent = pendulum_sac()
    state, _ = agent.train(n_timesteps=16, **SEGMENT)
    copied = jax.tree.map(jnp.copy, state)  # a resume takes its state's buffers
    params = jax.tree.map(lambda x: x.at[1].set(x[0]), copied.actor_state.params)

    alike = copied.replace(actor_state=copied.actor_state.replace(params=params))

    assert resumes_alike(agent, state, alike, caplog)


def test_a_weakly_typed_leaf_resumes_in_the_program_of_a_strong_one(caplog):
    """A state whose temperature's Adam moment is weakly typed (built from a
    Python number, as fresh SAC runs returned it before train made its states
    strong) resumes in the programs of the same state with the moment strong.
    Catches the first resume of every such run compiling a program of its
    own, apart from every later one's by a conversion (SAC on Hopper, MuJoCo
    Warp: 7 s)."""
    agent = pendulum_sac()
    state, _ = agent.train(n_timesteps=16, **SEGMENT)
    moment = ".alpha.opt_state[0].mu['log_alpha']"

    def with_moment(weak: bool) -> Any:
        def replaced(path, leaf):
            copied = jnp.copy(leaf)  # a resume takes its state's buffers
            if jax.tree_util.keystr(path) != moment:
                return copied
            zeros = jnp.full(leaf.shape, 0.0)  # weakly typed, as 0.0 is
            return zeros if weak else jax.lax.convert_element_type(zeros, leaf.dtype)

        return jax.tree_util.tree_map_with_path(replaced, state)

    weak, strong = with_moment(weak=True), with_moment(weak=False)

    def at(tree):
        leaves = jax.tree_util.tree_flatten_with_path(tree)[0]
        return {jax.tree_util.keystr(path): leaf for path, leaf in leaves}[moment]

    assert at(weak).weak_type and not at(strong).weak_type  # the case tested
    assert resumes_alike(agent, strong, weak, caplog)

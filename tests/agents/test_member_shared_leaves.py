"""A packed run whose state holds leaves every member shares.

MuJoCo Warp's DataWarp registers its own vmap rule, under which a few of its
fields (one contact buffer and its counters for all worlds, some of them
zero-size: mujoco.mjx.warp.types.DATA_NON_VMAP) are never batched, so the
state train returns holds leaves without a row per seed.

Contract (ajax.agents.devices.member_batched, ActorCritic.train, policy):

- a packed run on such an env resumes: seed_shared_leaves took row 0 of every
  leaf, an IndexError on a zero-size one (5 packed Meta-World seeds on bob,
  2026-12-15);
- a run in parts (runs_at_once, devices) returns a state shaped as the run of
  every member at once, one shared buffer whole, and resumes in parts;
- policy(state, seed_index) acts with that seed's rows, the shared leaves
  whole.

The env is the real one, gymnasium-mjx's Reacher on MuJoCo Warp, on the CPU.
"""

import importlib.metadata

import jax
import numpy as np
import pytest

from ajax import PPO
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
    MuJoCo Warp refused ("does not match naconmax"; SAC on Hopper on bob,
    2026-12-15)."""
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

"""The GPU tier's smokes: short runs through paths that have broken on a GPU
while CPU CI stayed green.

CPU CI cannot see these. MuJoCo Warp runs on an NVIDIA GPU only
(build_env_from_id refuses it on the CPU), and on a GPU XLA places host
memory and runs Warp's custom calls where the CPU never does. Each test
names the bug it catches.

Contract (ActorCritic.train, docs/guide/performance.md, the one-program
sweep's check):

- a packed SAC run on Warp with its replay on the host resumes;
- a Warp run in groups resumes;
- a run with its replay on the host resumes in groups (xfail: not fixed);
- a sweep on Warp passes the one-program check and trains each member;
- a resumed train call repeated compiles no new program
  (xfail on Warp: each trace of a Warp custom call takes a new call_id).

Large tests, skipped without a GPU: ``make ci-gpu`` runs them with the other
large tests (docs/developer/testing.md, "The GPU tier").
"""

import json
import os
import pathlib
import subprocess
import sys

import jax
import numpy as np
import pytest

from ajax import SAC
from ajax.buffers.host import is_on_host
from ajax.environments.create import build_env_from_id
from ajax.extensions.annealing import MEW

pytest.importorskip("mujoco_playground")
pytest.importorskip("gymnasium_mjx")
pytestmark = [
    pytest.mark.large,
    pytest.mark.skipif(jax.default_backend() != "gpu", reason="needs an NVIDIA GPU"),
]

SEEDS = [0, 1]
#: Past learning_starts, so each call updates the networks.
STEPS = 32
ROOT = pathlib.Path(__file__).resolve().parents[2]


def warp_hopper() -> object:
    env, _ = build_env_from_id("mujoco:Hopper-v5", n_envs=2, physics="warp")
    return env


def tiny_sac(env: object, **options) -> SAC:
    return SAC(
        env,
        n_envs=2,
        learning_starts=16,
        buffer_size=256,
        batch_size=8,
        actor_architecture=("8", "relu"),
        critic_architecture=("8", "relu"),
        **options,
    )


def trained_then_resumed(agent: SAC, **options) -> object:
    first, _ = agent.train(
        seed=SEEDS, n_timesteps=STEPS, logging_config=None, **options
    )
    state, _ = agent.train(
        seed=SEEDS,
        n_timesteps=STEPS,
        logging_config=None,
        initial_state=first,
        **options,
    )
    return state


def test_a_packed_warp_run_with_its_replay_on_the_host_resumes():
    """Catches the resume taking row 0 of every leaf of a Warp state, the
    zero-size contact leaves the worlds share included (an IndexError,
    #629), and the host ring's reads that did not compile on a GPU (#631),
    as the EVarEst study runs: packed seeds, replay on the host."""
    state = trained_then_resumed(tiny_sac(warp_hopper(), replay_on_host=True))

    np.testing.assert_array_equal(state.collector_state.timestep, [2 * STEPS] * 2)
    replay = state.collector_state.buffer_state
    assert all(is_on_host(ring) for ring in jax.tree.leaves(replay.experience))


def test_a_warp_run_in_groups_resumes():
    """Catches the groups' results joined leaf by leaf: two groups of one
    seed stacked the contact buffer Warp's worlds share, and the resume cut
    it by seed ("does not match naconmax", #632)."""
    state = trained_then_resumed(tiny_sac(warp_hopper()), runs_at_once=1)

    np.testing.assert_array_equal(state.collector_state.timestep, [2 * STEPS] * 2)


@pytest.mark.xfail(
    reason="Not fixed (found 2026-12-15): a resumed run cuts its host ring"
    " into groups whose program does not compile on a GPU. Groups of 1 fail"
    " on a host-to-host Copy-start, groups of 2 on RuntimeProgramInputMismatch.",
    raises=jax.errors.JaxRuntimeError,
)
def test_a_run_with_its_replay_on_the_host_resumes_in_groups():
    """Catches a resumed run in groups whose host ring the groups' program
    cannot read on a GPU. Pendulum, no Warp: the same agent's packed
    resumes compile."""
    agent = tiny_sac("Pendulum-v1", replay_on_host=True)

    state = trained_then_resumed(agent, runs_at_once=1)

    np.testing.assert_array_equal(state.collector_state.timestep, [2 * STEPS] * 2)


def test_a_sweep_on_warp_trains_its_members_in_one_program():
    """Catches the one-program check refusing every field on Warp ("still
    holds the value the agent was built with"): the first trace of a step
    held a key the fresh auto-reset built in it, which later traces lacked
    (#633). An agent's field and an extension's, as the EVarEst study
    sweeps them."""
    agent = tiny_sac(warp_hopper(), extensions=(MEW(history=101),))
    sweep = [
        {"actor_learning_rate": 1e-3, "MEW.speed": 1e-2},
        {"actor_learning_rate": 3e-4, "MEW.speed": 1e-1},
    ]

    state, _ = agent.train(
        seed=[0], n_timesteps=STEPS, logging_config=None, sweep=sweep
    )

    np.testing.assert_array_equal(state.collector_state.timestep, [STEPS] * 2)


@pytest.mark.parametrize(
    "env",
    [
        "pendulum",
        pytest.param(
            "warp",
            marks=pytest.mark.xfail(
                reason="MuJoCo Warp's FFI custom calls take the next call_id"
                " of a counter at each trace (mujoco/mjx/third_party/warp/_src"
                "/jax/ffi.py), so each train call's program differs from the"
                " last and compiles anew. A fix shows here as an XPASS.",
                strict=False,
            ),
        ),
    ],
)
def test_a_repeated_resumed_call_compiles_no_new_program(env, tmp_path):
    """Catches a resumed call that recompiles what the same call compiled
    just before (on Warp, ~45 s per call of the EVarEst study's segments).
    In a process of its own on an empty cache: a warm one answers the
    second call with another process's programs. Pendulum checks the count
    itself: its repeated call compiles nothing."""
    run = subprocess.run(
        [sys.executable, "-m", "tests.gpu.repeated_call", env],
        cwd=ROOT,
        env={**os.environ, "AJAX_JAX_COMPILE_CACHE_DIR": str(tmp_path)},
        capture_output=True,
        text=True,
        check=True,
    )
    counts = json.loads(run.stdout.strip().splitlines()[-1])

    assert counts["resumed"] > 0  # the cache started empty: the count counts
    assert counts["repeated"] == 0

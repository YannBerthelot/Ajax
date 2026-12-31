"""The harness itself: calibrations, faults, pinned presets and answers, the
env builder's contract, the oracles and readers on known values (one 0-step
run), every exported agent probed, and the line caps: per file and 7,000 for
the directory."""

from __future__ import annotations

import functools
import importlib
import math
import os
import subprocess
import types
from typing import Any

import distrax
import jax
import jax.numpy as jnp
import numpy as np
import probing_environments.gymnax_envs as discrete
import pytest
from probing_environments.gymnax_envs import continuous_actions as continuous

import ajax
from ajax.networks.memory import MemoryConfig

from . import agents, envs, faults, oracles, runs, verdict
from . import readouts as R

# The plan's lines per file; test_framework 145 + 35 for the API's checks,
# + 26 (and envs.py + 15) for the probes observing 1 for 0 (CONSTANT_ZERO),
# faults/ 170 + 30 (the catalogue proves each probe's power); the action-box
# family: envs.py + 22, oracles.py + 20, test_framework + 5; family 2's
# cells: oracles.py + 2, test_episode_ends + 36, this note + 1; the two
# families' faults together: faults/ + 4, this note + 1; the imitation
# cells' faults: faults/ + 5, this note + 1; PriorData's cell: faults/ + 2,
# this note + 1; imitation on TD3, REDQ, ASAC, AVG: test_extensions + 25,
# faults/ + 4, this note + 1; APO's q7-cloning rate note: test_extensions
# + 4, this note + 1; DAgger's two cells: test_imitation 103, faults/ + 3,
# this note + 2; the offline mode's cell: test_offline 62, faults/ + 1, this
# note + 2; TD3+BC's cell: test_offline + 49, faults/ + 2, this note + 1.
# IQL's cell: test_offline + 67, faults/ + 3, test_p4_split_run + 2, this
# note + 2; CQL's cell: test_offline + 60, faults/ + 2, this note + 1;
# ReBRAC's cell: test_offline + 62, faults/ + 2, this note + 1; GAIL's
# cell: test_imitation + 40, faults/ + 3, this note + 1; its saturating
# cell: test_imitation + 35, faults/ + 1, this note + 1. The budget counts the
# harness alone (trainings moved to tests/probing/<area>/): test_framework + 3.
# Families leave the gate with fast catches: faults.py + 4, test_framework
# + 17, this note + 3; the memory family's two uncatalogued faults: faults/
# + 2, this note + 1; the families out of the gate, one a line once they
# outgrow one: faults.py + 13, this note + 2; every family out, the set
# goes: faults.py - 16, test_framework + 1, this note + 1; PQN as
# purejaxql's estimator: oracles.py + 2, test_extensions + 3, this note + 1;
# APO's time limits as xtma/apo's: oracles.py + 4, test_episode_ends + 5,
# faults/ + 1, this note + 2; CrossQ's cells: agents.py + 4, test_bookkeeping
# + 2, test_value_chains + 9, test_framework + 1, this note + 1; TQC's cells:
# agents.py + 2, test_bookkeeping + 4, test_value_chains + 8, this note + 1.
# SAC's former expert defaults, passed explicitly: test_extensions + 10,
# test_framework + 2 (the caps, each line an update; the budget's note),
# this note + 2. The scratch copy's shared skip set and cleanup: faults.py
# + 19, this note + 1. IBRL on REDQ and TD3: test_extensions + 48, faults/
# + 2, test_framework + 2 (this note, the budget's). IBRL's acting (three
# cells, four faults): test_action_stage + 70, faults/ + 4, test_framework
# + 3 (this note, the budget's). IBRL's soft choice (two cells, two faults):
# test_action_stage + 51, faults/ + 2, test_framework + 2 (this note; the
# caps and the budget change in place). EDGE's fixed gate reading no critic
# (one fault): faults/ + 1, this note + 1. JSRL on DQN and PQN (two cells,
# one fault): test_action_stage + 67, faults/ + 1, test_framework + 2.
# Faults no probe sees, caught by their fast tests alone: faults.py + 3,
# test_framework + 3 (this note, the budget's); E10 in the extension
# check's words: test_extensions + 3 (the caps and the budget in place).
# The q2 readout read at every carried step: test_memory + 11. Keys by name
# re-calibrate box-ASAC and REDQ's q2 windows of two: test_memory + 6,
# test_action_box + 6, test_framework + 4 (this note, the budget's). GAIL's
# signed cell at learning rates 2e-4: test_imitation + 11, test_framework + 2.
# The strict fault verdict (a node catches by an assertion): faults.py + 29,
# faults/ - 1 (a stale fault deleted), test_framework + 1 (this note, two
# imports fewer). The q5 cells' unmapped-collector fault: faults/ + 1,
# test_framework + 2 (this note, the budget's). SpecEnv's record as a
# wrapper: envs.py + 3, test_framework + 2. RVI-SAC's, ValueCentering's and
# ResetCost's cells (three, sixteen faults): test_average_reward 186, agents.py
# + 2 (its resume check's preset too), faults/ + 16, test_framework + 4 (this note, the caps, the budget's).
# Faults a fast test alone catches (contracts.jsonl, sixty): faults/ + 60,
# test_framework + 3 (this note, the budget's). The final evaluation's and the
# ledger's: faults/ + 4, test_framework + 1. The expert methods' fixes (JSRL's
# gate, the residual's warm-up and critic, PriorData's starts, IQL's V, cloning's
# inputs, an expert's params): faults/ + 19, test_framework + 3. RLPD's and
# CHEQ's: faults/ + 4, test_framework + 2. Noise levels: faults/ + 4,
# test_framework + 1. Tests for 32 random edits the fast tier missed: faults/ +
# 32, test_framework + 2. The structure arms: faults/ + 3, test_framework + 3.
# PORL's: faults/ + 4, test_framework + 1. The study harness's gaps: faults/ + 14,
# test_framework + 1. The dataset fill's seam: faults/ + 1, test_framework + 1.
# The update starts' offline fault: faults/ + 1, test_framework + 1.
# The asynchronous evaluator's: faults/ + 1, test_framework + 2.
# APO's presets kept as calibrated: agents.py + 2, test_framework + 1.
# DQN's presets kept as calibrated, train_frequency's faults: agents.py + 2,
# faults/ + 4, test_framework + 4.
# DAgger's online fit kept: test_imitation + 1, test_action_stage + 1, this + 1.
# The one-program sweep's: faults/ + 1, test_framework + 1.
# The memory probes' power with the observed previous step (q2-cue's cell,
# P0b's one-step first episode): test_memory + 71, test_framework + 3.
# The shipped defaults, PPO's normalised returns (two faults): + 61.
# The shipped defaults, APO's reference rule (one fault): + 35.
# The shipped defaults, DAgger's iteration fit (one fault): + 21.
# The shipped defaults, DQN's spaced updates (one fault): + 24.
# The shipped defaults, PQN's decayed rate (one fault): + 33.
# The shipped defaults, the shared encoder (one fault): + 84.
# The source files that had no fault (43 faults): faults/ + 43, this + 1.
# RLPD's and CHEQ's cells: test_offline + 54 (cap + 39), test_action_stage + 66, faults/ + 2, this + 2.
# REINFORCE's box and P2 cells and five faults: agents.py + 3, test_action_box + 1,
# test_bookkeeping + 2, faults/ + 5, this + 3 (this note, the budget's).
# callback_per_member's fault: faults/ + 1, this + 2 (this note, the budget's).
# PQN's image divided by 255 (two faults): faults/ + 2, this + 2 (this note, the budget's).
# UDRL's command before its hidden layers on images: faults/ + 1, this + 2.
# UDRL's episode loop: agents.py + 1, test_extensions + 4, this + 1.
# UDRL's paper batch, its replay, layers and evaluation: faults/ + 16, this + 1.
# EVarEst's critics pooled into one variance: faults/ + 1, this + 1.
# The critic objective bound to a neighbour's state: faults/ + 1, this + 1.
# The critics' residual variance pooled over the critics: faults/ + 1, this + 1.
# A rate scale's path suffix matched on its last name: faults/ + 1, this + 1.
# An extension's critic optimiser settings on the actor too: faults/ + 1, this + 2.
# A replay in host memory drawing, adding or placed amiss: faults/ + 5, this + 2.
# A replay ring sized to its call, fresh or resumed: faults/ + 2, this + 2.
# CHEQ's masks drawn on a row's replay slot (two faults): faults/ + 2, this + 2.
# A replay agent's gradient steps (two faults): faults/ + 2, this + 2.
# A run saved on a signal or periodically (five faults): faults/ + 5, this + 2.
CAPS = {"verdict.py": 255, "envs.py": 255, "agents.py": 195, "runs.py": 250}
# TD-JEPA's predictor hooks (three faults): faults/ + 3, this + 2.
# A Gymnasium copy's MuJoCo model left unrestored: faults/ + 1, this + 2.
# The behaviour distribution a replay row records (seven faults): faults/ + 7, this + 2.
# FB's preset and six faults: agents.py + 14, faults/ + 6, this + 4.
# The hyperparameter search's twenty faults: faults/ + 20, this + 2.
# A converted checkpoint's dropped final observation: faults/ + 1, this + 2.
# A converted checkpoint's final observations left without room: faults/ + 1, this + 2.
# Rounded replay observations read at the wrong scale: faults/ + 1, this + 2.
# float16 replay observations stored without their clamp: faults/ + 1, this + 2.
# The research set's two faults and the window means' reset: faults/ + 3, this + 1.
CAPS.update({"readouts.py": 220, "oracles.py": 198, "faults.py": 152, "faults/": 632})
# A host replay split or joined out of its one copy: faults/ + 2, this + 2.
# DQN's target refreshed one update late (its CleanRL conformance): faults/ + 1, this + 1.
# A save timer counting a resumed call's compile: faults/ + 1, this + 3.
# Pieces timed by their dispatch, or never grown back: faults/ + 2, this + 3.
# A resume's abstract trace timing the stop: faults/ + 1, this + 2.
# REINFORCE's time limits read as terminations (its VPG conformance): faults/ + 1, this + 1.
# IQL's critics' target on V before its step (its conformance): faults/ + 1, this + 1.
# DAgger's fit keeping a short last minibatch (its conformance): faults/ + 1, this + 1.
# APG's reference loss and first-step derivative (its conformance): faults/ + 2, this + 1.
# Invalid-action masking: its logits, columns and raw mask (three faults): faults/ + 3, this + 2.
# A confirmation retraining its interims, or writing each call's progress: faults/ + 3, this + 2.
# Held members drawn each step or without their prior, white pink noise, a record
# of the policy's action: faults/ + 4, this + 4. A critic head's loss dropped
# (HL-Gauss): faults/ + 1, this + 2.
# Prioritised replay's three faults: faults/ + 3, this + 2.
# A loaded state's structure, commitment or weak counters (four faults): faults/ + 4, this + 2.
# The tests listed in this process, not in two child pytests: this + 16.
CAPS["agents.py"] = 209
CAPS.update({"test_average_reward.py": 186})
CAPS.update({"test_framework.py": 444, "test_value_chains.py": 1163})
CAPS.update({"test_episode_ends.py": 1138, "test_bookkeeping.py": 1013})
CAPS.update({"test_extensions.py": 859, "test_p4_split_run.py": 360})
CAPS.update({"test_memory.py": 522, "test_world_models.py": 452})
CAPS.update({"test_action_box.py": 208, "test_imitation.py": 211})
CAPS.update({"test_offline.py": 339, "test_action_stage.py": 480})


def _modules() -> list:
    """The scenario modules already in the framework (they define CASES)."""
    files = [f for f in sorted(os.listdir(faults.HERE)) if f.startswith("test_")]
    names = [f[:-3] for f in files if "\nCASES: " in open(f"{faults.HERE}/{f}").read()]
    return [importlib.import_module(f".{m}", __package__) for m in names]


def _lines(path: str) -> int:
    paths = [f"{path}/{f}" for f in os.listdir(path)] if os.path.isdir(path) else [path]
    return sum(sum(1 for _ in open(p)) for p in paths if os.path.isfile(p))


class _Listing:
    """A pytest plugin keeping what a collection found: node id, whether slow."""

    def pytest_collection_finish(self, session: pytest.Session) -> None:
        self.slow = {
            i.nodeid: bool(i.get_closest_marker("slow")) for i in session.items
        }


def _listed(files: list[str]) -> dict[str, bool]:
    """The files' tests, listed in this process: a child pytest would load JAX
    and every test file a second time."""
    args = ["--collect-only", "-q", f"--rootdir={faults.REPO}"]
    listing = _Listing()
    assert pytest.main([*args, *files], plugins=[listing]) == 0, "collection failed"
    return listing.slow


def test_every_calibrated_case_lies_within_its_wrong_answers() -> None:
    cases = [c for m in _modules() for c in m.CASES.values()]
    errors = [e for c in cases for e in verdict.calibration_errors(c)]
    assert not errors, errors


def test_presets_and_answers_are_pinned() -> None:
    """A calibration holds for its configuration and its oracle's answers
    only (``python -m tests.probing.verdict answers MODULE`` shows them)."""
    assert agents.digest() == agents.DIGEST, "a preset changed: recalibrate"
    got = {m.__name__: verdict.digest(m.CASES) for m in _modules()}
    assert got == {m.__name__: m.ANSWER_DIGEST for m in _modules()}


def test_choose_takes_the_first_budget_twice_whose_worst_error_fits() -> None:
    q = verdict.Query("V", 1.0, {"off": 0.8})
    case = verdict.Case("c", (q,), lambda seeds, budget: {}, 0)
    by_budget = {100: {"V": [1.0, 0.9]}, 200: {"V": [1.0, 0.97, 1.01]}}
    assert verdict.choose(case, by_budget) == (200, (0.06,))


def test_every_planted_fault_applies_once_and_names_live_nodes() -> None:
    files = [m.__file__ for m in _modules()]
    nodes = {n.removeprefix("tests/probing/") for n in _listed(files)}
    for fault in faults.load().values():
        with open(os.path.join(faults.REPO, fault.file)) as fh:
            assert fh.read().count(fault.old) == 1, fault.id
        dead = set(fault.catches) - nodes
        assert not dead, (fault.id, dead)


def test_spec_env_resets_records_and_truncates() -> None:
    """A recording 3-step counter: reward 1, termination on step 3 with its
    final observation, auto-reset, the record kept; a limit of 2 alone."""

    def transition(st: envs.State, a: jax.Array, key: jax.Array) -> tuple:
        return st.replace(s=st.s + 1), 1.0, st.s + 1 >= 3

    key = jax.random.PRNGKey(0)
    env, params = envs.Spec("t", transition, record=(2, 3)).make()
    _, st = env.reset(key, params)
    for t, a in enumerate((0.1, 0.2, 0.3, 0.4)):
        obs, st, r, term, trunc, info = env.step(key, st, jnp.array([a]), params)
        assert float(r) == 1.0 and bool(term) == (t == 2) and not bool(trunc)
        if t == 2:
            np.testing.assert_array_equal(info["final_observation"], [3.0])
    np.testing.assert_allclose(st.first_a, [0.1, 0.2])
    np.testing.assert_allclose(st.last_a, [0.4, 0.2, 0.3])  # a ring: step 4 overwrote 1
    assert int(st.clock) == 4 and int(st.s) == 1 and float(obs[0]) == 1.0
    env, params = envs.Spec("u", transition, limit=2).make()
    _, st = env.reset(key, params)
    for _ in range(2):
        _, st, _, term, trunc, _ = env.step(key, st, jnp.zeros(1), params)
    assert bool(trunc) and not bool(term) and int(st.s) == 0


def _observed(env: Any, params: Any) -> list[np.ndarray]:
    """Reset and one step on 16 keys: observations, reward, termination."""
    out = []
    for k in jax.random.split(jax.random.PRNGKey(0), 16):
        obs, st = env.reset(k, params)
        a = env.action_space(params).sample(k)
        nxt, _, r, done, *_ = env.step(k, st, a, params)
        out.append((obs, nxt, r, done))
    return [np.stack(x) for x in zip(*out, strict=False)]


def test_package_probes_observing_only_zero_observe_only_one() -> None:
    """Of the package's probes exactly ``CONSTANT_ZERO`` observe only 0;
    through ``package`` they observe only 1, rewards and ends unchanged, and
    the others are untouched."""
    for cls in (*discrete.env_list, *continuous.env_list):
        env, params = envs.package(cls)
        bare, seen = _observed(cls(), params), _observed(env, params)
        zero = cls in envs.CONSTANT_ZERO
        assert zero == (not bare[0].any() and not bare[1].any()), cls.__name__
        want = [np.ones_like(o) for o in bare[:2]] if zero else bare[:2]
        for got, w in zip(seen, (*want, *bare[2:]), strict=True):
            np.testing.assert_array_equal(got, w, err_msg=cls.__name__)


def test_oracles_and_readers_meet_known_values() -> None:
    """Q6's sigma*, entropy and softmax, a temperature from its entropy, P8's
    and P5's limits; a simulated 2-step episode paying 1 at its end, V =
    (gamma, 1); the leaf diff; rollout rows (seeds, envs, steps); the
    normaliser's (5 - 2) / 2; N(0, 1)'s entropy."""
    assert round(oracles.max_entropy_sigma(), 4) == 0.8744
    assert round(oracles.tanh_gaussian_entropy(0.8744), 5) == 0.68364
    assert round(oracles.softmax_optimum(1.0), 4) == 0.7311
    assert abs(oracles.maxent_mean_action(0.0, 1.0)) < 1e-6  # no slope, no lean
    h = oracles.maxent_policy(lambda a: 2.5 * a, 0.3)[1]  # back to its temperature
    assert oracles.shared_temperature([lambda a: 2.5 * a], h) == pytest.approx(0.3)
    assert oracles.clipped_square_mean(0.5, 100.0) == pytest.approx(0.25)
    assert oracles.ema_step_rms(1.0, 2.0) == pytest.approx(2.0 * math.sqrt(2.0))

    def episode(s: np.ndarray) -> tuple:  # state, obs, reward, terminated, final
        return 1 - s, s, 1.0 * s, s == 1, 1 - s

    cols = oracles.simulate(episode, np.zeros(2, int), 9)  # 2 envs, 8 rows
    v = oracles.fixed_point(oracles.blocks(cols, 4), 2, 0.5, 0.5)
    np.testing.assert_allclose(v, [0.5, 1.0])
    a, b = ({"k": jax.random.PRNGKey(i), "w": np.full(3, i)} for i in (0, 1))
    assert R.differing_leaves(a, a) == [] and len(R.differing_leaves(a, b)) == 2
    rollout = types.SimpleNamespace(obs=np.arange(30).reshape(2, 5, 3))
    rows = R.rollout_rows(types.SimpleNamespace(last_rollout=rollout), ("obs",))
    np.testing.assert_array_equal(rows["obs"][0, 1], [1, 4, 7, 10, 13])
    full = functools.partial(np.full, (2, 1, 1))  # (envs, 1, obs_dim) leaves
    stats = types.SimpleNamespace(count=full(4), mean=full(2), mean_2=full(16))
    n = R.Nets(None, stats=stats)
    assert float(R.input_error(n, jnp.array([[5.0]]), jnp.array([1.5]))) == 0.0
    soft = R.soft_value(distrax.Normal(0.0, 1.0), 1.0, lambda x: x, R.KEY)
    assert abs(soft - 0.5 * math.log(2 * math.pi * math.e)) < 0.05


def test_recurrent_readers_and_checkpoint_resume(tmp_path: Any) -> None:
    """A recurrent actor stepped reads what its sequence path reads; a resume
    through a checkpoint equals one in memory; the world models build."""
    env, p = envs.package(continuous.ValueLossOrOptimizerEnv)
    for name in ("DreamerV3", "TDMPC2"):
        for preset in ("tiny", "bookkeeping"):
            agents.make(name, env, p, preset=preset)
    memory = MemoryConfig("gru", 8)
    ppo = agents.make("PPO", env, p, preset="bookkeeping", memory=memory)
    run, axes = runs.train(ppo, (0, 1), 0), (0, None, None)
    obs, starts = jax.random.normal(R.KEY, (4, 3, 1)), jnp.eye(4, 3, dtype=bool)
    n = R.nets(run.state)
    seq = jax.vmap(lambda n: R.actor_sequence(n, obs, starts).mean())(n)
    step = jax.vmap(R.step_actor, axes)(n, obs, starts)
    np.testing.assert_allclose(step, seq, atol=1e-6)
    assert jax.vmap(R.critic_sequence, axes)(n, obs, starts).shape == (2, 4, 3)
    through = runs.resume(run, 32, str(tmp_path)).state  # first: the other donates
    assert R.differing_leaves(through, runs.resume(run, 32).state, 0.0, 0.0) == []


def test_every_file_keeps_to_its_cap() -> None:
    over = {f: (_lines(os.path.join(faults.HERE, f)), CAPS[f]) for f in CAPS}
    over = {f: v for f, v in over.items() if v[0] > v[1]}
    assert not over, over


def test_the_directory_keeps_to_its_budget() -> None:
    """The harness (not the trainings moved to tests/probing/<area>/), every file
    git tracks or would track: 7,000, plus 400 for the offline-learning and
    imitation probes (DAgger, offline mode, TD3+BC, IQL, CQL/Cal-QL,
    ReBRAC, GAIL), 12 for PQN's and APO's original rules, 17 for CrossQ's cells, 15
    for TQC's, 160 for residual RL and gain mode, 1 each for the context rename
    and APG's vector rate, 21 for the scratch copy's cleanup, 19 for SAC's former
    expert defaults passed explicitly, 4 for AVG's first update on the policy's
    step (the bookkeeping oracle), 225 for the action stage's reach (JSRL on
    TD3, AVG, DAgger and its discrete twin, EDGE on REDQ, three faults; the four
    faults of the stored expert action merged into one), 52 for IBRL on REDQ and
    TD3 (two cells, two faults), 77 for IBRL's acting (three cells, four
    faults), 55 for IBRL's soft choice (two cells, two faults), 3 for EDGE's
    fixed gate reading no critic (one fault), 70 for JSRL on DQN and PQN (two
    cells, one fault), 9 for faults no probe sees and E10's words, 26 for the
    q2 readout read at every carried step and two cells recalibrated, 13 for
    GAIL's signed cell at learning rates 2e-4, 29 for the strict fault verdict,
    3 for the q5 cells' unmapped-collector fault, 6 for SpecEnv's record as a
    wrapper, 201 for RVI-SAC's, ValueCentering's and ResetCost's three cells,
    sixteen faults and its resume check's preset, 63 for the faults a fast test
    alone catches, 5 for the final evaluation's and the ledger's faults, 18 for
    the expert methods' fixes (22 lines, 4 of them spare), 6 for RLPD's and
    CHEQ's faults, 5 for noise levels' faults, 4 for RepresentationProbe's, 34
    for the faults of 32 random edits the fast tier missed, 133 for the structure
    arms' cells and faults, 5 for PORL's, 15 for the harness's gaps, 1 for Warp's,
    2 for the dataset fill's seam, 2 for the update starts' offline fault,
    3 for the asynchronous evaluator's, 3 for APO's presets kept as calibrated,
    2 for SAC's update starts, 3 for DAgger's beta, 4 for IQL's calibrated
    actor rate and split-run horizon, 3 for PQN's presets, 10 for DQN's presets
    kept as calibrated and train_frequency's four faults, 3 for DAgger's
    calibrated online fit, 2 for the one-program sweep's fault and note, 57 for
    the memory probes reading the previous step Ni et al.'s networks read and
    their recalibration, 74 for q2-cue's cell and P0b's one-step first episode, 2
    for TD3's memory cells at Ni's rate, 3 for SAC's windows of two at 6000, and
    3 for these notes.
    The shipped defaults' cells, faults and notes: 61 for PPO's,
    35 for APO's, 21 for DAgger's, 24 for DQN's, 33 for PQN's, 84 for the
    shared encoder's. 44 for the source files that had no fault.
    124 for RLPD's and CHEQ's cells and their two faults; 6 for options' faults.
    14 for REINFORCE's cells and five faults, 5 for its resume check.
    3 for callback_per_member's fault and notes, 2 for planned ticks'.
    4 for PQN's image divided by 255: two faults and their notes.
    3 for UDRL's command before its hidden layers on images.
    6 for the DeepMind Control tasks' five faults.
    134 for TD-JEPA's zero-shot cell, its preset, three faults and resume
    entry.
    7 for the faults TD-JEPA's conformance check catches and this line.
    3 for an extension's optimiser settings' fault and its notes.
    7 for the host replay's five faults and their notes.
    4 for the replay ring sized to its call, two faults and notes.
    2 for the sweep's traced check: a rate its optimiser keeps.
    75 for FB's zero-shot cell, its preset, five faults and resume entry.
    2 for the fault only FB's five-update conformance record sees, and this.
    4 for CHEQ's masks drawn on a row's replay slot: two faults, two notes.
    4 for a replay agent's gradient steps: two faults, two notes.
    5 for TD-JEPA's predictor hooks: three faults, two notes.
    3 for a Gymnasium copy's MuJoCo model left unrestored: a fault, two notes.
    9 for the behaviour distribution a replay row records: seven faults, two notes.
    13 for SAC's exact split at its learning_starts and this line.
    7 for a run saved on a signal or periodically: 5 faults, 2 notes.
    22 for the hyperparameter search's twenty faults and their notes.
    3 for a converted checkpoint's dropped final observation, two notes.
    3 for a converted checkpoint's final observations left without room.
    3 for rounded replay observations read at the wrong scale, two notes.
    3 for float16 replay observations stored without their clamp.
    5 for the replay's share of final observations: three faults, two notes,
    4 for a host replay split and joined: two faults, two notes, 3 for a save
    timer counting a compile, 5 for pieces timed by their dispatch or never
    grown back, and 3 for a resume's abstract trace timing the stop.
    5 for invalid-action masking's three faults and notes, 2 for its Q-network faults.
    5 for a confirmation's saved interims and progress: three faults, two notes.
    4 for a repeated call's kept program: three faults and this line.
    8 for the held members', pink noise's and training episodes' four faults
    and these notes. 6 for a loaded state's structure, placement and weak
    counters: four faults, two notes.
    3 for a critic head's loss dropped (HL-Gauss): a fault, its cap note, this.
    5 for prioritised replay's three faults, this line and its cap's note.
    7 for the host replay's ring of words: six faults, and this line.
    16 for listing the tests in this process, not in child pytests."""
    cmd = ["git", "ls-files", "--cached", "--others", "--exclude-standard"]
    out = subprocess.run(
        [*cmd, "tests/probing"], cwd=faults.REPO, capture_output=True, text=True
    )
    files = [f for f in out.stdout.split() if f.count("/") == 2 or "/faults/" in f]
    total = sum(_lines(os.path.join(faults.REPO, f)) for f in files)
    assert total <= 9762, total


def test_every_fault_names_the_fast_tests_that_catch_it() -> None:
    """The pull-request gate runs the fast tier alone (ci.yml runs no probe:
    the slow tier does, slow.yml), so each planted fault names the fast tests
    that catch it (``python -m tests.fault_catches``): nodes outside
    tests/probing that the fast tier collects, parameters and all."""
    ci = open(os.path.join(faults.REPO, ".github", "workflows", "ci.yml")).read()
    assert "pytest tests/probing" not in ci
    catalogue = faults.load().values()
    files = sorted({node.split("::")[0] for fault in catalogue for node in fault.fast})
    listed = _listed([os.path.join(faults.REPO, f) for f in files])
    live = {node for node, slow in listed.items() if not slow}
    for fault in catalogue:
        assert fault.fast, f"{fault.id} lists no fast catch"
        dead = [n for n in fault.fast if "tests/probing/" in n or n not in live]
        assert not dead, (fault.id, dead)


def test_every_exported_agent_is_probed() -> None:
    ids = [f"{c}-" for m in _modules() for c in m.CASES]
    missing = [a for a in ajax.__all__ if not any(f"-{a}-" in i for i in ids)]
    assert not missing, missing

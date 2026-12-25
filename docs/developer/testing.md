# Testing

Ajax checks itself in four ways:

- **Unit tests** check each update's maths, and each component, against an
  exact contract, with no learning: a TD target on a hand-built batch, a
  loss's sign, GAE on a known trajectory.
- **Probes** train an agent briefly on tiny environments whose answers are
  known exactly, and check that it learns: the right value, the right
  action, the right count of steps.
- **Conformance tests** run one training step of an Ajax agent and of its
  original implementation from the same state, with the same random
  numbers, and compare the change each makes.
- **Comparisons of learning results** train Ajax and a reference
  implementation (Stable-Baselines3, Brax or the authors' code) on the same
  task and budget, and let [AdaStop](../guide/comparing-agents.md) decide
  how many seeds the answer takes. They are work in progress, run by hand
  with [`benchmarks/reference`](../../benchmarks/reference/README.md) rather
  than in CI; [Reproduction](../reproduction/index.md) has the protocol and
  the results so far.

Beside them, *pins* record what a tiny run produces today, so that a
restructuring can show it changed nothing. This page, for contributors, says
where each kind lives, how CI runs it, and how to add a probe.

## What a test is for

Every test names the realistic bug it would catch, in its name or
docstring. If you cannot name one, do not write the test. When a concern
deserves protection, add a [planted fault](#planted-faults) and make sure a
test catches it.

A setting copied from a reference implementation (an ordering, a default, a
constant) may have a test, which cites the reference. Whether a setting
should follow the reference is a matter for code review.

Unit tests and probes do not overlap. A unit test can show that a TD target
takes a `max` rather than a `mean`; it cannot show that the trained agent's
values come out right, which needs the target, the buffer, the episode-end
handling, the optimiser and the network to work together. A smoke test that
trains on CartPole and checks the return proves little either: a broken
agent often still solves CartPole.

## Where the tests live

| Kind | Where | Runs in |
| --- | --- | --- |
| Unit, one component | `tests/<area>/` (environments, networks, buffers, logging, ...), `tests/agents/<AGENT>/` | Tests |
| Unit, generic contracts | `tests/agents/test_*_contract.py`, `tests/extensions/test_phase_contract.py`, `tests/extensions/test_no_silent_noop.py`, `tests/environments/test_wrapper_contract.py`, ... ([below](#generic-contracts)) | Tests, Slow tier |
| Pins | `tests/agents/test_agent_pins.py`, `tests/agents/SAC/test_sac_parity.py`, `tests/extensions/test_sac_extensions_equivalence.py`, `tests/test_downstream_api.py` | Tests |
| Slow | anywhere, marked `@pytest.mark.slow`: the option matrix, the resume contract, long trainings | Slow tier |
| Probes | `tests/probing/` | Slow tier |
| Conformance | `tests/conformance/` | Conformance |
| GPU | marked `@pytest.mark.large`: MuJoCo Warp, a host replay on a GPU, `tests/gpu/` | the GPU tier (`make ci-gpu`), by hand: CI's runners have no GPU ([below](#the-gpu-tier)) |
| Learning checks | `benchmarks/world_models/learning_checks.py`: a world model learns its task at a small preset; hours on a CPU, run before merging such an agent | by hand |

Every directory of `tests/` that holds Python files is a package, so tests
import shared helpers by their full name (`from tests.environments.identity_env
import IdentityEnv`); `tests/test_repo_hygiene.py` checks it.

## Unit tests

### Generic contracts

These tests are written once and run over every agent, extension or wrapper
that shares the contract. Each finds its subjects from the code (the
exported agents, the subclasses of `Extension`, the signatures), so a new
one cannot slip past: it fails a completeness check until it has a row.
Several run on the *identity task* (`tests/environments/identity_env.py`),
whose observation `[t, c]` says which step of which episode a row comes from:
an episode with `c > 0` terminates at `t = 3`, the others are truncated at
`t = 5`.

| Test | The contract |
| --- | --- |
| `tests/agents/test_agent_contract.py` | every agent on the shared loop builds its configs on each action space it acts in and refuses the other; a default run keeps no extension state; a run of two seeds and two envs folds its extensions in step and adds their metrics to every evaluation; the measurement extensions find its critic by themselves; the evaluation key is apart from the training key; a continuous agent acts on the env's whole box |
| `tests/extensions/test_phase_contract.py` | for every agent and every phase it folds (`on_target`, `critic_loss`, `actor_loss`, `post_update`): each batch holds the keys the agent declares (`phase_batch_keys`) and the common ones; each fold gets a key of its own, never one the agent draws on; `critic_loss` gets the target `on_target` returned; a loss term moves the network it names, and that one only |
| `tests/extensions/test_no_silent_noop.py` | every extension implementing `on_target`, `critic_loss` or `actor_loss` raises on a batch without what it reads, rather than return its input or 0 |
| `tests/extensions/test_extension_phase_support.py` | each agent accepts exactly the phases it folds and the capabilities it declares; an extension needing anything else is refused, naming it |
| `tests/agents/test_compatibility.py` | every extension and network option (`memory`, `cnn`) on every agent, as the agent is built: it builds, or it is refused for a capability the algorithm lacks, or it is a gap pinned with the work that closes it; the matrix is [Compatibility](../guide/compatibility.md), rewritten with `AJAX_WRITE_COMPATIBILITY=1` |
| `tests/environments/test_wrapper_contract.py` | every Ajax env wrapper survives copy, deepcopy and pickle, and reports the episode-end flags each step raised, alone and in the stacks `create.py` builds |
| `tests/agents/test_transition_contract.py` | the transitions every agent hands `on_target` continue their own episode (a time-limited row's next observation is the final one, not the next episode's first), carry the flags the step raised, and carry the normalised rewards under reward normalisation |
| `tests/agents/test_expert_consumers.py` | every agent taking an `expert_policy` gives it the raw observation, and a stateful expert its state; the cloning dataset holds its actions in agent units; the evaluation's expert return is its closed form |
| `tests/test_evaluate.py`, `tests/extensions/test_instrumentation_extensions.py` | every output of the evaluation, and every metric of the measurement extensions, meets its closed form on a known rollout |
| `tests/agents/test_reward_normalisation.py` | every agent taking `normalize_rewards` hands the normaliser the discount it documents (its own `gamma` by default, 0.99 without one, `reward_normalization_gamma` when given) and reports its Train and Eval returns in the env's units; a constant reward is not divided by its zero spread |
| `tests/agents/test_carry_restart.py` | the recurrent actor of every agent taking memory remembers only its current episode, for every memory kind: the carry it acts with is the actor's run from a fresh carry over the episode's observations (APG's controller has its own test, `tests/agents/APG/test_episode_ends.py`) |
| `tests/agents/test_option_smoke.py` (slow) | the option matrix: every pair of an agent's options, and every extension stacked into an agent that folds it, trains a tiny logged run that updates the policy and keeps every parameter finite |
| `tests/agents/test_resume_contract.py` (slow) | a run split in two, its second half on a new agent instance, ends in the state one uninterrupted call reaches, every leaf alike (floats to a relative 1e-5): every agent of the contract table and APG, with the normalisation it takes and with memory where it takes one (the world models' own tests hold theirs) |

The option matrix and the resume contract train, so their main tests run in
the slow tier; their completeness checks (every switch of a signature, every
extension and every agent has a row) are fast.

### Each agent's maths

What each agent computes is tested in its own directory,
`tests/agents/<AGENT>/`: GAE on a known trajectory, a loss's sign, a target
on a hand-built batch, and that every configuration value reaches the code
that runs. That last kind exists because of a real bug: PPO once treated
`num_minibatches=32` as 1, and its CartPole smoke test still passed
(`tests/agents/PPO/test_PPO_code.py`).

## Pins

The pins are change detectors, not truth. `test_agent_pins.py` compares a
fingerprint of a tiny run (the sum of squares of each parameter tree, and the
state of a test extension) with the one recorded, under a relative tolerance
(1e-3) that absorbs the floating-point drift between platforms.
`tests/agents/test_agent_surface.py` pins every public name the agent modules
define and each agent's run config. On one machine, `uv run python -m
tests.exact_pins record DIR`, then `compare DIR` after a change, shows a
restructuring bitwise: every leaf of tiny runs' final states, their logged
evaluations and the text of their training programs' jaxprs. A
behaviour-neutral change that moves a pin only by that drift re-records it; a
change that moves the numbers on purpose re-records it in its own commit,
saying why. `test_downstream_api.py` pins the names and keywords the
downstream projects import, so that removing one is a deliberate step
(CLAUDE.md, rule 10).

## Conformance checks

A conformance check runs one training step of an Ajax agent and of its
original implementation from the same state, with the same random numbers,
and compares the change each makes to every leaf of the state: parameters,
optimiser moments, and for PQN the collected rollout and its targets. The
tolerance comes from rounding alone: each side's float32 run against the
same run in float64, times 10 (`tests/conformance/submaps.py`). A planted
fault, such as TD3's target noise at 0.22 instead of 0.2, must fail the
check.

| Agent | Original | Test |
| --- | --- | --- |
| IQL | ikostrikov/implicit_q_learning (JAX, the authors' code) | `tests/conformance/test_iql_original.py` |
| FB, one update and five in a row | facebookresearch/controllable_agent (PyTorch, the ICLR 2023 paper's code; records only) | `tests/conformance/test_fb_original.py` |
| TD-JEPA, asymmetric, symmetric and whitened goals | facebookresearch/td_jepa (PyTorch, CC BY-NC 4.0; records only) | `tests/conformance/test_td_jepa_original.py` |
| UDRL's behaviour function, three Adam updates | the authors' LunarLander notebook (PyTorch 1.4; records committed) | `tests/conformance/test_udrl_notebook.py` |
| PQN | purejaxql (JAX) | `tests/conformance/test_pqn_purejaxql.py` |
| DAgger's fit (`IterationFit`) | HumanCompatibleAI/imitation's behaviour cloning (PyTorch, SB3) | `tests/conformance/test_dagger_imitation.py` |
| DQN | CleanRL `dqn_jax.py` (JAX, run unmodified) | `tests/conformance/test_dqn_cleanrl.py` |
| REINFORCE | Spinning Up's VPG (PyTorch, run unmodified) | `tests/conformance/test_reinforce_spinup.py` |
| TD3 | sfujim/TD3 (PyTorch) | `tests/conformance/test_td3_sfujim.py` |
| TD3+BC | sfujim/TD3_BC (PyTorch) | `tests/conformance/test_td3bc_sfujim.py` |
| REDQ | watchernyu/REDQ (PyTorch) | `tests/conformance/test_redq_original.py` |
| APG's `contextual_controller` | buswayne/in-context-controller (PyTorch, records only: no licence) | `tests/conformance/test_apg_original.py` |
| AVG | gauthamvasan/avg (PyTorch) | `tests/conformance/test_avg_original.py` |
| ASAC | BobMak/asac (PyTorch, stable-baselines3) | `tests/conformance/test_asac_original.py` |
| RVI-SAC | yhisaki/average-reward-drl (PyTorch) | `tests/conformance/test_rvisac_original.py` |
| APO | xtma/apo on xtma/rlpyt (PyTorch) | `tests/conformance/test_apo_original.py` |
| CrossQ | adityab/CrossQ (JAX, its own versions) | `tests/conformance/test_crossq_original.py` |
| TQC | bayesgroup/tqc_pytorch (PyTorch, from Software Heritage) | `tests/conformance/test_tqc_original.py` |
| ReBRAC (TD3 with TD3+BC's term and `TargetBC`) | tinkoff-ai/ReBRAC (JAX, the oldest flax that runs) | `tests/conformance/test_rebrac_original.py` |
| IBRL's target and acting (on TD3 and REDQ) | hengyuan-hu/ibrl (PyTorch) | `tests/conformance/test_ibrl_original.py` |
| PPO, MLP and CNN (shared encoder) | openai/baselines ppo2 (TensorFlow 1.15) | `tests/conformance/test_ppo2_original.py` |
| Recurrent PPO (shared encoder), its parameters only | luchris429/purejaxrl `ppo_rnn.py` (JAX) | `tests/conformance/test_purejaxrl_rnn.py` |
| Recurrent SAC and TD3 (`memory=MemoryConfig("gru")`), against the original with one GRU bias per gate, and the difference from it on its own | twni2016/pomdp-baselines (PyTorch) | `tests/conformance/test_ni_recurrent_original.py` |

The world models were checked against their originals before this kit
existed, by parity tests that run with the other tests: TD-MPC2 against the
code behind its paper (nicklashansen/tdmpc2@5f6fade: four updates, five
planning decisions and the multi-task update, `tests/agents/TDMPC2/*_parity.py`)
and DreamerV3 against danijar/dreamerv3@29eb964 (the world model and three
training steps, `tests/agents/DreamerV3/*_parity.py`). Their records are
committed fixtures, written by the scripts in `docs/world_models/parity`, and
their tolerances are fixed per quantity rather than taken from rounding.

### How the originals run

- **Vendored.** The originals are vendored under
  `benchmarks/reference/vendor`, except RVI-SAC's and IBRL's, whose
  repositories have no licence, and TD-JEPA's (CC BY-NC) and FB's: only their
  records are committed (APG's reference, buswayne/in-context-controller,
  likewise).
- **In environments of their own.** A PyTorch original runs in
  `benchmarks/reference/envs/torch`; ASAC's, CrossQ's and ReBRAC's on the
  versions their authors pinned (`benchmarks/reference/envs/asac`:
  stable-baselines3 2.4 and gymnasium 1.0; `benchmarks/reference/envs/crossq`:
  jax, flax and Stable-Baselines3; `benchmarks/reference/envs/jax_offline`:
  ReBRAC's flax, which also runs IQL's original; `benchmarks/reference/envs/cleanrl`: CleanRL's gymnasium
  0.29; `benchmarks/reference/envs/spinup`: Spinning Up's VPG;
  `benchmarks/reference/envs/imitation`: imitation, installed at its pinned
  commit rather than vendored). Each environment is built on first use under
  `~/.cache/ajax/reference-envs`, once per lock file, so all checkouts share
  it; set `AJAX_REFERENCE_ENVS` to build them elsewhere.
- **Recorded.** Each original records its states to disk; CI keeps those
  records between runs while the original, its recorder and that
  environment's lock stay the same (`AJAX_CONFORMANCE_RECORDS`). TQC's
  original runs only on torch before 1.5, which has no arm64 wheels, and
  ppo2 on TensorFlow 1.15 in its official x86-64 container
  (`benchmarks/reference/envs/torch14`, `benchmarks/reference/envs/tf115`):
  both are recorded locally and their records committed under
  `tests/conformance/records`, ppo2's from seeded states the test recomputes
  (`benchmarks/reference/conformance_start.py`).

`tests/conformance/kit.py` holds the seams that make one step comparable
without changing the code under test: a tape of the random draws, and the
capture of an agent's update. A difference that is the original's convention
or defect is registered with its reason (`benchmarks/reference/refcmp_specs.py`)
and asserted by a test of its own; PQN's also appear in the
[reproduction specifications](../reproduction/specs.md).

## Running tests locally

The checks cost about half an hour of CPU, so CI runs them on the pull request.
Before pushing, run the cheap checks
([CLAUDE.md](../../CLAUDE.md), "Commit requirement"):

```bash
uv run pre-commit run --all-files            # ruff lint, ruff-format, mypy
uv run pytest --collect-only -q              # everything imports and collects
uv run pytest tests/agents/TD3               # the tests of what you changed
uv run pytest tests/probing/test_framework.py  # any change under src/ajax
uv run pytest tests/probing -k TD3           # a change to TD3's training: all its probe cells
```

The last two are rules: every planted fault quotes a line of the source, so
any edit under `src/ajax` can break one, and `test_framework.py` checks them
without training.

`make ci` runs the pull-request gate (`ci-precommit`, `ci-test`,
`ci-conformance`, and `docs`, the strict build of this site); `make ci-all`
adds the slow tier (`ci-slow`). The `make` targets hide the GPU
(`CUDA_VISIBLE_DEVICES=""`, `JAX_PLATFORMS=cpu`), so tests never compete with
an experiment running on it. Outside `make`, set `JAX_PLATFORMS=cpu` while a
GPU is busy.

`pyproject.toml` registers two markers, `slow` and `large` (a test that needs
a GPU, skipped without one), and runs pytest with `--strict-markers`, so a
misspelt marker is an error rather than a test that silently runs in the
wrong job.

## The GPU tier

Some bugs show only on a GPU, so CPU CI stays green over them. MuJoCo Warp
runs on an NVIDIA GPU only (`build_env_from_id` refuses it on the CPU), and
on a GPU XLA compiles host memory and Warp's custom calls where the CPU
never does. The tests marked `large` cover these paths and are skipped
without a GPU. `make ci-gpu` runs them on a machine with one:

```bash
uv sync --extra cuda
make ci-gpu
```

It stops at once when JAX sees no GPU: every test would be skipped, and the
tier would pass having checked nothing. On one L40S it takes about
12 minutes. Run it before merging a change to resuming, the replay
(`replay_on_host` above all), sweeps or Warp, and quote its summary in the
pull request.

Besides the Warp physics tests (`tests/environments/test_warp_physics.py`)
and the host replay's GPU compile (`tests/buffers/test_host_replay.py`), it
holds short smokes, `tests/gpu/test_smoke.py`, each named for a bug that
reached a study before a test:

| Smoke | The bug it catches |
| --- | --- |
| a packed SAC run on Warp, replay on the host, resumed | the resume indexed Warp's shared contact leaves by seed (#629) |
| a Warp run in groups, resumed | the groups' results stacked the shared contact buffer (#632) |
| a host-replay run in groups, resumed | the groups' rows were cut onto the GPU, and their program did not compile |
| a sweep on Warp, an agent's field and an extension's | the one-program check refused every field (#633) |
| a resumed train call repeated | xfail on Warp: its custom calls take a new `call_id` at each trace, so each call compiles anew; Pendulum checks the count itself |

An xfail names a bug that is not fixed yet. Its fix shows as an XPASS in the
summary (`-rxX`): the fix's pull request then removes the mark.

## Measured timings the test helpers cite

Figures behind comments in `tests/`, measured in late 2026:

- `tests/conftest.py`, `xdist_group`: on bob, the nine costliest files that
  share a run took 285 s grouped on one worker and 369 s spread over four.
- `tests/conftest.py`, the compiled-program release between files: at the
  dependency floors (JAX 0.10) the three workers of the compatibility job's
  shard 4 reached 18.7 GB and the 16 GB runner died twice; with the release
  they held 14.1 GB over the same tests in no more time.
- `tests/shards.py`, `assign_groups`: a shard holding one test of a probe
  case trains it again, which cost 1,075 s of the 6,726 s of probe training in one
  measured run.
- `tests/test_worker_memory.py`: the worker memory growth of the second item,
  seen in the compatibility job's shard 4.

## How CI splits the suite

The tests come in two tiers. The *fast tier* is the tests not marked slow,
which every pull request must pass. A fast test may train, but for at most 128
gradient steps: `tests/conftest.py` fails a fast test past them
(`AJAX_FAST_MAX_UPDATES`), and lists those past 30 s (`AJAX_FAST_MAX_SECONDS`)
without failing them. The *slow tier* is every test that trains:
`tests/probing` (marked slow as it is collected, but for the harness's own
checks) and the tests marked slow elsewhere.

[`.github/workflows/ci.yml`](../../.github/workflows/ci.yml) runs on CPU for
every pull request and every push to `main`:

| Job | What it runs |
| --- | --- |
| Pre-commit | ruff lint, ruff-format and mypy on every file |
| Tests (6 shards) | the tests not marked slow (the probing harness's checks among them), conformance excluded, under coverage, a pytest-xdist worker per vCPU, at XLA optimisation level 0, on arm64 runners. The shards split the test files by recorded time (`--shard I/6 --shard-by file`, `tests/.file_durations`); a file without a recorded time still lands in one, so a new test file always runs somewhere; `make file-durations` refreshes the times from CI's junit reports, `make durations` the slow tier's |
| Coverage | the six shards' coverage data combined and checked against the 90% floor |
| Conformance | `tests/conformance`: one training step of each agent that has a check against its original implementation (above) |
| Docs | `mkdocs build --strict` with the `docs` group alone: a broken link, a page left out of the navigation or a docstring naming a parameter the signature lacks fails it |
| Lint and Test | passes only when every job above passed; the one check branch protection requires |

The *Slow tier* workflow ([`slow.yml`](../../.github/workflows/slow.yml))
runs the slow tier in six shards of two xdist workers, a probe case's tests
on one worker (they read one cached training): daily on `main` when it
changed, by hand, and on a pull request each time the label `run-slow-tier`
is added. A red run on `main` opens an issue and, when that is cheap,
bisects the merges since the last green run. The *Release* workflow tags a
version only once the slow tier has passed on `main`'s head.

The test and conformance jobs restore the compile cache the last push to
`main` left, so a program a change leaves alone is loaded, not compiled. A
new push to a pull request cancels the run it supersedes. Nothing merges
while any job is red.

## The probing framework

A probe trains an agent on a tiny Markov decision process whose answer is
known exactly (a value, a best action, a count) and compares what the agent
learned with the right answer and with the answers that named bugs would
produce. When it fails, it says which mistake the agent's reading is closest
to.

The directory [`tests/probing`](../../tests/probing) holds:

| File | Role |
| --- | --- |
| `envs.py` | `Spec`: a small episodic environment from its transition function, with gymnax auto-reset, a time limit and, on request, a record of the executed actions |
| `agents.py` | each agent's frozen probe presets, pinned by `DIGEST`, and `make`, which checks every override reached the agent |
| `runs.py` | trains every seed of a case in one compiled program, and caches the readings so the tests of one case share its training |
| `readouts.py` | reads values and actions off a trained agent, through the same paths training uses |
| `oracles.py` | the right answers, and the wrong ones under named faults, from each estimator's fixed point or a closed form |
| `verdict.py` | `Query`, `Case`, the two-stage verdict, calibration and answer digests |
| `faults.py`, `faults/*.jsonl` | the planted-fault catalogue and its runner |
| `test_*.py` | the cases, grouped by subject (below); `test_framework.py` tests the harness itself |

| Module | What it probes |
| --- | --- |
| `test_value_chains.py` | values and actions on short chains: max bootstrap and action indexing, discounting, entropy bonuses, normalisation, gradients through a transition (APG) |
| `test_episode_ends.py` | terminations against time limits, rollout ends, parallel environments out of step, reward scale, average reward |
| `test_average_reward.py` | RVI-SAC, and the `ValueCentering` and `ResetCost` it brought to every agent, on reset cycles |
| `test_bookkeeping.py` | what an agent counts, logs, stores, draws and executes: step counters, UDRL's commands, an expert's warm-up, a declared action box |
| `test_extensions.py` | every extension phase an agent claims to fold, through test-only extensions of known effect; the expert extensions' numbers |
| `test_action_stage.py` | JSRL and EDGE handing the expert the step on every off-policy agent, the replay learning from the action executed |
| `test_transforms.py` | residual RL and gain mode, on a known best action |
| `test_imitation.py` | DAgger, and GAIL on PPO |
| `test_offline.py` | offline training on logged rows, with no environment step |
| `test_memory.py` | a recurrent agent acts on what an episode showed it and restarts at the episode's end |
| `test_world_models.py` | answers reachable only through a learned model (TD-MPC2's horizon, multi-task twins, DreamerV3's imagination) |
| `test_zero_shot.py` | TD-JEPA and FB's task vectors inferred from a reward, and the policy at each, on a one-step environment |
| `test_p4_split_run.py` | a run checkpointed, restored and resumed equals the run never interrupted |
| `test_action_box.py` | a trained policy's deterministic action at either edge of, and inside, a box that overhangs [-1, 1] unequally, in env units, against each agent family's oracle (no entropy term, an auto-tuned or a fixed temperature) |

### Known-answer cases

A `Query` names one reading, its right answer and the wrong answers that
named faults produce. A `Case` adds the readings function, the training
budget and the calibrated tolerances. This one, from `test_value_chains.py`,
is a two-step chain: state `s1` pays 0, 0.5 or 1 by action, and
`Q(s0) = 0.8 max_a Q(s1, a)`:

```python
# doc: skip (an excerpt of tests/probing/test_value_chains.py; it needs the test package)
R3, G3 = (0.0, 0.5, 1.0), 0.8  # s1's rewards by action; the discount
Q_S0_WRONG = {"mean bootstrap (D01)": G3 * 0.5, "no discount": 1.0}

CASES["p0a-DQN"] = Case(
    "p0a-DQN",
    (*Q_S1, *(Query(f"Q(s0, a={a})", G3, Q_S0_WRONG) for a in range(3)), GREEDY),
    _three_run("DQN"),  # train, then read Q at both states and the greedy action
    625,  # budget, in environment steps
    (0.021, 0.038, 0.074, 0.063, 0.061, 0.054, 0.02),  # one tolerance per query
    note="with its reference optimiser (centered RMSProp) 625 qualifies, cert 31/32",
)
```

The tolerance can never reach a wrong answer: it is at most half the gap to
the nearest one, and at most 0.1. So a reading within tolerance is closer to
the truth than to any named bug. A margin query asks only for the right sign
by a margin, for readings such as the gap between two actions' values.

Some cases are exact rather than judged. The bookkeeping and split-run probes
assert equalities (a counter, a logged timestep, a whole state) on two seeds
trained in one program.

### The two-stage seed rule

Learning is noisy, so a judged case trains several seeds and counts how many
land within tolerance:

1. Train seeds 0-7 in one program. Seven or more within tolerance: pass.
   Four or fewer: fail.
2. Five or six: train seeds 8-15 as well, and pass when 13 of the 16 are
   within.

A clear result costs one training; only an ambiguous one pays for a second.
A precondition (a reading of the wrong shape, an override that did not
reach the agent) raises `RuntimeError`, never `AssertionError`, so a strict
xfail cannot absorb it.

### Calibration and certification

A case's budget and tolerances are measured, never guessed, and on seeds no
check uses:

1. **Ladder.** Read two blocks of 32 seeds (1000-1031 and 2000-2031)
   untrained and at a series of budgets.
2. **Choose.** Pool the blocks and take the smallest budget at which twice
   the worst seed's error fits under the cap (the smaller of 0.1 and half
   the gap to the nearest wrong answer); that doubled error, at least 0.02,
   becomes the tolerance. For a margin query, half the weakest seed's margin
   must reach 0.25.
3. **Certify.** Check the chosen budget and tolerances on a third block,
   3000-3031, and record the result in the case's `note`.

```bash
uv run python -m tests.probing.verdict ladder test_value_chains p0a-DQN 1000 312,625,1250 a.json
uv run python -m tests.probing.verdict ladder test_value_chains p0a-DQN 2000 312,625,1250 b.json
uv run python -m tests.probing.verdict choose test_value_chains p0a-DQN a.json b.json
uv run python -m tests.probing.verdict certify test_value_chains p0a-DQN   # seeds 3000-3031
```

`test_framework.py` checks that every calibrated tolerance lies inside its
gap.

### Answer digests

A calibration holds only for the configuration and the answers it was made
on. Two digests pin both:

- `agents.DIGEST` hashes every agent's probe presets.
- Each scenario module's `ANSWER_DIGEST` hashes every query's right answer,
  wrong answers, tolerance and kind, to six decimals.

`test_presets_and_answers_are_pinned` fails when either moves. Change a
preset or an answer only together with a fresh calibration, then re-pin the
digest. To see what a module's digest covers:

```bash
uv run python -m tests.probing.verdict answers test_value_chains
```

### Planted faults

A probe that has never caught a bug has not shown it can. Each scenario
module has a catalogue, `faults/<module>.jsonl`, with one line per fault
(`faults/contracts.jsonl` holds the faults no scenario module is about,
caught by a fast test alone):

```json
{"id": "P0a-D01-DQN", "path": "agents/DQN/DQN.py",
 "old": "    max_next_q_values = jnp.max(next_q_values, axis=-1, keepdims=True)\n",
 "new": "    max_next_q_values = jnp.mean(next_q_values, axis=-1, keepdims=True)\n",
 "catches": ["test_value_chains.py::test_learns[p0a-DQN]"],
 "fast": ["tests/agents/DQN/test_dqn_equations.py::test_the_target_bootstraps_on_the_largest_next_value_unless_terminated"]}
```

`path` is under `src/ajax`; `old` must occur exactly once; `catches` lists the
probe nodes that catch the fault, and is empty for a fault no probe can see;
`fast` lists the fast tests that catch it, which every fault has, since the
pull-request gate runs no probe (a new fault's are found with `uv run python
-m tests.fault_catches SCRATCH [FAMILY ...]`, which plants it in a scratch
copy and runs the fast tests that execute its lines). A parametrized node is
named with its parameters. The runner copies the repository to a scratch
directory, plants the fault there (your checkout is never modified), checks
that Python imports the copy, runs the listed nodes with the compile cache
off, and prints OK when every one failed on an assertion, otherwise CHECK with
the nodes that did not (passed, not run, or the error they crashed with):

```bash
JAX_PLATFORMS=cpu uv run python -m tests.probing.faults /tmp/faults P0a-D01-DQN P0a-gather-up
# P0a-D01-DQN: OK
# P0a-gather-up: OK
```

A node catches a fault when it fails on an assertion, or on pytest's
`Failed` (a refusal `pytest.raises` expected that did not come). Any other
error is a crash, not a catch: a probe that crashed measured nothing. An
entry's `raises` names the one error its fast tests may fail with instead,
where the bug itself cannot run in their setting (`faults.py` lists the
cases).

CI does not plant faults. `test_framework.py` checks that each `old` text
still occurs once and that each listed node still exists: when a change
moves the code a fault edits, update the fault's line and run it again.

### Known defects

A probe that finds a live bug keeps failing, visibly. The case gets a
`defect`, which turns it into a strict xfail whose reason names the defect
(`LIVE defect: ...`). When the bug is fixed, the xfail passes, strict mode
fails the suite, and the annotation has to be removed. A known bug is never
hidden by loosening a tolerance.

### Size budgets

The framework is meant to stay readable. `test_framework.py` caps each
file's length (`CAPS`) and the directory's, and requires at least one case
for every agent `ajax` exports.

## The bugs the probes target

The catalogue reads as a list of the classic ways reinforcement-learning code
goes wrong without crashing:

| Bug | Example faults |
| --- | --- |
| The bootstrap averages instead of maximising; the taken action's value, or the greedy action, is read at the wrong index | `P0a-D01-DQN`, `P0a-gather-up`, `P0a-greedy-up` |
| The discount is squared, replaced by `1 - gamma`, or dropped | the value-chain cases: at the probe discount 0.62 those wrong answers sit about 0.24 or more from the right one |
| A time limit is treated as a termination; the reset observation replaces the episode's final one; truncation is dropped | `P6-PPO-OR`, `P6-RESET-OBS`, `P6-GYMNAX-TRUNC-DROPPED` |
| The reward scale is applied twice | `P5-S13`, `P5-ASAC-S13` |
| GAE runs forwards in time; the value bootstraps on the wrong observation; the configured lambda is ignored | `Q9-GAE-FORWARD`, `P09`, `Q9-PQN-LAMBDA` |
| The entropy term has the wrong sign or is missing; the tanh log-probability misses its Jacobian, in the policy or in the target | `P07`, `S-entropy-sign`, `S-no-jacobian`, `S-pre-tanh-target` |
| The observation normaliser is skipped in the target or at evaluation | `P1-sac-target-skips-agent-norm`, `P1-eval-skips-agent-norm` |
| TD3's target policy noise is not clipped | `T02` |
| Parallel environments share one random key; the step counter counts collection steps, not environment steps | `B02`, `P9-shared-reset-keys`, `B01` |
| Every seed gets the same key | `B11` |
| A recurrent memory is never reset at an episode start, or reset every step; the burn-in is too short | `P0b-never-restart`, `P0b-reset-every-step`, `Q2-short-burn` |
| A resumed run loses its random key, optimiser state, counter or buffer | `P4-rng`, `P4-optimizer`, `P4-counter`, `P4-buffer` |
| An extension's term has no gradient, its target is ignored, or `post_update` runs before the update | `P3-ppo-critic-term-no-gradient`, `P3-dqn-target-ignored`, `P3-post-update-first` |
| Logs go to the wrong run; the last evaluation is dropped | `W01`, `L01` |
| A planner forgets its terminal value; a world model ignores the action | `Q12-terminal`, `Q13-action-cut` |
| An action consumer clamps to the env's [-1, 1], or reads actions in the other units (env for agent, or the reverse) | `box-executed-clamped`, `box-replay-env-units`, `box-TDMPC2-plan-clamped` |

## Adding a probe

1. **Pick the module** by subject, and write the environment as an
   `envs.Spec`: a transition function returning the next state, the reward
   and the termination flag.
2. **Write the queries.** Give each reading its exact right answer and the
   wrong answers the bugs you are after would produce. Choose the problem's
   numbers so the wrong answers sit well apart from the right one: the
   tolerance can be at most half that gap.
3. **Write the readings** with `runs.readings(build, read)`: `build` makes
   the agent with `agents.make` (its probe preset plus your overrides), and
   `read` applies `readouts` to the trained state.
4. **Calibrate and certify** as above, and record the budget, the
   tolerances and the certification in the case's `note`.
5. **Re-pin** the module's `ANSWER_DIGEST` (and `agents.DIGEST` if you
   changed a preset). The failing pin test shows the new value.
6. **Plant the faults.** Add a line per bug to `faults/<module>.jsonl`, run
   them with the fault runner, and keep only lines it reports as caught. A
   fault that survives means the probe is weaker than you thought.
7. **Mind the caps.** If a file outgrows its cap, shorten the code before
   raising the cap.

A new agent needs probe presets in `agents.py` and at least one case; a new
probe file joins a probing shard without any workflow change (a test
missing from `tests/.durations` counts one second).

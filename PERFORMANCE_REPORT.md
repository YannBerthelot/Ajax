# Ajax Performance Report

Consolidated summary of memory and speed improvements landed across
four audit rounds. Source data and per-round narrative live in
[PERFORMANCE_LOG.md](PERFORMANCE_LOG.md). This document is the
executive summary.

## Headline numbers

The biggest single win is the persistent JAX compile cache (patch #10),
which dwarfs every per-step micro-optimisation combined.

On JAX 0.10 it only applies to programs without host callbacks: that
version never writes a program that calls `jax.debug.callback` to the
persistent cache, so a run with logging enabled recompiles in every
fresh process. JAX 0.11 caches those programs too. The numbers below
are from benchmark runs with logging off. The cache keeps one
subdirectory per host fingerprint (CPU, Python, JAX and jaxlib
versions; see [`ajax/_compile_cache.py`](src/ajax/_compile_cache.py)).

|                              | before | after  | delta            |
| ---------------------------- | -----: | -----: | :--------------- |
| **Wall-clock (steady-state, stress_sac)** | 11.98s | 11.33s | **-5.4%**        |
| **Wall-clock (warm-process, p3dcircle)**  | 16.26s | 3.35s  | **-79%**         |
| **Compile + warmup (warm-process, p3dcircle)** | 21.5s  | 4.9s   | **-77%**         |
| **Peak GPU memory (warm-process, p3dcircle)** | 302 MB | 15 MB  | **-95%**         |
| **Seed throughput (Pendulum, N=32)**       | -      | 28x    | (scaling)        |
| **Seed throughput (Plane3DCircle, N=100)** | -      | 86x    | (scaling)        |

"steady-state" = single fresh-process run, JIT cache hot from the
warmup in the same process. "warm-process" = a second invocation of
the same script, so `import ajax` lands the disk-cache hit before any
training starts. The two columns answer different questions: the
first is "how fast is each training step now"; the second is "how
fast does a relaunch of the same program reach steady state". A
distinct HPO trial is another program: its hyperparameters are
closed over as Python constants and compiled in, so it misses the
cache (see [HPO trials](#hpo-trials-scaled-worse-than-the-benches-2026-05-08)).

## What changed and why it helped

### Memory wins

| Patch | Where it lives | Effect | Workload-conditional? |
| ----- | -------------- | ------ | --------------------- |
| #1 obs-norm shape `(n_envs,*) -> (1,*)` | `init_agent_obs_norm`, `update_obs_norm` ([obs_norm.py](src/ajax/environments/obs_norm.py)) | n_envs× drop on running stats; redundant per-call `nanmean` reductions removed | Material when n_envs and obs_dim both grow (image obs, large vmap). Invisible at Pendulum scale. |
| #6 network init shape `(n_envs,*) -> (1,*)` | `get_initialized_actor_critic`, `get_initialized_critic` ([networks.py](src/ajax/networks/networks.py)) | One-shot allocation drop at agent build time | Material when obs is high-dim (images) or n_envs is large. |
| #4 carry-only inner update scan | `final_aux_scan` ([perf_utils.py](src/ajax/perf_utils.py)), used by SAC's, REDQ's and DQN's inner updates | Drops `[num_critic_updates, *aux]` of per-step diagnostics that get discarded | Material under vmap-over-seeds with large `num_critic_updates` (REDQ-style UTD>1). |
| #5 `donate_argnames` on top-level train jit | `build_resumable_train` ([perf_utils.py](src/ajax/perf_utils.py)) | XLA reuses caller's `initial_state` buffer instead of cloning | Material on resume-from-checkpoint paths. No-op (and free) on init paths. |
| **#10 persistent JAX compile cache** | [`ajax/_compile_cache.py`](src/ajax/_compile_cache.py) | **Eliminates ~290 MB of XLA transient compile-time scratch** | Material on every fresh process that runs a program already cached: relaunches of the same configuration, repeated agent rebuilds. Not distinct HPO trials. |

The peak-memory column on benchmark rows tracks the per-fresh-process
peak, which is dominated by JIT compilation transients on first
invocation. With the disk cache hit, those transients never allocate,
so the steady-state memory floor (around 15 MB on Plane3DCircle)
becomes the actual peak.

### Speed wins

| Patch | Where it lives | Effect | Workload-conditional? |
| ----- | -------------- | ------ | --------------------- |
| #2 gate redundant `q_preds_for_var` | `update_value_functions` ([SAC/train_SAC.py](src/ajax/agents/SAC/train_SAC.py)) | Pure SAC saves a full `[N_critics, B]` critic forward per critic step | Skipped unless an extension folds `on_target` (IBRL, LCBGatedBootstrap, CriticBlend, MCVarianceCorrection). Bigger relative win at higher `num_critics`. |
| #7 `nan_safe=False` opt-in for agent obs | `online_normalize` ([utils.py](src/ajax/utils.py)), `update_obs_norm` ([obs_norm.py](src/ajax/environments/obs_norm.py)) | `mean` instead of `nanmean` per call (skips the per-element NaN-mask compare) | Always on. AVG keeps `nan_safe=True` because of its NaN-sentinel `G_return`. |
| #9 reuse buffer-mix sample indices | deleted with the buffer-mix path (88124c5) | One `randint` call replaced N `random.choice` calls inside `tree.map` | Only triggered on the IBRL/expert buffer-mix path. |
| **#10 persistent JAX compile cache** | [`ajax/_compile_cache.py`](src/ajax/_compile_cache.py) | **~17s of HLO compile saved per fresh process when shapes match** | Hits on second and subsequent invocations of the same code. |

The per-step patches have preconditions. A configuration whose
extensions fold `on_target` (IBRL, for one) with one critic update per
step fires neither #2 nor #4, so its projected steady-state gain is about
1-2% instead of SAC's 5%. edge-qa was projected there too in 2026-05 (its
expert-Q path kept #2's forward); its `EDGEExploration` folds no
`on_target`, so #2 now fires for it. The compile cache and the seed
scaling below apply to every variant.

### Scaling wins (already present, now verified)

The vmap-over-seeds path in `ActorCritic.train`
([base.py](src/ajax/agents/base.py)) was structurally correct from the
start. Empirically the scaling is near-ideal up to compute saturation:

|             | Pendulum-v1            | Plane3DCircle |
| ----------- | ---------------------- | ------------- |
| N=1   wall  |   9.81s                | 15.77s        |
| N=2   wall  |  10.37s   (1.89x tput) | -             |
| N=4   wall  |  10.51s   (3.73x tput) | 17.46s (3.61x tput)  |
| N=8   wall  |  10.23s   (7.67x tput) | -             |
| N=16  wall  |  10.43s  (15.05x tput) | 18.75s (13.46x tput) |
| N=32  wall  |  11.08s  (28.34x tput) | 19.12s (26.40x tput) |
| N=50  wall  |  -                     | 18.99s (41.51x tput) |
| N=100 wall  |  -                     | 18.37s (85.86x tput) |

SAC with the edge-qa options (LCB gating, expert-state augmentation, obs
norm, a stub expert) scaled the same way on Plane3DCircle: 83% of ideal
at N=100 (16.42 s at N=1, 19.77 s at N=100), about 12 MB per seed.

Operational guidance from this:

- **More seeds is cheaper per seed.** Per-seed time at N=100 on
  Plane3DCircle is half that of N=50 (0.184s vs 0.380s). The fixed
  ~15s of compile + dispatch + kernel-launch overhead amortises
  across the parallel seeds. Do not run small-N sweeps to "save GPU";
  you are paying full overhead for fewer results.
- **Memory caps the seed count, not compute.** On Plane3DCircle the
  marginal cost is roughly 10-11 MB per seed past N=16. On a 35.7 GB
  GPU that leaves headroom for many hundreds of seeds before OOM.
  Wall clock stays nearly flat well past the point where naive
  intuition expects saturation.

### HPO trials scaled worse than the benches (2026-05-08)

A scan of past HPO trials (AjaxExperiments' `hp_results/`; the script,
`benchmarks/hpo_seed_scan.py`, was removed in 2026-10 and is in git
history) compared the cost per seed-step at N=20 (phase 1) and N=50
(phases 2-3), at width 512 with 4 critics. Of 13 (env, method) pairs,
as the N=50/N=20 ratio, 4 got cheaper (plane3dcircle sac 0.84, ibrl
0.63, jsrl 0.53; cheetahrun jsrl 0.59), 2 stayed flat (plane3dcircle
edge-qa 1.01, fourtank sac 0.94) and 7 got dearer (plane3dcircle
jsrl_curriculum 1.81, residual 1.12; cheetahrun sac 1.72, edge-qa 1.27;
glassfurnace edge-qa 1.53, residual 1.27; fourtank edge-qa 1.15). The
likely cause is a memory-bandwidth-bound regime once the per-seed working
set (about 8 MB of parameters per seed) outgrows the GPU cache; whether a
configuration saturates depends on how XLA fuses its shapes. This
supports HPO's 20 seeds (50 in the final phase): measure the
per-seed-step cost before a large-N study. None of the patches here
changes this curve, and the compile cache does not shorten a distinct
trial: its hyperparameters are compiled in, and a trial that logs is
never cached. Levers not landed: a smaller width or fewer critics (the
HPO explores both), bf16 (rejected, below), and sharding the seeds
across devices.

## What did not pan out

| Attempted | Why it was reverted |
| --------- | ------------------- |
| Cascade obs-norm shape into env-side `init_norm_info` ([wrappers.py](src/ajax/wrappers.py)) | Brax `VmapWrapper.step` calls `jax.vmap(env.step)(state, action)` over axis 0 of the entire env state. Env-side stats nested in that pytree must keep leading axis `n_envs`, otherwise vmap raises "inconsistent sizes". The narrow agent-side fix is fine because agent state is not vmapped by Brax. |
| Patch #4 (no-ys scan) on PPO / APO / AVG / ASAC | Their inner update scans intentionally aggregate the full ys axis (`flatten` then `mean`) for logging. Converting would silently change reported metrics. Left as-is. |
| bf16 mixed precision, patches #11-#12 (2026-05-08): bf16 compute for the critic, then the actor and critic (`AJAX_BF16_NETS`), and bf16 parameter storage behind an fp32 Adam state (`AJAX_BF16_PARAMS`) | Removed with its env vars and `benchmarks/convergence_check.py` (in git history). Plane3DCircle at the HPO config: bf16 compute saved 4.4% wall at N=20 and 7.7% at N=50, and 1.8-2.9% memory. bf16 parameters saved 26-27% peak memory but did not learn: updates below bf16's epsilon round to zero (Pendulum 30k, 8 seeds: mean -1307 against fp32's -568; Plane3DCircle 300k, 20 seeds: 0 seeds above -9000 against 14). bf16 compute matched fp32 on Pendulum (-600) and beat it on Plane3DCircle (17 of 20 seeds above -9000 against 14, median -3990 against -5928), within the seed spread (std about 3150) and itself unexplained. Decision: fp32 everywhere; single-digit wall-clock gains do not justify a numerical variable in precision-sensitive comparisons. |
| Fusing the two `predict_value` calls of the edge-qa LCB scores into one doubled batch (round 5, 2026-05-08) | XLA already fused them: -1.8% to +3.8% at N=1 to 100, memory unchanged; the explicit concatenate adds a temporary ([log](PERFORMANCE_LOG.md#round-5-edge-qa-lcb-predict-pair-fuse-reverted-2026-05-08)). |

## How wins were verified

All numbers came from
[`benchmarks/perf_bench.py`](benchmarks/perf_bench.py), one fresh
Python process per measurement so the JIT cache and the XLA memory
allocator both start cold inside the process. Scenarios:

- `pure_sac`: Pendulum-v1, n_envs=4, num_critics=2, 64-wide nets.
  Cheapest; smoke-test scenario.
- `obs_norm_sac`: same but `normalize_obs_running=True`. Exercises
  the agent obs-norm path.
- `stress_sac`: Pendulum-v1, n_envs=64, num_critics=10, 256-wide nets,
  obs norm on. Headline-number scenario.
- `stress_sac_utd`: same, with `num_critic_updates=10` (REDQ-style).
- `p3dcircle_sac`: target_gym `Plane3DCircle` (17-dim obs, 3-dim
  action), 256-wide nets. Used for cache + seed-scaling tests.

Reproduce a single before/after comparison:

```bash
git stash push -- <patched files>
python benchmarks/perf_bench.py --tag baseline   --scenario stress_sac --trials 3 --n-envs 64
git stash pop
python benchmarks/perf_bench.py --tag patched    --scenario stress_sac --trials 3 --n-envs 64
python benchmarks/seed_scaling_report.py benchmarks/results.jsonl   # for seed sweeps
```

Reproduce the cold-vs-warm cache result:

```bash
rm -rf ~/.cache/ajax/jax_compile_cache
python benchmarks/perf_bench.py --tag cache_cold --scenario p3dcircle_sac
python benchmarks/perf_bench.py --tag cache_warm --scenario p3dcircle_sac
```

## Playground fresh auto-reset (2026-10-02)

`build_env_from_id(env_id, fresh_reset=True)` swaps playground's
`BraxAutoResetWrapper` (every episode of env `i` restarts from one cached
state) for `ajax.wrappers.FreshAutoResetWrapper` (a new initial state per
episode). Fresh resets are the default since 2026-10-03, so the costs
below now apply to every playground run; `fresh_reset=False` restores the
cached behaviour and its timings. CPU, `JAX_PLATFORMS=cpu`, MJX
`impl="jax"`; measured while an unrelated CPU job used ~5.5 cores, so
single-digit-% deltas are noise.

Env step alone (zero actions, episode length 1000, vmapped over 2 seeds as
every Ajax agent runs), ms per env step:

| env | n_envs | cached (default) | fresh | playground `full_reset=True` |
|---|---|---|---|---|
| CheetahRun | 1 | 0.073 | 0.076 | 13.26 |
| CheetahRun | 16 | 0.33-0.38 | 0.43-0.46 | 60.7 |
| CartpoleBalance | 1 | 0.005 | 0.006 | 0.007 |

CheetahRun's reset runs a 200-step stabilisation, so a fresh episode start
costs ~200 steps of physics. Fresh mode pays it once per episode (the
16-env delta is mostly that: ~0.06 of the ~0.09 ms/step); `full_reset=True`
pays it every step, and in Ajax's stack it is also incorrect (on done steps
it zeroes `info["truncation"]` and overwrites `info["final_obs"]` with the
reset observation). Two gating designs were measured and rejected:
`lax.cond` on `done.any()` lowers to `select` under the seed vmap and costs
as much as `full_reset` (9.25 ms/step, CheetahRun, 1 env); a `while_loop`
whose body closes over a constant key gets the reset hoisted out of the loop
by XLA (13.24 ms/step). `_call_if_any` threads the key through the loop
carry to avoid the latter.

SAC end to end, execution only (train compiled once, min of 3 runs), 1 env,
3000 steps, `learning_starts=500`, ms per iteration: CartpoleBalance 2.80
cached / 2.70 fresh (noise), CheetahRun 3.51 / 3.58 (+1.9%). Compile plus
first run grows, because a reset is now compiled into the training and eval
loops: CartpoleBalance 18.0 -> 22.4 s, CheetahRun 36.1 -> 58.7 s per cold
process (the persistent compile cache amortises it across processes).
`benchmarks/agent_bench.py` does not cover this: it only runs gymnax envs,
whose code path the change does not touch.

## Brax auto-reset: reset only when an env is done (2026-10-03)

`ajax.wrappers.AutoResetWrapper` (Ajax's brax stack, `_build_brax_env`)
evaluated a full batched reset on every env step and discarded it unless
some env was done. Its comment claimed JAX reuses a cached result for an
unchanged seed; under jit nothing is cached, and the reset is part of every
compiled step. It is now gated with `_call_if_any` (the `while_loop` of the
playground fresh reset above, with an `advance` hook so the seed stream is
unchanged). `build_env_from_id(..., differentiable_reset=True)` keeps the
old reset-every-step path for reverse-mode gradients through the reset
itself (see `build_env_from_id`).

CPU, `JAX_PLATFORMS=cpu`, brax `generalized` backend, 16 envs vmapped over 2
seeds, zero actions. Measured while unrelated jobs kept the load average at
15-35 on 14 cores: whole-rollout timings swung by +-15% between runs (a
never-reset variant once came out slower than the reset-every-step one), so
the robust numbers below are the minimum over 500-1500 interleaved calls of
one jitted `step`, with XLA single-threaded, plus XLA's static cost
analysis, which load cannot affect. ms per call:

| env | old (reset every step) | gated, no env done | gated, envs done | never reset | reset alone |
|---|---|---|---|---|---|
| inverted_pendulum | 0.737 | 0.717 | 0.758 | 0.684 | 0.133 |
| ant | 3.61 | 3.76 | 3.88 | 3.75 | 0.467 |

The reset is 31% (ant) and 50% (inverted_pendulum) of a step's flops in the
old step (XLA cost analysis: 4.72e6 vs 3.25e6 flops with and without it on
ant, 2.68e5 vs 1.34e5 on inverted_pendulum), with similar shares of memory
traffic. On CPU at this batch size, though, the brax step is bound by
per-op overhead rather than arithmetic, and the reset is ~7-13% of the wall
time (the "reset alone" call includes dispatch). Gating removes that on
steps where no env is done and adds ~3% on steps where it runs. On ant the
~10% effect sits within the remaining noise (multi-threaded runs gave old
5.27 / gated-no-done 4.42 / never 4.92 ms). The net gain depends on how
many steps contain a done somewhere among `n_envs` x seeds: 73%
(inverted_pendulum) and 42% (ant) of steps with zero actions, close to 0
once a policy keeps episodes to the time limit. GPU was not measured; the
flops share suggests a larger gain there, where arithmetic counts more.
XLA compile time is unchanged within noise (2-4 s for a 1000-step rollout).

Exactness: the seed stream, done flags, step counters and reset
observations are bit-identical to the old wrapper. Brax states match to
float32 rounding only: inside the loop body XLA compiles the fields that
`pipeline.init` derives from positions (centre of mass, inertia, ...)
differently, moving them by ~1 ulp, which later steps carry on. On chaotic
contact dynamics that compounds: over 1000 zero-action ant steps the two
seeds had 265 and 239 steps containing a done instead of 268 and 246. Runs are therefore not
bitwise reproducible against the old wrapper.
`differentiable_reset=True` computes what the old wrapper did and was
bit-identical to it on inverted_pendulum on macOS ARM. The test holds it
only to float32 rounding, because whether two equivalent programs compile
to the same bits is up to XLA and differs across backends (CI is Linux
x86).

## Recurrent off-policy replay: head queries and exact time limits (2026-10-11)

Two changes to the recurrent SAC/ASAC/REDQ/TD3 replay
([recurrent.py](src/ajax/agents/recurrent.py)) move its cost. First, a
recurrent Q-critic embeds the observation and the previous action before
its memory and reads the queried action at a head after it, an MLP of the
critic's architecture (`Critic.query_dim`): every loss is one parallel
pass, and each critic call runs the encoder, the memory and the head.
Second, a window's bootstrap runs over a stream holding each time limit's
final observation after its row (`_bootstrap_stream`), exact for any
number of time limits in a window, so twice the rows long: the target
critic's and the bootstrap actor's forward passes grow from the 16 next
rows to 32 steps. The stream is built and read with one-hot selects;
building it with scatters, which XLA runs one index at a time on CPU,
cost about 15% more on the transformer.

SAC on Pendulum, 4 envs, 2,048 steps, actor and critic `("64", "relu")`,
memory width 32 (window 16), CPU, the second of two identical calls,
base and branch interleaved while unrelated jobs kept the load at 6-12 on
14 cores (single runs swing by about 15%); medians of five rounds (mamba
three), seconds:

| memory | base | both changes | delta |
|---|---|---|---|
| gru | 13.61 | 15.92 | +17% |
| transformer | 12.97 | 16.09 | +24% |
| mamba | 80.4 | 95.2 | +18% |

Where it goes, from the variants timed on the way (each against its own
interleaved base): the head without an embedder before the memory, which
then read the raw 4-wide input, measured -13% on the GRU and par on the
transformer; adding the exact stream to it, -12%, +17% and +25% (mamba).
That layout learned the probes' step counting more slowly (p0b's
cue-free value read 0.1 instead of 0 at 2,500 steps), so the embedder
came back by the owner's decision, for the last third of the deltas
above: the memory's input projection is 64 wide again. Attention
cost grows with the square of the stream's length and the state-space
scan with its length, on two forward passes per update. A stream holding
only a window's first time limit (two rows longer than the window)
measured +1% on the transformer and par on mamba, but cut the later time
limits' targets in windows holding several (episodes shorter than the
window); exactness was kept by the owner's decision. Holding the final
observations elsewhere (per-step carries, or extra query tokens) needs
per-memory-kind changes and costs as many tokens. A narrower embedder
(Ni et al.'s are small linear layers) would cut the memory's input
projection; not tried.

## The refactor, before and after (a1658d9 -> 91ee10f, 2026-10-11)

`benchmarks/agent_bench.py` at the audit commit a1658d9, before the
refactoring roadmap's merges, and at main 91ee10f, after them: Pendulum
(CartPole for the discrete agents, as the bench's presets), 4 envs, 8,000
steps, 3 trials, compile cache off, on a quiet Mac (CPU). Raw rows:
[`agent_refactor_before.jsonl`](benchmarks/agent_refactor_before.jsonl)
and [`agent_refactor_after.jsonl`](benchmarks/agent_refactor_after.jsonl);
`python benchmarks/agent_bench.py --compare` on them reports no regression
beyond 10%. Median steps/s and compile (plus warm-up) seconds:

| agent | steps/s before | after | delta | compile s before | after | delta |
|---|---|---|---|---|---|---|
| APG | 5594 | 5494 | -1.8% | 1.52 | 1.48 | -2% |
| APO | 4217 | 4486 | +6.4% | 1.92 | 2.03 | +6% |
| ASAC | 4164 | 5006 | +20.2% | 2.24 | 1.55 | -31% |
| AVG | 1787 | 4056 | +126.9% | 1.95 | 1.58 | -19% |
| DQN | 5547 | 6375 | +14.9% | 1.17 | 0.94 | -20% |
| DreamerV3 | 287 | 273 | -5.1% | 11.39 | 12.31 | +8% |
| PPO | 3904 | 4281 | +9.6% | 2.21 | 1.98 | -10% |
| PQN | 6364 | 7332 | +15.2% | 1.11 | 1.01 | -9% |
| REDQ | 3859 | 4868 | +26.2% | 2.14 | 1.58 | -26% |
| SAC | 4403 | 5051 | +14.7% | 4.46 | 4.71 | +6% |
| TD3 | 5317 | 6163 | +15.9% | 1.52 | 1.30 | -14% |
| TDMPC2 | 247 | 243 | -1.3% | 6.65 | 7.25 | +9% |

The SAC, TD3, REDQ and ASAC rows time collection only (see
[the next section](#the-off-policy-bench-rows-timed-collection-only-2026-10-11)).
SafeSAC, benchmarked before (4091 steps/s), was deleted in between
(#77). The causes, where known:

- AVG: the shared loop (a5ad4e8): its metrics are no longer stacked per
  step, and its length-1 inner scans became direct calls (88124c5).
- ASAC, REDQ: the shared loop (no per-step metric stacking) and the
  plain-MLP default (#87: no encoder LayerNorm), plus the length-1 scans
  gone.
- TD3: the shared loop and its plain critic (#82).
- SAC, DQN, PPO: the plain-MLP default (#87); DQN and PPO also moved
  onto the shared loop (#78, #79).
- PQN, APO: the shared loop (#79) and the dead work removed (#71); not
  attributed further.
- APG, TDMPC2, DreamerV3: within run-to-run spread; not attributed.

## The off-policy bench rows timed collection only (2026-10-11)

`benchmarks/agent_bench.py` ran SAC, TD3, REDQ and ASAC at their default
`learning_starts=10_000`, past the end of its 8,000-step run. Their
steps/s figures, in the table above, in its two raw files and in the
baselines before 2026-10-12, measured collection alone, with no gradient update. Their presets now set
`learning_starts=1000`, DQN's default, so the updates cover seven eighths
of the run, and `tests/benchmarks/test_agent_bench.py` checks from the
configs that every preset updates within the run. These four agents'
figures will drop: do not compare them with the earlier rows. The new
baseline is [below](#cpu-baseline-after-the-close-out-batch-1-2026-10-12).

The other presets already updated in the run: DQN from step 1,000, AVG
from the first step, PQN 16 rollouts, APG 125, DreamerV3 496 updates and
TD-MPC2 7,996. PPO and APO make one update: their default 2,048-step
rollout over 4 envs is 8,192 steps, more than the run, and the loop
always runs one rollout, so their steps/s count 8,000 of the 8,192 steps
they take (2.4% low, the same in every row).

## Where to look for more

The [audit-pending section](PERFORMANCE_LOG.md#audit-items-still-pending)
of the running log lists items not landed (cosmetic-only) or
out-of-scope (env-side stat refactor blocked by Brax shape coupling).
The set of patterns now codified in
[`ajax/perf_utils.py`](src/ajax/perf_utils.py) covers the universally
applicable wins; future agents only need to build their train with
`build_resumable_train` and use `final_aux_scan` for diagnostic-only
inner scans to inherit the benefit.

## Where the wins come from (mental model)

1. **Most "memory cost" was JAX compile-time transient scratch, not
   training memory.** Once the disk cache short-circuits compile, peak
   memory drops by 95% on a fresh process (a cached program: no host
   callbacks, so no logging). This is the largest single effect we
   measured.
2. **Most "speed cost" was waiting for `jit(train)` to compile.**
   Same fix; same source. Steady-state per-step compute is already
   tight (1-5% wins from the audit, which is the right order of
   magnitude for a mature JIT codebase).
3. **Seed parallelism was already correct in the structure.** What
   was missing was confidence that more seeds are free (they are on
   the benches; not on every HPO configuration, see above).
4. **The remaining audit-flagged items are either
   correctness-defensive (no observable wins at current scale) or
   blocked by external library shape coupling (Brax VmapWrapper). The
   diminishing-returns line is reached.**

## CPU baseline after the close-out batch 1 (2026-10-12)

`benchmarks/agent_baseline.jsonl` now holds this run: main `a8a13c2`, macOS
on Apple silicon (CPU only, `JAX_PLATFORMS=cpu`), the persistent compile
cache off (`AJAX_NO_COMPILE_CACHE=1`), the defaults of
`benchmarks/agent_bench.py` (4 envs, 8,000 steps, 1 seed, 3 trials), and no
other Ajax work running. The load average was about 5, from macOS background
services (Spotlight indexing).

Two methodology breaks with every earlier `benchmarks/agent_*.jsonl` file:
every preset now updates within the run (SAC, TD3, REDQ and ASAC start at
step 1,000), and `exec_s` times the run's execution alone, without tracing,
lowering or compiling (`measured_s` still includes them). Compare with
`--compare`, which reads `exec_steps_per_s` when both files have it.

| Agent | Env | exec steps/s | measured steps/s | compile s |
|---|---|---|---|---|
| SAC | Pendulum-v1 | 2,218 | 1,635 | 3.8 |
| SAC | inverted_pendulum (terminates) | 1,090 | 723 | 5.3 |
| TD3 | Pendulum-v1 | 2,659 | 1,961 | 1.4 |
| REDQ | Pendulum-v1 | 47 | 47 | 1.7 |
| ASAC | Pendulum-v1 | 1,254 | 1,032 | 1.6 |
| AVG | Pendulum-v1 | 9,460 | 4,027 | 1.5 |
| PPO | CartPole-v1 | 17,817 | 4,298 | 2.0 |
| APO | Pendulum-v1 | 16,390 | 4,024 | 2.0 |
| DQN | CartPole-v1 | 16,662 | 6,395 | 0.9 |
| PQN | CartPole-v1 | 36,961 | 7,358 | 1.0 |
| UDRL | Pendulum-v1 | 12,575 | 4,441 | 1.4 |
| APG | Pendulum-v1 (tracking) | 34,958 | 5,339 | 1.6 |
| DreamerV3 | CartPole-v1 | 367 | 275 | 12.9 |
| TDMPC2 | Pendulum-v1 | 292 | 245 | 7.3 |

Medians of the three trials. REDQ is slow by design: 20 critic updates of
10 critics per environment step after step 1,000. UDRL's trials spread the
most (9,604 to 15,069 exec steps/s); judge it on more trials before calling
a regression.

## Continuous actions mapped onto the env's box (2026-10-12)

Every model-free env step now maps the agent's `[-1, 1]` action onto the
env's box (`agent_action_to_env`, one `c + h * clip(a, -1, 1)`), and
experts are read in the same units. On `[-1, 1]` boxes every run is
bitwise unchanged. On Pendulum's `[-2, 2]` the squashed agents reached only half the
torque before.

`benchmarks/agent_bench.py` defaults, CPU, before and after the change,
medians of 3 trials, exec steps/s: SAC (Pendulum) 2,138 -> 2,141 (+0.1%),
TD3 (Pendulum) 2,699 -> 2,776 (+2.8%), PPO (CartPole, discrete: the map
passes it through) 16,784 -> 16,957 (+1.0%). All within noise.

Learning check: gymnax Pendulum-v1, 20k steps, the final evaluation return
(10 episodes) of seeds 0 and 1.

| Agent | before | after |
|---|---|---|
| SAC | -262, -291 | -166, -167 |
| TD3 | -242, -147 | -180, -87 |
| PPO | -1537, -1313 | -1400, -1334 |

20k steps are too few for PPO on Pendulum; its Gaussian is now read in
normalised units (its torque std doubles), so this row only shows it runs.

## Recurrent PPO bootstraps a time limit on its own episode (2026-10-17)

Recurrent PPO's value pass now runs step by step (the memories' acting
path) and, after each step, reads the next value on the step's next
observation from the carry that consumed it: one more critic step per
rollout step, so a time limit bootstraps on the episode's final
observation, as sb3-contrib's `RecurrentPPO` does.

CPU, PPO on CartPole, `n_envs=8`, `n_steps=128`, 8 rollouts, hidden size
32, wall-clock of one `train` after a warm-up call, 3 trials (median),
before -> after: GRU 8.74 s -> 9.72 s (+11%), transformer (window 16)
11.00 s -> 10.96 s (0%). The trials spread by up to 25% (7.26-9.29 s for
the GRU before), so the GRU's cost is near the noise; it is the extra
critic step, which the owner accepted for the exact bootstrap. Recurrent
PPO has no `agent_bench.py` entry.

## APO's reference stack (batch/apo-reference, 2026-10-19)

The batch that brings APO's reference head, hidden layers, optimiser and
entropy bonus onto main. `benchmarks/agent_bench.py --only APO` (Pendulum, 4
environments, 8,000 steps, 1 seed, 3 trials), CPU (`JAX_PLATFORMS=cpu`), the
compile cache off (`AJAX_NO_COMPILE_CACHE=1`), main `0ade41d` and the batch
`640a7e2` run in turn, twice each. Another job held about 5 of the 14 cores
throughout (load average 10 to 13), the same for both sides. Medians of the
6 trials of each side:

| APO | exec steps/s | measured steps/s | compile s |
|---|---|---|---|
| main `0ade41d` | 20,774 | 4,652 | 3.9 |
| batch `640a7e2` | 29,578 | 5,362 | 3.6 |

Exec steps/s +42% (`--compare`, which reads the upper median of the 6:
+42.6%), measured +15%: faster, no regression. The trials spread 17,420 to 22,804 on
main and 26,885 to 33,332 on the batch, so the ranges do not overlap. Two
changes make the update cheaper; their shares were not measured apart: the
hidden layers are two of 64 units (were 128), and each minibatch takes one
gradient of the summed loss over both networks (were a critic step, then an
actor step, each its own backward pass). The 2026-10-12 baseline row
(16,390) is not replaced: this run was under load.

## DQN, DAgger, UDRL and APG declared (batch/agent-dqn-dagger-udrl-apg, 2026-10-25)

`benchmarks/agent_bench.py --only DQN UDRL APG` (CartPole for DQN and
UDRL, Pendulum for APG, 4 environments, 8,000 steps, 1 seed), CPU
(`JAX_PLATFORMS=cpu`), the batch's base and its tip run in turn. UDRL and
APG compile the same programs as before (their jaxprs are the same text):
+1.6% and -1.8% exec steps/s, noise. DQN, 5 trials a run, three rounds
alternating:

| DQN | exec steps/s (medians of the three rounds) |
|---|---|
| base | 21,820, 22,008, 21,911 |
| batch `e372d69` | 20,079, 20,150, 19,925 |

Exec steps/s -8.5%, under the 10% guardrail. The cause is the removed
inner jit around DQN's update (the batch's "DQN's update is traced once"
commit): the trees just before and just after it alone give 21,819 and
21,930 against 20,347 and 19,822. Its outputs are bitwise the same; JAX
lowers a nested jit to a call of its own computation, which XLA's CPU
pipeline compiled into a faster schedule than the same operations inlined
in the scan body (the compiled HLO differs in instruction order and
computation boundaries, as critique H1 found). Restoring the jit would
recover it, with that reason, not its earlier one (a configurable scan
length).

## Speed and memory batch (batch/perf-memory, 2026-10-28)

### The update's own jit, at the shared update call

The batch of 2026-10-25 removed the jit around DQN's gradient step: the
outputs stayed bitwise, but DQN lost 8.5% of its execution speed, because
XLA's CPU pipeline schedules the step faster as a call of its own than
inlined in the scan body (section above). Two questions were registered
before measuring:

- Q1: does that jit, restored, raise DQN's exec steps/s by at least 8%,
  outputs bitwise?
- Q2: does the same jit at the shared update call (`TrainLoop.maybe_update`,
  the per-step update of every replay and incremental agent) move any other
  agent beyond its round-to-round spread?

Rule set in advance: if DQN recovers and no agent slows, keep the shared
jit (general before specific), else DQN's alone.

Method: `benchmarks/agent_bench.py`, CPU (`JAX_PLATFORMS=cpu`), macOS on
Apple silicon, on the batch's tip `a7fdb93` in three versions: no jit;
DQN's step jit (DQN only); the shared jit (every agent). Three rounds of
five trials, the order of the versions rotated each round, nothing else
running. Medians of each round's five trials, exec steps/s:

| DQN | round 1 | round 2 | round 3 | mean | vs no jit |
|---|---|---|---|---|---|
| no jit | 20,035 | 19,336 | 19,409 | 19,593 | |
| DQN's step jit | 20,886 | 21,343 | 21,203 | 21,144 | +7.9% |
| shared jit | 21,268 | 20,733 | 21,499 | 21,167 | +8.0% |

Q1: +7.9% by the mean of the round medians, +8.2% by the median of all 15
trials, round by round +4%, +10% and +9%: on the bar.

Q2, the shared jit against none, means of the round medians; an agent moved
when the gap exceeds the no-jit rounds' spread:

| Agent | no jit | shared jit | gap | spread | moved |
|---|---|---|---|---|---|
| AVG | 10,302 | 11,386 | +10.5% | 192 | faster |
| SAC/inverted_pendulum | 1,229 | 1,366 | +11.1% | 123 | faster |
| DQN | 19,593 | 21,167 | +8.0% | 700 | faster |
| SAC | 2,681 | 2,937 | +9.6% | 373 | |
| IQL | 1,798 | 2,164 | +20.4% | 421 | |
| ASAC | 1,543 | 1,696 | +9.9% | 1,208 | |
| TQC | 351 | 373 | +6.3% | 91 | |
| TD3 | 3,668 | 3,807 | +3.8% | 201 | |
| DAgger | 40,948 | 42,142 | +2.9% | 1,203 | |
| CrossQ | 86.4 | 86.5 | +0.1% | 6.3 | |
| REDQ | 55.6 | 55.5 | -0.2% | 1.7 | |

The agents the shared jit does not touch (PPO, PQN, APO, APG, UDRL,
DreamerV3, TD-MPC2) moved by -3.2% to +1.3%, the measurement's noise.

DQN recovers and no agent slows, so the rule keeps the shared jit; the owner
confirmed it. Unlike DQN's own jit, it is not bitwise: XLA rounds some sums
otherwise, and training carries the difference on. Against main, 83 of the
191 exact pins stay bitwise (DQN, the on-policy agents, the world models,
APG, UDRL) and 108 move: the logged evaluation returns by at most 9e-5
relative (median 2e-7), the parameters by a median of 2e-7. The
fingerprints of `tests/agents/test_agent_pins.py` (1e-3) hold, and the 13
planted faults they catch are still caught. The jit is a deliberate
workaround for XLA's CPU scheduling, and its comment says so.

### Replays sized to the run

A replay agent's replay held `buffer_size // n_envs` rows per env however
short the run. It now holds the rows the run writes, plus one, at most that
many. The benchmark's runs (4 envs, 8,000 steps, one seed):

| Run | rows per env | replay per seed |
|---|---|---|
| SAC, Pendulum-v1, before | 250,000 | 38.15 MiB |
| SAC, Pendulum-v1, after | 2,001 | 0.31 MiB |
| DQN, CartPole-v1, before | 25,000 | 4.58 MiB |
| DQN, CartPole-v1, after | 2,001 | 0.37 MiB |

The runs replay the same rows: before the jit moved, every exact pin was
bitwise on the rows written.

### A new CPU baseline

`benchmarks/agent_baseline.jsonl` now holds the batch's tip `80723b1`:
macOS on Apple silicon, CPU only, the compile cache off
(`AJAX_NO_COMPILE_CACHE=1`), the script's defaults (4 envs, 8,000 steps, one
seed) with five trials, load average 5 to 6.6 (macOS background services).
CrossQ, TQC, IQL and DAgger are new; each row also names its device
(`device_kind`). Medians of the five trials, against the baseline of
2026-10-12 (JAX 0.7.2):

| Agent | Env | exec steps/s | measured steps/s | compile s | trials' exec range | vs 2026-10-12 |
|---|---|---|---|---|---|---|
| DAgger | Pendulum-v1 (PD expert) | 42,406 | 9,508 | 0.8 | 42,201-42,653 | new |
| PQN | CartPole-v1 | 36,260 | 9,040 | 0.9 | 35,035-37,233 | -2% |
| APO | Pendulum-v1 | 31,243 | 7,203 | 1.2 | 30,252-33,120 | +91% |
| APG | Pendulum-v1 (tracking) | 28,105 | 6,385 | 1.3 | 27,930-30,015 | -20% |
| PPO | CartPole-v1 | 25,391 | 6,698 | 1.3 | 24,829-25,954 | +43% |
| UDRL | Pendulum-v1 | 21,876 | 6,419 | 1.1 | 21,693-22,172 | +74% |
| DQN | CartPole-v1 | 21,542 | 8,256 | 0.8 | 20,780-21,734 | +29% |
| AVG | Pendulum-v1 | 11,560 | 5,366 | 1.1 | 11,421-11,643 | +22% |
| TD3 | Pendulum-v1 | 4,063 | 2,911 | 1.2 | 3,836-4,224 | +53% |
| IQL | Pendulum-v1 | 3,145 | 2,319 | 1.1 | 2,354-3,462 | new |
| SAC | Pendulum-v1 | 3,094 | 2,302 | 4.6 | 2,838-3,262 | +39% |
| ASAC | Pendulum-v1 | 2,135 | 1,709 | 1.2 | 1,532-3,367 | +70% |
| SAC | inverted_pendulum (terminates) | 1,878 | 1,313 | 5.3 | 1,658-1,965 | +72% |
| DreamerV3 | CartPole-v1 | 508 | 407 | 7.6 | 455-539 | +38% |
| TDMPC2 | Pendulum-v1 | 412 | 360 | 4.5 | 410-414 | +41% |
| TQC | Pendulum-v1 | 392 | 374 | 1.3 | 387-403 | new |
| CrossQ | Pendulum-v1 | 91 | 90 | 1.7 | 90-93 | new |
| REDQ | Pendulum-v1 | 63 | 63 | 1.2 | 53-91 | +34% |

Most of the gains since 2026-10-12 come from JAX 0.11 (its section below)
and this batch's jit; APG's 20% loss is JAX's CPU compiler from 0.9 on, as
that section found. CrossQ's critics are 2,048 units wide and TQC updates 5
critics of three 512-unit layers, so both are slow on a CPU. ASAC's and
REDQ's trials spread the most: judge them on more trials before calling a
regression.

## On-policy agents train the steps they are asked for (2026-11-03)

PPO, APO and PQN no longer train one rollout past their budget. The bench
counts the 8,000 steps it asks for, not the steps trained, so only PQN's
work changed: its rollouts of 4 x 128 steps went from 16 (8,192 steps) to 15
(7,680). PPO and APO still train their one 8,192-step rollout (a budget
under one rollout trains one). Back to back on the same Mac, five trials
each, main (126ab58) then the change, execution steps per second (medians):
PQN 36,117 to 37,683 (+4.3%: 6% fewer steps, less the fixed cost of a run),
PPO 24,230 to 23,816 (-1.7%) and APO 32,572 to 31,288 (-3.9%), the same work
within this machine's noise. PQN's baseline rows are re-recorded from that
run; main's PQN measured 0.4% from its 2026-10-28 rows.

## What RepresentationProbe costs (2026-11-05)

Listing no extension compiles the program it always did: `tests.exact_pins`
reproduces all 191 cases bitwise, their programs' text included, with the code
the probe needed.

Listed, a probe costs its own work and nothing between probes. SAC at its
defaults (networks of 256 units, 2,048 states, six layers, `learning_starts`
10,000), CPU only, macOS on Apple silicon, `benchmarks/representation_overhead.py`:
both programs compiled once, then alternated, compile time left out.

| Task | Steps | Probes taken | CPU time, off | On | Overhead (each pair) |
| --- | --- | --- | --- | --- | --- |
| Pendulum-v1 | 50,000 | 81 | 316 s | 347 s | +5.9%, +10.2%, +18.4% |
| Brax hopper | 30,000 | 67 | 187 s | 207 s | +9.4%, +11.9%, +9.8% |

These are CPU times on a machine carrying a load of 50 to 70 on 14 cores from
other work, under which wall-clock times disagreed by more than the effect
(one Pendulum pair ran 18% faster with the probe on), and the on times still
rise with the load. So take them as about 10%, on a probe every 300 to 500 steps,
not as a precise figure. A probe costs 0.3 to 0.4 CPU seconds here; its parts,
timed apart, add up to about 95 ms under a lighter load (six SVDs of 2,048 x 256,
two forward passes, one file). The overhead falls in proportion to the steps
between probes: from these runs, a probe every 5,000 steps costs about 1%, and
100 probes over a million steps about 0.5%, extrapolated and not measured.
`layers=` and a longer `probe_interval` cut it further.

**The copy this measurement found.** A first version cost up to twice a run,
and most of that was not probing: a probe that never fired took 107 CPU seconds
over 8,000 steps against 59 without it, while a tiny one took 67. One cond read
the last activations for CKA and wrote the new ones, so both had to be in
memory, and XLA's buffer assignment then gave the cond's result a buffer of its
own, which the skip branch filled by copying, at every step. Dumps of the
compiled program showed the copies. Three changes removed them: reading and
writing take one cond each; the second is gated on the first's result, which
orders them, as XLA otherwise treats the two as concurrent and keeps the copy;
and the activations are carried flat, because XLA gave a four-dimensional
ensemble layer another memory layout in the branch that wrote it, which the
skip branch then copied into. The same compiled comparison then gave 63 CPU
seconds against 59. A loop carrying a large array through a cond that also reads
it pays this silently, on every step; small toy programs do not show it, because
their new value depends on the read.

Disk: 13 MB per probe per seed on SAC's defaults, half with `float16=True`.
Embedding a run offline (three seeds, 82 probes): 2.5 minutes, 4.5 GB at its peak.

## DreamerV3: the RSSM's weight gradients once per update (2026-11-12)

The world-model loss backpropagates through 64 filtering steps of the RSSM.
Differentiated directly, the reverse scan added each step's weight gradient,
a product over the batch's 16 rows that reads and writes the whole weight, to
a running sum: 64 small matrix products per weight per update, and as many
per seed when seeds are trained together. `observe` now carries the gradient
back through the steps with the parameters held fixed, then takes the
parameters' gradient once, as the gradient of the observe step applied to all
1,024 steps together (from each step's starting state). The batched step is
computed again for that, which costs arithmetic but few operations. Same
maths, summation order only: one training step of the 12m model on CPU gives
the same parameters bitwise and gradients within 7.2e-7 of each tensor's
largest entry.

The timings below are provisional: every GPU run shared its card with other
jobs, and a timing on a quiet machine is pending. The equality of the maths
(above) does not depend on them.

GPU, `mujoco:Hopper-v5` on MuJoCo Warp, 16 envs, the benchmark's settings,
one L40S shared with other jobs, main (d40a8069) and the change alternated in
one process, milliseconds per update (all seeds):

| Seeds | Main | Change | Change vs main, each round |
| --- | --- | --- | --- |
| 1 | 105.0, 102.4, 104.9 | 94.7, 94.5, 93.9 | -10%, -8%, -10% |
| 2 | 164.8, 163.4, 165.0 | 154.0, 153.3 | -7%, -6% |
| 4 | 217.1, 161.2, 129.5 | 164.6, 114.4, 114.7 | -24%, -29%, -11% |

The card ran another job throughout, so compare within a round. The 2-seed
run was stopped before its last sample (bob's jobs were stopped for a clean
start). The 4-seed run overlapped other jobs starting on the card, hence its
spread: indicative only. Peak GPU memory grew by about 0.2 GB per seed (the
batched step's activations).

CPU, the bench's DreamerV3 preset (1m model, batch 8 x 16), the two
alternated in one process: 15.1 s against 14.2 s of execution per trial
(+6%). Timed alone, the gradient of the loss takes the same time either way
(25 ms at that preset, 167 ms at batch 16 x 64), so the difference comes from
the training loop around it; it is within the 10% tolerance and was not
traced further.

## Adam's moments as one vector (2026-11-12)

`get_adam_tx` runs its update rule (Adam, AdamW, RMSProp) on the gradients
raveled into one vector (`optax.flatten`), so each moment is one vector over
every parameter. The maths is the same; XLA computes the vector with other
instructions, which can move a float32 result by an ulp or two. A checkpoint
saved with a moment per array restores into it, and code that edits the
moments per unit (a neuron reset) goes through `map_optimizer_moments`.

agent_bench, main (4d73ff38) against the change, execution steps per second,
one fresh process per trial, the two alternating; per-round ratios, median
[min, max]. GPU: one L40S with no other process, 3 rounds. CPU: Linux, pinned
to 4 cores, 5 rounds (CrossQ and REDQ at 3,000 steps).

| Agent | GPU | CPU |
| --- | --- | --- |
| AVG | +16% [+13, +34] | +8% [-19, +74] |
| CrossQ | +14% [+13, +14] | +49% [+41, +64] |
| DQN | | +5% [-24, +6] |
| IQL | +6% [+4, +6] | +7% [-3, +25] |
| PPO | +7% [+4, +8] | -5% [-19, +40] |
| REDQ | +17% [+16, +17] | -3% [-8, -2] |
| SAC | +7% [+5, +11] | +3% [-20, +22] |
| TD3 | +7% [+3, +10] | +8% [-13, +12] |

On the GPU each update launches fewer, larger kernels, and these small runs
wait on launches. Where the physics dominates, nothing changes: SAC on MuJoCo
Warp Hopper (10 seeds, the same GPU, 3 rounds) +0.3%, inside the 1.5% spread
between rounds. On the CPU, CrossQ gains most: per array, Adam's arithmetic
on its 2,048-unit layers took 16.6 of 38 worker seconds; joined, 3.6. On a Mac
(14 threads), IQL is 17% slower: XLA's CPU runtime runs the joined rule as one
stretch on one thread while the others wait, where per array its small pieces
ran beside the matrix products. On Linux with 4 cores IQL does not lose, and
on one core the joined rule is faster. REDQ's 3-5% on Linux is not explained.

## DQN on CleanRL's defaults (2026-11-13)

DQN's defaults became CleanRL's dqn.py: a 120-84 network, batches of 128 and
one update every 10 env steps (`train_frequency`, a new option of every
replay agent), where it updated every tick on batches of 64 with a 128-128
network. The bench's DQN row keeps the replay agents' 1,000-step warm-up
(its new default, 10,000, outlasts the run): 700 updates of the 8,000 steps
on 4 envs, where it made 1,750. Back to back on the same Mac, five trials
each, main (085cded4) then the change, execution steps per second (medians):
21,988 to 25,515 (+16%; trials 21,353-22,594 and 17,296-27,413, on a Mac
running other jobs). An update every 10 steps adds a gate on the tick;
its skipping branch passes the replay through without a copy (checked on
the optimised HLO), and at `train_frequency=1` the program is unchanged.
DQN's baseline rows are re-recorded from that run.

## DAgger fits as its reference code does (2026-11-13)

DAgger's default fit became HumanCompatibleAI/imitation's (`IterationFit`):
at the end of each 500-step iteration, 4 epochs of behaviour cloning over
every row the replay holds, in minibatches of 32. It made one gradient step
per tick before (`OnlineFit`). Over the bench's 8,000 steps on 4 envs that
is 16 fits of 8,472 gradient steps in all, where the online fit made 1,992:
4.25 times as many, and the count grows with the square of the run's length,
as the reference's does. Back to back on the same Mac, five trials each,
main (84144f61) then the change, execution steps per second (medians):
45,209 to 20,291 (-55%; trials 43,962-46,433 and 19,804-20,402). A gradient
step costs less than an online tick did, as no collection runs between the
steps. The fit's loops carry the actor alone, not the replay they read. At
`fit=OnlineFit()` the program is unchanged (the exact pins reproduce it bit
for bit). DAgger's baseline rows are re-recorded from that run.

## Every CPU core (2026-11-28)

On a CPU, JAX shows one device and XLA runs a program's small operations on
one core of it, so a call on four cores used 1.1 to 3.4 of them, as many with
50 seeds as with 10. With JAX_NUM_CPU_DEVICES set before JAX starts, `train`
splits the seeds over the CPU devices, one program per device, each in its
own thread (`train(devices=...)`, which GPUs already used).

`benchmarks/cpu_devices.py`, the speed comparison's settings
(benchmarks/speed), no evaluation, four cores of bob's AMD EPYC 9454 in one
core complex, 2026-11-28 (main 2a515e6c with `devices=jax.devices()`, the
split this change makes by itself). Each timed call first runs once from a
copy of the state, so it loads its programs from the compile cache: with
several devices one thread compiles while another trains, and subtracting
compile time from wall time then fails (it gave a negative speed).
Environment steps per second over all seeds, and the cores used (CPU
seconds per wall second):

| Agent | Task | Seeds | One device | Four devices |
| --- | --- | ---: | ---: | ---: |
| PPO | HalfCheetah-v5 (MJX) | 10 | 1,912 (1.3 cores) | 4,818 (3.1) |
| PPO | HalfCheetah-v5 (MJX) | 50 | 598 (1.1) | 8,641 (3.6) |
| DQN | CartPole-v1 | 10 | 87,915 (2.6) | 156,134 (3.9) |
| DQN | CartPole-v1 | 50 | 86,300 (2.3) | 160,573 (4.0) |
| SAC | Pendulum-v1 | 10 | 387 (3.3) | 485 (4.0) |
| SAC | Pendulum-v1 | 50 | 330 (3.4) | 401 (4.0) |

The machine ran other jobs: one-device cells timed again an hour later
moved by up to a third (SAC at 10 seeds: 291, then 387).
SAC's 256-wide layers on batches of 256 already spread over the cores through
Eigen. Ten seeds split three, three, two and two, so two devices wait at the
end of each step (3.1 cores). Each device compiles its own program: the
first call of PPO on HalfCheetah with 10 seeds took 78 s against 51 s, its
first two rollouts included (DQN: 9 s against 3 s). Timed again with this
change and JAX_NUM_CPU_DEVICES=4, train splitting by itself, DQN with 10
seeds made 91,866 and 166,467 steps a second (the run config said 4 devices).

PPO on HalfCheetah is slower per seed at 50 seeds than at 10 on one device.
MJX's step alone shows it (ms per seed and step, 1, 10, 13 or 50 copies of
HalfCheetah, vmapped, random actions): 1.17, 0.60, 0.50 and 1.44 to 1.58.
From 20 copies XLA's CPU backend hands small sums of MJX's constraint solver
to YNNPACK, which runs them 3 to 4 times slower than its own loops
([the next section](#xlas-ynnpack-sums-and-mjx-on-a-cpu-2026-11-28) has the
cause, the flag and its cost elsewhere). A vmapped while loop
also runs its batch's largest iteration count: the solver's mean is 1.7
iterations a physics step, the batch runs 3.2 at 10 seeds and 3.9 at 50.
Four devices hold 13 seeds each, below the YNNPACK switch, hence the 14-fold
gain there.

## XLA's YNNPACK sums and MJX on a CPU (2026-11-28)

**What.** From 20 simulations at once (the seeds times each seed's
environments), MJX's HalfCheetah step ran about three times slower per
simulation on a CPU than at 10. XLA's CPU compiler hands a sum to the YNNPACK
library whenever the sum or one of its operands holds 4,096 numbers or more
(`IsInstructionPreferredByYnn` in XLA's `backends/cpu/ynn_support.cc`, at
XLA 91888df6, the commit of jaxlib 0.11.2), however little work each call
does. MJX's constraint solver sums `f32[simulations, 70, 3]` over its 70
constraint rows in its line search, about 990 times per environment step
inside its while loops: from 20 simulations each sum holds 4,200 numbers or
more. A CPU profile of the step at 50 simulations, taken for
[Every CPU core](#every-cpu-core-2026-11-28), put three such sums at about
31 us a call in YNNPACK, about 92 ms of a 145 ms step, where XLA's own loop
fusion takes about 2 us at 13 simulations.

XLA's default YNNPACK fusions are INDIVIDUAL_DOT, INDIVIDUAL_CONVOLUTION and
REDUCE on jaxlib 0.10.2, 0.11.0, 0.11.2 and 0.12.1 (the flag's help text
calls the list empty, which it is not).
`XLA_FLAGS=--xla_cpu_experimental_ynn_fusion_type=-reduce` takes REDUCE out.

**How measured.** bob (AMD EPYC 9454), four cores of one CCD pinned with
taskset (66-69 or 48-51), at a load average of 65 to 105 from other jobs,
most of them on the SMT siblings of those cores; jax and jaxlib 0.11.2,
mujoco-mjx 3.15, Ajax at 116b74d9. The scripts and raw records are in
ajax-scratch/records/2026-11-28-ynn-reduce.

A sum in a loop of 1,000 calls, microseconds per call (`micro.py`):

| Sum | Numbers | XLA's default | Without REDUCE |
|---|---:|---:|---:|
| `f32[13,70,3]` over its rows | 2,730 | 2.27 (no YNNPACK) | 2.28 |
| `f32[20,70,3]` over its rows | 4,200 | 5.27 | 1.88 |
| `f32[50,70,3]` over its rows | 10,500 | 12.65 | 3.17 |
| `f32[1000,70,3]` over its rows | 210,000 | 144.1 | 45.9 |
| `f32[10,256,256]` over its middle axis | 655,360 | 153.7 | 74.3 |
| `f32[1,256,256]` over its last axis | 65,536 | 9.55 | 50.32 |
| `f32[50,256,256]` over its last axis | 3,276,800 | 758.9 | 1,313 |

YNNPACK is slower on these sums over a middle axis whatever their size, and
faster on sums over the last axis, such as a layer norm's mean. MJX
HalfCheetah-v5 alone (`physics.py`): the table in the
[guide](docs/guide/performance.md#many-mjx-simulations-at-once-on-a-cpu),
from 1.6-2.1 ms per simulation step to 0.38-0.50 from 20 simulations, the
same at 1 and 10.

Training, environment steps per second in all:

| Run | Seeds x envs | XLA's default | Without REDUCE |
|---|---|---:|---:|
| PPO, `mujoco:HalfCheetah-v5` | 10 x 1 | 2,144; 1,881 | 1,782; 1,741 |
| PPO, `mujoco:HalfCheetah-v5` | 50 x 1 | 637 | 2,313 |
| SAC, `mujoco:HalfCheetah-v5` | 10 x 1 | 261; 253 | 251; 253 |
| SAC, `mujoco:HalfCheetah-v5` | 50 x 1 | 193; 196 | 250; 254 |
| PPO, CheetahRun | 50 x 1 | 11,826 | 18,749 |
| APO, CheetahRun | 10 x 10 | 11,945 | 17,921 |

HalfCheetah has the speed comparison's settings (`benchmarks/speed`) and
CheetahRun the benchmark's (`timing-0.6/time_agents.py`). PPO and the
CheetahRun cells ran in separate processes, the flag in `XLA_FLAGS`; SAC's
two variants alternated in one process, the option given to the training
program as `jax.jit`'s `compiler_options`.

The agent benchmark's runs (`agent_bench.py`'s presets, 4 envs, 8,000
steps, one seed), the two variants alternating in one process, three pairs
of trials, median execution steps per second:

| Agent | XLA's default | Without REDUCE | Change |
|---|---:|---:|---:|
| DQN | 10,027 | 8,415 | -16.1% |
| UDRL | 6,482 | 5,611 | -13.4% |
| TD-MPC2 | 188.9 | 167.3 | -11.4% |
| PQN | 13,128 | 11,845 | -9.8% |
| DAgger | 11,973 | 10,797 | -9.8% |
| SAC | 1,160 | 1,062 | -8.4% |
| TD3 | 1,610 | 1,494 | -7.2% |
| ASAC | 1,262 | 1,184 | -6.1% |
| CrossQ | 34.3 | 32.5 | -5.2% |
| PPO | 12,316 | 11,696 | -5.0% |
| SAC, inverted_pendulum | 733.8 | 701.5 | -4.4% |
| TQC | 103.5 | 100.7 | -2.7% |
| IQL | 1,177 | 1,155 | -1.8% |
| REDQ | 36.3 | 36.2 | -0.3% |
| DreamerV3 | 166.3 | 168.5 | +1.3% |
| APG | 9,574 | 10,424 | +8.9% |
| AVG | 4,254 | 4,936 | +16.0% |
| APO | 11,853 | 14,178 | +19.6% |

`agent_bench.py --compare` flags DQN, UDRL and TD-MPC2. Trials of one agent
spread by up to 25% under this load, so a single row means little; the
pattern does not: 14 of the 18 run slower without REDUCE.

With 10 and 50 seeds (2,000 steps, two pairs of trials, means; at 50 seeds a
subset, DreamerV3 one pair, TD-MPC2 skipped):

| Agent | 10 seeds, default | Without REDUCE | Change | 50 seeds, default | Without REDUCE | Change |
|---|---:|---:|---:|---:|---:|---:|
| PPO | 18,066 | 17,736 | -1.8% | 19,407 | 26,782 | +38.0% |
| DQN | 35,953 | 38,333 | +6.6% | 88,407 | 84,513 | -4.4% |
| PQN | 20,136 | 20,262 | +0.6% | 53,192 | 39,796 | -25.2% |
| SAC | 2,268 | 2,313 | +2.0% | 2,242 | 2,197 | -2.0% |
| TD3 | 2,958 | 2,873 | -2.9% | 3,011 | 2,896 | -3.8% |
| SAC, inverted_pendulum | 1,471 | 1,555 | +5.7% | 1,974 | 1,952 | -1.1% |
| APO | 31,217 | 29,438 | -5.7% | 77,842 | 72,155 | -7.3% |
| AVG | 14,012 | 10,477 | -25.2% | 8,401 | 8,344 | -0.7% |
| DreamerV3 | 182.8 | 182.8 | 0.0% | 188.6 | 192.6 | +2.1% |
| TQC | 176.2 | 167.5 | -4.9% | | | |
| ASAC | 2,264 | 2,272 | +0.3% | | | |
| APG | 26,041 | 28,546 | +9.6% | | | |
| UDRL | 20,843 | 18,818 | -9.7% | | | |
| IQL | 2,255 | 2,246 | -0.4% | | | |
| DAgger | 27,368 | 33,704 | +23.1% | | | |
| TD-MPC2 | 425.1 | 369.2 | -13.1% | | | |

Off MJX the option goes either way, from -25% to +38% depending on the agent
and the number of seeds; TD-MPC2 loses 11 to 13% at 1 and 10 seeds.

**Decision: documented, not set by Ajax.** The option trades the networks'
sums for MJX's: it gains 1.3 to 3.6 times on runs of 20 MJX simulations or
more, and elsewhere goes either way, from -25% to +38%. It also does not fit
Ajax's programs: JAX takes compiler options on top-level programs only and
raises ValueError when a jit carrying them is traced into another
(`jax.jit`, or `jax.eval_shape` or `jax.make_jaxpr` of a vmap of it), and
Ajax's training programs are traced so
([PERFORMANCE_LOG.md](PERFORMANCE_LOG.md)). The guide says when to set the
flag. The cost model is XLA's to fix; an issue is drafted, not filed. The
speed comparison and the timing tables ran with XLA's default.

## The progress bar's reports (2026-11-28)

On a terminal or in a notebook, `train`'s default run draws a progress bar,
which the training feeds as it goes (`LoggingConfig.on_progress`,
`perf_utils.reporting_chunk`). Python acts only between the run's programs,
so the reports come from the programs, and where they come from decides
what they cost. A run without `on_progress` (any `logging_config` of the
caller's, `logging_config=None`, a default run off a terminal) runs the
programs it ran before. With `logging_config=None`, and with train's
evaluations and no `on_progress`, each of the 17 bench agents with chunks
compiled the same optimised programs on the branch as on main (8e47e2cd),
once source locations are left out (XLA's dumps of a 400-step run).

**On CPU the pieces are programs of their own.** A chunk between two
evaluations trains in pieces: a loop over each piece's ticks, and the
chunk's last tick apart, as the chunk does. A small program after each
piece takes a leaf of the state and reports. XLA's CPU runtime runs a
program that calls the host synchronously when nothing is queued before it,
so chunks that reported from inside their programs kept Python from
preparing the next programs while one trained, which cost the bench's runs
9-36% of their execution. A piece's report program queues behind the piece
instead. Each report still costs two dispatches, milliseconds of Python
under the seed vmap, taken from the cores that train: on smithers (2 x Xeon
E5-2687W v4, six cores of one socket per run), DQN's chunks at the bench's
size (4 envs, 8,000 steps) took 30% longer with a hundred reports a call,
DAgger's 25%. Pieces with no report program cost 2%; half the reports
halved the cost; a pure callback, a callback that does nothing, a report
reading no leaf of the state, and a shorter GIL switch interval did not
change it. So the CPU reports twenty times a call. The steady chunk time
(the median interval between two evaluations once compiled, median of three
runs each, the two arms in turn) with twenty:

| Agent | Without the bar | With it | Change |
| --- | ---: | ---: | ---: |
| SAC | 1,495.5 ms | 1,479.0 ms | -1.1% |
| TD3 | 1,047.0 ms | 1,034.0 ms | -1.2% |
| IQL | 1,273.0 ms | 1,266.0 ms | -0.5% |
| ASAC | 1,437.0 ms | 1,439.0 ms | +0.1% |
| APO | 68.0 ms | 71.0 ms | +4.4% |
| AVG | 279.5 ms | 295.0 ms | +5.5% |
| DQN | 80.0 ms | 89.0 ms | +11% |
| DAgger | 80.0 ms | 71.0 ms | -11% |
| PQN | 205.5 ms | 137.0 ms | -33% |
| UDRL | 252.0 ms | 128.5 ms | -49% |

From one session to the next these move by about ten points: DQN was 7%
and DAgger 12% in an earlier one. PQN's and UDRL's rows without the bar
are not their chunks' speed: their runs end with a shorter chunk, which
compiled while the others trained, and the bar's pieces compile nothing
there ("The chunk's scan and the bar's loops", below, 2026-11-29). The
heavy agents, timed in pairs on the other socket with a hundred reports a
call (agent_bench's execution seconds, both arms at once): CrossQ +1.1%,
DreamerV3 -2.1%, REDQ -11.8%, SAC on inverted_pendulum -1.7%, TD-MPC2 +8.3%,
TQC -0.1%. At the bench's size agent_bench's own execution seconds hold
mostly Python's work between compilations for the light agents (APO came
out 26-31% faster with the bar, its steady chunks 4% slower), so the light
agents are judged by their steady chunks.

**On accelerators the chunk stays one scan.** The tick that ends a piece
calls the host under a `lax.cond`, a hundred times a call, and the program
after the chunk reports its end. Pieces as programs cost MuJoCo Warp its
CUDA graphs, which it captures again each time a program runs: with a
hundred programs a call, SAC on Hopper (bob's GPU 0, 10 seeds, 20,000
steps) took 84 s of execution against 70 s, 266 graph captures (17.2 s)
against 54 (2.4 s). On bob's GPU 0, execution seconds without and with the
bar, 10 seeds:

| Run | Without | With | Change |
| --- | ---: | ---: | ---: |
| SAC, MuJoCo Warp Hopper, 20,000 steps | 69.4 | 70.2 | +1.1% |
| SAC, gymnax Pendulum, 20,000 steps | 3.40 | 3.87 | +14% |
| SAC, gymnax Pendulum, 20,000 steps, 50 seeds | 8.83 | 9.66 | +9.4% |

A chunk that calls the host returns only once it has trained, on a GPU too,
so Python dispatches each evaluation after its chunk instead of while it
trains: about 20 ms an evaluation on bob once all is compiled (0.205 s
against 0.186 s per 500-tick chunk on Pendulum), whatever the number of
reports (a quarter of them cost the same). On Warp, where a chunk takes
seconds, that is about 1%. The next section takes that cost apart: most of
it is the cond.

**What did not pan out.** Under the seed vmap, JAX calls the host once per
member: SAC on Pendulum at 50 seeds made 5,000 calls a call and trained 17%
slower. A `custom_vmap` rule now makes one call for all members. Scanning
the pieces inside the chunk moved bits: with a barrier between pieces, six
agents' (SAC, TD3, REDQ, CrossQ, TQC, IQL); with an optimisation barrier on
every tick, AVG's. A chunk's end reported inside its program came first,
even behind a barrier over its final state: nothing orders a callback that
reads no tick. Nested scans without a cond doubled the compile time in one
form, and moved AVG's bits at three seeds in the other.

**Bits.** On bob's CPU, with the bar every bench agent's final state and
evaluations are bitwise those without it but AVG's: 17 of the 18 entries
at one seed, and SAC, TD3, REDQ, CrossQ, TQC, IQL, PPO and DQN at three.
AVG's ticks and their order are the same, but cutting a chunk into
programs makes XLA round some of its operations differently: four ways of
cutting gave the same bits as each other at three seeds, the twenty pieces
of a call move them at one seed too (a hundred happened to keep them
there), and a report program between whole chunks keeps them. On bob's GPU
0, where the reports come from inside the chunk, SAC, AVG, PPO and DQN are
bitwise at one and three seeds.

## The bar's cost on a GPU, taken apart (2026-11-29)

The section above put the bar's GPU cost on Python dispatching each
evaluation after its chunk. Timed apart, most of it is the cond, and the two
ways tried to remove a part of it cost more elsewhere: the code is as it
was.

The steady time of a 500-tick chunk and its evaluation (the median interval
between two evaluations, from the second on), on bob's GPU 0 (L40S): SAC, 4
envs, 20,000 steps, train's default evaluations, two runs a way in the
order without, with, inside, inside, with, without ("inside": the
evaluation in the chunk's program, below). Other users kept bob's load at
110-160 (192 threads), so every core shared its second thread:

| Run | Without the bar | With it | With it, the evaluation inside |
| --- | ---: | ---: | ---: |
| gymnax Pendulum, 10 seeds | 182.8 ms | 203.5 ms (+11.3%) | 196.3 ms (+7.4%) |
| gymnax Pendulum, 50 seeds | 770.7 ms | 792.6 ms (+2.8%) | 800.4 ms (+3.9%) |
| MuJoCo Warp Hopper, 10 seeds | 6,448 ms | 6,563 ms (+1.8%) | 6,629 ms (+2.8%) |

**Where the time goes.** A GPU decides a cond on the host: XLA copies the
predicate to the host and waits for the device. The bar's scan body holds
three conds against two without it (SAC's warm-up and update gates), so
every tick waits for the host once more, and the call that runs a chunk
returns only once its last tick has: Python then dispatches the report
program and the evaluation after the chunk. A timeline of one run each
(member 0's reports and evaluations as the host hears them, 10 seeds) gives
a 50-tick piece 17.5 ms with the cond against about 16.2 ms without (from
the chunk's time), the report program about 4 ms and the evaluation's
dispatch about 4.5 ms. With the evaluation inside and ten reports a call,
so no piece ending inside a chunk, a chunk with the cond took 195 ms (193,
197) and one without it 188 ms (186, 190).

**What did not pan out.**

- The evaluation in the chunk's program, after the scan, behind an
  optimisation barrier that kept it from fusing with the last tick: no
  dispatch between the two (SAC's bits stayed at one seed, the one check
  run). It saved 7 ms a chunk on Pendulum at 10 seeds and nothing
  measurable at 50 (three pairings: +14, -2 and +8 ms against the bar as it
  is), and on Warp the call compiled 6 s longer (62.6 s against 56.5) and
  executed 3% longer (77.0 s against 74.6), with 66 graph captures against
  50-53.
- Pieces in a scan of their own, each followed by a report that reads the
  count of ticks its scan carried: no cond, no program after the chunk, and
  each report after its ticks (the toy tests' order held in fifteen runs
  out of fifteen on CPU). But each piece's last tick then computes the
  training metrics that only the chunk's last needs: a 50-tick piece took
  17.1 ms at 10 seeds (17.5 with the cond) and 75.9 ms at 50 (72.7), and
  the chunks 192 and 808 ms against 201 and 778 with the cond (one run
  each). Running the last piece apart would trace each tick four times
  instead of twice.

**Not the bar's.** At 50 seeds the next chunk starts about 34 ms after
member 0's evaluation reaches the host, bar or not: JAX's batching rule
calls the host once per seed for the evaluation's logging callback, 49 more
calls of about 0.7 ms each, some 4% of each chunk.

## One call to the host per evaluation (2026-11-29)

Under the seed vmap, JAX's batching rule for `jax.debug.callback` calls the
host once per member. The evaluation's logging (`log.gated_log_callback`)
and the evaluator's hand-over (`AsyncEvaluator.hand_over`) so made one call
per seed at each evaluation, and on a GPU each call waits for the device.
`perf_utils.callback_per_member` makes one call for all the members (a
`custom_vmap` rule, as the bar's reports), and the host then logs each
member's row, in the members' order.

On bob's GPU 0 (L40S), the run of the section above without the bar: SAC on
gymnax Pendulum-v1, 4 envs, 20,000 steps, train's default evaluations (one
per 500-tick chunk), no backend. Two rounds a seed count, in the orders
before, after, after, before and after, before, before, after, then one
round with the bar (on_progress) at 50 seeds; bob's load 82-108 (192
threads). The rounds without the bar ran on cores 44-47 and their siblings
140-143, before timings on bob moved to root-locked cores (11:12 that day);
the round with the bar started as that lock took 44-45 and 140-141, and ran
on 46-47 and 142-143. The median of the runs of a way (four, two with the
bar):

| Seeds | Chunk and evaluation, before | After | Spread, before | After |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 180.3 ms | 173.0 ms (-4.0%) | 7.1 ms | 0.05 ms |
| 50 | 771.6 ms | 732.0 ms (-5.1%) | 37.3 ms | 0.25 ms |
| 50, the bar | 804.5 ms | 753.7 ms (-6.3%) | 39.9 ms | 0.30 ms |

"Chunk and evaluation" is the interval between two evaluations (member 0's,
from the second on); "spread" is the time from member 0's evaluation
reaching `on_evaluation` to the last member's, about 0.8 ms a member before.
Without the bar, the runs of one way stayed within 2 ms of each other at 10
seeds and 10 ms at 50, and the two ways never overlapped. Their execution
time (the run but its lowering and compiling; its tracing included) went
from 3.90 to 3.62 s at 10 seeds and from 9.93 to 8.67 s at 50; the compile
time stayed at 27.4-27.7 s.

## The chunk's scan and the bar's loops (2026-11-29)

The bar's table above has PQN's steady chunks at 205.5 ms without the bar
and 137.0 ms with it, UDRL's at 252.0 and 128.5. The ticks train no faster
in the bar's loops.

**The two loops compile to the same instructions and train as fast.**
Without reports a chunk is a scan over its ticks but the last, then the
last apart; the bar's CPU pieces are a `fori_loop` with traced bounds,
then the chunk's last tick as a program of its own. In XLA's optimised
programs at agent_bench's size (one seed under the seed vmap, bob), the
loop's body is the scan's but for the bound it carries: instruction for
instruction, by operation and shape, for 13 of the 16 agents whose chunks
are longer than two ticks. REDQ also passes the bound into its inner loop,
TDMPC2 computes its tick as a scalar (three more scalar fusions), and
UDRL's chunk of 3 ticks fuses its random keys differently. Timed in one
process on an otherwise idle core of flanders (its two hyperthreads, the
two forms in turn, each call waiting for its result), the loop took 1.00
times as long as the scan for PQN's chunk of 7 ticks (the median of 80
pairs, quartiles 0.96 and 1.06), 1.00 for UDRL's chunk of 3 (0.95 and
1.05) and 0.97 for AVG's of 200 (0.93 and 1.00).

**What made the gap.** A scan's length is part of its program, so each
chunk length compiles once. The bench's 8,000 steps end PQN's run with a
chunk of 6 ticks after eight of 7, and UDRL's with one of 1 after ten of 3;
SAC, TD3, IQL, ASAC and APO, which showed no gap, have chunks of one length.
Python dispatches the programs ahead of the training, and reached the last
chunk while the earlier ones trained: it traced, lowered and compiled it
(2.8 s for PQN) on the cores they trained on, and they took 144, 190, 351
and 654 ms, against 113.5 ms before. JAX reports no span for the tracing,
and the steady chunks' filter kept those intervals: in each run of PQN and
UDRL without the bar, the medians came from intervals the last chunk's
tracing, lowering or compile overlaps, and after it PQN's chunks took
95-120 ms, the bar's 120-160 ms. The bar's loop, one program for every
length, compiled nothing there. PQN's run of 8,064 steps, which ends on a
whole chunk, took 10.2 s without the bar and 10.5 s with its pieces; of
8,000 steps, 12.1-13.0 s and 9.1-9.2 s.

**Where the loop is no gain.** On a GPU a loop with traced bounds goes back
to the host every tick to test its bound: on bob's L40S, SAC's chunk of 200
ticks took 395 ms as the loop against 69.6 ms as the scan, 5.7 times as
long; PQN's chunk, 7 long ticks, took the same either way. On CPU, where a
call's chunks have one length, the loop saves no compile, and it costs one
where the chunks are a single tick: XLA drops the empty loop of a one-tick
scan, so its program compiles the tick once, where the loop's program
compiles it twice. A first version that trained every CPU chunk in the
loop gave APO's runs 23% more wall time at agent_bench's size and PPO's
29%: their compiles took 3.8-4.1 s against 2.0-2.6 s, and 1.6-2.1 s
against 0.7-1.0 s.

**The change.** On CPU `build_chunked_train` now trains a call whose
chunks have more than one length with one program for any length
(`perf_utils.ticks_in_a_loop`: the ticks but the last in a `fori_loop` with
traced bounds, the last apart with its aux, as `final_aux_scan` lays out a
scan), and every other call with the scans, as before; `loops=` forces
either way. On accelerators and with the bar nothing changes. Before and
after on smithers, both on main's head (2eed0c3f): the bench's run with
train's evaluations after a 400-step warm-up call, the two in turn, the
persistent compile cache filled by a run of each first. Medians of five
runs (PQN, UDRL), two (TDMPC2) and three (the rest); "Interval" pools the
times between evaluations but the first, with whatever compiled alongside.
The other hyperthread of each core ran another session's jobs throughout:
APO, PPO, AVG and DQN, whose chunks have one length, run main's programs
in both arms and show how far that moves a row.

| Agent | Compiles | Compile s | Wall s | Change | Interval ms | Change | Runs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PQN | 4 → 3 | 1.9 → 1.1 | 5.84 → 5.20 | -11% | 140 → 110 | -22% | 5/5 |
| UDRL | 4 → 3 | 2.1 → 2.0 | 7.83 → 7.26 | -7% | 182 → 175 | -4% | 5/5 |
| TDMPC2 | 5 → 3 | 18.1 → 7.4 | 238.41 → 216.41 | -9% | 17,620 → 18,145 | +3% | 2/2 |
| APO | 3 → 3 | 1.3 → 1.3 | 6.15 → 6.22 | +1% | 69 → 91 | +32% | 3/3 |
| PPO | 3 → 3 | 0.9 → 1.0 | 4.70 → 4.38 | -7% | - | | 3/3 |
| AVG | 3 → 3 | 1.4 → 1.1 | 8.84 → 7.52 | -15% | 344 → 356 | +4% | 3/3 |
| DQN | 3 → 3 | 1.1 → 1.0 | 4.42 → 4.33 | -2% | 102 → 106 | +4% | 3/3 |

TDMPC2's chunks at this size are of 200, 201 and 1 ticks: three chunk
programs, one with the change. agent_bench's own runs train without
evaluations (`build_resumable_train`) and do not change.

**Bits.** Of the exact pins' 196 cases (tests/exact_pins.py, CPU, bob), 191
are bit for bit against a recording on d35c1322. The other five are bit for
bit against a recording of main's head: four APO cases moved on main with
#546, by float32 rounding, and SAC-expert-norm printed another jaxpr in the
long run, from its process-wide name counters, not in a fresh one. With
the bar, PQN's, UDRL's and TDMPC2's runs at agent_bench's size end bit for
bit as without it (one seed, bob). A first version that trained every CPU
chunk in the loop moved SAC-expert-gates by float32 rounding (1e-7 in its
replay's observations), so a call whose chunks differ in length can change
by rounding.

**Not done here.** Training the bar's last tick of a chunk in the loop's
program too, one program a piece, was tried with that first version: PQN's
steady chunks with the bar came out 39% shorter, DQN's, SAC's and UDRL's
8-11% longer, on the loaded smithers. It is left for a quieter machine
(done in the next section).

## The bar's pieces as one program each (2026-11-29)

With the bar on CPU, a chunk trained its pieces as loops with traced bounds
that keep no aux, then its last tick as a program of its own, keeping the
aux its evaluation reads: one program a chunk more than it has pieces. Now
each piece trains as the call trains a chunk without the bar: a scan of its
ticks, the last apart keeping its aux, or the loop of
`perf_utils.ticks_in_a_loop` where the call's pieces have more than one
length. The chunk's last piece hands the evaluation its aux. A
`final_aux_scan` of one step is now the step alone: the scan of no steps in
front of it traced the tick a second time, for a loop XLA dropped.

Timed on flanders (2 x Xeon Gold 6134), where no other process used more
than a tenth of a core throughout: the bench's run (4 envs, 8,000 steps,
one seed) with the bar, after a 400-step warm-up call, without the
persistent compile cache, as in the section above. One lane of six cores
and their hyperthreads on each socket, one run at a time on each; six
rounds, main (3777448a) and the change in turn within each, which goes
first alternating. "Steady chunk" is a chunk with its reports and its
evaluation: the median interval between two evaluations that no compile
overlaps, the first left out, then the median of the six runs. A ratio is
the change's time divided by main's in the same round, the median of the
six rounds, below 1 faster, with the lowest and highest round's in
brackets.

| Agent | Chunks; their pieces (ticks) | Steady chunk, ms: main | Change | Change ÷ main | Call, wall s: main | Change | Change ÷ main | Compile s a call: main | Change |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PQN | 8 of 7, 1 of 6; 7, 3 | 88.8 | 58.5 | 0.65 (0.62-0.84) | 5.68 | 4.96 | 0.87 (0.86-0.90) | 3.32 | 2.98 |
| AVG | 10 of 200; 100 | 208.1 | 152.8 | 0.73 (0.70-0.77) | 7.91 | 7.13 | 0.91 (0.77-1.03) | 3.76 | 3.61 |
| DQN | 10 of 200; 100 | 90.3 | 86.8 | 0.96 (0.91-1.02) | 5.73 | 4.92 | 0.87 (0.85-0.87) | 3.33 | 2.85 |
| DAgger | 10 of 200; 100 | 100.7 | 99.6 | 0.97 (0.86-1.11) | 6.28 | 5.70 | 0.90 (0.90-0.93) | 3.59 | 3.14 |
| SAC | 10 of 200; 100 | 623.4 | 625.1 | 1.00 (0.99-1.01) | 12.07 | 11.50 | 0.95 (0.94-0.97) | 4.18 | 3.75 |
| UDRL | 10 of 3, 1 of 1; 1 | 90.5 | 96.2 | 1.07 (1.02-1.13) | 7.33 | 5.48 | 0.74 (0.69-0.77) | 4.39 | 2.93 |
| APO | 10 of 1; 1 | 52.0 | 50.2 | 0.96 (0.88-1.05) | 5.27 | 5.24 | 0.99 (0.99-1.02) | 3.22 | 3.20 |
| PPO | 1 of 1; 1 | - | - | - | 4.71 | 4.75 | 1.00 (0.97-1.02) | 3.15 | 3.18 |

PQN's chunks of 7 ticks are one piece each: two programs a chunk (the
piece and its report) where there were three. AVG's chunks are two pieces
of 100 ticks, each a program of nothing but its loop on main, and on many
threads such a program trains AVG's ticks a quarter slower (next
section): timed alone (one seed, each call waiting for its result, 40
calls of each), AVG's chunk of 200 ticks took 133-144 ms as one program and
176-194 ms with its last tick apart, DQN's 152 ms and 158 ms. DQN's, DAgger's and
SAC's steady chunks move by less than their rounds do, but each call now
compiles one training program where it compiled two, 0.4-0.5 s less, and
takes 5-14% less time. UDRL's pieces are a tick each: two ticks of each
chunk were a loop of one turn keeping no aux, the third the last tick's
program; now each piece is a program of the tick alone, keeping its aux.
The tick compiles once instead of twice (1.5 s less a call), and each
piece computes the training metrics the evaluation reads, which UDRL's
chunks pay with 6% more time. A chunk of more than a tick has pieces of a
tick only in calls of at most 80 ticks (a piece is at least a quarter of
the call's ticks / 20), where the compile is most of the call. APO's and
PPO's one-tick chunks were the tick's program alone before, and are again.

A first version chose between the loop and the scans by the chunks'
lengths, as before: UDRL's pieces then ran in the loop's program, which
compiles the tick twice, and its calls took 7% less time than on main
instead of 26% (6.83 s against 7.34 s, medians of six rounds). Before the
one-step `final_aux_scan`, APO's and PPO's calls with the bar took 2-3%
longer than on main. Without the bar the one-step scan takes 3% off APO's
calls and 4% off PPO's (0.97 and 0.96 of main's, six rounds each), and
leaves UDRL's as they were (1.00): its chunks without the bar run in the
loop. On the loaded smithers, a version that trained every piece in the
loop's program had DQN's, SAC's and UDRL's chunks 8-11% longer; on flanders
DQN's and SAC's are within their rounds' spread of main's, and UDRL's 6-7%
longer with either version.

**Bits.** Each bench agent's run with the bar against the same run without
(every final-state leaf and evaluation, flanders): with the change all 18
are bit for bit at one seed, and all but DreamerV3 and TDMPC2, not run, at
three. On main AVG's are not, at one seed or three (largest relative gaps
2.0 in its final state, 0.85 and 1.85 in its evaluations), as the bar's
section above found when a chunk is cut into programs; with each piece
trained as a chunk is, AVG's rounding is that of the run without the bar.
The exact pins (tests/exact_pins.py, 196 cases, CPU, train's evaluations
every 40 steps, so the chunks without the bar), recorded on main and
compared on the change: all 196 bit for bit, their programs' text the
same.

## A program of nothing but a loop (2026-11-29)

The section above first put AVG's gap on its last tick run as a program of
its own. That program is not slow: timed alone (flanders, one seed under
the seed vmap, each call waiting for its result), AVG's tick as a program
takes 1.6 ms, 1.4 ms of it passing its 96-leaf state through any program at
all, where a tick inside a loop takes 0.6 ms. The time goes to the program
before it, which is nothing but a loop. AVG's 200 ticks, medians of 12-20
calls from several runs, `fori_loop` and `scan` alike:

| Program | ms a call (200 ticks, one seed), 12 threads | Same, 1 thread |
| --- | ---: | ---: |
| the loop alone | 170-186 | 106 |
| the loop, then the last tick | 130-144 | 98-99 |
| the loop, then a sum of the final state | 137-139 | 104 |
| a tick, then the loop | 130-132 | 101 |

On twelve threads (six cores and their hyperthreads) any work besides the
loop in the same program, before it or after, gives back the quarter; on
one thread the four take within 8% of each other. It is not the loop's code:
alone or before the last tick, the body compiles to the same instructions
but for a few tiny fusions on 4-element arrays (480 against 470
instructions, 0.5 MiB of copies a tick in each), the programs hold the
same 0.8 MiB of temporaries, and the loop's operations run on XLA's worker
threads in both (JAX's profiler). It is not YNNPACK: with none of its fusions left
(`--xla_cpu_experimental_ynn_fusion_type=reduce`), the loop alone still
took 36% longer (275 against 202 ms, both slower than with YNNPACK's
matrix products). XLA's scheduler moves it: with
`--xla_cpu_enable_concurrency_optimized_scheduler=false` the loop alone took
144 ms and a tick then the loop 199 ms. A plain-JAX loop of a 256-256
MLP's SGD steps on a batch of 4 shows no gap (15.3 ms either way), so it
takes more of AVG's program than its network; what, is not pinned down.

Since the bar's pieces end on their last tick (above), every chunk does.
Runs without evaluations, fresh and resumed, timed the same way, took
within 3% of the same program with a sum after its loop: fresh, AVG 1,442
against 1,401 ms (2,000 ticks), DQN 674 against 670, PQN 302 against 300
(62 ticks); resumed, AVG 1,276 against 1,309 and DQN 1,582 against 1,578.
DQN's resumed run, from a
state the seed vmap batches leaf by leaf, took 2.3 times its fresh run's
time: not looked into here.

**Threads.** On these small programs XLA's threads cost more than they
save. At one seed AVG's run without evaluations took 1,072 ms on one thread
and 1,442 ms on twelve, DQN's 181 ms and 674 ms (3.7 times as long), PQN's
293 ms and 302 ms; at ten seeds the threads help, DQN 1,446 ms on one
against 1,137 on twelve, AVG 11.3 s against 9.6 s. The plain-JAX loop above
took 9.6 ms on one thread against 15.3 ms on twelve. Not followed up here.

## The rollout step as one CUDA graph (2026-11-29)

On a GPU, XLA records a loop's body as a CUDA graph, which the GPU runs
from one launch. At CartPole's size a kernel lasts about a microsecond, so
a body split into pieces leaves the GPU waiting on the CPU's launches. A
speed comparison found Ajax's PPO 21-23% slower than PureJaxRL's on bob's
L40S with the same GPU work: the GPU was busy 58% of its training loop,
against 91% for PureJaxRL.

**The CUDA runtime.** `uv.lock` had resolved the CUDA runtime to 12.6.77,
and PureJaxRL's environment had 12.9.79. A scan's stacked outputs (the
rollout) are written by dynamic-slice copies on side streams, and XLA only
records those in a graph from CUDA 12.9 on: its log reads "child command
nodes require CUDA 12.9+". On 12.6, each step of PPO's rollout ran as two
graphs and ten pieces launched one by one. On 12.9, the same program is one
graph of 42 nodes, as PureJaxRL's is (43). The lock now holds the 12.9
wheels (`uv lock --upgrade-package` for each `nvidia-*-cu12`).

**Copies of the env state.** Inside the graph, each step still copied
CartPole's state (x, ẋ, θ, θ̇, time) and its episode index into the loop's
carry. `EpisodeKeyedAutoResetWrapper.step` derives the next episode's start
key at every step. XLA hashed it inside the fusion that writes the next
state, and the fusion that builds the next observation, which re-reads the
old state, then had to wait for that write. An `optimization_barrier` on
the key (an identity) removes the six copies; the graph has 36 nodes.
XLA's CPU programs had no such copies: there it adds two fusions.

GPU 0, cores 72-75 locked (siblings 168-171 idle), the speed comparison's
cells (`benchmarks/speed`): PPO with 4 envs, 128 steps, 2,048 warm-up steps
and 1,980,928 timed steps per seed; DQN with 1 env, 2,000 and 471,000. Each
cell ran once per round, in three interleaved rounds, PureJaxRL in its own
environment (CUDA 12.9). Env steps per second, all 10 seeds together,
median of three runs (lowest and highest):

| 10 seeds | PureJaxRL | Ajax, CUDA 12.6 | Ajax, CUDA 12.9 | And the barrier |
| --- | ---: | ---: | ---: | ---: |
| PPO CartPole-v1 | 896,339 (896,196-911,179) | 707,183 (704,806-710,864) | 877,059 (872,622-881,074) | 1,002,334 (998,648-1,003,152) |
| DQN CartPole-v1 | 209,475 (209,304-210,335) | 159,376 (159,097-159,952) | 159,614 (159,580-160,436) | 159,299 (158,399-159,316) |

| Rollout step (PPO) | PureJaxRL | Ajax, 12.6 | Ajax, 12.9 | And the barrier |
| --- | ---: | ---: | ---: | ---: |
| Copies into the carry, per step | 0 | 9 | 9 | 3 |
| CUDA graphs, pieces launched alone, per step | 1, 0 | 2, 10 | 1, 0 | 1, 0 |
| GPU busy in the training loop | 91.0% | 57.9% | 91.2% | 90.7% |
| The loop's span, all seeds | 328.6 ms | 499.2 ms | 338.4 ms | 299.9 ms |
| GPU work in it (main stream) | 299.2 ms | 288.9 ms | 308.6 ms | 272.1 ms |
| GPU operations in it | 242,312 | 242,002 | 262,005 | 223,605 |

From a `jax.profiler` trace of 50 updates (6,400 rollout steps) after a
2,048-step warm-up, in a run of its own on the same cores. The loop is the
longest stretch of the main stream with no gap above 2 ms. Busy is its GPU
work over its span. On 12.6, 20,000 more copies ran on three side streams
(20.3 ms). On 12.9 they join the main stream's graph. There the GPU no
longer waits, and the barrier's gain is less GPU work: 38,400 fewer
operations, six copies a step.

**Other agents.** The same cores and protocol, three interleaved rounds
(SAC's third round re-taken: another job shared its cores), env steps per
second, all 10 seeds together, median of three:

| 10 seeds | Ajax, CUDA 12.6 | Ajax, CUDA 12.9 | And the barrier |
| --- | ---: | ---: | ---: |
| REINFORCE CartPole-v1 | 755,324 | 935,888 (+23.9%) | 1,062,756 (+13.6%) |
| APO Pendulum-v1 | 381,732 | 450,101 (+17.9%) | 475,225 (+5.6%) |
| PQN CartPole-v1 | 1,996,599 | 2,180,522 (+9.2%) | 2,175,517 (-0.2%) |
| TD3 Pendulum-v1 | 40,919 | 40,916 | 41,224 |
| SAC Pendulum-v1 | 32,159 | 32,363 | 32,309 |

PQN, REINFORCE and APO ran at their defaults with 4 envs; PQN with the
speed comparison's settings. TD3 took SAC's cell (2,000 warm-up and 68,000
timed steps a seed). Interleaved with this branch, purejaxql's PQN (its
authors' code, CUDA 12.9) ran at 2,147,258 (2,142,850-2,162,812), against
Ajax's 2,184,552 (2,152,364-2,194,585).

In the compiled programs of every agent at agent_bench's settings (4 envs,
10 seeds), CUDA 12.9 puts back in a graph the pieces of the loops that
write per-step outputs, which ran alone on 12.6: in PPO, APO, PQN,
REINFORCE, UDRL, APG, TDMPC2 and DreamerV3 (47 pieces in one of
DreamerV3's loops). Loops of fewer than five operations run outside a
graph under either runtime, below XLA's smallest graph. The off-policy
agents' steps were one graph already. The barrier removes one to
six copies a step for every agent on a gymnax env but three: DreamerV3
keeps its 11, and so does PPO at its defaults. There the observation
normaliser, which follows the auto-reset, re-reads the old env state, and
14 copies stay. SAC on Brax's inverted_pendulum, which never goes through
this wrapper, keeps its own split (7 pieces launched alone a step) under
either runtime.

**DQN.** Its step was one graph already, and neither change moves it. Its
gap is the work in each tick: 37 kernels against PureJaxRL's 24, plus 56
against 39 in the update, which runs one tick in ten. The extra kernels
write 6-field replay rows (12 against 7), choose the action (6 against 1:
the warm-up's uniform action is drawn at every tick beside the
epsilon-greedy one, and a cond picks), copy into the carry (7 against 2),
and, in the update, clip the gradient norm (`max_grad_norm`, 8) and compute
the logged loss statistics. Copies are not the cause there: removing six of
them (the update gate's cond passed the collector's state through)
changed DQN by +0.6-0.7% and SAC on Pendulum by -0.1 to -1.2%, so that
change was left out.

**Not kept.** Ordering the rolling episode-return window's write before its
index update removes one more PPO copy but adds a kernel: 993,845 and
1,001,540 env steps per second against 1,002,401 and 989,097.

**On the CPU.** The CPU programs change by two fusions, and no result
changes: all 196 cases of `tests/exact_pins.py` compare bitwise
(main recorded, this branch compared, the same cores of bob). In
agent_bench (lane 90-93 locked, main and branch alternating per agent), 16
agents stay within 3%. DreamerV3 came out 13.4% slower in that first
pass, so it was timed again in turn. The same tree ran between 149 and 215
env steps per second from one call to the next. The two clean rounds were
level: medians 150.5 against 149.0, and 151.0 against 149.5.

## DQN's step on a GPU: the warm-up's cond and the unread metrics (2026-11-29)

On a GPU, DQN on CartPole-v1 trained 0.76 times as many env steps a second
as PureJaxRL (10 seeds). Its step is one CUDA graph, so the cost is in the
graph's nodes: about 1 µs a kernel, and much more for a conditional.

- **The warm-up's choice.** `explore_pipeline` and `policy_pipeline` chose
  between the uniform warm-up action and the policy's with a `lax.cond` on
  the unbatched warm-up flag. Both actions are drawn every step anyway, so
  the cond only picked between two arrays, but it stayed a conditional node
  in the step's graph. `jnp.where` picks the same values; XLA fuses it with
  the draws, and the step loses the conditional, its flag's compare, the
  integer draw's convert, a separate select and the cond's copy (it gains 4
  copies of the update's outputs into the loop carry). The action stage's two
  conds on the same flag pick between precomputed arrays too and are
  selects as well.
- **Metrics nobody reads.** A run updating every few steps (DQN's
  train_frequency 10) kept its last update's metrics on the state
  (`last_update_metrics`), for the evaluations between two updates to log.
  Kept even when the run logs nothing, they stayed live in the loop carry,
  so XLA computed them at every update: the gradients' global norm (7
  kernels; DQN clips no gradient by default), the loss statistics (3),
  epsilon (1) and more of the backward pass. A run that logs nothing now
  leaves the slot as it is (NaN), and the update drops from 56 kernels to
  41. The state keeps its structure, so checkpoints are unchanged.

On bob's GPU 0 (L40S), the speed comparison's DQN settings (CartPole-v1,
10 seeds vmapped, 1 env each, train_frequency 10, learning_starts 1000,
batch 128, a 2,000-step warm-up then 471,000 steps timed, no logging),
the host on root-locked cores 72-75, the variants interleaved over two
rounds. Env steps a second, all seeds together; kernels per tick from the
optimised HLO's loop body, both branches of a cond counted:

| Variant | Round 1 | Round 2 | Per tick: kernels + copies, conds | Update branch: kernels |
| --- | ---: | ---: | --- | ---: |
| main (891f95ac) | 159,662 | 157,923 | 30 + 7, the warm-up's and the update's | 56 |
| metrics kept only by a logging run | 164,769 | 162,957 | 30 + 7, both | 41 |
| warm-up choice a select | 189,983 | 189,888 | 27 + 10, the update's | 56 |
| both (this change) | 196,781 | 197,185 | 27 + 10, the update's | 41 |
| both, the warm-up draw inside the cond | 167,907 | 167,876 | 31 + 7 (2 in the warm-up branch), both | 41 |

Both changes together train 24% more steps a second (196,983 against
158,793, the rounds' means), 0.94 times PureJaxRL's 209,500 (measured on
the same GPU the same day by the session that found the gap). A tick went
from 63.0 to 50.8 µs: the update's 15 kernels fewer, one tick in ten, saved
about 2 µs a tick (1.3 µs a kernel); the select in place of the warm-up's
conditional saved about 10 µs a tick. Drawing the uniform action inside the cond's branch, so that
it ran only during the warm-up, saved 2 kernels but kept the conditional,
and gained little.

SAC on Pendulum-v1 (10 seeds, 2,000 steps then 68,000 timed, same lane)
loses its warm-up conditional too: 32,337 and 32,393 env steps a second
before, 33,626 and 33,557 after (+3.8%). Its update runs at every step and
never kept its metrics, so the rest of its step is unchanged.

On the CPU (agent_bench.py, bob's root-locked cores 90-93, main and the
change alternating, two rounds of three trials a side), the median
execution steps a second moved within the noise: DAgger -1.2%, DQN +2.0%,
PQN +2.0%, SAC +0.1%, TD3 +0.2%.

**Bits.** The select picks the values the cond did. Of the exact pins' 196
cases (tests/exact_pins.py, CPU, bob, recorded on 891f95ac), 178 end bit for
bit, DQN's and TD3's among them. The other 18 run `policy_pipeline` (SAC with
an expert, a transform or a warm-up chooser; ASAC's, CrossQ's and REDQ's
warm-ups; IQL's online runs) and moved by float32 rounding: 1e-7 relative in
the stored actions and the losses, up to 1e-4 in Adam's moments after
training, as XLA's CPU compiler fuses the action's computation into the
select differently. test_agent_pins' fingerprints hold. A logged run's
metrics are as before; an unlogged run's state differs only in
`last_update_metrics`, which it no longer writes
(tests/agents/test_logging_is_neutral.py lists the field with the logging
ones).

**Not done here.** Of the 27 kernels a tick, the replay's row write takes
12 (PureJaxRL's 7): Ajax writes six fields (obs, action, reward,
terminated, truncated, next_obs), one in-place update each, where PureJaxRL
writes four and reads the next observation from the next row. The time
limits' bootstrap needs the final observation of a truncated episode, so
next_obs stays; packing the scalar fields into one array would cut the
writes and the batch's reads, but it changes the replay's layout and so the
checkpoints. The update's gate is the step's remaining conditional (PureJaxRL
has one too).

## Ticks in groups (2026-11-29)

After the section above, DQN's CartPole tick on a GPU still held one
conditional, its update gate. Two variants were built for measurement
only: one that never updates but keeps the gate's cond, and one that never
updates and has no cond. On bob's GPU 0 (L40S, the settings above, root-locked
host cores, two rounds), env steps a second over the 10 seeds:

| Variant | Round 1 | Round 2 |
| --- | ---: | ---: |
| main after the section above | 197,183 | 194,804 |
| no update, the gate's cond kept | 199,277 | 196,885 |
| no update, no cond | 310,873 | 311,645 |

The updates, one tick in ten, cost about 1%. The gate's conditional node
cost about 18 µs a tick, a third of the tick. On the off-policy loop's
standard path (`TrainLoop.off_policy` with no `n_updates` and no `collect`
of its own), every tick collects `n_envs` steps. So whether a tick updates
follows from the call's start (`start_timestep`), `learning_starts` and
`train_frequency`, all known before the run.

`TrainLoop.planned_ticks` computes that on the host, with the gate's own
rules (`reached`, `reaches_multiple`) on the same counts.
`perf_utils.plan_ticks` cuts the ticks into scans: ticks that only collect,
ticks that also update, and groups of `train_frequency // n_envs` ticks
updating at their last (`run_planned`). The update then runs inline with no
gate traced. Updates at uneven intervals (`n_envs` not dividing
`train_frequency`) keep the gated ticks, and so does a CPU (below).
Planned chunks between evaluations compile a program per layout: the
warm-up's, the first updates', the rest's.

A group's ticks before its update run as an inner scan, whose loop runs
from the host on a GPU. With `train(unroll_ticks=True)` they are written
one after another in the group's body, so a group runs as one CUDA graph.

On GPU 0 (root-locked host cores 90-93, two rounds, main at 28fb6c86):

| Cell | main | groups (default) | groups, `unroll_ticks=True` |
| --- | ---: | ---: | ---: |
| DQN CartPole-v1, 10 seeds | 197,002 / 196,404 | 261,438 / 265,610 | 323,349 / 321,370 |
| SAC Pendulum-v1, 10 seeds | 33,493 / 33,281 | 34,381 / 34,477 | |

DQN trains 1.34 times as many env steps a second, and 1.64 times
unrolled: 1.26 and 1.54 times PureJaxRL's 209,500. SAC, which updates at
every step, only loses its warm-up gate: +3%. The compile time, read from
the runs' wall times around the timed calls (three `train` calls a run),
grew by about 2 s a call by default and by about 16 s unrolled. That is why
unrolling is an option for long GPU runs and not the default.

Two replay changes were measured on the way and left out:
- An in-bounds write of the row (`.at[].set(mode="promise_in_bounds")` in
  place of flashbax's add) removed the 3 kernels of the scatter's bounds
  check. The step ran no faster (197,270 and 196,682): those kernels are
  off its critical path.
- Packing reward, terminated and truncated into one stored field saved 2
  in-place writes a tick and gave +3-4% (202,526 and 203,482). It changes
  the replay's layout and so the checkpoints, and a downstream project
  reads `experience["reward"]`; the owner chose to look for larger wins
  first.

**CPU.** The plan first ran on CPUs too. agent_bench (no logging,
root-locked cores 90-93, main and the branch alternating, three trials a
side) then measured: DQN +3.0%, AVG +1.0%, CrossQ +1.1%, TQC -0.2%, ASAC
-4.5%, SAC -5.1%, TD3 -5.1%, REDQ -5.0%, IQL -7.0% and DAgger -13.4%.
Gated, an update is a computation of its own inside its cond's branch,
which is how `maybe_update`'s jit of the update keeps it. That jit runs XLA's
CPU pipeline up to about 10% faster ("The update's own jit, at the shared
update call"). Planned, the update is inlined in the tick. On a CPU a cond
costs little, so CPU ticks stay gated (`TrainLoop.plans_ticks`, None:
accelerators only) and run main's programs.

**Bits.** With the plan on the CPU, the exact pins' 196 cases
(tests/exact_pins.py, bob, recorded on 28fb6c86) were bit for bit, 60 of
them with another jaxpr (the off-policy programs). The off-policy agents'
298 probe cells (DQN, SAC, TD3, TQC, REDQ, CrossQ, ASAC, AVG, IQL, DAgger,
RVISAC) passed too. With CPU ticks gated, all 196 are bit for bit with the
same jaxpr: CPU runs compile main's programs. On a GPU the
planned ticks run the same operations but were not compared bit for bit.

## Default PPO's copies, and two barriers not kept (2026-11-29)

After "The rollout step as one CUDA graph" above, PPO at its defaults
(observation and reward normalisation on) still copied 14 values into its
loop carry at every rollout step on a GPU, against 3 without
normalisation. No code changes here: this records why the copies are
there and what removing them costs.

**Where the copies come from.** CartPole's dynamics are cheap. XLA re-runs
them from the old env state inside every kernel that reads a result of the
step: the next observation, the stored transition, the terminated flags
and the observation normaliser's clipped output. The observation
normaliser updates its statistics with the next observation and
normalises that observation with them. The reward normaliser keeps one
identical row of statistics per env and averages them at every step. XLA
computes both normalisers' statistics in the fusion that writes the new
env state. The kernels that re-read the old state need those statistics,
so the old state has to outlive its own overwrite, and XLA copies it: five
copies, CartPole's state. Five more are values the same fusion both reads
and writes, statistics of the reward normaliser and of the episode-return
window, which it does not update in place. The other four are the window's
index, the collection's key, the observation normaliser's count and a
constant.

**What removes them.** An `optimization_barrier` on `step_env`'s results
in `EpisodeKeyedAutoResetWrapper.step` takes default PPO from 14 copies to
9. Another on the next observation in `collect_experience` takes it to 5,
and the rollout step's graph from 55 nodes to 49. Barriers on the
wrapper's outputs, on the raw observation, or on the normaliser's updated
statistics change nothing. In agents that do not normalise, the first
barrier adds about 9 nodes to the step: PPO with the speed comparison's
settings went from 36 to 45, REINFORCE from 34 to 43, APO from 35 to 44.

**Timings.** bob's GPU 0 (L40S, CUDA 12.9), one cell at a time under its
gate lock, host cores 72-75 root-locked, main at 28fb6c86. Env steps per
second, all 10 seeds together, median of three interleaved runs. Cells:
- PPO with its defaults and with the speed comparison's settings
  (`benchmarks/speed`, no normalisation);
- REINFORCE and APO at their defaults with 4 envs;
- DQN with the speed comparison's settings.

The first two tables come from one set of rounds, which timed main and
each barrier alone; the third from an earlier set with both barriers.

The barrier on `step_env`'s results alone:

| 10 seeds | Main | With the barrier |
| --- | ---: | ---: |
| PPO, defaults | 717,648 | 755,892 (+5.3%) |
| DQN, speed settings | 197,371 | 209,804 (+6.3%) |
| APO | 473,256 | 472,430 (-0.2%) |
| PPO, speed settings | 989,437 | 961,374 (-2.8%) |
| REINFORCE | 1,054,785 | 1,026,986 (-2.6%) |

The barrier on the next observation alone:

| 10 seeds | Main | With the barrier |
| --- | ---: | ---: |
| PPO, defaults | 717,648 | 707,452 (-1.4%) |
| DQN, speed settings | 197,371 | 197,892 (+0.3%) |
| APO | 473,256 | 475,215 (+0.4%) |
| PPO, speed settings | 989,437 | 1,002,729 (+1.3%) |
| REINFORCE | 1,054,785 | 1,069,441 (+1.4%) |

Both barriers:

| 10 seeds | Main | With both |
| --- | ---: | ---: |
| PPO, defaults | 723,435 | 790,538 (+9.3%) |
| DQN, speed settings | 195,968 | 209,728 (+7.0%) |
| APO | 474,783 | 474,844 (0.0%) |
| PPO, speed settings | 995,873 | 962,826 (-3.3%) |
| REINFORCE | 1,061,854 | 1,006,143 (-5.2%) |

For each slowdown in these tables, no run of the barrier reached the
slowest run of main.

**Why nothing ships.** Every version slows one of these agents.
- The barrier on `step_env`'s results, alone or with the other, slows PPO
  without normalisation and REINFORCE by 2.6-5.2%.
- The barrier on the next observation alone slows default PPO by 1.4%.

Applying the first barrier only where it helps would need the agent to
tell the env wrapper about its normaliser, so main is left as it was.

## More seeds, more speed on octax (2026-12-02)

On octax's games, PPO and PQN ran slower in total with more seeds: PPO
went from 75k env steps a second at 1 seed to 51k at 10. Two changes
reverse that.

**Grouped convolutions.** Ajax trains seeds with `jax.vmap`, each with
its own parameters. Batched over a kernel, JAX makes a convolution
grouped (`feature_group_count` = seeds), and cuDNN ran octax's network
4.4 times as slow per frame that way as one dense convolution per seed.
`per_seed_convolution` (`ajax.networks.convolution`), which every image
encoder's `nn.Conv` uses, runs one dense convolution per seed from
`MIN_MULTIPLY_ADDS` (2**27) multiply-adds a call. Below that it is the lax
convolution itself: MinAtar's layer, at most 29M a call, ran 1.6 to 7
times as slow per seed.

**Copies between layers.** Per seed, each convolution still hands its
outputs back stacked, and the next layer splits them again. A profile at
50 seeds (nsys with `--cuda-graph-trace=node`, so kernels inside XLA's
CUDA graphs count) put copies at 4.5 us per env step against 1.0 at one
seed, more than the emulator gained from batching (2.4 to 0.3 us). A
gradient holding such a convolution is now computed one seed at a time
(`compute_gradients`, through `splits_by_seed`), so each seed's layers
read each other's outputs directly. Smaller gradients keep the batched
program: MinAtar's is unchanged, a test compares the jaxprs.

**Timings.** bob's GPU 1 (L40S), the speed harness's method (a long
stretch less a short one, compile times subtracted), octax's lean
emulator (riiswa/octax#22) for every row. Total env steps a second:

| octax:brix | 1 seed | 10 seeds | 50 seeds |
| --- | ---: | ---: | ---: |
| PPO, main (80941ee) | 75,440 | 51,200 | 52,761 |
| PPO, this change | 86,616 | 95,606 | 97,079 |
| octax's own PPO | 84,567 | 56,904 | 58,864 |
| PQN, main (80941ee) | 83,989 | 57,666 | 59,854 |
| PQN, this change | 97,754 | 120,273 | 119,646 |
| octax's own PQN | 86,361 | 57,334 | 59,545 |

The per-seed convolution alone gave PPO 86.0k, 81.1k and 78.8k: faster,
but still slower with more seeds.

**Guardrails.** Breakout-MinAtar at 50 seeds, main then this change: PPO
979k and 985k, PQN 2.145M and 2.148M, DQN 76.6k and 76.7k. The CPU agent
bench (`agent_bench.py --compare`) moved no agent by more than 5%.

**Forward passes too (2026-12-03).** The actor while it collects and PPO's
values of a rollout still stacked each layer's outputs per seed. Nothing
differentiates them, so they now run one seed at a time as well
(`one_seed_at_a_time` in `ajax.networks.convolution`, which
`compute_gradients` also uses). Same GPU, main c1fd813 then this change,
total env steps a second at 1/10/50 seeds: PPO 86,827/95,904/97,024 to
86,515/100,745/101,857; PQN 98,184/120,960/120,336 to
98,084/122,857/122,738. Breakout-MinAtar at 50 seeds: PPO 985,889 and
985,251, PQN 2,135,766 and 2,138,311, DQN 75,703 and 75,662.

**What did not help.** On top of the per-seed convolution, at 1/10/50
seeds: bfloat16 (opt-in, `precision="bfloat16"`) gave 0 to 2%; XLA's
`--xla_gpu_force_conv_nhwc` flag 2 to 4%; XLA's CUDA graphs for loops and
its dynamic-slice fusion nothing. Leaving octax's third layer grouped
made PPO 8% slower at 50 seeds. Valuing PPO's observations and next
observations in one critic call per piece changed nothing measurable.

## The critic ensemble's first layer (2026-12-28)

A feedforward `MultiCritic` gave every member the same input, unbatched
over the ensemble (`in_axes=None`). Batched over the members' kernels,
JAX's rule for that first matmul puts the ensemble axis among its output
columns, so XLA moved it back to the front for the next layer with a
transpose: of the activations going forward, of their gradient coming
back, and of the first layer's kernel gradient. Each member now reads its
own copy of the input on the ensemble axis (`in_axes=0`), so the first
layer is a batched matmul like the layers after it. Values and gradients
are unchanged up to float rounding (4e-7 on CPU for SAC's critic at 16
seeds). Recurrent, shared-encoder and image critics keep the broadcast
input: their first layers are not plain dense layers, and they were not
measured.

**Timings.** SAC as `agent_bench.py` builds it, 8,000 steps, bob's GPU 2
(L40S) alone, nsys with `--cuda-graph-trace=node`. GPU kernel time per
training tick, main then this change, each the mean of two reports run
main, change, change, main on seeds 100 onwards:

| SAC | 1 seed | 16 seeds | 128 seeds |
| --- | ---: | ---: | ---: |
| main (a043e225), µs | 156.6 | 334.0 | 5,388 |
| this change, µs | 152.9 | 322.2 | 5,236 |
| change | -2.4% | -3.6% | -2.8% |
| kernels a tick | 101 to 97 | 98 to 94 | 101 to 96 |

The same comparison on seeds 0 onwards gave -2.4%, -3.1% and -2.9%.

**Guardrail.** The CPU agent bench (`agent_bench.py --compare`, the twelve
agents with a critic ensemble) moved no agent by more than 10%: REDQ
-2.7% in all three trials (its ten members' input copies cost a little on
a CPU), PPO -6.3% with trials overlapping main's, the rest within 2%.

## Window means and the research set (2026-12-31)

What the two opt-in logging features cost, on the standard benchmark
(`benchmarks/agent_bench.py`, 4 envs, one seed) with train's default
logging, ten evaluations a run. Three arms on the same code: the default
(each metric is the last update's value), window means (`--logging mean`,
`LoggingConfig(training_metrics="mean")`) and the research set
(`--research-set`, `ResearchDiagnostics`, which logs window means too).
CPU, 4 threads of a shared server, arms in rotating order; medians of
steps per second, compile time left out.

| Agent | steps | default | window means | research set |
|---|---:|---:|---:|---:|
| SAC | 8,000 | 916 | 818 (-11%) | 778 (-15%) |
| PPO | 8,000 | 9,242 | 7,064 (-24%) | 5,388 (-42%) |
| DQN | 8,000 | 5,557 | 4,980 (-10%) | 4,509 (-19%) |
| PQN | 8,000 | 6,670 | 5,874 (-12%) | 5,187 (-22%) |
| APO | 8,000 | 6,733 | 5,725 (-15%) | 4,718 (-30%) |
| TQC | 8,000 | 82 | 80 (-1%) | 82 (0%) |
| SAC | 80,000 | 1,068 | 1,014 (-5%) | 1,013 (-5%) |
| PPO | 80,000 | 30,528 | 28,762 (-6%) | 23,964 (-22%) |
| DQN | 80,000 | 13,800 | 13,284 (-4%) | 13,083 (-5%) |
| TD3 | 80,000 | 1,512 | 1,422 (-6%) | 1,389 (-8%) |
| PQN | 80,000 | 25,497 | 23,639 (-7%) | 23,384 (-8%) |
| APO | 80,000 | 34,371 | 30,475 (-11%) | 27,567 (-20%) |

The 8,000-step rows are twelve runs an arm (six for TQC), the 80,000-step
rows six. The 8,000-step runs last one to nine seconds, so a cost paid
once per run weighs on them; the 80,000-step rows are closer to the cost
per step. That cost has a known source: a run logging the last update's
value computes its metrics only on the tick before a log, and a run
logging means computes and sums them at every update. With these 64-unit
networks on a CPU an update is cheap, so the share is visible; on TQC,
whose update is heavier, it is not measurable. The research set adds its
own metrics at each update (target statistics, the actor's parameter
change, which keeps a copy of the actor's parameters), which PPO and APO,
the fastest loops here, show most. CrossQ and REDQ were not measured.

Both are opt-in: a run that asks for neither logs as before. Main
against the branch on such runs (40,000 steps, nine runs an arm, same
machine): with train's default logging SAC -4.0%, PPO +2.5%, DQN +0.5%,
TD3 -0.2%, PQN -3.1%, APO -0.8%; without logging SAC -0.2%, PPO -5.6%,
DQN -1.6%, TD3 -0.6%, PQN -0.1%, APO -4.0%. No agent past the 10%
guardrail, and no consistent sign.

## JAX 0.11 and flax 0.12 (PR #199, 2026-10-19)

The lock moves from JAX 0.7.2 / flax 0.10.7 to JAX 0.11.2 / flax 0.12.10;
Ajax's code is unchanged. `benchmarks/agent_bench.py` (its standard runs, 3
trials), CPU, main `a0f6802` and the branch run back to back for each agent,
so that both sides of a pair share the load other jobs put on the machine
(load average 3 to 8 on 14 cores). Exec steps/s, medians:

| Agent | main (JAX 0.7.2) | branch (JAX 0.11.2) | delta |
|---|---|---|---|
| SAC | 2,234 | 2,725 | +22% |
| SAC/inverted_pendulum | 1,767 | 1,665 | -6% |
| ASAC | 2,065 | 2,522 | +22% |
| REDQ | 45.1 | 48.1 | +7% |
| TD3 | 3,095 | 3,383 | +9% |
| AVG | 9,594 | 10,388 | +8% |
| DQN | 17,102 | 20,936 | +22% |
| PQN | 38,410 | 36,550 | -5% |
| PPO | 24,357 | 25,439 | +4% |
| APO | 35,206 | 34,216 | -3% |
| UDRL | 16,400 | 21,835 | +33% |
| APG | 35,526 | 28,792 | -19% |
| DreamerV3 | 389.5 | 514.8 | +32% |
| TDMPC2 | 296.7 | 380.4 | +28% |

(AVG, UDRL and APG: two rounds each, main and branch alternating.)
Compilation is shorter on the branch for every agent, about half. A first
run of all of main, then all of the branch, put the branch under heavier
load (10 to 14) and showed slowdowns of 13% to 60% that the paired runs do
not.

**APG, -19%.** The preset is small (a 16-unit actor, BPTT over 16 steps, 4
environments), so per-operation cost dominates: the gap is 24% at 4
environments and 12% at 64. A pure-JAX program of the same shape (no flax,
optax or Ajax: an MLP through 16 pendulum steps, its gradient and an Adam
step, 500 updates in one `fori_loop`, 4 environments) takes 21 to 22 ms on
JAX 0.7.2 and 0.8.0, 40 ms on 0.9.0, 24 ms on 0.10.0 and 23 to 25 ms on
0.11. The slowdown comes from JAX's CPU compiler from 0.9 on, of which 0.10
recovered most; Ajax's code does not cause it.

## TD-MPC2 agent (M4b): CPU learning checks and bench entry (2026-10-03)

`benchmarks/world_models/learning_checks.py` (`docs/world_models/DESIGN.md` §0, §10): TD-MPC2
at `model_size=1` with every other hyperparameter at the paper default (512
planning samples including 24 policy-prior trajectories, 64 elites, 6 MPPI
iterations, batch 256, UTD 1, one env, `seed_steps = max(1000, 5 T)`, `gamma`
from `T`), evaluated by the planner in `eval_mode`. Seeds 0 and 1, run on the
uncommitted M4b worktree on top of `af0295e`, on a shared M-series CPU at load
average 25-40 (other jobs running).

| Check | Budget (agent steps) | Eval returns per seed (at steps) | Final | Bar | Verdict | Wall (2 seeds) |
|---|---|---|---|---|---|---|
| gymnax Pendulum-v1 (T = 200, bounds [-2, 2] mapped) | 6,000 | seed 0: -177, -134, -143; seed 1: -203, -287, -124 (2k, 4k, 6k) | -143, -124 | > -400 | PASS | 45 min |
| playground CartpoleBalance, action repeat 2 (T = 500) | 10,000 (20,000 frames) | seed 0: 656, 810; seed 1: 533, 854 (5k, 10k) | 810, 854 | > 800 | PASS | 88 min |

Pendulum is solved after the first 1,000 updates (a random policy scores about
-1200). CartpoleBalance is still improving at the end of its budget (533-656 at
5k steps, 810-854 at 10k; the paper's curve sits near 1000 from 100k frames).
Seed 0 clears its bar by only 10, so the bar is not met with much margin at
this budget.

Bench entry (`benchmarks/agent_bench.py`, preset documented there): one run
at load average ~35 then gave 64-66 steps/s (8,000 env steps, 4 envs, 7,996
updates; compile 46 s). Its baseline row is now in
[the 2026-10-12 baseline](#cpu-baseline-after-the-close-out-batch-1-2026-10-12).

The checks are the entries `tdmpc2-pendulum` and `tdmpc2-cartpole-balance` of
the shared `benchmarks/world_models/learning_checks.py` registry (merged with DreamerV3's in
M7; same agent arguments, budgets, cadences and bars as the runs above).

## DreamerV3 agent (M7): CPU learning checks, reference comparison and bench entry (2026-10-03)

`benchmarks/world_models/learning_checks.py`: DreamerV3 at `model_size="1m"` (`d = 64`: deter
512, 4 classes) with every other hyperparameter at the paper-era default (16
envs, train ratio 512, batches of 16 x 64, imagination horizon 15), 20,000 rows
(the agent's unit: one row per env per vector step, reset rows included), so
about 9,500 updates; evaluated every 2,000 rows on 10 episodes of sampled
actions from fresh resets (the reference has no deterministic mode). Seed 0, run
on the uncommitted M7 worktree on top of `db65f10`, both checks side by side on a
shared M-series CPU at load average 25-30.

| Check | Eval returns at 2k, 4k, ..., 20k rows | Final | Bar | Verdict | Wall |
|---|---|---|---|---|---|
| gymnax Pendulum-v1 (bounds [-2, 2] mapped) | -1182, -1198, -1118, -1252, -1177, -620, -264, -250, -198, -222 | -222 | > -400 | PASS | 68 min |
| gymnax CartPole-v1 (returns at most 500) | 22, 100, 378, 123, 182, 219, 186, 126, 121, 155 | 155 | > 400 | **FAIL** | 68 min |

Pendulum swings up from 12k rows on and stays up. CartPole learns but does not
reach the bar at this budget, and its evaluation curve is not monotonic.
Diagnostic runs (same configuration, outside the registry):

- Seeds 1 and 2, 20k rows, evaluated every 992 rows: both rise from about 19
  to 286-342 by 6k rows, then oscillate (peaks 462 and 342; finals 487 and
  121).
- Seed 0, 40k rows: the first 20k rows follow the check's curve (21, 105,
  390, 126, ..., 157 at 20k), then the policy reaches the 500 cap at 22k, 30k, 32k and 40k rows, but scores 150-400 on
  the evaluations in between. The training-episode return (the reference's
  score, a rolling mean of each env's last 10 episodes) rises monotonically,
  from 20 to 112 at 20k rows and 211 at 40k.

The agent learns CartPole, but this first check failed. The bar (400 at the
last log) is ours, not the paper's: DreamerV3 reports no gymnax CartPole result.

### Reference comparison (2026-10-03 to 10-04)

The first CartPole check failed a bar of our own (400 at the last log), and the
question was whether that is normal DreamerV3 behaviour or an end-to-end bug.
The real reference code (`danijar/dreamerv3` at `29eb964`, the version Ajax
follows) was run on the identical protocol in a throwaway venv (jax 0.4.26):
- a numpy port of gymnax CartPole-v1, checked step by step against gymnax;
- the 1m widths set key by key (637,511 vs 637,381 parameters; the 130 extra
  are the reference's padded two-hot output column);
- float32, 16 envs, train ratio 512, and 10-episode evaluations of the sampling
  policy from fresh resets at fixed seeds.

Both sides make their first update at row 1,040 and 9,481 updates by 20,000
rows. The statistics and decision rules were written down before each round's
results. The harness, protocol, pre-registrations, root-cause investigation and
compact results of all three rounds are in `docs/world_models/reference_comparison/`
(`README.md` there says how to rerun each round and recompute every table).

**Round 1** (3 seeds per side, 20k rows). What matched:
- the training-episode score, within 1% at 20k rows (106.6 vs 107.6); along
  the way the means were up to 22% apart (42.1 vs 33.0 at 8k rows);
- the dynamics, representation and reward losses, within 1.1% from 4k rows.

What did not:
- the pre-registered evaluation statistic, the mean evaluation at 16k-20k rows,
  failed: Ajax 204 vs reference seeds 241-386;
- the reconstruction loss was 16-25% lower in Ajax at 10k, 12k and 16k-20k
  rows (seed ranges disjoint only at 10k);
- two training statistics differed: the actor's entropy was lower in Ajax in
  every window from 4k to 18k rows (window means 6-23% lower, seed ranges
  disjoint in 5 of 10 windows), and the mean |encoder output| was 5-10% lower,
  the gap shrinking over training.

**Root causes**, from an independent investigation with every claim
adversarially verified:
- **Encoder output:** the seeds' initial draws, not code. With the same
  parameters both encoders agree to 2e-6, and 300 initialisations per side give
  the same mean.
- **Entropy:** deviation D22, the two-hot expectation. Under jit, XLA contracts
  the reference's mirror-pair sum into fused multiply-adds. Early in training
  this adds noise of std about 0.085 to every reward and value prediction.
  Ajax's mirror-difference form is exact. Patching the reference formula into
  Ajax reproduces the reference's entropy, advantage spread and losses at
  4k rows. `deviations.md` D22 now says so; it previously called the effect
  negligible.

**Round 2** (3 seeds per side, both directions): the reference with Ajax's
exact expectation, and Ajax with the reference's.
- With the same expectation on both sides, the entropy seed ranges overlap in
  all ten windows in both pairs. In round 1, five windows did not overlap.
- The evaluation statistic still failed, driven by one checkpoint. All six
  reference runs scored at least 399 at 20k rows (1 of 6 at 18k, 0 of 6 at
  16k); one of the six Ajax runs did (round 1 seed 2, 500), the other five
  scored 109-245.

**Round 3** (5 seeds per side, 24k rows, evaluation every 400 rows). The
reference used the exact expectation and a replay sampler seeded per run, as
Ajax does (D2). The stock `make_replay` seeds every run's sampler with 0, so the
reference's runs had drawn identical replay indices and were not independent.

The 20k concordance disappears: 2 of 5 runs reach 400 at 20k on each side. It
came from those correlated reference runs. Pre-registered results:

| Statistic (per seed) | Reference mean [range] | Ajax mean [range] | Rule | Welch p |
|---|---|---|---|---|
| mean eval over [12k, 24k] (primary) | 312.7 [270.3, 346.7] | 265.4 [198.3, 321.1] | fails: Ajax mean 4.9 below the lowest reference seed | 0.12 |
| mean eval at 16k, 18k, 20k | 282.1 [201.5, 358.1] | 305.8 [250.7, 373.8] | passes (within range) | 0.52 |

**Conclusion: no Ajax bug was found.**
- With D22 matched and the replay sampler seeded per run (round 3, 5 seeds per
  side), the seed ranges of the 90 training statistics both sides log overlap
  in at least 52 of the 58 400-row windows that contain updates: the
  replay-value loss in 52, the advantage spread in 53, every other statistic in
  54 or more, the non-overlapping windows lying between 7.6k and 20k rows.
  Three exceptions carry no information: the update counter `opt_grad_steps`
  (its reference window mean is 0.5 lower because the reference returns the
  previous call's metrics) and `ent/action/max` / `rand/action/max`, which sit
  at their maximum (ln 2, 1) on both sides and differ only in the last float32
  digit (0.693147 vs 0.693146). In round 2's pair E (3 seeds, D22
  matched, the stock reference sampler), Ajax's imagined return and value were
  17-31% higher at 10k-18k rows, with disjoint seed ranges in 5 of 10 windows.
- On evaluation, Ajax's late-phase mean is 15% below the reference's. This is
  not significant at 5 seeds (p = 0.12). The strict pre-registered rule (Ajax
  mean at least the lowest reference seed) fails by 4.9 points.
- The remaining structural difference is the reference's asynchronous acting
  (D1: parameters about 16 updates stale). It cannot be removed without
  changing the reference.

### The CartPole check, redefined

`dreamerv3-cartpole` now runs round 3's protocol: 24k rows, evaluated every 400
rows. Its statistic is the mean evaluation return over [12k, 24k] rows (31
logs), and the bar is > 156: half the reference's mean of that statistic (312.7).
A random policy scores about 22.

The check asks whether the agent learns. Whether it matches the reference is
answered by the comparison above. All five of round 3's Ajax seeds pass (310.6,
321.1, 198.3, 232.6, 264.6), and so do all five of the reference's.

Seed 0 run through the script (`--only dreamerv3-cartpole --seeds 0`, on
`aef355f` plus this change): statistic 295.1, PASS, 11,481 updates, 70 min at
load average about 15. Its curve up to 20k rows is the same as the first
check's, value for value (22, 100, 378, 123, ..., 155), because it is the same
program; it then reaches 500 at 22k rows.


### Bench entry

Bench entry (`benchmarks/agent_bench.py`, preset documented there: the 1m model
on 8 windows of 16 + 1 rows, train ratio 8, about 500 updates in 8,000 rows, 4
envs): one run at load average about 25 then gave a median of 80.9 steps/s
(3 trials at 66.5, 82.1 and 80.9 steps/s; compile 41 s). Its baseline row is
now in [the 2026-10-12 baseline](#cpu-baseline-after-the-close-out-batch-1-2026-10-12).

### Per-seed gradients on convolutions (2026-12)

On octax's network (one L40S), running the gradients one seed at a time took PPO
at 50 seeds from 79k to 97k env steps/s and PQN from 96k to 120k. On MinAtar's
small network, running one seed at a time was 29% (PPO) to 56% (PQN) slower, so
the other gradients stay batched. The comment in `update_steps.py` points here.

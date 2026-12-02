# Training speed against other libraries

How fast does Ajax train, against the libraries people use for the same
algorithms? Each cell times one algorithm on one task in one library:
environment steps per second, over every seed, during a stretch of training
once the updates run. `docs/guide/performance.md` shows the figure and the
table; `results/speed.jsonl` holds the records.

| Family | Algorithm | Tasks | Libraries |
|---|---|---|---|
| SAC and TD3 | SAC | Pendulum-v1, HalfCheetah-v5 | Ajax, SB3, SBX, CleanRL, Brax |
| | TD3 | Pendulum-v1, HalfCheetah-v5 | Ajax, SB3, SBX, CleanRL |
| PPO | PPO | CartPole-v1, HalfCheetah-v5, Breakout-MinAtar | Ajax, SB3, SBX, CleanRL, PureJaxRL, Brax (HalfCheetah only: no discrete actions) |
| DQN and PQN | DQN | CartPole-v1, Breakout-MinAtar | Ajax, SB3, SBX, CleanRL, PureJaxRL |
| | PQN | CartPole-v1, Breakout-MinAtar | Ajax, CleanRL, purejaxql |

## The same work in every library

`speed_specs.py` holds one set of settings per algorithm and task, set in each
library under its own names: the number of environments, rollout and batch
sizes, epochs, minibatches, network sizes, how often the networks update. They
are CleanRL's defaults where its scripts and PureJaxRL's agree (PPO on
CartPole, DQN), the defaults SB3 and CleanRL share for SAC, TD3 and PPO on
MuJoCo, and purejaxql's configuration for PQN; on Breakout-MinAtar, MinAtar's DQN
(Young and Tian, 2019), the PPO paper's Atari settings as CleanRL's
`ppo_atari.py` has them, and purejaxql's `pqn_minatar.yaml`. `EXCEPTIONS`
lists what a library cannot change and keeps of its own. Nothing was tuned towards Ajax:
the settings were fixed before any timing. No library evaluates during the
timed stretch.

## Each library its own way

| Library | Runs as | 10 and 50 seeds |
|---|---|---|
| Ajax | `train(seed=...)` | one program, the seeds vmapped; on the CPU also with a JAX device per core (`JAX_NUM_CPU_DEVICES=4`), the seeds split over them |
| PureJaxRL, purejaxql | `jax.jit(jax.vmap(make_train(config)))` | one program, the seeds vmapped |
| SB3, SBX | `Algorithm("MlpPolicy", env).learn(n)`, Gymnasium environments in a DummyVecEnv; on Breakout-MinAtar `"CnnPolicy"`, MinAtar's network its features extractor | on the CPU, all the processes at once or four at a time, torch at one thread each |
| CleanRL | its single-file scripts (`../reference/vendor/cleanrl`), unmodified but on Breakout-MinAtar, where copies take MinAtar's network (`*_minatar.py`): JAX versions for TD3 and DQN, which its docs call faster | on the CPU, all the processes at once or four at a time, torch at one thread each |
| Brax | `brax.training.agents.{sac,ppo}.train` | on the CPU, all the processes at once or four at a time |
| octax | `octax.agents.{PPOOctax,PQNOctax}` built as its `train.py` builds them, `jax.jit(jax.vmap(...train))` | one program, the seeds vmapped; GPU only |

Four at a time is one process per core: the four-process run's speed stands
for ten seeds (2.5 rounds of four) and fifty (12.5 rounds), so a library is
not held back by fifty processes crowding four cores.

Every library is timed at 1, 10 and 50 seeds on four CPU cores and on one
L40S, and shows its faster device at each number of seeds. On the GPU, a
library that runs one process per seed is timed with one: GPU 0 times one
job at a time, so its ten or fifty seeds run one after another there, at its
one-seed speed, which also stands for them on the CPU where one after another
is faster. SB3, SBX and CleanRL run on the GPU from
`envs/*-cuda`, twins of their CPU projects with torch's and JAX's CUDA
builds.

A single seed runs with each library's own threading. JAX's CPU thread pool
takes the run's four cores in every process; torch's threads are set to one
for ten or fifty processes. GPU 0 times one job at a time: each holds
`~/ajax-gpu/gpu0-gate.lock` for its whole run, once the card is quiet.

Every cell runs on four cores that no other process may use meanwhile, with
their SMT siblings and the two other cores of their L3 cache (bob's lanes
42-45, 60-63, 72-75 and 90-93, in caches 42-47, 60-65, 72-77 and 90-95).
Root takes these from every other process
with `systemctl set-property --runtime user.slice AllowedCPUs=<the rest>`
(likewise `system.slice` and `init.scope`), and the runs start in a scope
that has only them: `systemd-run --scope --slice=bench.slice -p
AllowedCPUs=<the lanes> --uid=$USER`. `AllowedCPUs=` (empty) gives them back.
The records from 29 November 2026, 11:25 to 15:12, on those lanes ran this
way, and Ajax's CartPole and PPO HalfCheetah records from 18:15 to 18:55,
timed again on the commit after #551, #552 and #555. SBX's SAC with fifty processes did not: it needs about 100 GB, more than
was free meanwhile, so its records are from before, on shared cores.

On HalfCheetah, SB3, SBX and CleanRL step C MuJoCo through Gymnasium
(CleanRL's scripts need Gymnasium 0.29's vector API, so they step
HalfCheetah-v4, the same model). Ajax, Brax and PureJaxRL step
[gymnasium-mjx](https://github.com/YannBerthelot/gymnasium-mjx)'s
HalfCheetah-v5 on MJX, MuJoCo in JAX: the same task, so the three train on the
same physics code. On the GPU, MJX runs its MuJoCo Warp implementation
(`speed_specs.mjx_impl`): stepped alone, 50 HalfCheetahs ran at 30,344 steps
per second on Warp and 2,078 on pure JAX. On a CPU, C MuJoCo steps one
environment faster than MJX.

## Versions

`envs/<library>/` pins each library in a uv project with its lockfile, at
its latest release. JAX is Ajax's (0.11.2) everywhere but in Brax's project:
Brax's trainers call `jax.device_put_replicated`, which JAX 0.10 removed, so
it pins 0.9.2. torch is 2.15.0 for SB3, SBX and CleanRL. The projects of
`../reference/envs` serve the learning comparisons, on gymnax environments
and an older JAX; changing them would change the fingerprints of their
recorded runs, so the speed comparison has its own.

`envs/octax` pins octax at the commit of riiswa/octax#21 (1f87b1f, not yet
released), with gymnax 0.0.9 as octax's training requirements ask. For the
octax cells, Ajax's environment gets the same commit installed without its
dependencies; each record names the commit.

Two seams adapt third-party code without editing it, as `../reference`
does: gymnax 1.0's step returns `terminated, truncated`, and PureJaxRL and
purejaxql, written for gymnax 0.0, get one `done`; PureJaxRL's `dqn.py` calls
`jax.tree_map`, which JAX 0.6 removed, and gets `jax.tree.map`, the same
function.

On Breakout-MinAtar, every library reads the image with MinAtar's network:
PureJaxRL's network classes are replaced at import (`run_jax.py`), purejaxql
runs its own `pqn_minatar.py`, CleanRL runs copies of its scripts with that
network, each headed with what changed (`*_minatar.py`), and SB3 and SBX take
it as their `CnnPolicy`'s features extractor (`run_sb3.py`). SB3, SBX and
CleanRL step MinAtar's NumPy original (`minatar` 1.0.15, in their projects),
with the three actions and the 1,000-step cut gymnax has (`speed_clock.py`).

## How a stretch is timed

The stretch starts once the updates run, after `warmup` steps per seed (past
`learning_starts`, and past the first compilation), and lasts `segment`
steps per seed. It counts every step and every update between its ends.

- **SB3, SBX, CleanRL**: their environments come from
  `gymnasium.make("speed_clock:speed/<id>")`, which wraps the task in a clock
  (`speed_clock.py`). The clock counts the process's steps; at the start it
  waits for the other processes of the run, so ten processes time the same
  stretch, and at the end it writes the seconds. Ten processes' speed is
  their steps over the time from the first start to the last end.
- **Brax**: two training epochs of `segment` steps; Brax reports each
  epoch's steps per second, evaluation left out. The first compiles; the
  second, after the same wait, is timed.
- **PureJaxRL, purejaxql**: a run is one compiled program, so two are timed,
  of `warmup` and of `warmup + segment` steps, each compiled first; the
  difference of their run times is the stretch's.
- **Ajax**: a first call trains `warmup` steps and compiles; two calls then
  resume from its state, one of a single update's steps and one of `segment`
  steps, each run once untimed and then timed less the seconds JAX spends
  compiling its program. The difference of the two is the stretch's: a
  call's fixed cost (seconds on HalfCheetah) cancels, as the set-up of the
  other libraries is left out. Without the untimed runs, the first resumed
  call's one-off work (3.4 s for PPO on HalfCheetah on four cores, 0.4 s for
  SAC on Pendulum with ten seeds on the L40S) fell in the short call and
  overstated Ajax's speed, by 2 to 12% on those cells. Ajax's
  single-device records were re-timed with the untimed runs on 29 November
  2026.

The segments are sized so that a stretch lasts about a minute (twenty
seconds at least) on four of bob's cores (`SEGMENTS` in `speed_specs.py`). Each
record notes how busy its cores and their SMT siblings were meanwhile, against
the run's own CPU time, so a stretch that shared its cores shows.

On the GPU, each run keeps JAX's default memory handling: it takes 75% of the
card at start-up, as one pool. The records up to 1 December 2026 turned that
off (`XLA_PYTHON_CLIENT_PREALLOCATE=false`). After a fresh compile, whose
autotuning had split the pool, 50 seeds on octax:brix then found no room for
their one 20.5 GB buffer. Ajax's PPO there took 91.8 s with the default and
92.0 s without for the same steps, so those records stand.

## Running it

Every library's project syncs once, then `drive.py` times one cell, from the
repository root on the machine to time:

```bash
for library in sb3 sbx cleanrl; do
    uv sync --locked --project benchmarks/speed/envs/$library
done
for library in brax purejaxrl purejaxql; do  # --extra cuda for the GPU
    uv sync --locked --project benchmarks/speed/envs/$library --extra cuda
done
uv sync --locked --extra gymnasium-mjx --extra cuda
python3 benchmarks/speed/drive.py SAC HalfCheetah-v5 SB3 --seeds 10 --cores 44-47 \
    --warmup 2000 --segment 3000
python3 benchmarks/speed/drive.py --list cpu   # every cell, with its stretch
uv run python benchmarks/speed/speed_figure.py  # the figure and the docs tables
```

`--gpu 0` times a cell on GPU 0 instead of the CPU (`--list gpu` gives the
GPU's cells). `speed_figure.py` takes the latest record of each cell.

# Performance

A run's time splits into two parts: compiling the program, and running it.
For short runs the first often dominates; for long runs, the second. This
page says what Ajax does about each, how to get the most out of a machine,
and how Ajax compares [with other libraries](#against-other-libraries).

| You want to | See |
| --- | --- |
| relaunch a script without compiling it again | [The compile cache](#the-compile-cache) |
| fill a device | [Seeds share one program](#seeds-share-one-program), [seeds in groups](#seeds-in-groups), [over several devices or every CPU core](#seeds-over-several-devices) |
| fit a replay agent in memory | [The replay's memory](#the-replays-memory) |
| speed up a GPU run | [bfloat16](#bfloat16), [updates every few steps](#updates-every-few-steps-on-a-gpu) |
| choose a device | [CPU or GPU](#cpu-or-gpu) |

The numbers belong to the machine they were measured on: use them for orders
of magnitude, not as promises. They are CPU measurements unless a line says
otherwise. [PERFORMANCE_REPORT.md](../../PERFORMANCE_REPORT.md) describes
the measurements.

## The compile cache

`train` compiles the whole run, environment included. With logging, the
training between evaluations and the evaluation are separate programs. That
takes seconds to tens of seconds, and a fresh Python process would pay
it every time. So `import ajax` points JAX's persistent compile cache at
`~/.cache/ajax/jax_compile_cache`: a later process that compiles the same
program loads it from disk instead.

On the report's Plane3DCircle SAC scenario, run on a GPU, a second launch
of the same script took 3.35 s instead of 16.26 s, compile and warm-up fell from 21.5 s
to 4.9 s, and peak GPU memory fell from 302 MB to 15 MB, because the
compiler's scratch memory is never allocated.

What to know about it:

- **It serves relaunches, not new trials.** A rerun of the same script, or
  a repeated or resumed trial, loads its program from the cache. A new trial
  of a hyperparameter sweep is a different program: its hyperparameters are
  compiled in as constants, so it compiles from scratch. `train(sweep=...)`
  avoids this for the fields it covers
  ([Hyperparameter sweeps](training.md#hyperparameter-sweeps)). The budget, the
  agent's settings and the shapes are all part of the program.
- **A run in several calls compiles its programs once.** The first call
  sizes the replay for the run's horizon, so later calls of the same length
  load their programs from the cache. Pass `total_timesteps`, the run's whole
  length, to every call. On MuJoCo Warp, a program that traces a Warp call
  again in the same process compiles again, since Warp numbers each traced
  call anew; a fresh process numbers them as the last one did, and loads
  them.
- **A logged run is cached from JAX 0.11.** The [logging worker](logging.md)
  is fed by a host callback, and JAX 0.10 never stores a program that
  contains one, so on 0.10 a run with a `LoggingConfig` compiles in every
  new process.
- **One subdirectory per machine and version.** Entries are kept per CPU
  model, architecture, and Python, JAX and jaxlib versions, so environments
  with different versions, or machines sharing a home directory, do not
  load each other's programs.
- **Nothing trims it on its own.** Clear the directory yourself if it grows
  too large, or call `ajax.prune_compile_cache(max_bytes)`, which deletes
  the least recently used files until the rest fit and returns the bytes
  deleted (the repository's CI does this once per job). It trims the
  cache's whole directory, every machine's and version's subdirectory
  included; `root=` names another directory.

  ```python
  import ajax

  ajax.prune_compile_cache(max_bytes=5_000_000_000)  # keep at most 5 GB
  ```

- `AJAX_JAX_COMPILE_CACHE_DIR` moves the cache; `AJAX_NO_COMPILE_CACHE=1`
  turns it off.

## Seeds share one program

`train` runs all seeds as one vmapped program, so the fixed cost of
compiling and launching is paid once for all of them; running seeds in
separate calls pays it again for each. Until the device is busy, extra
seeds add little time. SAC on one NVIDIA L40S, from the
[comparison with other libraries](#against-other-libraries):

| Seeds | HalfCheetah-v5 (env steps/s, all seeds together) | Pendulum-v1 (env steps/s, all seeds together) |
| ---: | ---: | ---: |
| 1 | 650 | 5,737 |
| 10 | 5,553 | 33,834 |
| 50 | 15,409 | 33,818 |

On Pendulum the total stops growing by 10 seeds, so 50 take five times as
long as 10.
Each seed of a replay agent keeps its own buffer, so memory grows with the
number of seeds.

The scaling depends on the workload. In the report's scan of real
hyperparameter sweeps (wide networks, critic ensembles), going from 20 to 50
seeds made the time per seed and step worse for several method and
environment pairs, by up to 81%. Measure your own configuration before
settling on a seed count.

## Seeds in groups

On a GPU, a set of seeds can fit a cache that more seeds overflow. A
critic ensemble keeps one set of weights per seed and per critic, so its
updates run as fast as their data arrives: from an NVIDIA L40S's 96 MB L2
cache while it fits, and two to three times slower from the card's memory
once it does not. REDQ's ten critics overflow that cache past about 12
seeds, so its env steps per second fell from 563 at 10 seeds to 360 at 50.
`train(runs_at_once=...)` trains the seeds (or a sweep's runs) in
consecutive groups of that many, one group after another:

```python
from ajax import PPO

agent = PPO("Pendulum-v1", n_envs=2, n_steps=8)
state, out = agent.train(seed=range(6), n_timesteps=64, runs_at_once=3)
```

With 50 seeds on the L40S (CheetahRun on MJX's JAX physics), REDQ ran 1.5
times as fast 10 at a time and 1.7 times as fast 5 at a time as all at
once. Each seed trains as it does with all of them at once, but for
rounding. The printed progress gives a line per group. The best size
depends on the agent and the card, and an agent whose seeds all fit, such
as SAC, only loses: measure before you choose it. A last, smaller group is
another program to compile. It takes no `devices`, and a CPU run in groups
stays on one device.

## The replay's memory

Late in a long run, an off-policy agent's replay is most of what the run
keeps in memory. A run reserves the rows it writes up to its horizon, at most
`buffer_size`, for each seed.

**Each observation is stored once.** A row's next observation is almost
always the next row's, so the replay keeps `obs` alone and reads `next_obs`
off the next row when it samples. The rows where the two differ, mostly
episodes a time limit cut, keep theirs in a small store, sized by
`replay_final_share`, a share of the replay's rows. The batches are the same
as with `next_obs` stored whole.

| `replay_final_share` | What it keeps |
| --- | --- |
| `"auto"` (default) | room for 1 / the environment's time limit, all that cut episodes can need; 0.1, with a warning, where the environment declares no limit. `next_obs` whole where no share is a bound: limits under 10 steps, offline training, FB, TD-JEPA, `PriorData`, `CHEQ` |
| a number in (0, 1] | that share: 1 / the time limit in agent steps, for an environment that declares none; more for one that also cuts episodes by a rule of its own |
| `None` | `next_obs` whole |

A run that needs more room than its share stops with an error naming a share
that is enough. Boolean images, as MinAtar's, also take 1 bit a cell. Code that reads the replay
itself gets whole rows from `ajax.buffers.utils.whole_rows(buffer_state)`.

### The replay in host memory

`replay_on_host=True` keeps the rows in pinned host memory instead of the
GPU's, on every agent of the shared replay; DreamerV3's option of the same
name does it for its latents. Each update draws its batch from the same rows
with the same keys and copies it to the device, so a run trains to the same
numbers, bit for bit, and the device holds the working set only:

```python
from ajax import SAC

agent = SAC("Pendulum-v1", batch_size=32, learning_starts=64, replay_on_host=True)
state, _ = agent.train(seed=0, n_timesteps=96, logging_config=None)
```

For 30 seeds of SAC on Hopper (MuJoCo Warp) at 270,000 steps, on an NVIDIA
L40S shared under MPS, the GPU's memory peaked at 0.45 GB with the option.
Without it, the peak was 2.15 GB in calls that each lengthened the replay,
and 1.46 GB with the replay at its full length from the start, as a run told
its horizon allocates it. Four calls of 10,000 steps took 436 s with the
option and 426 s without, 2% longer.

A run resumed with the option moves its replay to the host, and one resumed
without it moves the replay back. Code reading the replay's rows outside its
add and sample (DAgger's passes over the replay, MEW's recent rewards, the
expert share an expert-guided run logs) refuses a replay in host memory as
it compiles. On a CPU, host and device memory are the same memory, and the
option changes nothing. XLA caps pinned host memory at 64 GB by default: set
`XLA_PJRT_GPU_HOST_MEMORY_LIMIT_GB` higher for more.

### Rounded observations, for exploratory runs

`replay_obs_decimals=2` keeps the replay's float observations rounded to two
decimal places, clamped to ±`replay_obs_clip` (127 by default) first, as
16-bit integers, half their float32 bytes.
Sampling reads them back as float32. This follows Grossman and Plancher,
"Just Round" (ICRA 2023), whose SAC runs used 2 decimals and PPO runs 1. The
agent still acts on the environment's own observations, but its updates read
rounded ones, so a run is not the published algorithm. Use it for
exploratory measurements at scale, and store float32 (the default, `None`)
for confirmatory runs and reproductions:

```python
from ajax import SAC

agent = SAC("Pendulum-v1", batch_size=32, learning_starts=64, replay_obs_decimals=2)
state, _ = agent.train(seed=0, n_timesteps=96, logging_config=None)
```

The run's config records the setting, and so does its checkpoint's replay. A
checkpoint restores only into the rounding it was saved with:
`restore_into(skeleton, path, replay_rounding_change=True)` converts it
explicitly. Values beyond the clamp are counted per observation dimension,
and the train call warns of them by dimension. Check an environment's range
before relying on the default bound. In 1M-row SAC replays (December 2026), the
largest |observation| was 41 on MuJoCo HalfCheetah-v5, and 45 and 65 on the
DeepMind Control cheetah-run and walker-walk tasks. Humanoid-v5 reached 5654:
its contact-force dimensions put 0.5% of all values beyond 127. Two decimals
allow a bound of at most 327 (the 16-bit range), so such tasks store float16
instead:

`replay_obs_float16=True` keeps the observations as float16: the same bytes,
with a step relative to the value (2⁻¹¹ of it, 0.05%) instead of a fixed
0.01. Values below 16 keep a finer step than two decimals, 41 a step of 0.03,
and Humanoid's contact forces near 5000 a step of 4. The clamp is at float16's
largest value, 65504, unless `replay_obs_clip` says otherwise, and is counted
and warned of in the same way. It is the same exploratory option, and the two
modes cannot be combined. A checkpoint restores only into the mode it was
saved in.

## Updates every few steps on a GPU

An agent that updates every few steps (DQN's `train_frequency`, 10 by
default) collects those steps between two updates. On a GPU, Ajax plans
which steps update before the run, so the steps decide nothing on the
device. The steps between two updates still run as an inner loop that the
host launches. `train(unroll_ticks=True)` compiles them one after another
instead, so a whole period runs as one CUDA graph:

```python
from ajax import DQN

agent = DQN("CartPole-v1", learning_starts=32, train_frequency=4, batch_size=16)
state, _ = agent.train(seed=0, n_timesteps=64, logging_config=None, unroll_ticks=True)
```

With 10 seeds on an NVIDIA L40S, DQN on CartPole-v1 trained 322,000 env
steps a second this way, against 263,000 without. But each `train` call
compiled about 16 s longer. It pays on long GPU runs; it changes nothing for
an agent that updates every step, or on a CPU.

## Seeds over several devices

Once one device is busy, `train(devices=...)` splits the seeds (or a
sweep's configurations over the seeds) over several: each device trains a
consecutive slice of them at the same time, and the results come back in
the usual order, on the first device.

```python
import jax
from ajax import PPO

agent = PPO("Pendulum-v1", n_envs=2, n_steps=8)
state, out = agent.train(seed=range(4), n_timesteps=64, devices=jax.devices())
```

Each seed trains as it does on one device, but for rounding, which a long
run can amplify, as a change of the seed count does on one device. Each replay
buffer lives on the device that trains its seed, so the memory is split
too. A slice of another size is another program to compile: a number of
seeds the devices divide compiles once per device at most. One run is
never spread over devices: its environments and its updates stay on one.
A Gymnasium environment and an `evaluation_device` take no `devices`.

### Every CPU core

JAX shows a CPU as one device, on which XLA runs a program's small
operations one after another, on one core: in the measurements below a call
used 1.1 to 3.4 of four cores, with 10 seeds as with 50. Asked before it
starts, JAX shows one device per core, and `train` then splits the seeds over
them without `devices=`:

```bash
JAX_NUM_CPU_DEVICES=4 python train.py
```

or, in Python, before anything imports Ajax (importing it starts JAX):

```python
# doc: skip
import jax

jax.config.update("jax_num_cpu_devices", 4)

from ajax import PPO
```

A run of one seed, a Gymnasium environment, a run with an `evaluation_device`
and one with `runs_at_once` stay on the default device, and `devices=` still
chooses the devices. The run config records how many devices trained
(`devices`).

Without the setting, a CPU run whose seeds could split says how to split
them, once for each line that calls `train`, with the number of cores the
process can use (fewer under `taskset`). A chosen count, `JAX_NUM_CPU_DEVICES=1`
included, leaves the note out.

Environment steps per second over all seeds, on four cores of an AMD EPYC
9454 in one core complex, with the [comparison's](#against-other-libraries)
settings and no evaluation (2026-11-28,
[records](../../benchmarks/cpu_devices.jsonl)):

| Agent | Task | Seeds | One device | Four devices |
|---|---|---:|---:|---:|
| PPO | HalfCheetah-v5 (MJX) | 10 | 1,912 | 4,818 |
| PPO | HalfCheetah-v5 (MJX) | 50 | 598 | 8,641 |
| DQN | CartPole-v1 | 10 | 87,915 | 156,134 |
| DQN | CartPole-v1 | 50 | 86,300 | 160,573 |
| SAC | Pendulum-v1 | 10 | 387 | 485 |
| SAC | Pendulum-v1 | 50 | 330 | 401 |

SAC gains least: on one device its 256-wide layers on batches of 256 already
spread over the cores. Ten seeds split three, three, two and two, so two
devices wait at the end of each step. PPO on HalfCheetah gains most at 50
seeds, where one device is slow per seed: from 20 simulations at once XLA's
CPU backend hands small sums of MJX's constraint solver to YNNPACK, which
runs them 3 to 4 times slower than XLA's own loops
([below](#many-mjx-simulations-at-once-on-a-cpu)), and four devices hold 13
seeds each.

Each device compiles its own program, so a first call compiles longer (PPO on
HalfCheetah, 10 seeds: 78 s against 51 s, its first two rollouts included).
Processes sharing the same cores share their time: give each process its own
cores (`taskset`) and as many devices.

## bfloat16

`train(precision=...)` runs the networks' layers in bfloat16 (mixed
precision): the parameters, gradients and optimiser stay float32, each
layer computes in bfloat16 with its products summed in float32, and every
network returns float32, so the heads of the shared networks,
distributions, log-probabilities, losses, targets and normalisers stay
float32.

```python
from ajax import PPO

agent = PPO("Pendulum-v1", n_envs=2, n_steps=8)
state, out = agent.train(seed=0, n_timesteps=64, precision="auto")
print(agent.config["precision"])  # float32 on a CPU
```

- `"float32"`: as before. `None`, the default, is the agent's original
  code's precision: float32 for every agent. DreamerV3's original computes
  in bfloat16 (deviation D4 in the world-model deviations).
- `"bfloat16"`: bfloat16 even where the hardware has no bfloat16 units,
  with a warning: there XLA emulates it, no faster than float32 (about
  equal on an RTX 2080 Ti, slower on a CPU).
- `"auto"`: bfloat16 where every device of the run has bfloat16 units (an
  NVIDIA GPU of compute capability 8.0 or more, Ampere on, or a TPU), else
  float32: older GPUs and CPUs, so tests and CPU runs never change.

The run config records what the run computed in (`precision`). The
parameters are float32 either way, so a run may resume in another
precision. bfloat16 changes the numbers: it keeps about three significant
digits.

What reaches bfloat16: the shared networks' observation encoders (the
hidden layers before any memory; image encoders and memory cells stay
float32), PQN's and APG's hidden layers, TD-MPC2's world model and policy
prior, and DreamerV3's model, recurrent state and stored latents (half the
replay, without loss). An agent reading images through the shared networks
(PPO, DQN or PQN on MinAtar or octax) has no layer bfloat16 reaches, so it
refuses bfloat16. On an NVIDIA L40S (2026-11-20, float32 and bfloat16
alternating in one process, HalfCheetah on MuJoCo Warp), environment steps
per second were 1.51x for DreamerV3 (4 seeds), 1.18x for TD-MPC2 and 1.03x
for SAC, and 0.93x for PPO, whose 64-wide layers are too small to gain:
the gain follows the size of the networks and batches.

## Parallel environments

`n_envs` copies of the environment step together inside each seed, as one
vectorised operation. Unlike seeds, they change the algorithm: an
off-policy agent makes one update per iteration, so more copies at a fixed
budget mean fewer updates ([Training](training.md)). Pick `n_envs` for the
learning you want, then use seeds to fill the device.

## CPU or GPU

On four CPU cores and on one GPU, on CheetahRun (top) and Breakout-MinAtar
(below):

<!-- agent-timing:start -->
| Agent | Task | Four CPU cores | One NVIDIA L40S | Gain | Compile s, CPU / GPU |
|---|---|---:|---:|---:|---:|
| SAC | CheetahRun | 45 | 1,171 | 26 times | 51 / 26 |
| TD3 | CheetahRun | 65 | 1,369 | 21 times | 51 / 30 |
| ASAC | CheetahRun | 42 | 1,155 | 27 times | 60 / 26 |
| RVI-SAC | CheetahRun | 47 | 1,149 | 24 times | 58 / 32 |
| AVG | CheetahRun | 592 | 1,640 | 2.8 times | 59 / 10 |
| APO | CheetahRun | 7,849 | 13,268 | 1.7 times | 58 / 16 |
| PPO | CheetahRun | 4,539 | 1,762 | 0.39 times | 62 / 14 |
| REDQ | CheetahRun | 0.97 | 63 | 65 times | 56 / 32 |
| TQC | CheetahRun | 3 | 181 | 61 times | 62 / 32 |
| CrossQ | CheetahRun | 1 | 97 | 94 times | 68 / 32 |
| DreamerV3 | CheetahRun | 0.064 | 7.1 | 110 times | 51 / 169 |
| TD-MPC2 | CheetahRun | 0.38 | 38 | 101 times | 120 / 129 |
| DQN | Breakout | 182 | 9,119 | 50 times | 9 / 5 |
| PQN | Breakout | 1,138 | 132,646 | 117 times | 16 / 14 |
| PPO | Breakout | 224 | 53,477 | 238 times | 19 / 14 |
| UDRL | Breakout | 704 | 41,809 | 59 times | 21 / 19 |

Environment steps per second per seed, higher is faster, with 10 seeds trained together: the run makes 10 times as many in all. Each is timed on a segment of training once the agent's updates run, without evaluations; the compile seconds are those of the run's first call. The CPU column ran on four cores of an AMD EPYC 9454 48-Core Processor, the GPU column on one NVIDIA L40S of the same machine, at commits `aade1b5` and `b4b0db7` and `7687a4d` and `39403af` and `93f4872` and `7bc8b3c` ([records](https://github.com/YannBerthelot/Ajax/tree/main/benchmarks/suite/results/timing-0.6)). On CheetahRun and HalfCheetah-v5, the CPU column runs MJX's pure-JAX physics, the GPU column runs MuJoCo Warp. The CPU column splits the seeds over 4 JAX devices, one per core (`JAX_NUM_CPU_DEVICES`).
<!-- agent-timing:end -->

The Breakout rows, here and by seeds below, train with MinAtar's network,
Ajax's default on MinAtar's games, UDRL with 16 environments per seed.
UDRL's rows came before it took its paper's algorithm in 0.8.0 and
have not been timed again.

Each agent has the [benchmark's](../reproduction/benchmark.md) settings,
except that the off-policy agents started their updates by step 256 in these
runs, so that the timed segments train throughout. Each speed is that of the
steps a timed call trains beyond a shorter, warm one, so a call's fixed cost
(about 2.3 s with MuJoCo Warp) is left out. On CheetahRun, the GPU column
steps MuJoCo Warp, the default on an NVIDIA GPU, and the CPU column MJX's
pure-JAX physics, its seeds split over one JAX device per core
([Every CPU core](#every-cpu-core)). DreamerV3's row is still the 0.6.0
timing (pure-JAX physics on both, one CPU device): at 10 seeds its replay
takes over 100 GB of host memory, which this pass could not spare. The
benchmark's [score against time](../reproduction/benchmark.md#at-a-glance)
turns these speeds into hours.

A GPU gains most where updates take the time: many critics, wide networks
and world models (REDQ, TQC, CrossQ, DreamerV3, TD-MPC2) train about 60 to
110 times as fast on the L40S, and the Breakout agents, whose convolutions
are slow on the CPU, 50 to 238 times. It gains little on one simulator step
per seed: AVG and APO gain 1.7 to 2.8 times, and PPO on CheetahRun runs
faster on the four CPU cores: with one environment per seed, the card steps
only 10 simulations at a time.

How the gain changes with the number of seeds trained together, on
HalfCheetah-v5 through gymnasium-mjx, the
[speed comparison's](#against-other-libraries) task (MuJoCo Warp on the GPU,
pure JAX on the CPU, the seeds split over one device per core), and on
Breakout-MinAtar, timed the same way. DreamerV3 has one seed only: at 10 its
replay takes over 100 GB of host memory, which this pass could not spare,
and at 50 about 500 GB.

![How many times as fast one GPU trains each agent as four CPU cores, against the number of seeds trained together](../reproduction/benchmark-figures/gain-by-seeds.svg)

<!-- agent-gain-by-seeds:start -->
| Agent | Task | 1 seed | 10 seeds | 50 seeds |
|---|---|---:|---:|---:|
| SAC | HalfCheetah-v5 | 2.6 | 12 | 39 |
| TD3 | HalfCheetah-v5 | 1.8 | 9.1 | 31 |
| ASAC | HalfCheetah-v5 | 2.3 | 13 | 36 |
| RVI-SAC | HalfCheetah-v5 | 2.3 | 13 | 38 |
| AVG | HalfCheetah-v5 | 2.3 | 1.9 | 8.7 |
| APO | HalfCheetah-v5 | 5.9 | 21 | 72 |
| PPO | HalfCheetah-v5 | 0.66 | 1 | 3.1 |
| REDQ | HalfCheetah-v5 | 28 | 68 | 41 |
| TQC | HalfCheetah-v5 | 20 | 48 | 55 |
| CrossQ | HalfCheetah-v5 | 52 | 86 | 86 |
| DreamerV3 | HalfCheetah-v5 | 140 | – | – |
| TD-MPC2 | HalfCheetah-v5 | 66 | 101 | 102 |
| DQN | Breakout | 9.3 | 50 | 122 |
| PQN | Breakout | 54 | 117 | 212 |
| PPO | Breakout | 62 | 238 | 316 |
| UDRL | Breakout | 20 | 59 | 109 |
<!-- agent-gain-by-seeds:end -->

With one seed, the GPU wins by little where updates are light: 1.8 to 5.9
times on HalfCheetah, and PPO there runs faster on the CPU. Agents with heavy
updates gain 20 to 140 times already, and the Breakout agents 9.3 to 62.

On the CPU, the four devices are full by 10 seeds: from 10 to 50, each agent's
total stays within 15% (PPO's and APO's on HalfCheetah grow about 1.4 times),
so each seed runs about five times slower. The L40S still has room at 10
seeds for most agents: their total grows 2.6 to 4.5 times by 50 seeds, and
their gain with it, SAC's from 12 to 39 times and PPO's on HalfCheetah from 1
to 3.1. PQN, UDRL and PPO on Breakout use more of the card at 10 seeds: their
total grows 1.2 to 1.7 times. TQC, CrossQ and TD-MPC2 fill the card by 10
seeds, so their total stays about the same at 50. REDQ's total
falls, from 591 to 361 steps per second, and its gain from 68 to 41 times:
past about a dozen seeds its critics outgrow the L40S's L2 cache, which
[seeds in groups](#seeds-in-groups) works around.

An earlier sweep (2026-11-06, records in `benchmarks/gpu/`) found SAC's total
levelling off near 8,000 steps per second from 64 seeds, and PPO reaching
42,000 at 256. Three SAC jobs at once on an otherwise idle card gave 1.9 times
the throughput of one. `benchmarks/gpu_check.sh` compares four agents on CartPole and Pendulum with
the same machine's CPU, in `benchmarks/gpu/report.md`.

The logging worker always runs on the CPU, so it never takes GPU memory.
On an NVIDIA GPU, Playground and `"mujoco:"` tasks step MuJoCo Warp by default
where it can run ([Environments](environments.md#mujoco-warp-on-a-gpu)). It
trained about five times faster than MJX's pure-JAX physics (`physics="jax"`)
on an L40S, with 10 seeds of one environment each:

| Agent, task | Pure JAX | Pure JAX, command buffers | Warp |
|---|---:|---:|---:|
| SAC, `mujoco:Hopper-v5` | 28 | 38 | 181 |
| PPO, `mujoco:HalfCheetah-v5` | 84 | 102 | 569 |

These are steps per second per seed, from timing runs without evaluations.
With 100 seeds, SAC on Warp ran 80 steps per second per seed, 8,000 in all.
The command buffers are `XLA_FLAGS="--xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUBLASLT,CUSTOM_CALL,CUDNN,WHILE,CONDITIONAL --xla_gpu_graph_min_graph_size=1 --xla_gpu_command_buffer_unroll_loops=true"`;
without the last flag they gave pure JAX 32 and 85.
Leave command buffers off with Warp: without the last flag they slowed its
PPO run to 173 steps per second per seed, with or without `CUSTOM_CALL`.

A GPU doesn't promise the same result twice by default: two identical PPO runs
on HumanoidWalk differed. `XLA_FLAGS=--xla_gpu_deterministic_ops=true` made
repeated and resumed runs match exactly on CheetahRun and HumanoidWalk. At 10
seeds it cost 11% of speed on TQC and 33% on APO on HumanoidWalk. gymnax tasks
matched without it.

To keep a run on the CPU of a machine with a GPU, set `JAX_PLATFORMS=cpu`
(and `CUDA_VISIBLE_DEVICES=""` to hide the GPU entirely). The repository's
tests and benchmarks run this way, so they never compete with an experiment
on the GPU.

### Many MJX simulations at once on a CPU

XLA's CPU compiler hands a sum to the YNNPACK library whenever the sum reads
4,096 numbers or more. MJX's constraint solver sums an array of simulations
by constraint rows by 3 about a thousand times per environment step, inside
its loops. On HalfCheetah, with 70 rows, these sums reach that size from 20
simulations at once (the seeds times each seed's environments); a model with
more rows reaches it with fewer. YNNPACK runs these small sums 3 to 4 times
slower than XLA's own loops, and the physics slows down with them:

| Simulations at once | 1 | 10 | 20 | 50 | 100 |
|---|---:|---:|---:|---:|---:|
| XLA's default | 1.1-1.3 | 0.50-0.64 | 1.6-1.7 | 1.6-1.7 | 1.6-2.1 |
| With the flag below | 1.2-1.3 | 0.53-0.72 | 0.43-0.45 | 0.38-0.39 | 0.46-0.50 |

Milliseconds per simulation step of `mujoco:HalfCheetah-v5`, its
simulations stepped together on four CPU cores, two runs each.

This flag keeps the sums in XLA's loops. XLA reads its flags when JAX starts,
and importing Ajax starts JAX: set it in the shell, or in `os.environ` before
the script first imports `jax` or `ajax`.

```bash
XLA_FLAGS=--xla_cpu_experimental_ynn_fusion_type=-reduce python train.py
```

| Run | Seeds x environments | Without the flag | With the flag |
|---|---|---:|---:|
| PPO, `mujoco:HalfCheetah-v5` | 50 x 1 | 637 | 2,313 |
| SAC, `mujoco:HalfCheetah-v5` | 50 x 1 | 193-196 | 250-254 |
| PPO, CheetahRun | 50 x 1 | 11,826 | 18,749 |
| APO, CheetahRun | 10 x 10 | 11,945 | 17,921 |
| PPO, `mujoco:HalfCheetah-v5` | 10 x 1 | 1,881-2,144 | 1,741-1,782 |
| SAC, `mujoco:HalfCheetah-v5` | 10 x 1 | 253-261 | 251-253 |

Environment steps per second in all, on the same four cores as one CPU
device; the timings above ran without the flag. Below 20 simulations the
physics gains nothing, and the networks' sums can run faster in YNNPACK: on
Pendulum and CartPole, with 1, 10 or 50 seeds, the agent benchmark's agents
ran from 25% slower to 38% faster with the flag, depending on the agent and
the seeds. Set it for runs that step 20 or more MJX simulations at once and
spend their time in the physics; elsewhere, time your own run with and
without it. Each device's program counts its own simulations:
[split over four CPU devices](#every-cpu-core), 50 seeds are 13 a device,
below 20. Only the rounding of the sums changes. A GPU has no YNNPACK and
ignores the flag.

## Logging

Evaluation runs `num_episode_test` whole episodes every `log_frequency`
steps, on top of training: evaluate as often as your curves need, not more.
Without a `LoggingConfig` the evaluation is not compiled at all, and the
program can be cached.

## Against other libraries

The same algorithms, with the same settings, in Ajax and in
[Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3),
[SBX](https://github.com/araffin/sbx), [CleanRL](https://github.com/vwxyzjn/cleanrl),
[PureJaxRL](https://github.com/luchris429/purejaxrl),
[Brax](https://github.com/google/brax) and
[purejaxql](https://github.com/mttga/purejaxql), each run its own documented
way with 1, 10 and 50 seeds, on four cores of a CPU or on one NVIDIA L40S,
whichever trains that library faster at that number of seeds.

Ajax trains many seeds, or many configurations, in one program, for fast
experiments and hyperparameter searches: its speed grows with the number of
seeds, where a library that runs one seed per process stops at one process
per core. With one seed it can be slower ([One seed and
many](#one-seed-and-many)).

![Environment steps per second of each library against the number of seeds, by algorithm and task, on its faster device](performance-figures/speed-by-family.svg)

How long that takes: the wall clock to train every seed for 1,000,000 steps
at those speeds, each library on its faster device. On HalfCheetah, Warp is
MuJoCo Warp, which runs on the L40S only, and MJX is MJX's pure-JAX physics;
Ajax has a line for each, each on its faster device.

![The wall clock to train every seed for 1,000,000 steps, by library, algorithm and task, against the number of seeds](performance-figures/time-to-train-by-family-light.svg#only-light)
![The wall clock to train every seed for 1,000,000 steps, by library, algorithm and task, against the number of seeds](performance-figures/time-to-train-by-family-dark.svg#only-dark)

And Ajax against each library, with as many seeds:

![How many times as fast Ajax trains as each library, with 1, 10 and 50 seeds, each on its faster device](performance-figures/speed-vs-each-library-wide-light.svg#only-light)
![How many times as fast Ajax trains as each library, with 1, 10 and 50 seeds, each on its faster device](performance-figures/speed-vs-each-library-wide-dark.svg#only-dark)

And how much faster each library trains 10 and 50 seeds together than one
after another, on one task a family:

![Each library's speed with 10 and 50 seeds over its speed with one, on one task a family; 1x is no faster than seeds one after another](performance-figures/speed-gain-readme-light.svg#only-light)
![Each library's speed with 10 and 50 seeds over its speed with one, on one task a family; 1x is no faster than seeds one after another](performance-figures/speed-gain-readme-dark.svg#only-dark)

<!-- speed-by-family:start -->
With 10 seeds, against the fastest other library on each task, each library on its faster device, Ajax trains at:

- **SAC and TD3**: 8.3 times Brax's speed (SAC, Pendulum-v1) to 77.6 times SB3's speed (TD3, Pendulum-v1)
- **PPO**: 0.9 times SB3's speed (PPO, HalfCheetah-v5) to 1.7 times octax's speed (PPO, octax:brix)
- **DQN and PQN**: 1.0 times purejaxql's speed (PQN, CartPole-v1) to 2.0 times octax's speed (PQN, octax:brix)

With 50 seeds, against the fastest other library on each task, each library on its faster device, Ajax trains at:

- **SAC and TD3**: 8.3 times Brax's speed (SAC, Pendulum-v1) to 89.7 times SB3's speed (TD3, Pendulum-v1)
- **PPO**: 1.0 times PureJaxRL's speed (PPO, Breakout-MinAtar) to 1.6 times octax's speed (PPO, octax:brix)
- **DQN and PQN**: 0.9 times purejaxql's speed (PQN, CartPole-v1) to 1.7 times octax's speed (PQN, octax:brix)

| Algorithm | Task | Seeds | Ajax (env steps/s, all seeds together) | Fastest other (env steps/s, all seeds together) | Ajax ÷ fastest other (above 1: Ajax faster) |
|---|---|---:|---|---|---:|
| SAC | Pendulum-v1 | 1 | 5,737 (one L40S, one program) | Brax, 4,064 (one L40S, one process) | 1.41 |
| SAC | Pendulum-v1 | 10 | 33,834 (one L40S, one program) | Brax, 4,064 (one L40S, one after another) | 8.32 |
| SAC | Pendulum-v1 | 50 | 33,818 (one L40S, one program) | Brax, 4,064 (one L40S, one after another) | 8.32 |
| SAC | HalfCheetah-v5 | 1 | 650 (one L40S, one program) | Brax, 413 (one L40S, one process) | 1.57 |
| SAC | HalfCheetah-v5 | 10 | 5,553 (one L40S, one program) | Brax, 413 (one L40S, one after another) | 13.44 |
| SAC | HalfCheetah-v5 | 50 | 15,409 (one L40S, one program) | Brax, 413 (one L40S, one after another) | 37.29 |
| TD3 | Pendulum-v1 | 1 | 6,895 (one L40S, one program) | CleanRL, 547 (one L40S, one process) | 12.61 |
| TD3 | Pendulum-v1 | 10 | 44,274 (one L40S, one program) | SB3, 570 (four CPU cores, four at a time) | 77.63 |
| TD3 | Pendulum-v1 | 50 | 51,157 (one L40S, one program) | SB3, 570 (four CPU cores, four at a time) | 89.70 |
| TD3 | HalfCheetah-v5 | 1 | 663 (one L40S, one program) | CleanRL, 518 (one L40S, one process) | 1.28 |
| TD3 | HalfCheetah-v5 | 10 | 5,679 (one L40S, one program) | CleanRL, 518 (one L40S, one after another) | 10.95 |
| TD3 | HalfCheetah-v5 | 50 | 18,261 (one L40S, one program) | CleanRL, 518 (one L40S, one after another) | 35.22 |
| PPO | CartPole-v1 | 1 | 153,975 (four CPU cores, one program) | PureJaxRL, 166,151 (four CPU cores, one program) | 0.93 |
| PPO | CartPole-v1 | 10 | 983,365 (one L40S, one program) | PureJaxRL, 912,574 (one L40S, one program) | 1.08 |
| PPO | CartPole-v1 | 50 | 4,198,491 (one L40S, one program) | PureJaxRL, 4,152,211 (one L40S, one program) | 1.01 |
| PPO | HalfCheetah-v5 | 1 | 1,208 (four CPU cores, one program) | SB3, 1,756 (four CPU cores, one process) | 0.69 |
| PPO | HalfCheetah-v5 | 10 | 6,589 (one L40S, one program) | SB3, 7,093 (four CPU cores, four at a time) | 0.93 |
| PPO | HalfCheetah-v5 | 50 | 29,491 (one L40S, one program) | PureJaxRL, 29,489 (one L40S, one program) | 1.00 |
| PPO | Breakout-MinAtar | 1 | 116,116 (one L40S, one program) | PureJaxRL, 105,458 (one L40S, one program) | 1.10 |
| PPO | Breakout-MinAtar | 10 | 533,396 (one L40S, one program) | PureJaxRL, 552,843 (one L40S, one program) | 0.96 |
| PPO | Breakout-MinAtar | 50 | 973,813 (one L40S, one program) | PureJaxRL, 988,196 (one L40S, one program) | 0.99 |
| PPO | octax:brix | 1 | 79,487 (one L40S, one program) | octax, 77,164 (one L40S, one program) | 1.03 |
| PPO | octax:brix | 10 | 96,202 (one L40S, one program) | octax, 55,422 (one L40S, one program) | 1.74 |
| PPO | octax:brix | 50 | 76,329 (one L40S, one program) | octax, 48,763 (one L40S, one program) | 1.57 |
| DQN | CartPole-v1 | 1 | 20,328 (one L40S, one program) | PureJaxRL, 18,221 (one L40S, one program) | 1.12 |
| DQN | CartPole-v1 | 10 | 267,494 (one L40S, one program) | PureJaxRL, 207,331 (one L40S, one program) | 1.29 |
| DQN | CartPole-v1 | 50 | 1,209,215 (one L40S, one program) | PureJaxRL, 979,100 (one L40S, one program) | 1.24 |
| DQN | Breakout-MinAtar | 1 | 7,555 (one L40S, one program) | PureJaxRL, 7,176 (one L40S, one program) | 1.05 |
| DQN | Breakout-MinAtar | 10 | 42,980 (one L40S, one program) | PureJaxRL, 35,163 (one L40S, one program) | 1.22 |
| DQN | Breakout-MinAtar | 50 | 75,040 (one L40S, one program) | PureJaxRL, 48,434 (one L40S, one program) | 1.55 |
| PQN | CartPole-v1 | 1 | 282,244 (one L40S, one program) | purejaxql, 257,118 (one L40S, one program) | 1.10 |
| PQN | CartPole-v1 | 10 | 2,191,692 (one L40S, one program) | purejaxql, 2,166,592 (one L40S, one program) | 1.01 |
| PQN | CartPole-v1 | 50 | 6,184,234 (one L40S, one program) | purejaxql, 6,770,231 (one L40S, one program) | 0.91 |
| PQN | Breakout-MinAtar | 1 | 522,668 (one L40S, one program) | purejaxql, 468,370 (one L40S, one program) | 1.12 |
| PQN | Breakout-MinAtar | 10 | 1,312,047 (one L40S, one program) | purejaxql, 1,250,800 (one L40S, one program) | 1.05 |
| PQN | Breakout-MinAtar | 50 | 2,143,074 (one L40S, one program) | purejaxql, 2,050,704 (one L40S, one program) | 1.05 |
| PQN | octax:brix | 1 | 87,347 (one L40S, one program) | octax, 79,627 (one L40S, one program) | 1.10 |
| PQN | octax:brix | 10 | 114,684 (one L40S, one program) | octax, 56,230 (one L40S, one program) | 2.04 |
| PQN | octax:brix | 50 | 86,506 (one L40S, one program) | octax, 49,681 (one L40S, one program) | 1.74 |

Environment steps per second over every seed together, from a stretch of training once the updates run on four cores of an AMD EPYC 9454 48-Core Processor or one NVIDIA L40S ([records](https://github.com/YannBerthelot/Ajax/blob/main/benchmarks/speed/results/speed.jsonl)).
<!-- speed-by-family:end -->

- **Seeds and devices**: Ajax, PureJaxRL and purejaxql train every seed in
  one program. On the CPU, Ajax's ten and fifty seeds are also timed with a
  JAX device per core (`JAX_NUM_CPU_DEVICES=4`, see
  [Every CPU core](#every-cpu-core)), its seeds split over them. SB3, SBX,
  CleanRL and Brax train one seed per process: on the
  four cores, all the processes at once or four at a time, one per core (ten
  seeds in 2.5 rounds of four, fifty in 12.5); on the GPU, one after another,
  at their one-seed speed. Each library shows its fastest way at each number
  of seeds, and the table names it.
- **HalfCheetah**: Ajax, Brax and PureJaxRL step gymnasium-mjx's
  HalfCheetah-v5 on MJX: its MuJoCo Warp implementation on the GPU, about
  fifteen times faster there with 50 environments, and its pure-JAX one on
  the CPU, where Warp does not run. SB3, SBX and CleanRL step C MuJoCo
  through Gymnasium; CleanRL's scripts need Gymnasium 0.29, so they step
  HalfCheetah-v4, the same model.
- **Breakout-MinAtar**: Ajax, PureJaxRL and purejaxql step gymnax's JAX
  Breakout-MinAtar; SB3, SBX and CleanRL step MinAtar's NumPy original
  (`minatar` 1.0.15) through Gymnasium, with gymnax's three actions and its
  cut at 1,000 steps. Every library reads the 10 x 10 x 4 image with
  MinAtar's network (Young and Tian, 2019): a 3x3 convolution of 16
  channels, then a dense layer of 128 units.
- **octax:brix**: Ajax and octax's own agents (`octax.agents`, built on
  rejax) step octax's JAX CHIP-8 emulator running Brix; only these two are
  timed there. Both read the last 4 frames of the 32 x 64 screen with
  octax's network: convolutions of 32, 64 and 64 channels, then a dense
  layer of 256 units. Ajax steps octax 0.1.1, as its `octax` extra installs
  it. octax's own agents run at the commit of riiswa/octax#21, which makes
  their convolutions slide over the screen's rows and columns (its 0.1.1
  release slides them over frames and rows). Only the GPU is timed: on four
  CPU cores a cell would take hours. With 50 seeds both libraries train
  fewer steps per second than with 10: octax's emulator costs more per step
  with 25,600 environments. Its lean version, proposed in riiswa/octax#22,
  kept Ajax's 50 seeds level with 10 in a separate run.
- **CartPole, Breakout-MinAtar and octax:brix**: Brax's PPO has no discrete
  actions, so it skips them.
- **What is timed**: environment steps per second over every seed, during a
  stretch of training once the updates run. Compilation, start-up and
  evaluations are left out. The machine is shared, so every number in the
  table ran on four cores closed to every other process meanwhile, with their
  SMT siblings and the rest of their L3 cache; a GPU run's host threads too.
  The figure's exception is SBX's SAC with fifty processes, timed
  earlier on shared cores: they need about 100 GB of memory, more than was
  free while the cores were closed. Each record notes how busy its cores were.
- **Which Ajax**: most cells were timed again as Ajax's code changed. SAC's
  are from before two changes that make it about 3 to 4% faster on the GPU.
  octax's own cells are from before Ajax's last change, as
  octax's code did not change.
- **Off by default**: `train(unroll_ticks=True)`, which makes DQN on CartPole
  about 1.2 times as fast
  ([above](#updates-every-few-steps-on-a-gpu)). The figure and table keep the
  default.

The settings, the same in every library where it takes them; they are
CleanRL's and PureJaxRL's defaults for PPO on CartPole and DQN, the defaults
SB3 and CleanRL share for SAC, TD3 and PPO on HalfCheetah, and purejaxql's for
PQN. On Breakout-MinAtar, they are MinAtar's DQN (Young and Tian, 2019), the
PPO paper's Atari settings as CleanRL's `ppo_atari.py` has them, and
purejaxql's MinAtar configuration for PQN:

??? note "Settings"

    <!-- speed-settings:start -->
    | Setting | SAC | TD3 | PPO, CartPole-v1 | PPO, HalfCheetah-v5 | PPO, Breakout-MinAtar | PPO, octax:brix | DQN, CartPole-v1 | DQN, Breakout-MinAtar | PQN, CartPole-v1 | PQN, Breakout-MinAtar | PQN, octax:brix |
    |---|---|---|---|---|---|---|---|---|---|---|---|
    | Environments per seed | 1 | 1 | 4 | 1 | 8 | 512 | 1 | 1 | 32 | 128 | 512 |
    | Rollout steps per environment |  |  | 128 | 2,048 | 128 | 32 |  |  | 64 | 32 | 32 |
    | Epochs per rollout |  |  | 4 | 10 | 4 | 4 |  |  | 4 | 2 | 4 |
    | Minibatches per epoch |  |  | 4 | 32 | 4 | 32 |  |  | 16 | 32 | 32 |
    | Batch size | 256 | 256 |  |  |  |  | 128 | 32 |  |  |  |
    | Replay buffer | 1,000,000 | 1,000,000 |  |  |  |  | 10,000 | 100,000 |  |  |  |
    | Updates per environment step | 1 | 1 |  |  |  |  |  |  |  |  |  |
    | Environment steps per update |  |  |  |  |  |  | 10 | 1 |  |  |  |
    | Environment steps per target copy |  |  |  |  |  |  | 500 | 1,000 |  |  |  |
    | Updates start after | 1,000 | 1,000 |  |  |  |  | 1,000 | 5,000 |  |  |  |
    | Convolution before the hidden layers |  |  |  |  | 16 channels, 3x3 | 32, 64, 64 channels; 8x4, 4x4, 3x3 |  | 16 channels, 3x3 |  | 16 channels, 3x3 | 32, 64, 64 channels; 8x4, 4x4, 3x3 |
    | Hidden layers | 256-256 | 256-256 | 64-64 | 64-64 | 128 | 256 | 120-84 | 128 | 256-256 | 128 | 256 |
    | Activation | relu | relu | tanh | tanh | relu | relu | relu | relu | relu | relu | relu |
    | Layer norm |  |  |  |  |  |  |  |  | yes | yes | yes |
    | Learning rate | 0.0003 | 0.0003 | 0.00025 | 0.0003 | 0.00025 | 0.0005 | 0.00025 | 0.00025 | 0.0001 | 0.0005 | 0.0005 |
    | Discount | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 |
    | Target smoothing | 0.005 | 0.005 |  |  |  |  |  |  |  |  |  |
    | Policy delay |  | 2 |  |  |  |  |  |  |  |  |  |
    | Target noise (clip) |  | 0.2 (0.5) |  |  |  |  |  |  |  |  |  |
    | Exploration noise |  | 0.1 |  |  |  |  |  |  |  |  |  |
    | Epsilon (final, decay share) |  |  |  |  |  |  | 1 to 0.05 (50%) | 1 to 0.1 (2%) | 1 to 0.2 (20%) | 1 to 0.05 (10%) | 1 to 0.05 (10%) |
    | GAE lambda |  |  | 0.95 | 0.95 | 0.95 | 0.95 |  |  |  |  |  |
    | Q(lambda) |  |  |  |  |  |  |  |  | 0.95 | 0.65 | 0.9 |
    | Clip range |  |  | 0.2 | 0.2 | 0.1 | 0.2 |  |  |  |  |  |
    | Entropy coefficient |  |  | 0.01 | 0 | 0.01 | 0.01 |  |  |  |  |  |
    | Gradient norm clip |  |  | 0.5 | 0.5 | 0.5 |  |  |  | 10 | 10 |  |
    | Observation and reward normalisation |  |  | no | yes | no | no |  |  |  |  |  |

    - CleanRL's PQN: 120-84 layers with layer norm (fixed in pqn.py); on Breakout-MinAtar, MinAtar's network with layer norm (pqn_minatar.py).
    - PureJaxRL's PPO: 256-256 layers on HalfCheetah (fixed in ppo_continuous_action.py); on Breakout-MinAtar, MinAtar's network in place of its MLP, the image its scripts flatten restored in the network.
    - PureJaxRL's DQN: on Breakout-MinAtar, MinAtar's network in place of its MLP, the image its script flattens restored in the network.
    - CleanRL's DQN: on Breakout-MinAtar, dqn_jax.py with MinAtar's network in place of its MLP (dqn_jax_minatar.py).
    - CleanRL's PPO: on Breakout-MinAtar, ppo.py with MinAtar's network, one shared by the actor and the critic as in ppo_atari.py (ppo_minatar.py).
    - Brax's PPO: minibatches of whole 64-step unrolls, GAE within each, observations normalised but not rewards (Brax has no reward normaliser).
    <!-- speed-settings:end -->

[benchmarks/speed](https://github.com/YannBerthelot/Ajax/tree/main/benchmarks/speed)
has the method, each library's versions, the scripts and the records.

### How long a run takes

The time figure takes each speed out to 1,000,000 steps per seed. Full runs
of Ajax's SAC, timed from launch to end with start-up included, land within
5% of it (within 2% from 10 seeds), and the speed holds as the replay buffers
fill:

<!-- speed-full-runs:start -->
| Seeds | Projected from the timed stretch (min) | Full run, launch to end (min) | Its last 99% ÷ 11 times its first 9% (time over time) |
|---:|---:|---:|---:|
| 1 | 25.6 | 26.7 | 0.99 |
| 10 | 30.0 | 30.5 | 0.97 |
| 50 | 54.1 | 53.8 | 0.98 |

SAC on HalfCheetah-v5, 1,000,000 steps per seed, MuJoCo Warp on one NVIDIA L40S, no evaluation.
<!-- speed-full-runs:end -->

The time figure leaves each library's start-up out. Ajax's, from launch to
the end of a first call that runs through the first update (imports,
building the environment, compiling), on each cell's shown device: cold,
with empty compile caches as on a first run, and warm, with the caches Ajax
and MuJoCo Warp keep by default filled by an earlier run:

<!-- speed-startup:start -->
| Algorithm | Task | Seeds | Device | Cold (s) | Warm (s) |
|---|---|---:|---|---:|---:|
| SAC | Pendulum-v1 | 1 | one NVIDIA L40S | 22 | 5 |
| SAC | Pendulum-v1 | 10 | one NVIDIA L40S | 23 | 6 |
| SAC | Pendulum-v1 | 50 | one NVIDIA L40S | 24 | 5 |
| SAC | HalfCheetah-v5 | 1 | one NVIDIA L40S | 61 | 14 |
| SAC | HalfCheetah-v5 | 10 | one NVIDIA L40S | 54 | 14 |
| SAC | HalfCheetah-v5 | 50 | one NVIDIA L40S | 52 | 14 |
| TD3 | Pendulum-v1 | 1 | one NVIDIA L40S | 22 | 5 |
| TD3 | Pendulum-v1 | 10 | one NVIDIA L40S | 23 | 5 |
| TD3 | Pendulum-v1 | 50 | one NVIDIA L40S | 23 | 5 |
| TD3 | HalfCheetah-v5 | 1 | one NVIDIA L40S | 48 | 14 |
| TD3 | HalfCheetah-v5 | 10 | one NVIDIA L40S | 51 | 14 |
| TD3 | HalfCheetah-v5 | 50 | one NVIDIA L40S | 51 | 15 |
| PPO | CartPole-v1 | 1 | four CPU cores | 6 | 3 |
| PPO | CartPole-v1 | 10 | one NVIDIA L40S | 16 | 5 |
| PPO | CartPole-v1 | 50 | one NVIDIA L40S | 16 | 5 |
| PPO | HalfCheetah-v5 | 1 | four CPU cores | 31 | 21 |
| PPO | HalfCheetah-v5 | 10 | one NVIDIA L40S | 37 | 14 |
| PPO | HalfCheetah-v5 | 50 | one NVIDIA L40S | 39 | 14 |
| DQN | CartPole-v1 | 1 | one NVIDIA L40S | 17 | 6 |
| DQN | CartPole-v1 | 10 | one NVIDIA L40S | 17 | 6 |
| DQN | CartPole-v1 | 50 | one NVIDIA L40S | 18 | 5 |
| PQN | CartPole-v1 | 1 | one NVIDIA L40S | 14 | 4 |
| PQN | CartPole-v1 | 10 | one NVIDIA L40S | 16 | 4 |
| PQN | CartPole-v1 | 50 | one NVIDIA L40S | 15 | 4 |
<!-- speed-startup:end -->

### One seed and many

PPO on HalfCheetah shows both sides. With one seed, SB3 trains faster: 1,756
environment steps per second on four CPU cores, against Ajax's 1,208 there
(715 on the L40S; on the CPU, runs on the same locked cores ranged from about
700 to 1,200). The difference is the physics. For one HalfCheetah on four
cores, a step of MJX's physics takes about 0.6 ms, a step of C MuJoCo's about
0.03 ms. MJX alone takes about 1.2 s of each 2,048-step iteration of Ajax;
SB3's whole iteration takes 1.16 s, 0.75 s collecting and 0.41 s updating.

With more seeds, SB3's speed stays where four processes, one per core, put it
(sixteen processes at once ran slower, 6,161 environment steps per second),
while Ajax's seeds share one program on the L40S. From about a dozen seeds,
Ajax trains faster. Timed on 29 November 2026 for this note, on the same
locked cores and GPU (seeds 11 to 20 are not in the records):

| Seeds | Ajax, one L40S (env steps/s, all seeds together) | SB3, four CPU cores, four at a time (env steps/s, all seeds together) | Ajax ÷ SB3 (above 1: Ajax faster) |
| ---: | ---: | ---: | ---: |
| 10 | 6,589 | 7,093 | 0.93 |
| 11 | 7,207 | 7,093 | 1.02 |
| 12 | 7,819 | 7,093 | 1.10 |
| 16 | 10,204 | 7,093 | 1.44 |
| 20 | 12,714 | 7,093 | 1.79 |
| 50 | 29,491 | 7,093 | 4.16 |

## Agent speeds

`benchmarks/agent_bench.py` times each agent but REINFORCE, RVI-SAC, TD-JEPA,
FB and TDMPC2MultiTask on a fixed task (CartPole for
DQN, PQN, PPO and DreamerV3, a Pendulum tracking task for APG, Pendulum for
the others, DAgger imitating a PD controller), 4 environment copies, 8,000
steps, one seed, 5 trials, the compile cache off, on a Mac's CPU. Every
agent updates within the run: the replay agents start at step 1,000 instead
of their defaults (10,000 for SAC, TD3, REDQ and ASAC). Medians of the five
trials, from the baseline recorded on 2026-10-28 (PQN's on 2026-11-03, once
it stopped training a rollout past its budget):

| Agent | Steps per second, execution | Steps per second, whole run | Compile and warm-up (s) |
| --- | --- | --- | --- |
| DAgger | 42,406 | 9,508 | 0.8 |
| PQN | 37,683 | 8,973 | 0.9 |
| APO | 31,243 | 7,203 | 1.2 |
| APG | 28,105 | 6,385 | 1.3 |
| PPO | 25,391 | 6,698 | 1.3 |
| UDRL | 21,876 | 6,419 | 1.1 |
| DQN | 21,542 | 8,256 | 0.8 |
| AVG | 11,560 | 5,366 | 1.1 |
| TD3 | 4,063 | 2,911 | 1.2 |
| IQL | 3,145 | 2,319 | 1.1 |
| SAC | 3,094 | 2,302 | 4.6 |
| ASAC | 2,135 | 1,709 | 1.2 |
| DreamerV3 | 508 | 407 | 7.6 |
| TDMPC2 | 412 | 360 | 4.5 |
| TQC | 392 | 374 | 1.3 |
| CrossQ | 91 | 90 | 1.7 |
| REDQ | 63 | 63 | 1.2 |

"Execution" leaves out the time JAX spends tracing, lowering and compiling
the program; "whole run" includes it, because every trial builds a fresh
agent, whose program is traced again. REDQ is slow by design: from step
1,000 it makes 20 updates of 10 critics per environment step. CrossQ's
critics are 2,048 units wide, and TQC updates 5 critics of three 512-unit
layers. ASAC's and IQL's trials spread the most. DreamerV3 and TD-MPC2 run at reduced presets (DreamerV3's
smallest size, `"1m"`; a TD-MPC2 narrowed to 64-unit layers and a smaller
planner); at its paper's defaults TD-MPC2 would take minutes per bench run
on a CPU, since it updates its model and plans at every environment step.
Speeds on your machine will differ; the ratios between agents are the
useful part. [Developer performance](../developer/performance.md) explains
how to run the benchmark and the 10% no-regression rule every change
follows.

## Other measured costs

- **The action map.** Mapping every continuous action onto the
  environment's bounds ([Actions](environments.md#actions)) cost nothing
  measurable: SAC +0.1%, TD3 +2.8% and PPO +1.0% steps per second, within
  noise.
- **Playground fresh resets.** Drawing a new initial state per episode
  (the default) costs a reset per episode. On CheetahRun, whose reset runs a
  200-step stabilisation, SAC's iterations took about 2% longer, and compile
  plus first run grew from 36 s to 59 s per cold process.
- **Brax resets.** Ajax's Brax wrapper computes a reset only on steps where
  some copy's episode ended. `differentiable_reset=True` computes one every
  step, which cost about 7-13% of a step's time in the report's
  measurement.
- **Memory blocks** in the replay agents: see [Memory](memory.md).

# Ajax against reference implementations

Does an Ajax agent learn like a well-known implementation of the same
algorithm? Each comparison (`refcmp_specs.py`) trains one Ajax agent and one
reference on the same JAX environment and budget, then compares their
per-seed evaluation curves. `envs/<library>/` pins each reference's
libraries in a uv project with its lockfile. It runs on demand, not in CI.

| Ajax | Reference | Task | Budget |
|---|---|---|---|
| PPO | Stable-Baselines3 | CartPole-v1 | 200,704 steps |
| PPO | SBX (Stable-Baselines3 in JAX) | CartPole-v1 | 200,704 steps |
| PPO | Brax's PPO trainer | inverted_pendulum (Brax) | 819,200 steps |
| DQN | Stable-Baselines3 | CartPole-v1 | 100,000 steps |
| SAC | Stable-Baselines3 | Pendulum-v1 | 20,000 steps |
| SAC | SBX | Pendulum-v1 | 20,000 steps |
| TD3 | Stable-Baselines3 | Pendulum-v1 | 20,000 steps |
| PQN | purejaxql, the PQN authors' code (`vendor/`) | CartPole-v1 | 491,520 steps |
| PQN | purejaxql | Asterix-MinAtar | 1,228,800 steps |
| APG | Brax's APG trainer, on gymnax Pendulum | Pendulum-v1 | 2,048,000 steps |
| REINFORCE | Spinning Up's VPG (`vendor/`) | CartPole-v1 | 200,000 steps |
| REINFORCE | Spinning Up's VPG | Pendulum-v1 | 200,000 steps |
| PPO | Stable-Baselines3 with RL Zoo's settings, on Gymnasium | Hopper-v5, HalfCheetah-v5 | 1,024,000 steps |
| SAC | Stable-Baselines3 with RL Zoo's settings, on Gymnasium | Hopper-v5, HalfCheetah-v5 | 1,000,000 steps |

## Two arms

- **matched**: Ajax set to the reference's conventions. A gap here points at
  Ajax's maths, environment or evaluation, or at one of the differences no
  Ajax option can match, which each spec lists under `unmatched`.
- **defaults**: Ajax as shipped. A gap here is a difference of convention,
  to review and document, not a bug by itself.

`solved` (475 on CartPole, -200 on Pendulum) was fixed before any run.
`refcmp_report.py` counts the seeds solved at the final evaluation and how
steadily each seed stays solved over the last third of the run, and tests
both against the reference (its docstring has the statistics). Its last
column runs [AdaStop](../../docs/guide/comparing-agents.md) on the final
returns, the recorded seeds fed four per interim.

## Running it

`refcmp_protocol.py` runs a comparison as the [reproduction
protocol](../../docs/reproduction/protocol.md) sets it: AdaStop, fed one interim
at a time, decides how many seeds each side trains. From the repository
root:

```bash
uv run python benchmarks/reference/refcmp_protocol.py run PQN          # the matched arm
uv run python benchmarks/reference/refcmp_protocol.py run PQN defaults
uv run python benchmarks/reference/refcmp_protocol.py report PQN
```

Each reference runs in its own uv project, `envs/<library>/`, whose
environment is built on first use from its lockfile, once per lock under
`~/.cache/ajax/reference-envs` (`AJAX_REFERENCE_ENVS` moves it); Ajax runs in
the repository's. Ajax and
purejaxql train a batch of seeds in one program, SB3 and Brax one process
per seed, all on the CPU. Every batch appends a record to
`results/protocol/<comparison>.jsonl`: the per-seed evaluation curves, the
speed (wall, CPU and compile seconds, steps per second, the machine) and a
manifest (Ajax's commit and whether the tree was clean, the lockfile's
hash, the libraries' versions, the platform, the resolved settings). A run
reuses every recorded seed whose fingerprint (the hash of its settings and
of the code it ran) still matches, so a reference is trained once and an
Ajax arm again only after a change to Ajax.

## MuJoCo: SB3 on Gymnasium, Ajax on gymnasium-mjx

The four MuJoCo comparisons (`PPO-Hopper`, `PPO-HalfCheetah`, `SAC-Hopper`,
`SAC-HalfCheetah`) do not share one environment: SB3 trains as RL Baselines3
Zoo trains it, on Gymnasium's own env (C MuJoCo, CPU), with the Zoo's
hyperparameters (commit and lines in each spec's `source`), and Ajax trains on
gymnasium-mjx's port of that env (`mujoco:<id>`, MuJoCo Warp on a GPU).
`refcmp_sb3_gymnasium.py` is the SB3 runner, `envs/sb3-gymnasium/` its pinned
libraries. They run a fixed 50 seeds a side, each side in one batch, and the
two one-sided tests at 5% judge the final returns against a margin of 5% of
SB3's mean:

```bash
uv run python benchmarks/reference/refcmp_protocol.py fixed PPO-Hopper 50 reference --processes 50
CUDA_VISIBLE_DEVICES=0 uv run --extra cuda python benchmarks/reference/refcmp_protocol.py fixed PPO-Hopper 50 matched --gpu
uv run python benchmarks/reference/refcmp_publish.py mujoco
```

The last command writes [`docs/reproduction/mujoco.md`](../../docs/reproduction/mujoco.md):
the tests, both sides' wall and CPU time, and the curves.

### Results, 2026-11-30

Final returns, 50 seeds a side (margin set before the runs):

| Comparison | SB3 | Ajax | Difference [90% interval] | Margin | Verdict |
|---|---|---|---|---|---|
| PPO-Hopper | 917 | 900 | -17 [-106, +72] | ±46 | inconclusive |
| PPO-HalfCheetah | 5582 | 5478 | -104 [-368, +160] | ±279 | inconclusive |
| SAC-Hopper | 2788 | 3111 | +324 [+79, +568] | ±139 | inconclusive, Ajax higher |
| SAC-HalfCheetah | 10676 | 10885 | +208 [-79, +496] | ±534 | similar |

The mean curves overlap for both PPO tasks and SAC-HalfCheetah; on SAC-Hopper
Ajax learns faster and ends about 12% higher. The two PPO tests are
inconclusive because the seed spread is wide, not because the means differ.

PPO-Hopper stays near 900-1000 on both sides, below the Zoo's published 2410
(one seed, Hopper-v3). Running the Zoo's own `train.py` at the pinned commit
(`--algo ppo --env Hopper-v4`, seeds 0-2, SB3 2.9.2) gave 1014, 1002 and 993,
so the harness reproduces what the Zoo's settings do today.

Time. The batch times in `docs/reproduction/mujoco.md` ran on shared hosts:
SB3 25 seeds at a time on bob (AMD EPYC 9454, load 140-200 on 168-192
threads) and, for SAC-HalfCheetah, on flanders (Xeon Gold 6134, 25 processes
on 16 physical cores); Ajax ran all 50 seeds in one program on one L40S. Clean
SB3 seed times were measured separately on an otherwise idle flanders, 3 seeds
per comparison, one process per physical core (12 of 16, load about 12 then 6):

| Comparison | SB3, one seed on one core | SB3, 50 seeds on 16 cores (4 rounds) | Ajax, 50 seeds on one L40S | Ratio |
|---|---|---|---|---|
| PPO-Hopper | 32 min | 128 min | 73 min | 1.8x |
| PPO-HalfCheetah | 36 min | 146 min | 37 min | 3.9x |
| SAC-Hopper | 232 min | 928 min | 91 min | 10x |
| SAC-HalfCheetah | 219 min | 876 min | 55 min | 16x |

The 16-core column is the clean one-seed time times four rounds; the ratio is
that column over Ajax's. Ajax's time was measured only at 50 seeds, so the
seed count where it starts to beat SB3 is not measured here.

The records in `results/*.jsonl` and `refcmp_report.py` are an earlier
recording, made before the protocol, while SB3 still trained on
Gymnasium's own environments; the sections below describe them.

## Earlier recording: cost (Apple M4 Pro, CPU)

Measured on 2026-10-17, 16 seeds. The SB3 references ran as 8
single-thread processes; JAX runs use every core.

| Comparison | Reference, recorded once | Ajax, both arms |
|---|---|---|
| PPO | 39 s (5 CPU-min) | 89 s (3.5 CPU-min) |
| DQN | 114 s (15 CPU-min) | 460 s (10 CPU-min) |
| SAC | 171 s (21 CPU-min) | 814 s (81 CPU-min) |
| TD3 | 182 s (21 CPU-min) | 762 s (85 CPU-min) |
| PQN | 139 s (6 CPU-min) | 162 s (7 CPU-min) |
| APG | 69 s (2 CPU-min) | 170 s (4 CPU-min) |

Re-checking one agent's matched arm takes from 30 s (APG) to 9-10 min
(SAC, TD3). On a CPU, SAC and TD3 with one environment cost Ajax about four
times SB3's CPU time here: their training time grows almost linearly with
the number of seeds, where the on-policy agents' barely grows. Eight seeds halve the Ajax side; the report asks for
16 only when 8 leave the verdict unclear.

## Earlier recording: results

Recorded on 2026-10-17: Ajax at e96ba15, SB3 2.9.0 with torch 2.13.0,
purejaxql at 47af6d7, Brax 0.14.2.

| Agent | Arm | Seeds | Solved | Held | Final | p(solved) | p(held) | Verdict | AdaStop |
|---|---|---|---|---|---|---|---|---|---|
| PPO | sb3 | 16 | 16/16 | 0.95 | 500.0 | | | | |
| PPO | Ajax matched | 16 | 14/16 | 0.91 | 468.2 | 0.48 | 0.47 | match | equal, 16 seeds |
| PPO | Ajax defaults | 16 | 10/16 | 0.66 | 438.1 | 0.018 | 0.0012 | gap | Ajax smaller, 16 seeds |
| DQN | sb3 | 16 | 4/16 | 0.30 | 244.2 | | | | |
| DQN | Ajax matched | 16 | 3/16 | 0.15 | 182.6 | 1 | 0.074 | match | equal, 16 seeds |
| DQN | Ajax defaults | 16 | 14/16 | 0.76 | 473.5 | 0.00097 | 0.0002 | Ajax better | Ajax larger, 12 seeds |
| SAC | sb3 | 16 | 16/16 | 0.97 | -141.0 | | | | |
| SAC | Ajax matched | 16 | 16/16 | 0.98 | -145.7 | 1 | 0.99 | match | equal, 16 seeds |
| SAC | Ajax defaults | 16 | 15/16 | 0.95 | -153.8 | 1 | 0.74 | match | equal, 16 seeds |
| TD3 | sb3 | 16 | 16/16 | 0.95 | -144.0 | | | | |
| TD3 | Ajax matched | 16 | 16/16 | 0.99 | -143.4 | 1 | 0.17 | match | equal, 16 seeds |
| TD3 | Ajax defaults | 16 | 15/16 | 0.89 | -172.5 | 1 | 0.21 | match | equal, 16 seeds |
| PQN | purejaxql | 16 | 16/16 | 0.95 | 500.0 | | | | |
| PQN | Ajax matched | 16 | 16/16 | 0.94 | 500.0 | 1 | 1 | match | equal, 16 seeds |
| PQN | Ajax defaults | 16 | 14/16 | 0.89 | 484.1 | 0.48 | 0.49 | match | equal, 16 seeds |
| APG | brax | 16 | 1/16 | 0.06 | -543.8 | | | | |
| APG | Ajax matched | 16 | 2/16 | 0.12 | -466.1 | 1 | - | match | equal, 16 seeds |
| APG | Ajax defaults | 16 | 4/16 | 0.25 | -367.8 | 0.33 | - | match | equal, 16 seeds |

- Every matched arm matches its reference. For PPO, that takes the flat
  minibatch geometry of #146 and a value weight of 1.0 (Ajax's value loss
  carries a 0.5 that SB3's does not).
- PPO's defaults differ from SB3's in ways that matter on CartPole: 10/16
  solved against 16/16. The matched arm shows they are conventions, not a
  bug; #147 (the logits head's initial gain) is one of them.
- DQN and APG have little power: their references are unstable themselves
  under these settings (SB3's DQN holds 475 on 4/16 seeds at the end,
  after reaching it on 15/16; Brax's APG solves 1/16). Ajax's own DQN
  defaults hold CartPole better than SB3 with the matched settings.
- AdaStop on the final returns reaches the same verdict on every arm. It
  decides DQN's defaults after 12 seeds; the other arms take all 16, under
  the 30 the paper advises. Recording 32 seeds per arm would meet that.

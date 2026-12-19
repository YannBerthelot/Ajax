# SB3 on Gymnasium MuJoCo against Ajax on gymnasium-mjx

Written by `benchmarks/reference/refcmp_publish.py mujoco` from the records of
`refcmp_protocol.py fixed NAME 50`. Stable-Baselines3 trains with RL Zoo's
hyperparameters on Gymnasium's own environments (C MuJoCo, one CPU thread per seed);
Ajax's matched arm trains on gymnasium-mjx's ports (MuJoCo Warp), every seed in one
program on one GPU. The [specifications](specs.md) list both sides' settings.

A seed's score is the mean return of 10 deterministic episodes at the end. The
difference is Ajax's mean minus SB3's, with its 90% Welch interval: the two
one-sided tests at 5% call the two similar when that interval lies inside the
margin, 5% of SB3's mean, registered before the runs.

| Comparison | Seeds | SB3 | Ajax | Difference [90% interval] | Margin | Verdict |
|---|---|---|---|---|---|---|
| PPO-Hopper | 50, 50 | 917 | 900 | -17 [-106, +72] | ±46 | inconclusive (p = 0.29) |
| PPO-HalfCheetah | 50, 50 | 5582 | 5478 | -104 [-368, +160] | ±279 | inconclusive (p = 0.14) |
| SAC-Hopper | 50, 50 | 2788 | 3111 | +324 [+79, +568] | ±139 | inconclusive (p = 0.89) |
| SAC-HalfCheetah | 50, 50 | 10676 | 10885 | +208 [-79, +496] | ±534 | similar (p = 0.032) |

## Time

Each side's batch, evaluations included. CPU hours are the processes' user and
system time; the GPU side's include its host thread.

| Comparison | Side | Seeds | Wall (min) | CPU (h) | At once | Machine |
|---|---|---|---|---|---|---|
| PPO-Hopper | SB3 | 50 | 45 | 18.0 | 25 | AMD EPYC 9454 48-Core Processor |
| PPO-Hopper | Ajax | 50 | 73 | 1.2 | 1 | AMD EPYC 9454 48-Core Processor, NVIDIA L40S |
| PPO-HalfCheetah | SB3 | 50 | 70 | 27.3 | 25 | AMD EPYC 9454 48-Core Processor |
| PPO-HalfCheetah | Ajax | 50 | 37 | 0.6 | 1 | AMD EPYC 9454 48-Core Processor, NVIDIA L40S |
| SAC-Hopper | SB3 | 50 | 726 | 294.3 | 25 | AMD EPYC 9454 48-Core Processor |
| SAC-Hopper | Ajax | 50 | 91 | 1.5 | 1 | AMD EPYC 9454 48-Core Processor, NVIDIA L40S |
| SAC-HalfCheetah | SB3 | 50 | 925 | 362.6 | 25 | Intel(R) Xeon(R) Gold 6134 CPU @ 3.20GHz |
| SAC-HalfCheetah | Ajax | 50 | 55 | 0.9 | 1 | AMD EPYC 9454 48-Core Processor, NVIDIA L40S |

![SB3 against Ajax on MuJoCo](mujoco.svg)

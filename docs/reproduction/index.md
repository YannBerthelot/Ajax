# Reproduction

Does each Ajax agent learn like the implementation it reproduces? Each
comparison trains Ajax and a reference implementation (Stable-Baselines3,
Brax, or the authors' code) on the same JAX environment and budget, and
AdaStop decides how many seeds the answer takes.

- [Protocol](protocol.md): how comparisons are set up, run and judged,
  and what each run records.
- [Specifications](specs.md): every comparison's settings, written before
  its runs.
- [Results](results.md): the verdicts, speeds and learning curves.
- [SB3 on MuJoCo](mujoco.md): Ajax's PPO and SAC beside
  Stable-Baselines3's on Hopper and HalfCheetah.
- [Expert guidance](expert-guidance.md): four ways of using an expert
  against SAC alone on Pendulum, registered before they ran.
- [Agent benchmark](benchmark.md): every agent at its defaults on
  DeepMind Control and MinAtar tasks, without a reference to match.

The harness is [`benchmarks/reference`](../../benchmarks/reference/README.md),
run on demand, not in CI. The [conformance checks](../developer/testing.md#conformance-checks),
which do run in CI, compare one update rather than whole runs.

The runs are published as a Hugging Face dataset, which
`ajax.reproduction.load` reads (the `reproduction` extra).

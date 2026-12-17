# Hyperparameter search

`ajax.hpo` searches an agent's hyperparameters on few, wide processes. It
cuts weak settings early, and it treats what it finds as a lead to confirm
on fresh seeds, not as a result.

```python
import ajax
from ajax import hpo


def make_ppo(**settings):
    # Tiny, so that this page runs in seconds; a real search uses the defaults.
    tiny = {"n_envs": 2, "n_steps": 16, "batch_size": 16, "n_epochs": 1}
    return ajax.PPO("CartPole-v1", **tiny, **settings)


space = {
    "actor_learning_rate": hpo.LogUniform(1e-4, 1e-2),
    "clip_range": hpo.Uniform(0.1, 0.3),
}
plan = hpo.Hyperband(max_timesteps=96, min_timesteps=32, eta=3, seeds=2)
result = hpo.search(make_ppo, space, plan, out_dir="hpo-cartpole", eval_every=32)
result.pick  # the best configuration at the full budget
result.iqm, result.interval  # on the tuning seeds: optimistic
```

Then test the pick against the defaults on seeds the search never saw:

```python
# doc: skip (trains up to 30 seeds of each arm)
verdicts = hpo.confirm(make_ppo, result.pick, n_timesteps=96, eval_every=32)
verdict = verdicts["default"]  # the pick against the agent's defaults
verdict.decision  # "larger", "smaller" or "equal" (none detected)
verdict.difference  # the paired IQM difference and its 95% interval
verdict.resolution  # with "equal": the smallest gap the test could see
```

## How it searches

**Hyperband's brackets of successive halving** (Li et al., JMLR 2018;
Jamieson and Talwalkar, AISTATS 2016). A bracket trains many candidates for
a few steps and keeps the best third. It trains those further, and so on,
until one candidate reaches the full budget. Brackets differ in how short
their first rung is; by default the search runs all of them, one after
another. `Hyperband(..., brackets=(s,))` runs one; `brackets=(plan.s_max,)`
is plain successive halving. `iterations=k` runs the brackets `k` times in
turn, as BOHB does, its model learning from each: a task whose early rungs
foretell nothing (the pilot's `min_timesteps` is the full budget) still gets
several candidates.

**BOHB's candidates** (Falkner et al., ICML 2018). A third are drawn at
random. The rest come from a model of where the good scores lie, fitted on
the longest rung with enough of them, so later brackets aim where earlier
ones did well.

**One program per bracket and rung.** A bracket's candidates train as one
[sweep](training.md#hyperparameter-sweeps), every candidate on the same
tuning seeds. At a rung, the state is cut down to the survivors, who resume
where they stopped. A survivor therefore trains each step once, and the
process narrows as it cuts: by the last rung it holds a third of a third of
its first width, and the scheduler can give the rest to other jobs. A
program recompiles once per rung.

Every rung trains under the full budget's horizon. A schedule over the run
(DQN's exploration, an extension's annealing) is then at the same point in a
short rung as in the full run.

**Settings no sweep varies** (a network's width, a batch size) are given as
`hpo.Choice(...)` and passed to `make_agent` as keywords. Each of their
combinations is a program of its own. At each rung the programs train one
after another, and the cut ranks all candidates together. `max_programs`
(8 by default) caps how many the space may make, since each one compiles at
every rung. A range over such a setting is refused.

## What "best" means

A candidate's score at a rung is the IQM over its tuning seeds of each
seed's score. By default a seed's score is the mean of the last third of its
evaluations so far (`ajax.compare.last_third`). The IQM is the mean of the
middle half, as rliable reports it (Agarwal et al., NeurIPS 2021;
`ajax.stats`). Every candidate shares the same seeds, so their comparison
is paired.

The pick is the candidate with the highest IQM at the full budget. Its
tuning seeds chose it, so its score on them is optimistic (Cawley and
Talbot, JMLR 2010). Treat the pick as exploratory. `confirm` turns it into
a claim, or not:

- the pick and its baselines (`baselines={"default": None, "grid": {...}}`:
  the agent's defaults, a preset's values, another search's pick) train on
  fresh seeds from 10,000 upwards, the same seeds in every arm, the arms of
  one program in one sweep;
- paired AdaStop decides in up to `K` interims of `n` seeds
  ([Comparing agents](comparing-agents.md));
- the result carries each arm's IQM with a 95% bootstrap interval, and their
  paired difference;
- "equal" means none detected. It comes with the smallest gap the test
  could have detected; it never means the two are the same.

## Is cutting early safe on this task?

Successive halving cuts well only if a run's rank early on foretells its
rank at the end. No published study shows that this holds for RL in
general. `pilot` measures it for a task: it trains random candidates to the
full budget in one program, then gives the rank correlation (Spearman, with
a bootstrap interval) between each rung's scores and the final ones. Its
`min_timesteps` is the first rung whose interval stays above the threshold
(0.5). Use it as the plan's `min_timesteps`.

```python
found = hpo.pilot(make_ppo, space, plan, eval_every=32, candidates=6)
found.rungs  # [(timesteps, rho, (low, high)), ...]
found.min_timesteps
```

## Running it on the lab server

A search is one job. Its record (`search.json`) and the survivors' states are
written after each rung. Started again with the same `out_dir`, the search
continues from the last rung written.

While it runs, labd's progress file (`$LAB_PROGRESS`) holds the search's
share of its steps. The steps are known before launch: `plan.timesteps(s,
eval_every)` for each bracket. The first rung is the widest: book GPU memory
and RAM for `candidates × seeds` members of the agent (`runs_at_once` is not
needed: the width falls by `eta` at each rung).

## What it leaves out

- Population-based training (PBT, PB2). It yields a schedule rather than a
  configuration, and copying the leaders' weights is fragile under RL's
  noise.
- Asynchronous promotion (ASHA). Members of one program share one step
  counter, so a bracket's rungs are synchronous; separate searches run as
  separate jobs.
- Gaussian-process models, multi-objective search, learning-curve
  extrapolation.
- Equivalence claims: "equal" stays "not detected".

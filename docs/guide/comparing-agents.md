# Comparing agents

Is one agent better than another, and how many seeds does it take to say
so? `ajax.compare` answers with AdaStop (Mathieu et al., "AdaStop: adaptive
statistical testing for sound comparisons of Deep RL agents", TMLR 2024,
[arXiv:2306.10882](https://arxiv.org/abs/2306.10882)). It trains a few seeds
of each agent, tests, and trains more only while the answer is unclear. For
one agent, [`estimate`](#one-agent-how-sure-is-a-number) says how well a
number is known.

```python
# doc: skip (trains 5 to 25 seeds of each agent: tens of minutes on a CPU)
import ajax
from ajax.compare import compare, last_third

result = compare(
    {"SAC": lambda: ajax.SAC("Pendulum-v1"), "TD3": lambda: ajax.TD3("Pendulum-v1")},
    n_timesteps=20_000,
    eval_every=1_000,
    score=last_third,
)
result.decisions  # {("SAC", "TD3"): "equal"}, say
result.seeds  # the seeds each agent trained
result.plot()  # each agent's scores, the decisions as the title
```

At each of up to `K` interims, every agent still in an undecided comparison
trains `n` new seeds in one `train` call, so all of them run in one compiled
program. Every pair of agents is compared, or with `baseline="SAC"` only SAC
against each other agent. `AdaStop` itself takes scores from anywhere, one
interim at a time, for runs recorded elsewhere.

## What it decides

- **"larger" or "smaller"**: the two agents' scores do not come from the same
  distribution, and the first agent's mean is larger (or smaller).
- **"equal"**: no difference was shown after `n * K` runs each. This does not
  show that the agents are equal: a small difference can need more runs than
  that.

The chance of reporting any difference between agents that do not differ
(the family-wise error) is at most `alpha`, whatever the number of
comparisons. That holds exactly for two agents. With three or more it rests
on the paper's shared permutations, which are an approximation there: over
20,000 simulated comparisons of equal agents at `alpha = 0.05`, two agents
gave 0.044 and three or four gave 0.054 to 0.056.

## What a verdict leaves open

Two numbers say how much a verdict tells, and belong next to it:

```python
# doc: skip (reads the comparison above)
from ajax.compare import difference, resolution

a, b = result.scores["SAC"], result.scores["TD3"]
gap, (low, high) = difference(a, b)  # mean(a) - mean(b), 95% bootstrap interval
smallest = resolution(a, b, n=5, K=5)  # the gap detected 80% of the time
```

`difference` estimates the gap between the means. `resolution` is the
smallest gap that AdaStop, with the same `n`, `K` and `alpha`, detects with
probability `power` (0.8 by default) for scores spread like these. It
simulates, as the paper's power study does, but resamples the observed
scores instead of assuming a distribution. An "equal" rules out gaps much
larger than the resolution; it says nothing about smaller ones. On normal
scores with 32 runs each (`n = 8`, `K = 4`) the resolution is about 0.75
standard deviations.

To report the scores rather than test them, `ajax.stats` has the
interquartile mean (IQM, the mean of the middle half of the seeds) and
percentile bootstrap intervals over the seeds, as rliable reports them
(Agarwal et al., NeurIPS 2021):

```python
from ajax.stats import interval, paired_difference

sac = [-151.0, -139.0, -162.0, -144.0]  # final returns of seeds 0 to 3
td3 = [-158.0, -149.0, -171.0, -150.0]  # the same seeds
score, (low, high) = interval(sac)  # SAC's IQM and its 95% interval
gap, (gap_low, gap_high) = paired_difference(sac, td3)  # IQM(SAC) - IQM(TD3)
```

`paired_difference` resamples whole seeds, so what a seed gives both agents
stays out of the interval.

### Across several tasks

One IQM per task does not say which agent is better overall. Two summaries
from the same paper answer that over a whole suite of tasks:

- the **probability of improvement**, the chance that a run of one agent
  scores higher than a run of the other on a task picked at random;
- the **performance profile**, the fraction of runs scoring above each
  threshold, averaged over the tasks. One curve per agent shows the whole
  spread of results instead of one number.

Both take a table with one row per run and one column per task. Scores on
different tasks should be on one scale first, for example divided by a
reference score per task.

```python
import numpy as np

from ajax.stats import performance_profile, probability_of_improvement

rng = np.random.default_rng(0)
sac = rng.normal(0.8, 0.1, (10, 3))  # normalised scores: 10 runs, 3 tasks
td3 = rng.normal(0.7, 0.1, (10, 3))
chance, (low, high) = probability_of_improvement(sac, td3)  # 0.68 for these draws
thresholds = np.linspace(0.0, 1.2, 25)
profile, (band_low, band_high) = performance_profile(sac, thresholds)
```

`probability_of_improvement` counts every pair of runs on a task, a tie as
half a win, so P(SAC > TD3) and P(TD3 > SAC) add up to 1. The two agents
may have different numbers of runs. A value near 0.5 means neither agent is
ahead; the paper calls an improvement meaningful when the interval's lower
bound is above 0.5. The intervals come from a stratified bootstrap: each
draw resamples the runs of every task on its own, so a task never borrows
another task's runs.

## Paired runs

Two agents that share something run by run compare better as pairs. If
seed number `i` of every agent meets the same episodes, a hard set of
episodes costs both agents, and that spread says nothing about which is
better. With `paired=True`, each comparison reads the differences between
same-numbered runs, so what they share cancels:

```python
import numpy as np

from ajax.compare import AdaStop

rng = np.random.default_rng(0)
hardness = rng.normal(size=(2, 10))  # each seed number's episodes, two interims
test = AdaStop(["a", "b"], n=10, K=2, paired=True)
while not test.finished:
    test.update(
        {
            "a": hardness[test.k] + 0.3 + 0.1 * rng.normal(size=10),
            "b": hardness[test.k] + 0.1 * rng.normal(size=10),
        }
    )
test.decisions  # {("a", "b"): "larger"}
```

- **Rows go by interim.** Row `i` of interim `k` must be the same seed number
  in every agent, whichever agents have stopped. Rows of unequal length are
  refused. `compare` trains the same seeds in every agent when you pass
  `paired=True`, instead of disjoint ones.
- **Pairing helps only if the rows share something.** Runs that share
  nothing gain nothing, and lose a little: the test then rests on `n * K`
  differences, not `2 * n * K` scores.
- **The test.** Each permutation flips the sign of whole rows, with the same
  flips in every comparison and the observed rows first. The rest is the
  unpaired test: step-down, boundaries, ties and level carried over.
- **What holds exactly.** For two equal agents the level is exact when a
  row's two scores are exchangeable. With three or more it is exact for
  symmetric noise, and otherwise rests on the shared flips, which came out
  cautious on skewed noise (0.03 at `alpha = 0.05`, 12 agents).
- **`difference` and `resolution` take `paired=True` too.** They then
  resample whole rows. Without it they describe an unpaired test:
  `difference` gives an interval that still holds the rows' shared spread,
  and `resolution` the gap an unpaired test would detect.

## The score

The test compares one number per run, and the choice of that number changes
the question:

| Score | Each run's | Asks |
| --- | --- | --- |
| `final_return` | last evaluation | how the run ends |
| `last_third` | mean over the last third of the evaluations | how steadily it stays there |
| `auc` | mean over all evaluations | how fast it learns |

!!! warning
    The scores can disagree on the same runs: choose one before seeing the
    results, as picking it afterwards voids the error guarantee.

## Cost

At most `n * K` runs per agent: 25 with the defaults `n = K = 5`. A
comparison stops early only on a clear difference; agents that differ
little, or not at all, use every run. The paper advises `n * K >= 30` for
the means to be well estimated. Very few runs cannot reject anything: with
`n = 2` and `K = 2` no outcome is extreme enough at `alpha = 0.05`. The test
itself takes milliseconds; the training is the cost. The
[reference comparison](../../benchmarks/reference/README.md) reports an
AdaStop verdict on its recorded runs.

**A small `alpha` needs more permutations.** Only about `alpha * B / K`
permutations sit beyond each interim's boundary: 13 at `alpha = 0.05 / 19`,
`K = 2` and `B = 10,000`. Below `B = 1 / alpha` there are none, and nothing
can be rejected. The error rate held at those settings: 0.0030 over 12,000
simulated paired runs of 12 equal agents, against a level of 0.0026. But a
boundary read off so few permutations is noisy, so raise `B` with a small
`alpha`. It costs seconds rather than milliseconds.

## Differences from the paper and the authors' package

The authors' `adastop` package (0.1.3) compares the observed difference with
quantiles of the signed permuted differences, which about doubles the error
rate (0.097 at `alpha = 0.05` over 1,000 simulations of equal agents). It can
also reject on rounding alone, when every permutation gives the same
statistic. `ajax.compare` follows the paper instead, with these choices:

- Absolute values on both sides of the test, as in the paper's Eqs. 8-9.
- Statistics equal up to rounding tie.
- Level that ties leave unspent at an interim carries to the next, as in the
  authors' package.
- Permutations are always Monte Carlo (`B` draws, the identity first); the
  paper enumerates them when there are fewer than `B`.
- No early acceptance (the paper's Appendix F, which gives no error bound
  for it), as in the package's default.
- Every agent adds the same `n` runs per interim, as in the paper.
- Paired runs flip signs row by row, and `active` still says which agents can
  stop; the package's `paired` branch tests each pair's differences against
  a dummy agent of zeros.

## One agent: how sure is a number?

With nothing to compare, the question is how well one agent does: its
success rate, say. `estimate` trains `n` seeds per `train` call until each
chosen metric is known well enough, or `max_seeds` have trained:

```python
# doc: skip (trains 16 to 128 seeds: tens of minutes on a CPU)
from ajax.compare import estimate, final_return, half_width, threshold


def final(evals):  # evals: train's evaluations, each (seeds, evaluations)
    return final_return(evals["Eval/episodic mean reward"])


result = estimate(
    lambda: ajax.PPO("CartPole-v1"),
    # Whole rollouts (48 of PPO's 2,048 steps): a budget ending inside
    # one leaves its last evaluation NaN.
    n_timesteps=98_304,
    eval_every=8_192,
    metrics={  # name: (per-seed score, its true bounds, when to stop)
        "solved": (lambda evals: final(evals) >= 475, (0, 1), threshold(0.8)),
        "final return": (final, (0, 500), half_width(25)),
    },
    n=16,
    max_seeds=128,
)
result.interval  # {"solved": (0.83, 1.0), "final return": (452.1, 500.0)}, say
result.mean, result.met, result.seeds, result.scores
```

`threshold(t)` stops once the interval lies above or below `t`, deciding
whether the mean is above `t`; `half_width(w)` once it is at most `2 * w`
wide. The intervals are the hedged betting confidence sequence of
Waudby-Smith and Ramdas ("Estimating means of bounded random variables by
betting", JRSS-B, Section 4.4), the authors' `Bounded_Confseq` from the
`adastop` package. It needs the `compare` extra, which
[Installation](../getting-started/installation.md#extras) explains, as no
`adastop` release has it yet.

- **Valid at every seed count at once**: with probability at least
  `1 - delta` the interval holds the true mean after every round, not only
  after a number of seeds fixed in advance, so stopping once the scores look
  good enough keeps the guarantee.
- **All metrics together**: `delta` is split evenly between them (a union
  bound), so each extra metric widens every interval a little.
- **Only within true bounds**: `(low, high)` must bound every score a run
  could get, not only those seen: `(0, 500)` for CartPole's return, about
  `(-3254, 0)` for Pendulum's. A score outside them is refused.
- `mean` is the sample mean; the interval need not be centred on it.

The cost is many seeds. A metric that is 1 on every seed has a 95% lower
bound of 0.63 after 16 seeds and 0.92 after 64. On the reference
comparison's recorded runs, 16 seeds left PPO on CartPole a success rate
(final return of at least 475) of 0.88 within `[0.45, 1]` and a final
return of 468 within `[275, 500]`, and SAC on Pendulum a final return of
-146 within `[-1359, 0]`. So decide against a threshold rather than aim for
a width; prefer metrics whose bounds are close to what runs reach, such as
success rates or other fractions, to returns; and train many seeds per round,
which share one compiled program.

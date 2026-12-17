"""Confirming a search's pick on fresh seeds, and checking that a task's
early ranks foretell its final ones.

The search chose its pick on its tuning seeds, so its score there is
optimistic (Cawley and Talbot, JMLR 2010); a claim needs seeds that chose
nothing. :func:`confirm` trains the pick and a baseline (the agent's default,
or a preset) on fresh seeds, the same seeds for both, in AdaStop's interims
(:class:`ajax.compare.AdaStop`, paired), and reports each arm's IQM with its
95% bootstrap interval, their paired difference, and, when nothing is
detected, the smallest gap the test could have detected
(:func:`ajax.compare.resolution`): "no difference detected", with a bound,
never "equal".

Successive halving cuts reliably only when a run's rank early on foretells
its rank at the end, which no published study shows for RL in general.
:func:`pilot` measures it on a task: candidates trained to the full budget,
and the rank correlation between their scores at each rung and at the end.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from typing import Any, Optional

import numpy as np

from ajax import stats
from ajax.compare import AdaStop, last_third, resolution
from ajax.hpo.schedule import Hyperband
from ajax.hpo.space import Space, draw, split
from ajax.logging.wandb_logging import LoggingConfig

#: The first confirmation seed: far from any search's tuning seeds.
FRESH_SEEDS = 10_000


@dataclasses.dataclass(frozen=True)
class Confirmation:
    """``decision``: AdaStop's, the pick against the baseline ("larger",
    "smaller", or "equal": none detected). ``pick`` and ``baseline``: each
    arm's IQM and 95% bootstrap interval; ``difference``: the paired IQM
    difference and its interval; ``resolution``: with "equal", the smallest
    gap of means the test detects with probability 0.8 (infinite when its
    seeds are too few to detect any). ``seeds``: the runs,
    the same in both arms; ``scores``: each arm's, in their order."""

    decision: str
    pick: tuple[float, tuple[float, float]]
    baseline: tuple[float, tuple[float, float]]
    difference: tuple[float, tuple[float, float]]
    resolution: Optional[float]
    seeds: list
    scores: dict


def confirm(
    make_agent: Callable[..., Any],
    pick: Mapping[str, Any],
    n_timesteps: int,
    eval_every: int,
    baseline: Optional[Mapping[str, Any]] = None,
    score: Callable[[np.ndarray], np.ndarray] = last_third,
    n: int = 5,
    K: int = 6,
    alpha: float = 0.05,
    num_episode_test: int = 10,
    first_seed: int = FRESH_SEEDS,
) -> Confirmation:
    """Test ``pick`` against ``baseline`` (``None``: the agent's defaults)
    on fresh seeds, ``n`` per arm and interim, at most ``K`` interims.

    ``make_agent`` is the search's: the settings no sweep varies are its
    keywords, the others are swept. Each arm trains its interim's seeds in
    one call of ``n_timesteps``; ``score`` maps the returns to one score
    per seed.
    """
    sweepable = make_agent().sweepable_fields()
    test = AdaStop(["pick", "baseline"], n=n, K=K, alpha=alpha, paired=True)
    arms = {"pick": dict(pick), "baseline": dict(baseline or {})}
    seeds: list = []
    scores: dict = {"pick": [], "baseline": []}
    logging = LoggingConfig(log_frequency=eval_every, backends=())
    while not test.finished:
        block = [first_seed + test.k * n + r for r in range(n)]
        new = {}
        for name, configuration in arms.items():
            swept = {k: v for k, v in configuration.items() if k in sweepable}
            built = {k: v for k, v in configuration.items() if k not in sweepable}
            _, evaluations = make_agent(**built).train(
                seed=block,
                n_timesteps=n_timesteps,
                sweep=[swept] if swept else None,
                logging_config=logging,
                num_episode_test=num_episode_test,
            )
            new[name] = score(np.asarray(evaluations.returns, dtype=float))
            scores[name] += new[name].tolist()
        seeds += block
        test.update(new)
    decision = test.decisions[("pick", "baseline")]
    found = None
    if decision == "equal":
        try:
            found = resolution(
                scores["pick"], scores["baseline"], n, K, alpha=alpha, paired=True
            )
        except ValueError:  # too few seeds: no gap is ever detected
            found = float("inf")
    return Confirmation(
        decision,
        stats.interval(scores["pick"]),
        stats.interval(scores["baseline"]),
        stats.paired_difference(scores["pick"], scores["baseline"]),
        found,
        seeds,
        {name: np.asarray(s) for name, s in scores.items()},
    )


@dataclasses.dataclass(frozen=True)
class Pilot:
    """``rungs``: per rung of ``plan``'s most aggressive bracket, its steps,
    the Spearman correlation between the candidates' IQMs there and at the
    full budget, and its 95% bootstrap interval over candidates.
    ``min_timesteps``: the first rung whose interval's lower end reaches
    ``threshold``, the shortest first rung this task supports."""

    rungs: list
    min_timesteps: int


def pilot(
    make_agent: Callable[..., Any],
    space: Space,
    plan: Hyperband,
    eval_every: int,
    candidates: int = 27,
    score: Callable[[np.ndarray], np.ndarray] = last_third,
    threshold: float = 0.5,
    seed: int = 0,
    num_episode_test: int = 10,
) -> Pilot:
    """Train ``candidates`` uniform draws of a space of swept settings to
    the full budget, all in one program, and measure how well each rung's
    ranks foretell the final ones."""
    in_program, per_program = split(space, make_agent().sweepable_fields())
    if per_program:
        raise ValueError(f"A pilot sweeps its candidates in one program: {per_program}")
    drawn = draw(space, candidates, np.random.default_rng(seed))
    seeds = list(range(seed, seed + plan.seeds))
    _, evaluations = make_agent().train(
        seed=seeds,
        n_timesteps=plan.max_timesteps,
        sweep=drawn,
        logging_config=LoggingConfig(log_frequency=eval_every, backends=()),
        num_episode_test=num_episode_test,
    )
    # Configuration-major: candidate c's seeds are rows c*S to c*S+S.
    curves = np.asarray(evaluations.returns, dtype=float)
    curves = curves.reshape(candidates, len(seeds), -1)

    def iqms(evaluations_done: int) -> np.ndarray:
        return np.array([stats.iqm(score(c[:, :evaluations_done])) for c in curves])

    final = iqms(curves.shape[-1])
    rungs = []
    for rung in plan.rungs(plan.s_max, eval_every)[:-1]:
        early = iqms(rung.timesteps // eval_every)
        rho, interval = stats.spearman_interval(early, final, seed=seed)
        rungs.append((rung.timesteps, rho, interval))
    reliable = [t for t, _, (low, _) in rungs if low >= threshold]
    return Pilot(rungs, reliable[0] if reliable else plan.max_timesteps)

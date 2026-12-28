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
never "equal". With ``out_dir``, each interim's scores are written as it
ends and each train call saves itself there, so a stopped confirmation
called again goes on where it stopped.

Successive halving cuts reliably only when a run's rank early on foretells
its rank at the end, which no published study shows for RL in general.
:func:`pilot` measures it on a task: candidates trained to the full budget,
and the rank correlation between their scores at each rung and at the end.
"""

from __future__ import annotations

import dataclasses
import json
import numbers
import os
from collections.abc import Callable, Mapping
from typing import Any, Optional

import numpy as np

from ajax import stats
from ajax.compare import AdaStop, last_third, resolution
from ajax.hpo.schedule import Hyperband
from ajax.hpo.search import progress_kept_from_train, read_record, write_record
from ajax.hpo.space import Space, draw, split
from ajax.interrupt import SAVE_SECONDS
from ajax.logging.progress import ProgressFile
from ajax.logging.wandb_logging import LoggingConfig

#: The first confirmation seed: far from any search's tuning seeds.
FRESH_SEEDS = 10_000


@dataclasses.dataclass(frozen=True)
class Confirmation:
    """The pick against one baseline. ``decision``: AdaStop's ("larger",
    "smaller", or "equal": none detected). ``pick`` and ``baseline``: each
    arm's IQM and 95% bootstrap interval; ``difference``: the paired IQM
    difference and its interval; ``resolution``: with "equal", the smallest
    gap of means the test detects with probability 0.8 (infinite when its
    seeds are too few to detect any). ``seeds``: the runs, the same in both
    arms; ``scores``: each arm's, in their order."""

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
    baselines: Optional[Mapping[str, Optional[Mapping[str, Any]]]] = None,
    score: Callable[[np.ndarray], np.ndarray] = last_third,
    n: int = 5,
    K: int = 6,
    alpha: float = 0.05,
    num_episode_test: int = 10,
    first_seed: int = FRESH_SEEDS,
    out_dir: Optional[str] = None,
    checkpoint_every: float = SAVE_SECONDS,
) -> dict[str, Confirmation]:
    """Test ``pick`` against each of ``baselines``, by name (``None``: the
    agent's defaults; by default ``{"default": None}``), on fresh seeds,
    ``n`` per arm and interim, at most ``K`` interims. AdaStop keeps the
    chance of any false "larger" or "smaller" over the comparisons at most
    ``alpha``.

    ``make_agent`` is the search's: the settings no sweep varies are its
    keywords, the others are swept. The arms that share a program (the same
    keywords) train each interim's seeds in one call of ``n_timesteps``, a
    sweep of their configurations, an arm's unset fields at the agent's
    defaults; ``score`` maps the returns to one score per seed.

    ``out_dir``: a folder where each interim's scores are written as it
    ends (``interims.json``) and each train call saves itself every
    ``checkpoint_every`` seconds; the same call made again trains only what
    is left. labd's progress file holds the share of the ``K`` interims done.
    """
    arms = {"pick": dict(pick)}
    for name, configuration in (baselines or {"default": None}).items():
        arms[name] = dict(configuration or {})
    groups = _programs(make_agent, arms)
    others = [name for name in arms if name != "pick"]
    test = AdaStop(
        list(arms),
        n=n,
        K=K,
        alpha=alpha,
        paired=True,
        comparisons=[("pick", name) for name in others],
    )
    seeds: list = []
    scores: dict = {name: [] for name in arms}
    plan = {
        "arms": arms,
        "n_timesteps": n_timesteps,
        "eval_every": eval_every,
        "n": n,
        "K": K,
        "alpha": alpha,
        "num_episode_test": num_episode_test,
        "first_seed": first_seed,
    }
    plan = json.loads(json.dumps(plan, default=str))
    path = os.path.join(out_dir, "interims.json") if out_dir else None
    record = (read_record(path) if path else None) or {"plan": plan, "interims": []}
    if record["plan"] != plan:
        raise ValueError(f"{out_dir} holds another confirmation: {record['plan']}")
    with progress_kept_from_train() as progress:
        while not test.finished:
            block = [first_seed + test.k * n + r for r in range(n)]
            written = record["interims"][test.k : test.k + 1]
            new = {name: np.asarray(v) for name, v in (written or [{}])[0].items()}
            for i, (built, members) in enumerate(groups if not written else []):
                names = [name for name, _ in members if name in test.active]
                if not names:
                    continue
                swept = [values for name, values in members if name in names]
                # This call's share of the K interims, for labd's progress file.
                first = (test.k + i / len(groups)) / K
                span = (first, first + 1 / (len(groups) * K))
                report = (
                    ProgressFile(progress, len(names) * n, span=span)
                    if progress
                    else None
                )
                saves = {}
                if out_dir:
                    saves = {
                        "checkpoint_path": os.path.join(
                            out_dir, f"interim-{test.k}-{i}.ckpt"
                        ),
                        "checkpoint_every": checkpoint_every,
                    }
                _, evaluations = make_agent(**built).train(
                    seed=block,
                    n_timesteps=n_timesteps,
                    sweep=swept if swept[0] else None,
                    logging_config=LoggingConfig(
                        log_frequency=eval_every, backends=(), on_progress=report
                    ),
                    num_episode_test=num_episode_test,
                    **saves,
                )
                per_seed = score(np.asarray(evaluations.returns, dtype=float))
                for j, name in enumerate(names):
                    # Configuration-major rows; without a sweep, every arm of
                    # the program is the same run.
                    new[name] = per_seed[j * n : (j + 1) * n] if swept[0] else per_seed
            if not written:
                record["interims"].append({k: v.tolist() for k, v in new.items()})
                if path:
                    write_record(path, record)
            for name, values in new.items():
                scores[name] += values.tolist()
            seeds += block
            test.update(new)
        if progress:
            ProgressFile(progress, 1).write(1.0)
    return {
        name: _confirmation(
            test.decisions[("pick", name)], scores, name, seeds, n, K, alpha
        )
        for name in others
    }


def _programs(
    make_agent: Callable[..., Any], arms: Mapping[str, dict]
) -> list[tuple[dict, list[tuple[str, dict]]]]:
    """The arms by program: each program's keywords and its arms' swept
    values. An arm leaves at the agent's defaults the swept fields another
    arm of its program sets, so that they share one sweep; a default the
    agent's config does not hold as a number (a schedule, an extension's
    field) gives the arm a program of its own."""
    sweepable = make_agent().sweepable_fields()
    names = sorted({k for c in arms.values() for k in c if k in sweepable})
    found: dict[str, tuple[dict, list]] = {}
    for name, configuration in arms.items():
        built = {k: v for k, v in configuration.items() if k not in sweepable}
        swept = {k: v for k, v in configuration.items() if k in sweepable}
        defaults = make_agent(**built).config
        for field in names:
            value = defaults.get(field)
            if field not in swept and isinstance(value, numbers.Real):
                swept[field] = value
        key = json.dumps([built, sorted(swept)], sort_keys=True, default=str)
        found.setdefault(key, (built, []))[1].append((name, swept))
    return list(found.values())


def _confirmation(
    decision: str, scores: dict, name: str, seeds: list, n: int, K: int, alpha: float
) -> Confirmation:
    found = None
    used = len(scores[name])
    pick, other = scores["pick"][:used], scores[name]
    if decision == "equal":
        try:
            found = resolution(pick, other, n, K, alpha=alpha, paired=True)
        except ValueError:  # too few seeds: no gap is ever detected
            found = float("inf")
    return Confirmation(
        decision,
        stats.interval(pick),
        stats.interval(other),
        stats.paired_difference(pick, other),
        found,
        seeds[:used],
        {"pick": np.asarray(pick), name: np.asarray(other)},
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

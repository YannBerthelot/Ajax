"""The search: Hyperband's brackets of BOHB's candidates, each bracket's
candidates trained as one-program sweeps that resume from rung to rung.

A bracket draws its candidates, groups them by program (the values of the
settings no sweep varies: a width, a batch size), and at each rung trains
every group's survivors up to the rung's steps, all with the same tuning
seeds. Every candidate is then scored, the IQM of its seeds' scores, and the
best ``1/eta`` across all groups kept: each group's state is cut to its
survivors' rows and resumes at the next rung, so a survivor trains each step
once, and the process narrows as it cuts. Every rung trains under the full
budget's horizon, so a schedule (a learning rate's decay) is the full run's.

The pick is exploratory: its tuning seeds chose it, so its score on them is
optimistic (Cawley and Talbot, JMLR 2010). :func:`ajax.hpo.confirm` tests it
on fresh seeds before any claim.

After each rung the search writes its record (``search.json``) and each
group's state; a search started again on the same ``out_dir`` goes on from
the last rung written.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import os
import tempfile
from collections.abc import Callable, Iterator, Mapping
from typing import Any, Optional

import numpy as np

from ajax import stats
from ajax.agents.devices import joined, member_parts
from ajax.checkpoint import restore_into, save_checkpoint
from ajax.compare import last_third
from ajax.hpo.bohb import BOHB
from ajax.hpo.schedule import Hyperband
from ajax.hpo.space import Choice, Space, split
from ajax.logging.progress import (
    PROGRESS_FILE_VARIABLES,
    ProgressFile,
    progress_file_path,
)
from ajax.logging.wandb_logging import LoggingConfig


@dataclasses.dataclass(frozen=True)
class Result:
    """The search's pick and what chose it.

    ``pick``: the configuration with the highest IQM at the full budget, its
    tuning seeds' ``scores``, their ``iqm`` and its 95% bootstrap
    ``interval`` (optimistic: these seeds chose it). ``timesteps``: the
    environment steps the search trained; ``record``: its ``search.json``.
    """

    pick: dict
    iqm: float
    interval: tuple[float, float]
    scores: list
    tuning_seeds: list
    timesteps: int
    record: str


def search(
    make_agent: Callable[..., Any],
    space: Space,
    plan: Hyperband,
    out_dir: str,
    eval_every: int,
    score: Callable[[np.ndarray], np.ndarray] = last_third,
    num_episode_test: int = 10,
    seed: int = 0,
    max_programs: int = 8,
) -> Result:
    """Search ``space`` with ``plan``'s brackets, in turn.

    Args:
        make_agent: builds the agent, taking the space's settings that need
            a program of their own as keywords (``lambda **kw: SAC(env,
            **kw)``); the others are swept.
        eval_every: environment steps between evaluations; every rung is a
            whole number of them, so it is also the rungs' granularity (a
            multiple of the agent's iteration, for an on-policy agent).
        score: maps a candidate's ``(seeds, evaluations)`` returns so far to
            one score per seed (``ajax.compare``'s ``last_third`` by default).
        seed: the first tuning seed and BOHB's; the tuning seeds are
            ``seed, ..., seed + plan.seeds - 1``.
        max_programs: the most programs the space may make (the product of
            its per-program choices): each is compiled at every rung.
    """
    in_program, per_program = programs_of(make_agent, space, max_programs)
    seeds = list(range(seed, seed + plan.seeds))
    path = os.path.join(out_dir, "search.json")
    record = read_record(path) or {
        "tuning_seeds": seeds,
        "brackets": {},
        "observations": [],
    }
    model = BOHB(space, seed=seed)
    for budget, configuration, value in record["observations"]:
        model.observe(budget, configuration, value)
    brackets = plan.in_order()
    total = sum(plan.timesteps(s, eval_every) for _, s in brackets)
    run = _Run(make_agent, plan, out_dir, eval_every, score, num_episode_test)
    with progress_kept_from_train() as progress_path:
        run.progress = (progress_path, total)
        for iteration, s in brackets:
            run.bracket(
                iteration, s, record, model, in_program, per_program, seeds, path
            )
    return _result(record, plan, seeds, path, eval_every)


def programs_of(
    make_agent: Callable[..., Any], space: Space, max_programs: int
) -> tuple[list[str], list[str]]:
    """The space's settings one program sweeps and those that need a program
    per value (:func:`ajax.hpo.space.split`), refused past ``max_programs``."""
    in_program, per_program = split(space, make_agent().sweepable_fields())
    # split gives a program per value of a choice only.
    choices = [space[n] for n in per_program]
    programs = math.prod(len(c.values) for c in choices if isinstance(c, Choice))
    if programs > max_programs:
        raise ValueError(
            f"The space makes {programs} programs ({', '.join(per_program)}),"
            f" more than max_programs={max_programs}: each compiles at every rung."
        )
    return in_program, per_program


class _Run:
    def __init__(self, make_agent, plan, out_dir, eval_every, score, episodes):
        self.make_agent, self.plan, self.out_dir = make_agent, plan, out_dir
        self.eval_every, self.score, self.episodes = eval_every, score, episodes
        self.progress: tuple[Optional[str], int] = (None, 1)
        self.trained = 0

    def bracket(
        self, iteration, s, record, model, in_program, per_program, seeds, path
    ):
        rungs = self.plan.rungs(s, self.eval_every)
        name = f"{iteration}-{s}"
        own = record["brackets"].setdefault(name, {"rungs": []})
        if "candidates" not in own:
            # Equal draws (a space of choices alone) would train twice.
            drawn = list(
                {
                    json.dumps(c, sort_keys=True): c
                    for c in model.propose(
                        rungs[0].candidates, seed=[seeds[0], iteration, s]
                    )
                }.values()
            )
            own["candidates"] = [
                {
                    "program": {n: c[n] for n in per_program},
                    "floats": {n: c[n] for n in in_program},
                }
                for c in drawn
            ]
            own["curves"] = {}
        candidates = own["candidates"]
        live = list(range(len(candidates)))
        states: dict[str, Any] = {}
        done = 0
        for i, rung in enumerate(rungs):
            if i < len(own["rungs"]):  # written before a restart
                self.trained += _steps(rungs, i, len(seeds))
                live, done = own["rungs"][i]["kept"], rung.timesteps
                continue
            if i and not states:
                states = self._load(name, candidates, live, seeds)
            for key, members in _groups(candidates, live).items():
                states[key] = self._train(
                    candidates, members, states.get(key), seeds, rung.timesteps - done
                ) | {"members": members}
                for row, c in enumerate(members):
                    curves = states[key]["returns"][row * len(seeds) :][: len(seeds)]
                    own["curves"].setdefault(str(c), [[] for _ in seeds])
                    for j, curve in enumerate(curves):
                        own["curves"][str(c)][j].extend(np.asarray(curve).tolist())
            scores = {c: self._scores(own["curves"][str(c)]) for c in live}
            ranked = sorted(live, key=lambda c: -stats.iqm(scores[c]))
            n_next = rungs[i + 1].candidates if i + 1 < len(rungs) else 1
            kept = sorted(ranked[:n_next])
            for c in live:
                configuration = {**candidates[c]["program"], **candidates[c]["floats"]}
                value = float(stats.iqm(scores[c]))
                model.observe(rung.timesteps, configuration, value)
                record["observations"].append([rung.timesteps, configuration, value])
            own["rungs"].append(
                {
                    "timesteps": rung.timesteps,
                    "scores": {str(c): scores[c].tolist() for c in live},
                    "kept": kept,
                }
            )
            if i + 1 < len(rungs):
                states = self._cut(states, set(kept), len(seeds), name)
            live, done = kept, rung.timesteps
            write_record(path, record)
        own["done"] = True
        write_record(path, record)

    def _train(self, candidates, members, state, seeds, n_timesteps):
        first = candidates[members[0]]
        agent = self.make_agent(**first["program"])
        sweep = [candidates[c]["floats"] for c in members] if first["floats"] else None
        before = self.trained
        self.trained += n_timesteps * len(members) * len(seeds)
        path, total = self.progress
        on_progress = None
        if path is not None:
            span = (before / total, self.trained / total)
            on_progress = ProgressFile(path, len(members) * len(seeds), span=span)
        logging = LoggingConfig(
            log_frequency=self.eval_every, backends=(), on_progress=on_progress
        )
        state, evaluations = agent.train(
            seed=seeds,
            n_timesteps=n_timesteps,
            total_timesteps=self.plan.max_timesteps,
            sweep=sweep,
            initial_state=None if state is None else state["state"],
            logging_config=logging,
            num_episode_test=self.episodes,
        )
        return {
            "agent": agent,
            "state": state,
            "returns": np.asarray(evaluations.returns),
        }

    def _scores(self, curves: list) -> np.ndarray:
        return np.asarray(self.score(np.asarray(curves, dtype=float)), dtype=float)

    def _cut(self, states, kept, n_seeds, name):
        """Each group's state cut to its kept candidates' rows (members run
        configuration-major: candidate k's seeds are rows k*n to k*n+n), and
        written for a restart; a group with none kept is dropped."""
        found = {}
        for key, group in states.items():
            rows = [i for i, c in enumerate(group["members"]) if c in kept]
            if not rows:
                continue
            blocks = [slice(r * n_seeds, (r + 1) * n_seeds) for r in rows]
            state = joined(member_parts(group["state"], blocks))
            save_checkpoint(state, self._state_path(name, key))
            members = [group["members"][r] for r in rows]
            found[key] = {"agent": group["agent"], "state": state, "members": members}
        return found

    def _load(self, name, candidates, live, seeds):
        """The groups' states written after the last rung, for a restart:
        each restored into a 0-step train of the same sweep, whose state has
        the structure the file's has (a swept learning rate keeps its value
        in the optimiser's state)."""
        found = {}
        for key, members in _groups(candidates, live).items():
            first = candidates[members[0]]
            agent = self.make_agent(**first["program"])
            sweep = (
                [candidates[c]["floats"] for c in members] if first["floats"] else None
            )
            skeleton, _ = agent.train(
                seed=seeds,
                n_timesteps=0,
                total_timesteps=self.plan.max_timesteps,
                sweep=sweep,
                logging_config=None,
            )
            state = restore_into(skeleton, self._state_path(name, key))
            found[key] = {"agent": agent, "state": state, "members": members}
        return found

    def _state_path(self, bracket: str, key: str) -> str:
        return os.path.join(self.out_dir, f"bracket-{bracket}", f"{key}.ckpt")


def _groups(candidates: list, live: list) -> dict[str, list[int]]:
    """The live candidates by program, each program's in the search's order."""
    found: dict[str, list[int]] = {}
    for c in live:
        key = "-".join(f"{n}={v}" for n, v in candidates[c]["program"].items())
        found.setdefault(key or "program", []).append(c)
    return found


def _steps(rungs: list, i: int, n_seeds: int) -> int:
    previous = rungs[i - 1].timesteps if i else 0
    return rungs[i].candidates * n_seeds * (rungs[i].timesteps - previous)


def _result(
    record: dict, plan: Hyperband, seeds: list, path: str, granularity: int
) -> Result:
    best: Optional[tuple[float, dict, np.ndarray]] = None
    for own in record["brackets"].values():
        last = own["rungs"][-1]
        if last["timesteps"] < plan.max_timesteps:
            continue
        for c, values in last["scores"].items():
            value = float(stats.iqm(values))
            if best is None or value > best[0]:
                candidate = own["candidates"][int(c)]
                best = (value, {**candidate["program"], **candidate["floats"]}, values)
    assert best is not None, "every bracket ends at the full budget"
    value, pick, values = best
    _, interval = stats.interval(values)
    steps = sum(
        plan.timesteps(int(name.split("-")[1]), granularity)
        for name in record["brackets"]
    )
    return Result(pick, value, interval, list(values), seeds, steps, path)


@contextlib.contextmanager
def progress_kept_from_train() -> Iterator[Optional[str]]:
    """The scheduler's progress file (progress_file_path), taken from the
    environment while the search runs: each train call would write its own
    run's share there; the search writes the search's instead (each call's
    on_progress spans its share of the search's steps). A deliberate
    workaround: train reads the variables itself and takes no file of ours."""
    path = progress_file_path()
    taken = {}
    for variable in PROGRESS_FILE_VARIABLES:
        value = os.environ.pop(variable, None)
        if value is not None:
            taken[variable] = value
    try:
        yield path
    finally:
        os.environ.update(taken)


def read_record(path: str) -> Optional[dict]:
    """The JSON record saved at path, or None while no file is there."""
    if not os.path.isfile(path):
        return None
    with open(path) as file:
        return json.load(file)


def write_record(path: str, record: Mapping) -> None:
    """The record, replaced whole: a restart never reads half of one."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=os.path.dirname(path) or ".")
    with os.fdopen(handle, "w") as file:
        json.dump(record, file)
    os.replace(temporary, path)


# The old private names, for downstream projects that import them;
# to be removed in a later release.
_progress_kept_from_train = progress_kept_from_train
_read = read_record
_write = write_record

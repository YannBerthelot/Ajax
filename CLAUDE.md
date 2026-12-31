# CLAUDE.md

Guidance for Claude Code (and any agent) working in the Ajax repository.

Before writing, changing or reviewing a test, read `~/.claude/TESTING.md`.
Before preparing a release, read `~/.claude/RELEASING.md`. Both are the
owner's protocols, kept outside the repository; skip a file that is absent.

## Commit requirement

**Nothing merges into main unless every check below is green.** They
cost about half an hour of CPU, so they run in GitHub CI on the pull
request, not locally before each commit. Before committing, run
the cheap checks locally: pre-commit (step 1), `uv run pytest
--collect-only -q`, and the test files that exercise what you changed.
A change under `src/ajax` also runs `uv run pytest
tests/probing/test_framework.py` (no training): planted faults quote
source lines, so any source edit can break one. A change to an agent's
training runs all of that agent's probe cells (`-k <Agent>` over
`tests/probing`) and its conformance test, if it has one
(`tests/conformance`). Then push and let CI run the rest; fix anything it
reports on the same branch. The checks:

1. **pre-commit** (`make ci-precommit`) — `uv run pre-commit run
   --all-files` (ruff lint, ruff-format, mypy).
2. **The fast tier + coverage** (`make ci-test`) — the tests not marked
   slow, conformance aside, then `uv run coverage report --fail-under=90`.
3. **Conformance tests** (`make ci-conformance`) — `uv run pytest
   tests/conformance`: one training step of each agent against its
   original implementation.
4. **Docs** (`make docs`) — `uv run --group docs mkdocs build --strict`.

`make ci` runs all four on one machine when you do want them, with the GPU
hidden (`CUDA_VISIBLE_DEVICES=""`, `JAX_PLATFORMS=cpu`) so they never
compete with a running experiment. Run it on a server (on bob, `lab run --
make ci`), never on a laptop shared with other sessions: the full suite
takes more memory than a laptop has to spare, and the same holds for `make
ci-test` and `make ci-slow`. `.github/workflows/ci.yml` runs the
same commands on CPU as parallel jobs. Its *Lint and Test* job, the one
check branch protection requires, passes only when all of them passed.
Never merge while any of them is red. If a failure is
pre-existing and unrelated to the change, call it out explicitly instead
of merging over it.

The slow tier (`make ci-slow`: `tests/probing` and the tests marked slow)
runs daily on main, by hand, and on a pull request with the label
`run-slow-tier`. A pull request that changes how an agent trains gets the
label before it merges. A release needs it green.

The GPU tier (`make ci-gpu`: the tests marked large, MuJoCo Warp and host
memory on a GPU) runs by hand on a GPU machine; CPU CI skips it. A pull
request that changes resuming, the replay, sweeps or Warp runs it before it
merges and quotes its summary.

See `CONTRIBUTING.md` for repository layout, the agent-implementation
template, and the Extension framework conventions.

## Refactoring & code-quality standards

Heavy or risky changes go on a dedicated branch — never committed
directly to a shared branch. Every test names the realistic bug it
would catch, in its name or docstring; if you cannot name one, do not
write the test. When a concern deserves protection, add a planted fault
to `tests/probing/faults/` and make sure a test catches it. Full CI must be green
before a branch merges; never build new work on a red branch (if a
failure is pre-existing and unrelated, call it out explicitly instead
of merging over it).

Improve quality as you go — readability, refactoring, performance —
but never at the expense of clarity or reliability. No tricks, no
hacks: find the root cause and fix it. If a change is a deliberate
workaround, say so explicitly in the commit message and in a code
comment so future readers know.

Treat experiments as opportunities to improve the tools, not to
overfit them. An improvement prompted by one experiment must be
general; do not bake experiment-specific assumptions into the
framework. If a feature only makes sense for one paper, it belongs
as an Extension or a downstream script — not in the core agent.

We are not in a rush; do things as cleanly as possible.

### Refactoring rules

1. **Pin behaviour first.** Before moving code, a test must record what
   it does today (goldens, `tests/probing`, the downstream API pin).
2. **Restructure or change behaviour, never both** in one commit. A fix
   that moves numbers re-records its goldens in its own commit, saying why.
   Bitwise reproduction of earlier outputs is not a goal: the target is
   each paper's algorithm and performance. Exact-output pins are change
   detectors, not truth; a behaviour-neutral change that shifts them only
   by floating-point drift re-records them in the same PR.
3. **Small steps**, each green in CI before reaching main, and bisectable.
4. **One source of truth per piece of knowledge.** Descendants import
   the parent's maths. Merge only what is truly the same; abstract on the
   third occurrence, not the second.
5. **Delete before abstracting.** Dead code and unused options go first.
6. **Same problem, same solution:** one way to build a training loop, log,
   resume and fold extensions across all agents.
7. **No hidden global state:** RNG keys, config and caches are passed in.
8. **Code says what, comments say why.** Docstrings and comments that
   restate the code go; keep reasons, citations and deviations from the
   paper.
9. **Budget size up front.** State a line budget before a step and measure
   it after; code generated without a budget is presumed too long.
10. **Expand, then contract** for public names, checkpoints and config
    keys: add the new form, migrate the downstream projects, then remove
    the old.
11. **One concern per branch, one CI run per batch.** Each concern is its
    own branch and commits, small enough to read. Related concerns are
    merged (with merge commits, no CI) into a `batch/<theme>` branch of
    about 4-8 concerns, and one PR from the batch to main runs the full
    CI; it merges with a merge commit so each concern stays revertible.
    A large behaviour change gets its own PR to main. A red batch is
    fixed on the batch branch, or the culprit's merge is reverted and it
    ships in the next batch.

### Extensions are self-contained

An :class:`Extension` is a composable mutation of an agent's training
loop. The base agent must NOT hardcode any extension's hyperparameters
or know about any specific extension's existence. Extensions own their
own frozen-dataclass fields and (when they need agent context) carry a
:meth:`bind_to_agent` method to attach it without touching the agent.

If you find yourself adding a per-extension kwarg to an agent's
``__init__`` to make a new feature work, **stop**: make the feature
an Extension instead. The agent surface is closed — it accepts only
the algorithm's own hyperparameters plus ``extensions=()``. Past
violations (the SAC legacy back-compat shim that grew ``__init__`` to
~100 kwargs) were the worst offender; Phase 5 of the architecture
rework deleted them. Don't reintroduce that pattern.

### Performance no-regression guardrail

Cross-agent perf baseline lives in ``benchmarks/agent_baseline.jsonl``;
a change's before/after runs are compared to it with ``agent_bench.py
--compare``. Any agent that
regresses beyond ~10% on the standardized ``benchmarks/agent_bench.py``
run (fixed env, fixed n_envs / n_timesteps / seed) is investigated to
root cause **before** the change lands. Small explained deltas are
recorded in ``PERFORMANCE_REPORT.md``. Benchmarks are CPU-only by
default — never compete with running GPU experiments.

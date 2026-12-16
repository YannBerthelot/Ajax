SHELL=/bin/bash

# Strict CPU isolation -- required when running tests while a live experiment
# uses the GPU on this machine. CUDA_VISIBLE_DEVICES="" hides the GPU from
# the CUDA driver entirely so even CUDA init can't probe it. JAX_PLATFORMS
# (newer) + JAX_PLATFORM_NAME (older) are belt-and-suspenders.
CPU_ENV := CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_PLATFORM_NAME=cpu
# The tests not marked slow check logic on tiny programs: XLA's optimisation
# level 0 compiles them faster (as ci.yml's test shards do).
FAST_XLA := XLA_FLAGS="--xla_backend_optimization_level=0 --xla_llvm_disable_expensive_passes=true"

.PHONY: ci ci-all ci-precommit ci-test ci-slow ci-gpu ci-probe ci-conformance docs docs-serve test-cpu probe-cpu durations file-durations help

help:  ## Show this help message
	@awk 'BEGIN {FS = ":.*##"} /^[a-zA-Z_-]+:.*##/ { printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2 }' $(MAKEFILE_LIST)

# ---------------------------------------------------------------------------
# Canonical local-CI -- mirrors .github/workflows/ci.yml (the pull-request
# gate, `ci`) and slow.yml (the slow tier, `ci-slow`): the same commands, CPU
# environment and markers. CI splits ci-test across six runners and only
# adds reporting flags (--durations, -v). Use these instead of ad-hoc
# commands so the local checks match what merges.
# ---------------------------------------------------------------------------

ci: ci-precommit ci-test ci-conformance docs  ## The pull-request gate: pre-commit, the fast tier + coverage, conformance, docs

ci-all: ci ci-slow  ## The gate and the slow tier

ci-precommit:  ## pre-commit on all files (ruff lint + ruff-format + mypy)
	uv run pre-commit run --all-files

ci-test:  ## The fast tier: tests not marked slow (conformance aside) + coverage >= 90, one worker per core
	uv run coverage erase
	$(CPU_ENV) $(FAST_XLA) uv run pytest -n auto --dist loadgroup --cov --cov-report= --cov-fail-under=0 -m "not slow" --ignore=tests/conformance
	uv run coverage report --fail-under=90

ci-slow:  ## The slow tier: every test that trains (tests/probing and the tests marked slow), without coverage
	$(CPU_ENV) uv run pytest -m slow -n 2 --dist loadgroup

# The GPU tier: what CPU CI cannot see (MuJoCo Warp, host memory on a GPU).
# By hand on a machine with an NVIDIA GPU, before merging a change to resume,
# the replay, sweeps or Warp (docs/developer/testing.md, "The GPU tier"). It
# runs on the GPU, so it refuses to start without one: on the CPU every test
# would be skipped and the tier would pass having checked nothing.
ci-gpu:  ## The GPU tier: the tests marked large (MuJoCo Warp, host replay, the GPU smokes), by hand on an NVIDIA GPU
	uv run --extra cuda python -c "import jax, sys; jax.default_backend() == 'gpu' or sys.exit('make ci-gpu needs an NVIDIA GPU; JAX runs on ' + jax.default_backend())"
	uv run --extra cuda pytest -m large -rxXs --durations=15

ci-probe:  ## Cross-agent probing tests (the known-answer probes)
	$(CPU_ENV) uv run pytest tests/probing

ci-conformance:  ## Each agent's training step against its original implementation
	$(CPU_ENV) uv run pytest tests/conformance

durations:  ## Refresh tests/.durations (pytest --shard) from junit reports: make durations REPORTS="a.xml b.xml"
	uv run python .github/scripts/durations.py $(REPORTS)

file-durations:  ## Refresh tests/.file_durations (the fast shards, pytest --shard-by file) from CI's junit-fast reports: make file-durations REPORTS="a.xml b.xml"
	uv run python .github/scripts/durations.py --files $(REPORTS)

docs:  ## Build the documentation site into site/, strictly, as CI does
	uv run --group docs mkdocs build --strict

docs-serve:  ## Serve the documentation at http://127.0.0.1:8000, rebuilt on save
	uv run --group docs mkdocs serve

# ---------------------------------------------------------------------------
# Convenience: fast CPU-only test runs that skip the coverage gate.
# ---------------------------------------------------------------------------

test-cpu:  ## Run tests on CPU only (no coverage gate)
	$(CPU_ENV) uv run pytest --tb=short --disable-warnings

probe-cpu:  ## Run probing on CPU only
	$(CPU_ENV) uv run pytest tests/probing -v

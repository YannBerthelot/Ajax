"""The logging side effect under the seed vmap.

Contract (gated_log_callback's docstring, LoggingConfig.on_evaluation's and
docs/guide/logging.md): log_fn(metrics, index) runs in the host, with NumPy
arrays, once per member whose flag is set, on that member's metrics and index;
the members trained side by side come in their order and share one call to
the host. Under a batched predicate (the cond lowered to a select) only the
members whose flag is set log. Each seed's evaluations reach on_evaluation and
the backends once each, under its own index and run, whether the seeds train
side by side or one at a time (runs_at_once=1).
"""

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ajax.log import gated_log_callback
from ajax.logging import LoggingConfig
from tests.logging import fake_wandb
from tests.logging.test_logging_backends import RecordingBackend
from tests.logging.test_logging_pins import AGENTS, SEEDS, logged_rows
from tests.test_perf_utils import host_calls


def test_gated_callback_fires_once_per_true_flag_under_vmap_select():
    calls = []

    def log_fn(metrics, index):
        calls.append((int(index), float(metrics["x"])))

    def body(flag, x, index):
        def run(x):
            gated_log_callback(log_fn, flag, {"x": x}, index)
            return x

        # batched predicate -> lowered to select under vmap: both branches run
        return jax.lax.cond(flag, run, lambda x: x, x)

    flags = jnp.array([True, False, True, False])
    jax.vmap(body)(flags, jnp.arange(4.0), jnp.arange(4))
    jax.effects_barrier()
    assert sorted(calls) == [(0, 0.0), (2, 2.0)]


def evaluation(log_fn):
    """An evaluation program's logging: a cond on the shared flag whose
    branch logs the step every member shares and the member's own score."""

    def evaluate(flag, score, index):
        def run(score):
            metrics = {"timestep": jnp.int32(40), "score": score}
            gated_log_callback(log_fn, flag, metrics, index)
            return score

        return jax.lax.cond(flag, run, lambda score: score, score)

    return evaluate


def test_a_shared_gate_logs_each_member_once_on_its_own_metrics():
    """The seed vmap's path: the gate's counters are shared, so the cond stays
    a cond. Catches a member logged with another's metrics or index (the
    indices here are a later group's, not positions), twice or not at all,
    the shared step cut into rows, the members out of order, and the
    callback unrolled per member (a host call each, on a GPU a sync of the
    device)."""
    calls = []

    def log_fn(metrics, index):
        calls.append((int(index), int(metrics["timestep"]), float(metrics["score"])))

    program = jax.jit(jax.vmap(evaluation(log_fn), in_axes=(None, 0, 0)))
    args = (True, jnp.array([0.5, 1.5, 2.5]), jnp.array([4, 5, 6]))
    program(*args)
    jax.effects_barrier()
    assert calls == [(4, 40, 0.5), (5, 40, 1.5), (6, 40, 2.5)]
    assert host_calls(program.lower(*args).as_text()) == 1


def test_seed_by_seed_each_program_logs_its_seed_once():
    """A Gymnasium run trains its seeds one after another, each program
    unbatched (ajax.agents.base._seed_by_seed). Catches that call dropped or
    its metrics handed over as anything but NumPy arrays."""
    calls = []

    def log_fn(metrics, index):
        arrays = all(isinstance(v, np.ndarray) for v in (*metrics.values(), index))
        calls.append((int(index), float(metrics["score"]), arrays))

    program = jax.jit(evaluation(log_fn))
    program(True, jnp.float32(0.5), jnp.int32(0))
    program(True, jnp.float32(1.5), jnp.int32(1))
    jax.effects_barrier()
    assert calls == [(0, 0.5, True), (1, 1.5, True)]


def as_row(metrics: dict) -> tuple[int, dict]:
    """An evaluation's step and metrics, its NaN metrics left out, as the
    backends get them."""
    kept = {k: v.item() for k, v in metrics.items() if not np.isnan(v)}
    return int(metrics["timestep"]), kept


@pytest.mark.parametrize(
    "runs_at_once, indices",
    # Twelve evaluations a seed: side by side, each evaluation's two seeds in
    # their order; one at a time, the first seed's run, then the second's.
    [(None, [0, 1] * 12), (1, [0] * 12 + [1] * 12)],
    ids=["side by side", "one at a time"],
)
def test_each_seeds_evaluations_reach_on_evaluation_and_the_backends_once(
    runs_at_once: Any, indices: list, tmp_path: Any
) -> None:
    """Catches an evaluation reaching on_evaluation or a backend under another
    seed's index or run, twice or not at all, or out of order. One at a time,
    the second seed's index is not its place in its vmap (the first). The
    oracle: the rows train returns, which the program writes itself."""
    make, n_timesteps, every = AGENTS["SAC"]
    path = str(tmp_path / "calls.jsonl")
    seen: list = []
    config = LoggingConfig(
        log_frequency=every,
        backends=(RecordingBackend(path),),
        on_evaluation=lambda metrics, index: seen.append((int(index), metrics)),
    )
    run_ids: list[str] = []
    _, evaluations = make().train(
        seed=SEEDS,
        n_timesteps=n_timesteps,
        num_episode_test=2,
        logging_config=config,
        runs_at_once=runs_at_once,
        on_ids_ready=run_ids.extend,
    )

    assert [index for index, _ in seen] == indices
    calls = fake_wandb.read_calls(path)
    for seed_index, run_id in enumerate(run_ids):
        expected = logged_rows(evaluations, seed_index)
        own = [as_row(metrics) for index, metrics in seen if index == seed_index]
        assert own == expected
        logged = [
            (c["step"], c["metrics"])
            for c in calls
            if c["call"] == "log" and c["run_id"] == run_id
        ]
        assert logged == expected

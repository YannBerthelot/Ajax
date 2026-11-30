"""``benchmarks/suite/publish.py``, which writes the agent benchmark's tables
from its records.

Contract: a cell is the return at the last evaluation of each seed's latest
attempt, shown as mean ± sample standard deviation, and only once every seed
of the run reached the step budget; seeds run in parts are gathered. The
benchmark page carries exactly what the records give, and the performance
page what the timing pass gives. The aggregate scores follow rliable
(Agarwal et al., NeurIPS 2021): DeepMind Control returns over 1000, MinAtar
returns over the game's best mean; the interquartile mean drops a quarter of
the runs (rounded down) at each end; the interval is a 95% percentile
bootstrap that draws seeds within each task; the profile is the fraction of
runs strictly above each threshold.
"""

import json

import numpy as np
import publish
import pytest


def record(seeds, attempt, start, end, returns, budget=4):
    return {
        "seeds": seeds,
        "attempt": attempt,
        "start": start,
        "end": end,
        "budget": budget,
        "eval_steps": list(range(start + 2, end + 1, 2)),
        "returns": returns,
    }


def write(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records))


def test_published_tables_match_the_records():
    """Catches records added or changed without rerunning publish.py, and
    hand edits to the generated tables."""
    runs = publish.read_runs()
    page = publish.PAGE.read_text()
    assert (
        publish.replace_block(page, "benchmark-tables", publish.page_block(runs))
        == page
    )
    performance = publish.PERFORMANCE_PAGE.read_text()
    timing = publish.timing_block(runs, publish.read_timings())
    gain = publish.gain_block(runs, publish.gains(publish.seed_passes()))
    rebuilt = publish.replace_block(performance, "agent-timing", timing)
    assert publish.replace_block(rebuilt, "agent-gain-by-seeds", gain) == performance


def test_score_uses_the_latest_attempt_and_gathers_seeds_run_in_parts(tmp_path):
    """Catches scoring an abandoned first attempt, or dropping the seeds
    that ran in a second file."""
    write(
        tmp_path / "SAC" / "seeds-0-0.jsonl",
        [
            record([0], 0, 0, 2, [[100.0]]),  # abandoned at step 2 of 4
            record([0], 1, 0, 2, [[0.0]]),
            record([0], 1, 2, 4, [[1.0]]),
        ],
    )
    write(tmp_path / "SAC" / "seeds-1-1.jsonl", [record([1], 0, 0, 4, [[5.0, 3.0]])])

    run = publish.read_run("SAC", tmp_path)

    assert run.final.tolist() == [1.0, 3.0]
    # mean 2, sample standard deviation sqrt(((1-2)^2 + (3-2)^2) / 1) = 1.41
    assert publish.table_body(["T"], ["SAC"], {("T", "SAC"): run}, bold=True) == (
        "| T | 2.0 ± 1.4 |"
    )


def test_unfinished_run_has_no_cell(tmp_path):
    """Catches showing a run in progress, whose last evaluation is not the
    end of training."""
    write(
        tmp_path / "SAC" / "seeds-0-9.jsonl", [record([0, 1], 0, 0, 2, [[1.0], [2.0]])]
    )

    assert publish.read_run("SAC", tmp_path) is None


def test_bold_marks_the_best_mean_of_each_row(tmp_path):
    """Catches bolding the wrong agent, e.g. the lowest or the last."""
    write(
        tmp_path / "SAC" / "seeds-0-1.jsonl",
        [record([0, 1], 0, 0, 4, [[0.0, 2.0], [0.0, 4.0]])],
    )
    write(
        tmp_path / "TD3" / "seeds-0-1.jsonl",
        [record([0, 1], 0, 0, 4, [[0.0, 5.0], [0.0, 7.0]])],
    )
    cell = {("T", a): publish.read_run(a, tmp_path) for a in ("SAC", "TD3")}

    assert publish.table_body(["T"], ["SAC", "TD3"], cell, bold=True) == (
        "| T | 3.0 ± 1.4 | **6.0 ± 1.4** |"
    )


def final_run(agent, task, suite, finals):
    return publish.Run(agent, task, suite, np.array([1]), np.array([finals]).T)


def iqm_interval(per_task):
    resampled = publish.stratified_resamples(per_task)
    return publish.interval(publish.interquartile_mean(resampled))


def test_interquartile_mean_drops_the_lowest_and_highest_quarters():
    """Catches a plain mean, or a cut of the wrong size."""
    # Sorted: -50 1 | 2 3 4 5 | 6 100, two cut at each end: (2 + 3 + 4 + 5) / 4.
    assert publish.interquartile_mean(np.array([5, 1, 100, 3, 2, 4, -50, 6.0])) == 3.5
    # Five values: 5 // 4 = 1 dropped at each end, (2 + 4 + 8) / 3.
    middle = publish.interquartile_mean(np.array([16, 1, 8, 2, 4.0]))
    assert middle == pytest.approx(14 / 3)


def test_interval_holds_the_point_estimate():
    """Catches an interval drawn around another statistic."""
    per_task = [np.array([0.1, 0.4, 0.5, 0.9]), np.array([0.2, 0.3, 0.6, 0.8])]
    # Pooled: 0.1 0.2 | 0.3 0.4 0.5 0.6 | 0.8 0.9, so (0.3 + 0.4 + 0.5 + 0.6) / 4.
    point = publish.interquartile_mean(np.concatenate(per_task))
    low, high = iqm_interval(per_task)
    assert point == pytest.approx(0.45)
    assert low < point < high


def test_a_single_value_has_a_zero_width_interval():
    low, high = iqm_interval([np.array([0.7])])
    assert low == high == 0.7


def test_resamples_draw_seeds_within_each_task():
    """Catches resampling the pooled runs: two tasks of constant scores keep
    four zeros and four ones in every draw, (0 + 0 + 1 + 1) / 4 each."""
    low, high = iqm_interval([np.zeros(4), np.ones(4)])
    assert low == high == 0.5


def test_scores_share_one_scale_per_suite():
    """Catches scaling DeepMind Control by its best agent, or MinAtar by its
    best seed, its last agent or the mean of the agents."""
    runs = [
        final_run("SAC", "CheetahRun", "DeepMind Control", [500.0, 700.0]),
        final_run("PQN", "Breakout", "MinAtar", [40.0, 40.0]),  # mean 40, the best
        final_run("DQN", "Breakout", "MinAtar", [10.0, 50.0]),  # mean 30
    ]
    assert publish.score_scales(runs) == {
        ("DeepMind Control", "CheetahRun"): 1000.0,
        ("MinAtar", "Breakout"): 40.0,
    }


def test_profile_counts_the_runs_strictly_above_each_threshold():
    """Catches counting the runs at the threshold, or those below it."""
    fractions = publish.performance_profile(
        np.array([0.1, 0.5, 0.9]), np.array([0.0, 0.5, 0.95])
    )
    np.testing.assert_allclose(fractions, [1.0, 1 / 3, 0.0])


def timing_record(
    machine, timed_steps, exec_s, compile_s, agent="SAC", n_seeds=10, env="CheetahRun"
):
    manifest = {"commit": "abcdef0", "machine": {"cpu": "A CPU"}, "device": "B"}
    record = {"agent": agent, "env": env, "machine": machine}
    record.update({"n_seeds": n_seeds, "timed_steps": timed_steps, "exec_s": exec_s})
    record.update({"compile_s": compile_s, "manifest": manifest})
    return record


def test_timing_table_gives_each_machine_and_the_gpu_gain(tmp_path):
    """Catches the gain inverted, or the machines' columns swapped."""
    # 4,000 steps in 100 s on the CPU, 24,000 on the GPU: 40 and 240 per second.
    write(tmp_path / "cpu.jsonl", [timing_record("cpu", 4000, 100.0, 19.0)])
    write(tmp_path / "gpu.jsonl", [timing_record("gpu", 24000, 100.0, 63.0)])
    runs = [final_run("SAC", "CheetahRun", "DeepMind Control", [1.0])]

    table = publish.timing_block(runs, publish.read_timings(tmp_path))

    assert "| SAC | CheetahRun | 40 | 240 | 6 times | 19 / 63 |" in table.splitlines()


def test_timing_table_writes_a_gain_of_a_hundred_or_more_in_full(tmp_path):
    """Catches scientific notation ("1.1e+02 times") for a large gain."""
    # 100 steps in 100 s on the CPU, 11,000 on the GPU: 1 and 110 per second.
    write(tmp_path / "cpu.jsonl", [timing_record("cpu", 100, 100.0, 19.0)])
    write(tmp_path / "gpu.jsonl", [timing_record("gpu", 11000, 100.0, 63.0)])
    runs = [final_run("SAC", "CheetahRun", "DeepMind Control", [1.0])]

    table = publish.timing_block(runs, publish.read_timings(tmp_path))

    assert "| SAC | CheetahRun | 1 | 110 | 110 times | 19 / 63 |" in table.splitlines()


HALFCHEETAH = "mujoco:HalfCheetah-v5"


def write_pass(directory, seeds, cpu_steps, gpu_steps, agent="SAC", env=HALFCHEETAH):
    """A pass's records: 100 s timed on each machine."""
    records = [
        timing_record(machine, steps, 100.0, 19.0, agent, n_seeds=seeds, env=env)
        for machine, steps in (("cpu", cpu_steps), ("gpu", gpu_steps))
        if steps is not None
    ]
    for record in records:
        write(directory / f"{record['machine']}.jsonl", [record])


def test_gains_divide_the_gpu_by_the_cpu_for_each_number_of_seeds(tmp_path):
    """Catches the gain inverted, passes mixed up, or a pass that one machine
    has not timed counted."""
    # 10 seeds: 40 and 240 per second, 6 times; 50 seeds: 8 and 400, 50 times.
    write_pass(tmp_path, 10, 4000, 24000)
    write_pass(tmp_path / "50-seeds", 50, 800, 40000)
    write_pass(tmp_path / "1-seed", 1, 10000, None)  # no GPU record yet

    found = publish.gains(publish.seed_passes(tmp_path))

    assert found == {
        ("SAC", "Gymnasium MuJoCo"): ("HalfCheetah-v5", {10: 6.0, 50: 50.0})
    }


def test_gains_leave_out_the_benchmarks_cheetah_run(tmp_path):
    """Catches the 10-seed CheetahRun pass, timed for the timing table and the
    benchmark's hours, drawn in the gain by seeds (timed on HalfCheetah)."""
    write_pass(tmp_path, 10, 4000, 24000, env="CheetahRun")

    assert publish.gains(publish.seed_passes(tmp_path)) == {}


def test_gain_table_has_a_column_per_number_of_seeds(tmp_path):
    """Catches the seed counts out of order, or a missing gain left blank."""
    write_pass(tmp_path, 10, 4000, 24000)
    write_pass(tmp_path / "1-seed", 1, 4000, 2000)  # half as fast on the GPU
    write_pass(tmp_path / "50-seeds", 50, 800, 40000, agent="TD3")
    runs = [
        final_run(agent, "CheetahRun", "DeepMind Control", [1.0])
        for agent in ("SAC", "TD3")
    ]

    table = publish.gain_block(runs, publish.gains(publish.seed_passes(tmp_path)))

    dash = publish.DASH
    assert table.splitlines() == [
        "| Agent | Task | 1 seed | 10 seeds | 50 seeds |",
        "|---|---|---:|---:|---:|",
        f"| SAC | HalfCheetah-v5 | 0.5 | 6 | {dash} |",
        f"| TD3 | HalfCheetah-v5 | {dash} | {dash} | 50 |",
    ]


def test_speed_is_the_stretch_beyond_the_second_pilot_where_timed(tmp_path):
    """Catches the timed call's whole time used where the record times the
    stretch beyond the warm pilot, which counts a call's fixed cost."""
    record = timing_record("gpu", 4000, 10.0, 19.0)
    record.update({"stretch_steps": 3000, "stretch_s": 5.0})

    assert publish.steps_per_second(record) == 600.0


def test_timing_sentence_names_each_columns_physics_and_cpu_devices():
    """Catches the two columns' physics swapped, or the CPU's devices left out."""
    records = [
        dict(timing_record("cpu", 1, 1.0, 1.0), physics="jax", devices=4),
        dict(timing_record("gpu", 1, 1.0, 1.0), physics="warp", devices=1),
    ]

    assert publish.setting_sentence(records) == (
        " On CheetahRun, the CPU column runs MJX's pure-JAX physics, the GPU"
        " column runs MuJoCo Warp. The CPU column splits the seeds over 4 JAX"
        " devices, one per core (`JAX_NUM_CPU_DEVICES`)."
    )


def test_timing_table_shows_a_dash_where_the_gpu_has_not_timed_an_agent(tmp_path):
    """Catches a missing GPU record read as a speed, or the row dropped."""
    cpu = [timing_record("cpu", 4000, 100.0, 19.0, agent) for agent in ("SAC", "TD3")]
    write(tmp_path / "cpu.jsonl", cpu)
    write(tmp_path / "gpu.jsonl", [timing_record("gpu", 24000, 100.0, 63.0)])
    runs = [
        final_run(agent, "CheetahRun", "DeepMind Control", [1.0])
        for agent in ("SAC", "TD3")
    ]

    table = publish.timing_block(runs, publish.read_timings(tmp_path))

    dash = publish.DASH
    row = f"| TD3 | CheetahRun | 40 | {dash} | {dash} | 19 / {dash} |"
    assert row in table.splitlines()


def test_timing_table_without_a_gpu_record_has_only_the_cpu_columns(tmp_path):
    """Catches empty GPU columns left in; a speed below one keeps two digits
    (16 steps in 250 s)."""
    write(tmp_path / "cpu.jsonl", [timing_record("cpu", 16, 250.0, 19.0)])
    runs = [final_run("SAC", "CheetahRun", "DeepMind Control", [1.0])]

    table = publish.timing_block(runs, publish.read_timings(tmp_path)).splitlines()

    assert table[:3] == [
        "| Agent | Task | Four CPU cores | Compile s |",
        "|---|---|---:|---:|",
        "| SAC | CheetahRun | 0.064 | 19 |",
    ]


@pytest.mark.parametrize(
    ("machines", "hours", "where"),
    [(["cpu"], 0.25, "four CPU cores"), (["cpu", "gpu"], 1 / 24, "one B")],
)
def test_time_axis_takes_the_gpu_once_timed_there_and_the_cpu_until_then(
    tmp_path, machines, hours, where
):
    """Catches hours read from the other machine, or a label naming it."""
    # 4,000 steps in 100 s on the CPU and 24,000 on the GPU: 40 and 240 per
    # second, so step 36,000 comes at 36,000 / 40 / 3600 = 0.25 h on the CPU
    # and at 36,000 / 240 / 3600 = 1/24 h on the GPU.
    timed_steps = {"cpu": 4000, "gpu": 24000}
    for machine in machines:
        record = timing_record(machine, timed_steps[machine], 100.0, 19.0)
        write(tmp_path / f"{machine}.jsonl", [record])
    run = publish.Run(
        "SAC", "CheetahRun", "DeepMind Control", np.array([0, 36000]), np.zeros((1, 2))
    )

    timed, label = publish.figure_hours([run], publish.read_timings(tmp_path))

    np.testing.assert_allclose(timed["SAC"], [0.0, hours])
    assert label == f"Hours on {where}, from the timing pass on CheetahRun"

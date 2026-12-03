"""``benchmarks/speed/speed_figure.py``, which writes the speed comparison's
tables and the README's sentence from its records.

Contract (benchmarks/speed/README.md): at each seed count a library shows
its fastest way to train that many seeds, from the latest record of each
algorithm, task, library, seed count and device; a library that runs one
process per seed may train ten or fifty seeds one after another, at its
one-seed speed; Ajax's factor is its speed over the fastest other library's
at the same seed count; a family's headline spans its tasks' factors.
"""

import json

import speed_figure


def record(library, seeds, speed, how, algorithm="SAC", device="cpu"):
    return {
        "algorithm": algorithm,
        "task": "Pendulum-v1",
        "library": library,
        "seeds": seeds,
        "device": device,
        "env_steps_per_s": speed,
        "how": how,
    }


def write(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records))


def test_docs_and_readme_match_the_records():
    """Catches records added or changed without rerunning speed_figure.py,
    and hand edits to the generated tables or sentence."""
    speeds = speed_figure.read()
    page = speed_figure.PAGE.read_text()
    block = speed_figure.replace_block(
        page, "speed-by-family", speed_figure.table(speeds)
    )
    full = speed_figure.full_runs_block(speeds)
    block = speed_figure.replace_block(block, "speed-full-runs", full)
    startup = speed_figure.startup_block()
    block = speed_figure.replace_block(block, "speed-startup", startup)
    settings = speed_figure.settings_block()
    assert speed_figure.replace_block(block, "speed-settings", settings) == page
    readme = speed_figure.README.read_text()
    sentence = speed_figure.sentence(speeds)
    assert speed_figure.replace_block(readme, "speed-by-family", sentence) == readme


def test_seeds_one_after_another_when_faster_than_processes_at_once(tmp_path):
    """Catches crediting a process-per-seed library with its ten-process run
    when its seeds one after another (its one-seed speed) are faster, which
    would overstate Ajax's factor."""
    path = tmp_path / "speed.jsonl"
    write(
        path,
        [
            record("SB3", 1, 100.0, "processes"),
            record("SB3", 10, 80.0, "processes"),
            record("Ajax", 10, 400.0, "program"),
        ],
    )
    speeds = speed_figure.read(path)
    assert speeds[("SAC", "Pendulum-v1", "SB3", 10)] == (
        100.0,
        "cpu",
        "one after another",
    )
    assert speed_figure.factor(speeds, "SAC", "Pendulum-v1", 10) == (4.0, "SB3")


def test_four_at_a_time_stands_for_ten_and_fifty_seeds(tmp_path):
    """Catches crediting a process-per-seed library with fifty processes
    crowding four cores when running them four at a time, one per core, is
    faster: 12.5 rounds of four take as long per seed as one round."""
    path = tmp_path / "speed.jsonl"
    write(
        path,
        [
            record("SB3", 1, 100.0, "processes"),
            record("SB3", 4, 380.0, "processes"),
            record("SB3", 50, 250.0, "processes"),
            record("Ajax", 50, 950.0, "program"),
        ],
    )
    speeds = speed_figure.read(path)
    assert speeds[("SAC", "Pendulum-v1", "SB3", 50)] == (380.0, "cpu", "four at a time")
    assert speeds[("SAC", "Pendulum-v1", "SB3", 10)] == (380.0, "cpu", "four at a time")
    assert ("SAC", "Pendulum-v1", "SB3", 4) not in speeds
    assert speed_figure.factor(speeds, "SAC", "Pendulum-v1", 50) == (2.5, "SB3")


def test_a_library_shows_its_faster_device(tmp_path):
    """Catches showing a library on its slower device, at any seed count:
    the GPU's one-seed speed of a process-per-seed library stands for its
    seeds one after another there."""
    path = tmp_path / "speed.jsonl"
    write(
        path,
        [
            record("Ajax", 10, 300.0, "program"),
            record("Ajax", 10, 900.0, "program", device="gpu"),
            record("SBX", 1, 50.0, "processes"),
            record("SBX", 1, 70.0, "processes", device="gpu"),
            record("SBX", 10, 60.0, "processes"),
        ],
    )
    speeds = speed_figure.read(path)
    assert speeds[("SAC", "Pendulum-v1", "Ajax", 10)] == (900.0, "gpu", "one program")
    assert speeds[("SAC", "Pendulum-v1", "SBX", 10)] == (
        70.0,
        "gpu",
        "one after another",
    )


def test_ajax_on_four_cpu_devices_is_kept_beside_one_device(tmp_path):
    """Catches a four-device record replacing the same cell's one-device
    record as if it were a rerun, so a slower four-device run would hide the
    faster way, and catches showing a faster one unnamed."""
    path = tmp_path / "speed.jsonl"
    four = {**record("Ajax", 10, 900.0, "program"), "cpu_devices": 4}
    write(path, [record("Ajax", 10, 300.0, "program"), four])
    assert speed_figure.read(path)[("SAC", "Pendulum-v1", "Ajax", 10)] == (
        900.0,
        "cpu",
        "one program, a device per core",
    )
    write(
        path, [record("Ajax", 10, 300.0, "program"), {**four, "env_steps_per_s": 200.0}]
    )
    assert speed_figure.read(path)[("SAC", "Pendulum-v1", "Ajax", 10)] == (
        300.0,
        "cpu",
        "one program",
    )


def test_the_latest_record_of_a_cell_replaces_the_earlier(tmp_path):
    """Catches a rerun of a cell that leaves the stale record in the table."""
    path = tmp_path / "speed.jsonl"
    write(
        path,
        [
            record("Ajax", 1, 50.0, "program"),
            record("SBX", 1, 100.0, "processes"),
            record("Ajax", 1, 300.0, "program"),
        ],
    )
    speeds = speed_figure.read(path)
    assert speed_figure.factor(speeds, "SAC", "Pendulum-v1", 1) == (3.0, "SBX")


def test_a_family_headline_spans_its_tasks_at_one_seed_count(tmp_path):
    """Catches a headline mixing seed counts, or drawn from one task only."""
    path = tmp_path / "speed.jsonl"
    write(
        path,
        [
            record("Ajax", 10, 300.0, "program"),
            record("SBX", 10, 100.0, "processes"),
            record("Ajax", 10, 100.0, "program", algorithm="TD3"),
            record("SBX", 10, 200.0, "processes", algorithm="TD3"),
            record("Ajax", 50, 9000.0, "program"),  # fifty seeds: its own headline
            record("SBX", 50, 1.0, "processes"),
        ],
    )
    speeds = speed_figure.read(path)
    assert speed_figure.headlines(speeds, 10) == {"SAC and TD3": (0.5, 3.0)}
    assert speed_figure.headlines(speeds, 50) == {"SAC": (9000.0, 9000.0)}


def test_wall_clock_is_every_seeds_steps_at_the_shown_speed(tmp_path):
    """Catches the wall clock taken for one seed, or at another seed count's
    speed: ten seeds of a million steps at 2,000 env steps per second (all
    seeds together) take 5,000 s."""
    path = tmp_path / "speed.jsonl"
    write(
        path,
        [record("Ajax", 10, 2000.0, "program"), record("Ajax", 1, 500.0, "program")],
    )
    speeds = speed_figure.read(path)

    assert speed_figure.wall_clock(speeds, "SAC", "Pendulum-v1", "Ajax", 10) == 5000.0
    assert speed_figure.wall_clock(speeds, "SAC", "Pendulum-v1", "SB3", 10) is None


def test_table_writes_ajax_over_the_library_as_one_ratio():
    """Catches a ratio inverted (the library over Ajax) or rounded past its
    meaning: whole numbers from 10, one decimal below, so 0.67 stays 0.7."""
    assert speed_figure.times(45.2) == "45\u00d7"
    assert speed_figure.times(2.04) == "2.0\u00d7"
    assert speed_figure.times(1 / 1.5) == "0.7\u00d7"
    assert speed_figure.times(1.03) == "1.0\u00d7"


def test_table_rows_divide_ajax_by_each_library_at_as_many_seeds(tmp_path):
    """Catches the ratio inverted, a seed count mixed up, or a library with no
    record given a row."""
    path = tmp_path / "speed.jsonl"
    write(
        path,
        [
            record("Ajax", 10, 1800.0, "program"),
            record("SB3", 10, 900.0, "processes"),
        ],
    )
    rows = speed_figure.table_rows(speed_figure.read(path))

    sac = [row for row in rows if row[:2] == ("SAC", "Pendulum-v1")]
    assert sac == [("SAC", "Pendulum-v1", "SB3", [None, 2.0, None])]


def test_ajax_on_each_physics_at_its_faster_device(tmp_path):
    """Catches pure JAX on the GPU taking Warp's place as the speed Ajax is
    shown with, or MJX's line not taking its faster device (here the CPU)."""
    path = tmp_path / "speed.jsonl"
    warp = dict(
        record("Ajax", 10, 5000.0, "program", device="gpu"), physics="MJX, warp"
    )
    gpu_jax = dict(
        record("Ajax", 10, 1000.0, "program", device="gpu"), physics="MJX, jax"
    )
    cpu_jax = dict(record("Ajax", 10, 1500.0, "program"), physics="MJX, jax")
    write(path, [warp, gpu_jax, cpu_jax])

    shown = speed_figure.read(path)[("SAC", "Pendulum-v1", "Ajax", 10)]
    assert shown == (5000.0, "gpu", "one program")
    physics = speed_figure.by_physics(path)
    assert physics[("SAC", "Pendulum-v1", "Ajax", 10, "Warp")] == (5000.0, "gpu")
    assert physics[("SAC", "Pendulum-v1", "Ajax", 10, "MJX")] == (1500.0, "cpu")


def test_full_run_is_set_against_its_projection_and_its_early_pace(tmp_path):
    """Catches the projection taken for one seed, minutes mixed with seconds,
    or the pace ratio not set over ten times the early stretch."""
    path = tmp_path / "speed.jsonl"
    write(path, [record("Ajax", 10, 2000.0, "program")])  # 10 x 1M / 2,000 = 5,000 s
    speeds = speed_figure.read(path)
    # Ticks: 1% at t=100 s, 10% at t=190 s (90 s for 9%), 100% at t=1,180 s
    # (1,080 s for 99%, against 11 x 90 = 990 s at the early pace).
    ticks = [(100.0, 0.01), (190.0, 0.1), (1180.0, 1.0)]
    run = {
        "algorithm": "SAC",
        "task": "Pendulum-v1",
        "seeds": 10,
        "launch": 40.0,
        "ended": 1240.0,
        "ticks": ticks,
    }

    seeds, projected, measured, pace = speed_figure.full_run_row(speeds, run)

    assert (seeds, projected, measured) == (10, 5000 / 60, 1200 / 60)
    assert abs(pace - 1080 / 990) < 1e-12


def test_tasks_timed_only_against_octax_share_one_panel_a_row_per_algorithm():
    """Catches octax's one-row panels drawn apart again, an algorithm's row
    under the wrong one, or the shared panel placed among the others: it
    comes after every algorithm's own panels."""
    speeds = {
        ("SAC", "Pendulum-v1", "Ajax", 1): (20.0, "gpu", "one program"),
        ("SAC", "Pendulum-v1", "SB3", 1): (10.0, "cpu", "one process"),
        ("PPO", "octax:brix", "Ajax", 1): (30.0, "gpu", "one program"),
        ("PPO", "octax:brix", "octax", 1): (10.0, "gpu", "one program"),
        ("PQN", "octax:brix", "Ajax", 1): (40.0, "gpu", "one program"),
        ("PQN", "octax:brix", "octax", 1): (20.0, "gpu", "one program"),
    }
    panels = speed_figure.table_panels(speeds)

    assert [title for title, _ in panels] == [
        "SAC \u00b7 Pendulum-v1",
        "octax:brix \u00b7 against octax",
    ]
    assert panels[1][1] == [("PPO", [3.0, None, None]), ("PQN", [2.0, None, None])]

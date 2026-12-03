"""Draws the speed comparison's figure and writes its tables from the records.

usage: uv run python benchmarks/speed/speed_figure.py

At each seed count, a library shows its fastest way to train that many
seeds, the device named: four CPU cores or one NVIDIA L40S. A record is the
latest of its algorithm, task, library, seed count and device in
results/speed.jsonl. A library that runs one process per seed trains ten or
fifty seeds as that many processes at once (on the CPU), four at a time
(on the CPU, one per core: 2.5 or 12.5 rounds at its four-process speed) or
one after another, at its one-seed speed: it shows the fastest. Ajax's factor is its
speed over the fastest other library's at the same seed count, and a
family's headline runs from its lowest to its highest task. The figure goes
to docs/guide/performance-figures/; the headlines, the table and the
settings go between markers in docs/guide/performance.md, the headline
sentence into the README. tests/benchmarks/test_speed.py checks that they
match the records.
"""

import itertools
import json
import math
import pathlib
import re
import textwrap

import speed_specs as specs

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RECORDS = HERE / "results" / "speed.jsonl"
PAGE = ROOT / "docs" / "guide" / "performance.md"
README = ROOT / "README.md"
FIGURE = ROOT / "docs" / "guide" / "performance-figures" / "speed-by-family.svg"
FULL_RUNS = HERE / "results" / "full-runs.jsonl"
STARTUP = HERE / "results" / "startup.jsonl"
CLOCK_FIGURE = FIGURE.with_name("time-to-train-by-family.svg")
TABLE_FIGURE = FIGURE.with_name("speed-vs-each-library.svg")
#: Steps per seed of the run the time figure shows.
RUN_STEPS = 1_000_000
#: The README's bar figures show one task a family (the performance page
#: shows every task): (algorithm, task).
README_CELLS = (
    ("SAC", "HalfCheetah-v5"),
    ("PPO", "Breakout-MinAtar"),
    ("DQN", "CartPole-v1"),
    ("PQN", "octax:brix"),
)
#: The gain figure's ticks: how many times a library's one-seed speed.
GAIN_TICKS = (0.5, 1, 3, 10, 30, 100)
#: The time figure's ticks: seconds and their labels.
CLOCK_TICKS = {
    1: "1 s",
    10: "10 s",
    60: "1 min",
    600: "10 min",
    3600: "1 h",
    36000: "10 h",
    360000: "100 h",
}
#: Within this factor of each other, the table calls two speeds the same.
AS_FAST = 1.05
DASH = "\u2013"
RECORDS_URL = "https://github.com/YannBerthelot/Ajax/blob/main/benchmarks/speed/results/speed.jsonl"
PAGE_URL = "https://yannberthelot.github.io/Ajax/latest/guide/performance/#against-other-libraries"
#: Ajax in the benchmark figures' blue, every other library in grey: each
#: line is labelled, so colour only singles Ajax out (seven hues cannot all
#: be told apart, side by side, by colour-blind readers).
AJAX, OTHER, MUTED = "#2a78d6", "#5f5e5a", "#8a8984"
DEVICES = {"cpu": "four CPU cores", "gpu": "one L40S"}


def records(path: pathlib.Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def pure_jax_on_gpu(record: dict) -> bool:
    """A record of MJX's pure JAX on the GPU, where the faster Warp is what a
    library is shown with (speed_specs.mjx_impl)."""
    return record["device"] == "gpu" and record.get("physics", "").endswith(", jax")


def by_physics(path: pathlib.Path = RECORDS) -> dict:
    """(algorithm, task, library, seeds, physics) -> (env steps per second,
    device) of MuJoCo records: the library's faster device for each physics,
    "Warp" (MuJoCo Warp, a GPU only) or "MJX" (MJX's pure JAX), from the
    latest record of each device and CPU device count."""
    latest = {}
    for r in records(path):
        physics = r.get("physics", "")
        if not physics.startswith("MJX"):
            continue
        name = "Warp" if physics.endswith("warp") else "MJX"
        cell = (r["algorithm"], r["task"], r["library"], r["seeds"], name)
        latest[(*cell, r["device"], r.get("cpu_devices", 1))] = (
            r["env_steps_per_s"],
            r["device"],
        )
    found: dict = {}
    for key, value in latest.items():
        cell = key[:5]
        if cell not in found or value[0] > found[cell][0]:
            found[cell] = value
    return found


def read(path: pathlib.Path = RECORDS) -> dict:
    """(algorithm, task, library, seeds) -> (steps per second, device, how):
    the library's fastest way to train that many seeds."""
    latest = {}
    for r in records(path):
        if pure_jax_on_gpu(r):  # beside Warp in the time figure only
            continue
        devices = r.get("cpu_devices", 1)
        latest[
            (r["algorithm"], r["task"], r["library"], r["seeds"], r["device"], devices)
        ] = r
    options: dict = {}
    for (algorithm, task, library, seeds, device, devices), r in latest.items():
        more = specs.SEEDS[1:]
        if r["how"] == "program":
            shown = [
                (seeds, "one program" + (", a device per core" if devices > 1 else ""))
            ]
        elif seeds == 1:  # seeds one after another run at the one-seed speed
            shown = [(1, "one process")] + [(n, "one after another") for n in more]
        elif seeds == specs.ROUND:  # ten or fifty seeds in rounds of four
            shown = [(n, "four at a time") for n in more]
        else:
            shown = [(seeds, f"{seeds} processes at once")]
        for count, how in shown:
            options.setdefault((algorithm, task, library, count), []).append(
                (r["env_steps_per_s"], device, how)
            )
    return {key: max(found) for key, found in options.items()}


def cells() -> list[tuple[str, str, str]]:
    """(family, algorithm, task), in the figure's order."""
    return [
        (family, algorithm, task)
        for family, algorithms in specs.FAMILIES.items()
        for algorithm in algorithms
        for task in specs.TASKS[algorithm]
    ]


def factor(speeds: dict, algorithm: str, task: str, seeds: int):
    """Ajax's speed over the fastest other library's, and that library."""
    others = {
        library: speeds[(algorithm, task, library, seeds)][0]
        for library in specs.LIBRARIES[algorithm]
        if library != "Ajax" and (algorithm, task, library, seeds) in speeds
    }
    ajax = speeds.get((algorithm, task, "Ajax", seeds))
    if ajax is None or not others:
        return None, None
    best = max(others, key=others.get)
    return ajax[0] / others[best], best


def number(x: float) -> str:
    return f"{x:,.0f}" if x >= 100 else f"{x:.3g}"


def extremes(speeds: dict, seeds: int) -> dict:
    """The family's algorithms (its label) -> their lowest and highest
    (factor, library, algorithm, task) at ``seeds``."""
    found: dict = {}
    for family, algorithm, task in cells():
        ratio, best = factor(speeds, algorithm, task, seeds)
        if ratio is not None:
            found.setdefault(family, []).append((ratio, best, algorithm, task))
    out = {}
    for group in found.values():
        label = " and ".join(dict.fromkeys(cell[2] for cell in group))
        out[label] = (min(group), max(group))
    return out


def headlines(speeds: dict, seeds: int = 10) -> dict:
    """Family -> (lowest, highest) factor over its tasks at ``seeds``."""
    return {f: (low[0], high[0]) for f, (low, high) in extremes(speeds, seeds).items()}


def span(low: float, high: float) -> str:
    if f"{low:.1f}" == f"{high:.1f}":
        return f"{low:.1f}"
    return f"{low:.1f} to {high:.1f}"


def entry(value: tuple) -> str:
    speed, device, how = value
    return f"{number(speed)} ({DEVICES[device]}, {how})"


def table(speeds: dict, path: pathlib.Path = RECORDS) -> str:
    lines = []
    for seeds in specs.SEEDS[1:]:
        found = extremes(speeds, seeds)
        if not found:
            continue
        lines += [
            f"With {seeds} seeds, against the fastest other library on each task,"
            " each library on its faster device, Ajax trains at:",
            "",
        ]
        for label, (low, high) in found.items():
            ends = [
                f"{r:.1f} times {lib}'s speed ({a}, {t})"
                for r, lib, a, t in (low, high)
            ]
            lines.append(
                f"- **{label}**: "
                + (ends[0] if low == high else f"{ends[0]} to {ends[1]}")
            )
        lines.append("")
    lines += [
        "| Algorithm | Task | Seeds | Ajax (env steps/s, all seeds together)"
        " | Fastest other (env steps/s, all seeds together)"
        " | Ajax ÷ fastest other (above 1: Ajax faster) |",
        "|---|---|---:|---|---|---:|",
    ]
    for _, algorithm, task in cells():
        for seeds in specs.SEEDS:
            ratio, best = factor(speeds, algorithm, task, seeds)
            if ratio is None:
                continue
            ajax = entry(speeds[(algorithm, task, "Ajax", seeds)])
            other = entry(speeds[(algorithm, task, best, seeds)])
            lines.append(
                f"| {algorithm} | {task} | {seeds} | {ajax} | {best}, {other} | {ratio:.2f} |"
            )
    machines = {
        (r["manifest"]["machine"]["cpu"], r["manifest"]["machine"]["gpu"])
        for r in records(path)
    }
    cpus = sorted({cpu for cpu, _ in machines})
    gpus = sorted({gpu for _, gpu in machines if gpu})
    where = f" on four cores of an {' and '.join(cpus)}" if cpus else ""
    where += f" or one {' and '.join(gpus)}" if gpus else ""
    lines.append(
        "\nEnvironment steps per second over every seed together, from a"
        f" stretch of training once the updates run{where}"
        f" ([records]({RECORDS_URL}))."
    )
    return "\n".join(lines)


#: The settings table's rows: a setting and how to show its value.
LABELS = {
    "n_envs": "Environments per seed",
    "n_steps": "Rollout steps per environment",
    "n_epochs": "Epochs per rollout",
    "n_minibatches": "Minibatches per epoch",
    "batch_size": "Batch size",
    "buffer_size": "Replay buffer",
    "updates_per_step": "Updates per environment step",
    "train_frequency": "Environment steps per update",
    "target_update": "Environment steps per target copy",
    "learning_starts": "Updates start after",
    "cnn": "Convolution before the hidden layers",
    "hidden": "Hidden layers",
    "activation": "Activation",
    "layer_norm": "Layer norm",
    "learning_rate": "Learning rate",
    "gamma": "Discount",
    "tau": "Target smoothing",
    "policy_delay": "Policy delay",
    "target_noise": "Target noise (clip)",
    "exploration_noise": "Exploration noise",
    "epsilon": "Epsilon (final, decay share)",
    "gae_lambda": "GAE lambda",
    "q_lambda": "Q(lambda)",
    "clip_range": "Clip range",
    "ent_coef": "Entropy coefficient",
    "max_grad_norm": "Gradient norm clip",
    "normalize": "Observation and reward normalisation",
}


#: The settings table's name for each network's convolution.
CNNS = {"minatar": "16 channels, 3x3", "octax": "32, 64, 64 channels; 8x4, 4x4, 3x3"}


def shown(key: str, s: dict) -> str:
    value = s.get(key)
    if value is None:
        return ""
    if key == "cnn":
        return CNNS[value]
    if key == "hidden":
        return "-".join(map(str, value))
    if key == "epsilon":
        return f"{value[0]:g} to {value[1]:g} ({value[2]:.0%})"
    if key == "target_noise":
        return f"{value:g} ({s['target_noise_clip']:g})"
    if isinstance(value, bool):
        return "yes" if value else "no"
    return (
        f"{value:,}"
        if isinstance(value, int)
        else f"{value:g}"
        if isinstance(value, float)
        else str(value)
    )


def settings_block() -> str:
    """Every algorithm's settings, and what a library keeps of its own."""
    columns = [(a, t) for a in specs.TASKS for t in specs.TASKS[a]]
    columns = [
        c for c in columns if not (c[0] in ("SAC", "TD3") and c[1] != "Pendulum-v1")
    ]
    algorithms = [a for a, _ in columns]
    names = [f"{a}, {t}" if algorithms.count(a) > 1 else a for a, t in columns]
    lines = [
        "| Setting | " + " | ".join(names) + " |",
        "|---" * (len(columns) + 1) + "|",
    ]
    for key, label in LABELS.items():
        cells = [shown(key, specs.settings(a, t)) for a, t in columns]
        if any(cells):
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines.append("")
    lines += [
        f"- {library}'s {a}: {text}." for (a, library), text in specs.EXCEPTIONS.items()
    ]
    return "\n".join(lines)


def sentence(speeds: dict) -> str:
    """The README's line: each family's range of factors per seed count."""
    parts = []
    for seeds in specs.SEEDS[1:]:
        heads = headlines(speeds, seeds)
        each = [f"{label} {span(*heads[label])} times" for label in heads]
        if each:
            parts.append(f"with {seeds} seeds, " + ", ".join(each))
    if not parts:
        return ""
    return (
        "Ajax's speed over the fastest other library on each task, each library"
        " on its faster device (four CPU cores or one NVIDIA L40S): "
        + "; ".join(parts)
        + ". On HalfCheetah, Ajax, Brax and PureJaxRL step MuJoCo Warp on the GPU"
        " and MJX's pure JAX on the CPU, the others C MuJoCo; on Breakout-MinAtar,"
        " the JAX libraries step gymnax's port and the others MinAtar's NumPy original"
        f" ([figure and settings]({PAGE_URL}))."
    )


def spread(values: list[float], gap: float) -> list[float]:
    """``values`` pushed apart to ``gap`` at least, in their order."""
    order = sorted(range(len(values)), key=values.__getitem__)
    out = list(values)
    for previous, index in itertools.pairwise(order):
        out[index] = max(out[index], out[previous] + gap)
    return out


#: The README's figures: as wide as its text column at full screen, 838 px
#: on github.com in a 1920 px window. A browser shows an SVG at 4/3 px a
#: point and never enlarges it past that, so at this width a point size
#: renders at 4/3 of it: 10.5 pt at 14 px, near the README's 16 px body text.
#: A table cell takes 10 pt: eight cells of "105\u00d7 faster" then fit a band.
README_WIDTH = 838 * 72 / 96 / 72
README_TEXT = 11.5
README_SMALL = 10.5
README_CELL = 10


def panel_grid(
    plt, panels: int, columns: int = 4, width: float = 12, row_height: float = 3.3
):
    """A figure of ``columns`` panels a row for ``panels`` panels, the unused
    ones of the last row hidden."""
    rows = -(-panels // columns)
    figure, axes = plt.subplots(
        rows, columns, figsize=(width, row_height * rows), sharex=True, squeeze=False
    )
    for axis in axes.flat[panels:]:
        axis.set_visible(False)
    return figure, axes


def pyplot():
    """matplotlib's pyplot, styled for the speed figures (no date or random
    ids in the SVG, so a rerun on the same records writes the same file)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 8,
            # Fallbacks in the SVG for a browser without DejaVu Sans.
            "font.family": "sans-serif",
            "svg.hashsalt": "ajax",
            "svg.fonttype": "none",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    return plt


def plot_library(axis, points: list, ajax: bool) -> str:
    """One library's line through (seeds, value, device) points, its markers
    filled where it ran on the GPU, hollow on the CPU; returns its colour."""
    colour = AJAX if ajax else OTHER
    xs = [seeds for seeds, _, _ in points]
    ys = [value for _, value, _ in points]
    axis.plot(
        xs,
        ys,
        color=colour,
        linewidth=2 if ajax else 1,
        alpha=0.8,
        zorder=3 if ajax else 2,
    )
    for x, y, device in points:
        face = colour if device == "gpu" else "white"
        axis.plot(
            x,
            y,
            "o",
            markersize=4.5,
            color=colour,
            markerfacecolor=face,
            markeredgewidth=1.1,
            zorder=4 if ajax else 3,
        )
    return colour


def label_ends(axis, ends: list, gap: float = 0.075, fontsize: float = 7) -> None:
    """Each line's (x, log10 y, label, colour) written past its end, pushed
    apart by gap (a share of the axis) so labels do not overlap, the y axis
    stretched to fit them."""
    low, high = (math.log10(v) for v in axis.get_ylim())
    placed = spread([y for _, y, _, _ in ends], gap * (high - low))
    for (x, end, name, colour), y in zip(ends, placed, strict=True):
        # A label pushed off its line's end gets a leader line back to it.
        leader = {
            "arrowstyle": "-",
            "color": colour,
            "linewidth": 0.5,
            "shrinkB": 4,
        }
        axis.annotate(
            name,
            (x, 10**end),
            xytext=(x * 1.3, 10**y),
            va="center",
            fontsize=fontsize,
            color=colour,
            arrowprops=leader if abs(y - end) > 0.02 * (high - low) else None,
        )
    axis.set_ylim(10**low, 10 ** max(high, max(placed, default=high) + 0.05))


def seed_axis(axis) -> None:
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xticks(specs.SEEDS, [str(s) for s in specs.SEEDS])
    axis.minorticks_off()
    axis.set_xlim(0.7, 400)


def device_keys(plt) -> list:
    return [
        plt.Line2D([], [], color=AJAX, linewidth=2, label="Ajax"),
        plt.Line2D([], [], color=OTHER, linewidth=1, label="other libraries"),
        plt.Line2D([], [], marker="o", linestyle="", color=OTHER, label="one L40S"),
        plt.Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            color=OTHER,
            markerfacecolor="white",
            label="four CPU cores",
        ),
    ]


def library_name(task: str, library: str, device: str | None = None) -> str:
    """The library's label, with its physics on HalfCheetah. The JAX libraries
    step MuJoCo Warp ("Warp") on the GPU and MJX's pure JAX ("MJX") on the
    CPU; without a device their physics goes unnamed."""
    physics = specs.physics(task, library)
    if physics == "MJX":
        physics = {"gpu": "Warp", "cpu": "MJX"}.get(device, "")
    return library + (f" ({physics})" if physics else "")


def timed_cells(speeds: dict) -> list:
    """The (algorithm, task) panels in the figures' order, of the tasks with a
    record: a task added to the specs shows once it has been timed."""
    return [
        (algorithm, task)
        for _, algorithm, task in cells()
        if any(key[:2] == (algorithm, task) for key in speeds)
    ]


def draw(speeds: dict, path: pathlib.Path = FIGURE) -> None:
    """A panel per algorithm and task: each library's fastest speed against
    the number of seeds, filled where it ran on the GPU, hollow on the CPU."""
    plt = pyplot()
    panels = timed_cells(speeds)
    figure, axes = panel_grid(plt, len(panels))
    for (algorithm, task), axis in zip(panels, axes.flat, strict=False):
        ends = []
        for library in specs.LIBRARIES[algorithm]:
            points = [
                (seeds, *speeds[(algorithm, task, library, seeds)][:2])
                for seeds in specs.SEEDS
                if (algorithm, task, library, seeds) in speeds
            ]
            if not points:
                continue
            colour = plot_library(axis, points, library == "Ajax")
            x, y, device = points[-1]
            ends.append((x, math.log10(y), library_name(task, library, device), colour))
        seed_axis(axis)
        label_ends(axis, ends)
        factors = []
        for seeds in specs.SEEDS[1:]:
            ratio, _ = factor(speeds, algorithm, task, seeds)
            if ratio is not None:
                factors.append(f"{ratio:.1f}x at {seeds}")
        title = f"{algorithm}, {task}"
        axis.set_title(title, fontsize=8.5, loc="left", fontweight="bold", pad=14)
        if factors:
            axis.text(
                0.0,
                1.0,
                "Ajax: " + ", ".join(factors) + " seeds",
                transform=axis.transAxes,
                fontsize=7,
                color=AJAX,
                va="bottom",
            )
        axis.grid(axis="y", color="#e5e4e0", linewidth=0.6)
        axis.set_axisbelow(True)
    for axis in axes[-1]:
        axis.set_xlabel("Seeds")
    for axis in axes[:, 0]:
        axis.set_ylabel("Environment steps per second, all seeds")
    figure.legend(
        handles=device_keys(plt),
        loc="upper right",
        ncol=4,
        frameon=False,
        labelcolor=MUTED,
    )
    figure.text(
        0.01,
        0.985,
        "Above each panel: Ajax's speed over the fastest other"
        " library's, with as many seeds",
        fontsize=7.5,
        color=AJAX,
        va="top",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.95), h_pad=2.5)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, metadata={"Date": None})


def wall_clock(speeds: dict, algorithm: str, task: str, library: str, seeds: int):
    """Seconds to train every seed for RUN_STEPS steps at the library's shown
    speed with that many seeds (its faster way), or None without a record."""
    shown = speeds.get((algorithm, task, library, seeds))
    if shown is None:
        return None
    return seeds * RUN_STEPS / shown[0]


def clock(seconds: float) -> str:
    """A wall clock as the time figure writes it: 45 s, 27 min, 1.4 h."""
    if seconds < 60:
        return f"{seconds:.0f} s"
    if seconds < 3600:
        return f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:.2g} h"


def verdict(ratio: float) -> str:
    """Ajax's speed over a library's in words: 45 times faster, 1.5 times
    slower (with the multiplication sign), or as fast within AS_FAST."""
    if 1 / AS_FAST < ratio < AS_FAST:
        return "as fast"
    times = ratio if ratio > 1 else 1 / ratio
    number = f"{times:.0f}" if times >= 10 else f"{times:.1f}"
    return f"{number}\u00d7 {'faster' if ratio > 1 else 'slower'}"


def table_rows(speeds: dict) -> list:
    """(algorithm, task, library, Ajax's speed over the library's at each
    seed count or None), for every library with a record in the cell."""
    rows = []
    for _, algorithm, task in cells():
        for library in specs.LIBRARIES[algorithm]:
            if library == "Ajax":
                continue
            ratios = []
            for seeds in specs.SEEDS:
                ajax = speeds.get((algorithm, task, "Ajax", seeds))
                theirs = speeds.get((algorithm, task, library, seeds))
                ratios.append(ajax[0] / theirs[0] if ajax and theirs else None)
            if any(ratio is not None for ratio in ratios):
                rows.append((algorithm, task, library, ratios))
    return rows


#: The time figure and the table in two themes, each its own file, which the
#: README and the docs pick by the reader's colour scheme.
THEMES = {
    "light": {
        "ground": "#f6f8fb",
        "grid": "#dfe5ee",
        "text": "#0f172a",
        "muted": "#4b5a70",
        "accent": "#0369a1",
        "others": ("#5b6b82", "#3f4d61", "#77869c"),
        "faster": ("#e3f5f1", "#7fcfc0"),
        "slower": ("#fbe9e5", "#f0a594"),
        "same": "#e6eaf0",
        # The README's bars with 1, 10 and 50 seeds, lightest to darkest.
        "accent_steps": ("#bfe0f3", "#5fa8d3", "#0369a1"),
        "other_steps": ("#dde3ec", "#a8b3c4", "#5b6b82"),
    },
    "dark": {
        "ground": "#0b1120",
        "grid": "#1c2638",
        "text": "#e6ebf2",
        "muted": "#93a1b5",
        "accent": "#38bdf8",
        "others": ("#8794a8", "#a4b0c1", "#6f7d92"),
        "faster": ("#123734", "#196b5f"),
        "slower": ("#3a1f22", "#87403a"),
        "same": "#1d2533",
        "accent_steps": ("#0e3a55", "#1d7fb8", "#38bdf8"),
        "other_steps": ("#1e2838", "#4b5a70", "#8794a8"),
    },
}
#: Each other library's line: (dash pattern, marker), so colour is not the
#: only cue.
LIBRARY_LINES = {
    "SB3": ((0, (4, 2)), "s"),
    "SBX": ((0, (1, 1.6)), "^"),
    "CleanRL": ((0, (6, 2, 1, 2)), "D"),
    "Brax": ((0, (2, 1.2)), "v"),
    "PureJaxRL": ((0, (8, 2.5)), "P"),
    "purejaxql": ((0, (3, 1, 1, 1)), "X"),
}


def theme_style(theme: dict, size: float = 7.5) -> dict:
    """matplotlib settings for a theme: its ground and inks, no frame, no
    tick marks, a clean sans."""
    return {
        "figure.facecolor": theme["ground"],
        "axes.facecolor": theme["ground"],
        "savefig.facecolor": theme["ground"],
        "text.color": theme["text"],
        "axes.labelcolor": theme["muted"],
        "xtick.color": theme["muted"],
        "ytick.color": theme["muted"],
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        # DejaVu Sans, which the layout is measured in, then the fallbacks a
        # browser without it has (matplotlib writes the list into the SVG).
        "font.family": "sans-serif",
        "font.size": size,
    }


def tracked(text: str) -> str:
    """text with a hair space between its letters: the panel titles' slight
    letter spacing, which matplotlib has no setting for."""
    return "\u200a".join(text)


def themed_line(axis, points: list, theme: dict, library: str, index: int, dashes=None):
    """One library's line through (seeds, value, device) points: Ajax in the
    accent (solid unless dashes says otherwise), each other in a slate tone
    with its dash and marker; markers filled on the GPU, hollow on the CPU.
    Returns the line's colour."""
    ajax = library == "Ajax"
    colour = theme["accent"] if ajax else theme["others"][index % len(theme["others"])]
    style, marker = (
        ("-", "o") if ajax else LIBRARY_LINES.get(library, ((0, (4, 2)), "o"))
    )
    dashes = dashes or style
    xs = [seeds for seeds, _, _ in points]
    ys = [value for _, value, _ in points]
    axis.plot(
        xs,
        ys,
        color=colour,
        linestyle=dashes,
        linewidth=1.6 if ajax else 1.0,
        zorder=4 if ajax else 2,
    )
    for x, y, device in points:
        axis.plot(
            x,
            y,
            marker=marker,
            markersize=4 if ajax else 3.4,
            color=colour,
            markerfacecolor=colour if device == "gpu" else theme["ground"],
            markeredgewidth=1.0,
            linestyle="",
            zorder=5 if ajax else 3,
        )
    return colour


def themed_axes(
    axis,
    theme: dict,
    title: str,
    subtitle: str,
    size: float = 7.5,
    subtitle_size: float = 7,
    spaced: bool = True,
) -> None:
    """A panel's grid, its title (letter-spaced unless spaced is False, where
    a panel is narrow), and its subtitle lines between the two."""
    axis.grid(axis="both", color=theme["grid"], linewidth=0.5)
    axis.set_axisbelow(True)
    lines = subtitle.count("\n") + 1 if subtitle else 0
    axis.set_title(
        tracked(title) if spaced else title,
        fontsize=size,
        loc="left",
        color=theme["text"],
        pad=6 + 1.35 * subtitle_size * lines,
    )
    if subtitle:
        axis.text(
            0.0,
            1.0,
            subtitle,
            transform=axis.transAxes,
            fontsize=subtitle_size,
            color=theme["accent"],
            va="bottom",
        )


def compact_times(seconds: list) -> str:
    """Wall clocks as the time figure's panels list them, the unit written
    once where they share it: "26 / 30 / 54 min", else "9 s / 28 s / 1 min"."""
    parts = [clock(s).split(" ") for s in seconds]
    if len({unit for _, unit in parts}) == 1:
        return " / ".join(value for value, _ in parts) + " " + parts[0][1]
    return " / ".join(" ".join(part) for part in parts)


def draw_wall_clock(
    speeds: dict,
    theme_name: str = "light",
    path: pathlib.Path | None = None,
    physics: dict | None = None,
) -> None:
    """A panel per algorithm and task, a line per library: the wall clock to
    train every seed for RUN_STEPS steps against the number of seeds, at its
    faster device. Where Ajax has MuJoCo records (by_physics), two lines for
    it: MuJoCo Warp (solid) and MJX's pure JAX (dashed), each on its faster
    device. Ajax's times above each panel."""
    theme = THEMES[theme_name]
    path = path or CLOCK_FIGURE.with_name(f"time-to-train-by-family-{theme_name}.svg")
    if physics is None:
        physics = by_physics()
    plt = pyplot()
    with plt.rc_context(theme_style(theme, README_SMALL)):
        panels = timed_cells(speeds)
        figure, axes = panel_grid(
            plt, len(panels), columns=3, width=README_WIDTH, row_height=3.15
        )
        for (algorithm, task), axis in zip(panels, axes.flat, strict=False):
            split = {}
            for name in ("Warp", "MJX"):
                points = []
                for seeds in specs.SEEDS:
                    found = physics.get((algorithm, task, "Ajax", seeds, name))
                    if found is not None:
                        points.append((seeds, seeds * RUN_STEPS / found[0], found[1]))
                if points:
                    split[name] = points
            ends, others, times = [], 0, []
            for library in specs.LIBRARIES[algorithm]:
                if library == "Ajax" and split:
                    continue
                points = []
                for seeds in specs.SEEDS:
                    seconds = wall_clock(speeds, algorithm, task, library, seeds)
                    if seconds is not None:
                        device = speeds[(algorithm, task, library, seeds)][1]
                        points.append((seeds, seconds, device))
                if not points:
                    continue
                colour = themed_line(axis, points, theme, library, others)
                if library == "Ajax":
                    times.append(compact_times([s for _, s, _ in points]))
                else:
                    others += 1
                # The name alone, to fit beside a third of the page: the key
                # says which physics each library steps.
                x, y, device = points[-1]
                ends.append((x, math.log10(y), library, colour))
            for name, points in split.items():
                dashes = "-" if name == "Warp" else (0, (3, 2))
                colour = themed_line(axis, points, theme, "Ajax", 0, dashes=dashes)
                times.append(f"{name} " + compact_times([s for _, s, _ in points]))
                x, y, _ = points[-1]
                ends.append((x, math.log10(y), f"Ajax {name}", colour))
            seed_axis(axis)
            label_ends(axis, ends, gap=0.11, fontsize=README_SMALL - 0.5)
            low, high = axis.get_ylim()
            ticks = [tick for tick in CLOCK_TICKS if low <= tick <= high]
            axis.set_yticks(ticks, [CLOCK_TICKS[tick] for tick in ticks])
            axis.minorticks_off()
            # "Ajax" once: a second line is Ajax on the other physics.
            subtitle = "\n".join(["Ajax " + times[0], *times[1:]]) if times else ""
            themed_axes(
                axis,
                theme,
                f"{algorithm} \u00b7 {task}",
                subtitle,
                README_TEXT,
                subtitle_size=README_SMALL - 0.5,
                spaced=False,
            )
        for axis in axes[-1]:
            axis.set_xlabel("seeds trained together")
        for axis in axes[:, 0]:
            axis.set_ylabel(f"time for {RUN_STEPS:,} steps a seed")
        key = (
            "\u25cf filled: one NVIDIA L40S      \u25cb hollow: four CPU cores\n"
            "On HalfCheetah, the JAX libraries step MuJoCo Warp on the GPU and MJX's"
            " pure JAX on the CPU,\nSB3, SBX and CleanRL C MuJoCo; Ajax solid on Warp,"
            " dashed on MJX, each on its faster device"
        )
        figure.text(
            0.01,
            0.01,
            key,
            fontsize=README_SMALL,
            color=theme["muted"],
            va="bottom",
            linespacing=1.6,
        )
        key_inches = 3 * README_SMALL * 1.6 / 72 + 0.15
        bottom = key_inches / figure.get_figheight()
        # Room right of each panel for its end labels.
        figure.tight_layout(rect=(0, bottom, 0.92, 1), h_pad=1.5, w_pad=6)
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, metadata={"Date": None})
        plt.close(figure)


def times_over_one(ratio: float) -> str:
    """A speed over the one-seed speed as the gain figure writes it: 24x, 1.3x."""
    return f"{ratio:.0f}\u00d7" if ratio >= 10 else f"{ratio:.1f}\u00d7"


def draw_readme_bars(
    speeds: dict,
    theme_name: str = "light",
    gains: bool = False,
    path: pathlib.Path | None = None,
) -> None:
    """The README's figures: a panel per task of README_CELLS, a row per
    library timed there (Ajax first), a bar per seed count. Without gains,
    the wall clock to train every seed for RUN_STEPS steps with 1, 10 and 50
    seeds; with gains, the library's speed with 10 and 50 seeds over its
    speed with one, a bar from 1x (seeds one after another) to it."""
    theme = THEMES[theme_name]
    stem = "speed-gain" if gains else "time-to-train"
    path = path or FIGURE.with_name(f"{stem}-readme-{theme_name}.svg")
    counts = specs.SEEDS[1:] if gains else specs.SEEDS
    steps = len(specs.SEEDS) - len(counts)  # gains use the two darker shades
    plt = pyplot()
    with plt.rc_context(theme_style(theme, README_SMALL)):
        figure, axes = plt.subplots(2, 2, figsize=(README_WIDTH, 6.6), squeeze=False)
        rows = 0
        for (algorithm, task), axis in zip(README_CELLS, axes.flat, strict=True):
            libraries = [
                library
                for library in specs.LIBRARIES[algorithm]
                if (algorithm, task, library, 1) in speeds
            ]
            libraries.sort(key=lambda library: library != "Ajax")
            rows = max(rows, len(libraries))
            height = 0.8 / len(counts)
            bars = []  # (y, value, colour, library)
            for row, library in enumerate(libraries):
                one = speeds[(algorithm, task, library, 1)][0]
                shades = theme["accent_steps" if library == "Ajax" else "other_steps"]
                for k, seeds in enumerate(counts):
                    shown = speeds.get((algorithm, task, library, seeds))
                    if shown is None:
                        continue
                    value = (
                        shown[0] / one
                        if gains
                        else wall_clock(speeds, algorithm, task, library, seeds)
                    )
                    y = row - 0.4 + height * (k + 0.5)
                    bars.append((y, value, shades[steps + k], library))
            values = [value for _, value, _, _ in bars]
            if gains:
                # Room left of 1x for a slower library's labels.
                low, high = 0.2, 150.0
                axis.axvline(
                    1, color=theme["muted"], linewidth=0.8, linestyle=(0, (3, 2))
                )
            else:
                low, high = min(values) / 2.5, max(values) * 8
            for y, value, colour, library in bars:
                start = min(1.0, value) if gains else low
                end = max(1.0, value) if gains else value
                axis.barh(y, end - start, left=start, height=height * 0.9, color=colour)
                label = times_over_one(value) if gains else clock(value)
                below = gains and value < 1
                axis.text(
                    value / 1.08 if below else end * 1.08,
                    y,
                    label,
                    ha="right" if below else "left",
                    va="center",
                    fontsize=README_SMALL - 1.5,
                    color=theme["text"] if library == "Ajax" else theme["muted"],
                )
            axis.set_xscale("log")
            axis.set_xlim(low, high)
            ticks = (
                [t for t in GAIN_TICKS if low <= t <= high]
                if gains
                else [t for t in CLOCK_TICKS if low <= t <= high]
            )
            labels = (
                [f"{t:g}\u00d7" for t in ticks]
                if gains
                else [CLOCK_TICKS[t] for t in ticks]
            )
            axis.set_xticks(ticks, labels)
            axis.minorticks_off()
            axis.set_yticks(range(len(libraries)), libraries)
            for label in axis.get_yticklabels():
                if label.get_text() == "Ajax":
                    label.set_color(theme["accent"])
            themed_axes(
                axis, theme, f"{algorithm} · {task}", "", README_TEXT, spaced=False
            )
            axis.yaxis.grid(False)
        for axis in axes.flat:
            axis.set_ylim(rows - 0.5, -0.5)
        from matplotlib.patches import Patch

        handles = [
            Patch(
                color=theme["accent_steps"][steps + k],
                label=f"{seeds} seed" + "s" * (seeds > 1),
            )
            for k, seeds in enumerate(counts)
        ]
        note = (
            "A library's total env steps a second with that many seeds over its speed"
            " with one;\n1\u00d7 (dashed): no faster than seeds one after another.\n"
            "Libraries on the CPU run at most four seeds side by side, one per core."
            if gains
            else f"The time to train every seed for {RUN_STEPS:,} steps. On small tasks"
            " a step is mostly fixed GPU overhead,\nso more seeds can take no longer."
        )
        note += (
            "\nEach library on its faster device and way (Ajax in blue, the others"
            " grey); on HalfCheetah\nthe JAX libraries step MuJoCo Warp, the others"
            " C MuJoCo. Every task: the performance page."
        )
        figure.legend(
            handles=handles,
            loc="lower left",
            bbox_to_anchor=(0.0, 0.0),
            ncol=len(handles),
            frameon=False,
            fontsize=README_SMALL,
        )
        figure.text(
            0.01,
            0.045,
            note,
            fontsize=README_SMALL - 0.5,
            color=theme["muted"],
            va="bottom",
            linespacing=1.5,
        )
        # The note's lines and the key below the panels, in inches.
        lines = note.count("\n") + 1
        below = lines * 1.5 * (README_SMALL - 0.5) / 72 + 0.45
        figure.tight_layout(
            rect=(0, below / figure.get_figheight(), 1, 1), h_pad=1.5, w_pad=2.5
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, metadata={"Date": None})
        plt.close(figure)


def tint(ratio: float, theme: dict) -> str:
    """A cell's colour: teal where Ajax is faster, coral where it is slower,
    grey within AS_FAST, deeper with the ratio on a log scale (full at 100
    times). The cell's words say the same, for readers who cannot tell the
    hues apart."""
    if 1 / AS_FAST < ratio < AS_FAST:
        return theme["same"]
    light, strong = theme["faster"] if ratio > 1 else theme["slower"]
    depth = min(abs(math.log10(ratio)) / 2, 1)
    import matplotlib.colors as colours

    a, b = colours.to_rgb(light), colours.to_rgb(strong)
    return colours.to_hex([x + (y - x) * depth for x, y in zip(a, b, strict=True)])


def table_canvas(plt, width: float, height: float, margin: float):
    """A table's figure and its axes, in inches from the top left, with the
    margin above for the caption."""
    figure = plt.figure(figsize=(width + 0.2, height + margin))
    axis = figure.add_axes(
        (
            0.1 / (width + 0.2),
            0.05 / (height + margin),
            width / (width + 0.2),
            height / (height + margin),
        )
    )
    axis.set_xlim(0, width)
    axis.set_ylim(height, 0)
    axis.axis("off")
    return figure, axis


def table_cell(
    axis,
    left: float,
    top: float,
    width: float,
    height: float,
    ratio,
    theme: dict,
    fontsize: float = 7.5,
    inset: float = 0.06,
) -> None:
    """One cell: Ajax's speed over the library's in words on its tint, or a
    dash where the library has no record at that seed count."""
    import matplotlib.patches as patches

    x, y = left + width / 2, top + height / 2
    if ratio is None:
        axis.text(
            x,
            y,
            DASH,
            ha="center",
            va="center",
            fontsize=fontsize,
            color=theme["muted"],
        )
        return
    axis.add_patch(
        patches.FancyBboxPatch(
            (left + inset, top + 0.04),
            width - 2 * inset,
            height - 0.08,
            boxstyle="round,pad=0,rounding_size=0.06",
            facecolor=tint(ratio, theme),
            edgecolor="none",
        )
    )
    axis.text(
        x,
        y,
        verdict(ratio),
        ha="center",
        va="center",
        fontsize=fontsize,
        color=theme["text"],
    )


def draw_table(
    speeds: dict,
    theme_name: str = "light",
    path: pathlib.Path | None = None,
) -> None:
    """Ajax against each library as a table: a row per library, grouped by
    algorithm and task, a column per seed count, each cell Ajax's speed over
    the library's in words and in a tint. A figure, as Markdown cannot merge
    cells and GitHub strips the colours of HTML tables."""
    theme = THEMES[theme_name]
    path = path or TABLE_FIGURE.with_name(f"speed-vs-each-library-{theme_name}.svg")
    plt = pyplot()
    rows = table_rows(speeds)
    widths = [1.7, 1.6, *[1.2] * len(specs.SEEDS)]
    row_height, head_height, gap, margin = 0.3, 0.5, 0.08, 0.75
    groups = len({row[:2] for row in rows})
    width = sum(widths)
    height = head_height + row_height * len(rows) + gap * (groups - 1)
    with plt.rc_context(theme_style(theme)):
        figure, axis = table_canvas(plt, width, height, margin)
        lefts = [sum(widths[:column]) for column in range(len(widths))]
        heads = ["algorithm · task", "library"]
        heads += [f"{seeds} seed{'' if seeds == 1 else 's'}" for seeds in specs.SEEDS]
        for column, head in enumerate(heads):
            centred = column >= 2
            x = lefts[column] + (widths[column] / 2 if centred else 0.1)
            axis.text(
                x,
                head_height / 2,
                tracked(head),
                ha="center" if centred else "left",
                va="center",
                fontsize=7.5,
                color=theme["muted"],
            )
        top, first_of_group = head_height, 0
        for index, (algorithm, task, library, ratios) in enumerate(rows):
            for slot, ratio in enumerate(ratios):
                column = 2 + slot
                table_cell(
                    axis, lefts[column], top, widths[column], row_height, ratio, theme
                )
            axis.text(
                lefts[1] + 0.1,
                top + row_height / 2,
                library_name(task, library),
                va="center",
                fontsize=7.5,
                color=theme["text"],
            )
            next_group = rows[index + 1][:2] if index + 1 < len(rows) else None
            if next_group != (algorithm, task):
                group_top = top - row_height * (index - first_of_group)
                middle = (group_top + top + row_height) / 2
                axis.text(
                    0.1,
                    middle,
                    f"{algorithm} · {task}",
                    va="center",
                    fontsize=8,
                    color=theme["accent"],
                )
                top += gap
                first_of_group = index + 1
            top += row_height
        figure.text(
            0.01,
            1 - 0.14 / (height + margin),
            "Ajax against each library with as many seeds, each on its faster device.\n"
            "On HalfCheetah, Ajax, Brax and PureJaxRL step MuJoCo Warp on the L40S"
            " and MJX's\npure JAX on the CPU; on Breakout-MinAtar, the JAX libraries"
            " step gymnax's port\nand the others MinAtar's NumPy original.",
            fontsize=7.5,
            color=theme["muted"],
            va="top",
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, metadata={"Date": None})
        plt.close(figure)


#: Algorithm-and-task groups in a band of the README's table: four, as the
#: time figure has four panels a row.
def table_bands(widths: list, available: float, gap: float) -> list:
    """Blocks of the given widths, in order, in bands no wider than
    ``available`` with ``gap`` between blocks: a block that does not fit
    starts the next band rather than stretch this one (one too wide for any
    band has a band of its own). Returns each band's block indices."""
    bands: list = []
    used = 0.0
    for index, width in enumerate(widths):
        if bands and used + gap + width <= available:
            bands[-1].append(index)
            used += gap + width
        else:
            bands.append([index])
            used = width
    return bands


def draw_wide_table(
    speeds: dict, theme_name: str = "light", path: pathlib.Path | None = None
) -> None:
    """The README's table, the guide's flipped: under each algorithm and task
    a column per library that has it, and a row per seed count. The groups
    wrap in bands as wide as the README's column at its text size
    (table_bands), in the time figure's order."""
    theme = THEMES[theme_name]
    path = path or TABLE_FIGURE.with_name(
        f"speed-vs-each-library-wide-{theme_name}.svg"
    )
    plt = pyplot()
    groups: dict = {}
    for algorithm, task, library, ratios in table_rows(speeds):
        groups.setdefault((algorithm, task), []).append((library, ratios))
    keys = list(groups)
    # A cell fits "105\u00d7 faster" at README_CELL: eight cells a band.
    label_width, cell_width, group_gap = 0.82, 0.93, 0.11
    title_height, name_height, row_height, band_gap = 0.5, 0.33, 0.37, 0.33
    width = README_WIDTH - 0.2
    spans = [cell_width * len(groups[key]) for key in keys]
    bands = [
        [keys[index] for index in band]
        for band in table_bands(spans, width - label_width, group_gap)
    ]
    caption = (
        "Ajax against each library with as many seeds, each on its faster device."
        " On HalfCheetah, Ajax, Brax and PureJaxRL step MuJoCo Warp on the L40S and"
        " MJX's pure JAX on the CPU, the others C MuJoCo; on Breakout-MinAtar, the"
        " JAX libraries step gymnax's port and the others MinAtar's NumPy original."
    )
    caption = textwrap.fill(caption, 92)
    margin = (caption.count("\n") + 1) * README_SMALL * 1.5 / 72 + 0.25
    band_height = title_height + name_height + row_height * len(specs.SEEDS)
    height = band_height * len(bands) + band_gap * (len(bands) - 1)
    with plt.rc_context(theme_style(theme, README_SMALL)):
        figure, axis = table_canvas(plt, width, height, margin)
        for number, band in enumerate(bands):
            top = (band_height + band_gap) * number
            rows_top = top + title_height + name_height
            for slot, seeds in enumerate(specs.SEEDS):
                axis.text(
                    0.1,
                    rows_top + row_height * (slot + 0.5),
                    f"{seeds} seed{'' if seeds == 1 else 's'}",
                    va="center",
                    fontsize=README_SMALL,
                    color=theme["muted"],
                )
            left = label_width
            for algorithm, task in band:
                libraries = groups[(algorithm, task)]
                span = cell_width * len(libraries)
                # A title wider than its block takes two lines.
                title = f"{algorithm} · {task}"
                if len(title) * README_TEXT * 0.6 / 72 > span:
                    title = f"{algorithm}\n{task}"
                axis.text(
                    left + span / 2,
                    top + title_height / 2,
                    title,
                    ha="center",
                    va="center",
                    fontsize=README_TEXT,
                    color=theme["accent"],
                )
                axis.plot(
                    [left + 0.06, left + span - 0.06],
                    [top + title_height - 0.02] * 2,
                    color=theme["grid"],
                    linewidth=0.8,
                )
                for column, (library, ratios) in enumerate(libraries):
                    x = left + cell_width * column
                    axis.text(
                        x + cell_width / 2,
                        top + title_height + name_height / 2,
                        library,
                        ha="center",
                        va="center",
                        fontsize=README_SMALL,
                        color=theme["text"],
                    )
                    for slot, ratio in enumerate(ratios):
                        top_of_cell = rows_top + row_height * slot
                        table_cell(
                            axis,
                            x,
                            top_of_cell,
                            cell_width,
                            row_height,
                            ratio,
                            theme,
                            fontsize=README_CELL,
                            inset=0.03,
                        )
                left += span + group_gap
        figure.text(
            0.01,
            1 - 0.14 / (height + margin),
            caption,
            fontsize=README_SMALL,
            color=theme["muted"],
            va="top",
        )
        figure.savefig(path, metadata={"Date": None})
        plt.close(figure)


def at_fraction(ticks: list, fraction: float) -> float:
    """The time of the first progress tick at or past fraction of the run."""
    return next(time for time, done in ticks if done >= fraction - 1e-9)


def full_run_row(speeds: dict, run: dict) -> tuple:
    """(seeds, projected minutes, measured minutes, pace ratio) of a full run:
    projected from the shown speed (wall_clock), measured from launch to end,
    and the time from the first tick (1%) to the end over 11 times that to
    10%, the last 99% against ten times the first stretch's pace."""
    projected = wall_clock(speeds, run["algorithm"], run["task"], "Ajax", run["seeds"])
    measured = run["ended"] - run["launch"]
    first = run["ticks"][0][0]
    early = at_fraction(run["ticks"], 0.1) - first
    whole = at_fraction(run["ticks"], 1.0) - first
    return run["seeds"], projected / 60, measured / 60, whole / (early * 99 / 9)


def full_runs_block(speeds: dict, path: pathlib.Path = FULL_RUNS) -> str:
    runs = records(path)
    if not runs:
        return ""
    first = runs[0]
    lines = [
        "| Seeds | Projected from the timed stretch (min) | Full run, launch to end"
        " (min) | Its last 99% \u00f7 11 times its first 9% (time over time) |",
        "|---:|---:|---:|---:|",
    ]
    for run in sorted(runs, key=lambda run: run["seeds"]):
        seeds, projected, measured, pace = full_run_row(speeds, run)
        lines.append(f"| {seeds} | {projected:.1f} | {measured:.1f} | {pace:.2f} |")
    lines.append(
        f"\n{first['algorithm']} on {first['task']}, {first['steps_per_seed']:,}"
        f" steps per seed, MuJoCo Warp on one {first['device']}, no evaluation."
    )
    return "\n".join(lines)


def startup_block(path: pathlib.Path = STARTUP) -> str:
    found: dict = {}
    for r in records(path):
        device = DEVICES["cpu"] if r["device"] == "cpu" else f"one {r['device']}"
        cell = (r["algorithm"], r["task"], r["seeds"], device)
        found.setdefault(cell, {})[r["cache"]] = r["startup_s"]
    if not found:
        return ""
    # In the speed figure's order of cells, then by seeds.
    order = [(algorithm, task) for _, algorithm, task in cells()]
    found = dict(
        sorted(found.items(), key=lambda item: (order.index(item[0][:2]), item[0][2]))
    )
    lines = [
        "| Algorithm | Task | Seeds | Device | Cold (s) | Warm (s) |",
        "|---|---|---:|---|---:|---:|",
    ]
    for (algorithm, task, seeds, device), times in found.items():
        cold, warm = times.get("cold"), times.get("warm")
        times_s = [f"{x:.0f}" if x is not None else DASH for x in (cold, warm)]
        lines.append(
            f"| {algorithm} | {task} | {seeds} | {device} | "
            + " | ".join(times_s)
            + " |"
        )
    return "\n".join(lines)


def replace_block(text: str, marker: str, block: str) -> str:
    """``text`` with ``block`` between the marker comments, indented as the
    start marker is (inside an admonition, say)."""
    pattern = re.compile(
        rf"^([ \t]*)(<!-- {marker}:start -->\n).*?^[ \t]*(<!-- {marker}:end -->)",
        re.DOTALL | re.MULTILINE,
    )
    match = pattern.search(text)
    if not match:
        raise ValueError(f"no {marker} markers")
    indent = match[1]
    body = "".join(indent + line + "\n" if line else "\n" for line in block.split("\n"))
    replaced = indent + match[2] + body + indent + match[3]
    return text[: match.start()] + replaced + text[match.end() :]


def main() -> None:
    speeds = read()
    draw(speeds)
    for theme in THEMES:
        draw_wall_clock(speeds, theme)
        # The README's: one task a family, as bars.
        draw_readme_bars(speeds, theme)
        draw_readme_bars(speeds, theme, gains=True)
        draw_table(speeds, theme)
        # The README's: the same table flipped, as its many rows are long there.
        draw_wide_table(speeds, theme)
    page = replace_block(PAGE.read_text(), "speed-by-family", table(speeds))
    page = replace_block(page, "speed-full-runs", full_runs_block(speeds))
    page = replace_block(page, "speed-startup", startup_block())
    PAGE.write_text(replace_block(page, "speed-settings", settings_block()))
    README.write_text(
        replace_block(README.read_text(), "speed-by-family", sentence(speeds))
    )


if __name__ == "__main__":
    main()

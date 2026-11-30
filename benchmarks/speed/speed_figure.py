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

import speed_specs as specs

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RECORDS = HERE / "results" / "speed.jsonl"
PAGE = ROOT / "docs" / "guide" / "performance.md"
README = ROOT / "README.md"
FIGURE = ROOT / "docs" / "guide" / "performance-figures" / "speed-by-family.svg"
RELATIVE_FIGURE = FIGURE.with_name("speed-relative-to-cleanrl.svg")
#: The library the relative figure divides by: it has a record in every cell.
REFERENCE = "CleanRL"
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


def read(path: pathlib.Path = RECORDS) -> dict:
    """(algorithm, task, library, seeds) -> (steps per second, device, how):
    the library's fastest way to train that many seeds."""
    latest = {}
    for r in records(path):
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


def shown(key: str, s: dict) -> str:
    value = s.get(key)
    if value is None:
        return ""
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
    names = [f"{a}, {t}" if a == "PPO" else a for a, t in columns]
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
        + ". On HalfCheetah, Ajax, Brax and PureJaxRL step MJX (MuJoCo Warp on the"
        " GPU), the others C MuJoCo"
        f" ([figure and settings]({PAGE_URL}))."
    )


def spread(values: list[float], gap: float) -> list[float]:
    """``values`` pushed apart to ``gap`` at least, in their order."""
    order = sorted(range(len(values)), key=values.__getitem__)
    out = list(values)
    for previous, index in itertools.pairwise(order):
        out[index] = max(out[index], out[previous] + gap)
    return out


def pyplot():
    """matplotlib's pyplot, styled for the speed figures (no date or random
    ids in the SVG, so a rerun on the same records writes the same file)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 8,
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


def label_ends(axis, ends: list) -> None:
    """Each line's (x, log10 y, label, colour) written past its end, pushed
    apart so labels do not overlap, the y axis stretched to fit them."""
    low, high = (math.log10(v) for v in axis.get_ylim())
    placed = spread([y for _, y, _, _ in ends], 0.075 * (high - low))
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
            fontsize=7,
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


def library_name(task: str, library: str) -> str:
    physics = specs.physics(task, library)
    return library + (f" ({physics})" if physics else "")


def draw(speeds: dict, path: pathlib.Path = FIGURE) -> None:
    """A panel per algorithm and task: each library's fastest speed against
    the number of seeds, filled where it ran on the GPU, hollow on the CPU."""
    plt = pyplot()
    panels = cells()
    figure, axes = plt.subplots(2, 4, figsize=(12, 6.6), sharex=True)
    for (_, algorithm, task), axis in zip(panels, axes.flat, strict=True):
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
            x, y, _ = points[-1]
            ends.append((x, math.log10(y), library_name(task, library), colour))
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


def times(ratio: float) -> str:
    """A ratio as the figure writes it: 0.41x, 3.2x, 15x."""
    return f"{ratio:.2g}x" if ratio < 10 else f"{ratio:.0f}x"


def over_reference(speeds: dict, algorithm: str, task: str, library: str, seeds: int):
    """library's shown speed over the reference library's in the same cell
    and with as many seeds, or None when either has no record there."""
    mine = speeds.get((algorithm, task, library, seeds))
    theirs = speeds.get((algorithm, task, REFERENCE, seeds))
    if mine is None or theirs is None:
        return None
    return mine[0] / theirs[0]


def draw_relative(speeds: dict, path: pathlib.Path = RELATIVE_FIGURE) -> None:
    """The speed figure's panels with each library's shown speed over
    REFERENCE's in the same cell and with as many seeds, on a log scale
    around 1: above the line, faster than the reference."""
    plt = pyplot()
    figure, axes = plt.subplots(2, 4, figsize=(12, 6.6), sharex=True)
    for (_, algorithm, task), axis in zip(cells(), axes.flat, strict=True):
        axis.axhline(1, color=MUTED, linewidth=1, linestyle="--", zorder=1)
        ends = []
        for library in specs.LIBRARIES[algorithm]:
            if library == REFERENCE:
                continue
            points = []
            for seeds in specs.SEEDS:
                ratio = over_reference(speeds, algorithm, task, library, seeds)
                if ratio is not None:
                    device = speeds[(algorithm, task, library, seeds)][1]
                    points.append((seeds, ratio, device))
            if not points:
                continue
            colour = plot_library(axis, points, library == "Ajax")
            x, y, _ = points[-1]
            name = f"{library_name(task, library)} {times(y)}"
            ends.append((x, math.log10(y), name, colour))
        seed_axis(axis)
        low, high = axis.get_ylim()
        axis.set_ylim(min(low, 0.8), max(high, 1.25))
        label_ends(axis, ends)
        axis.yaxis.set_major_formatter(lambda value, _: f"{value:g}x")
        ajax = []
        for seeds in specs.SEEDS:
            ratio = over_reference(speeds, algorithm, task, "Ajax", seeds)
            if ratio is not None:
                ajax.append(f"{times(ratio)} at {seeds}")
        axis.set_title(
            f"{algorithm}, {task}", fontsize=8.5, loc="left", fontweight="bold", pad=14
        )
        if ajax:
            axis.text(
                0.0,
                1.0,
                "Ajax: " + ", ".join(ajax) + " seeds",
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
        axis.set_ylabel(f"Speed ÷ {REFERENCE}'s\n(above 1: faster than {REFERENCE})")
    reference = plt.Line2D(
        [], [], color=MUTED, linewidth=1, linestyle="--", label=f"{REFERENCE} (1x)"
    )
    figure.legend(
        handles=[*device_keys(plt), reference],
        loc="upper right",
        ncol=5,
        frameon=False,
        labelcolor=MUTED,
    )
    figure.text(
        0.01,
        0.985,
        f"Each library's speed over {REFERENCE}'s on the same task with as many"
        " seeds, each on its faster device",
        fontsize=7.5,
        color=AJAX,
        va="top",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.95), h_pad=2.5)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, metadata={"Date": None})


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
    draw_relative(speeds)
    page = replace_block(PAGE.read_text(), "speed-by-family", table(speeds))
    PAGE.write_text(replace_block(page, "speed-settings", settings_block()))
    README.write_text(
        replace_block(README.read_text(), "speed-by-family", sentence(speeds))
    )


if __name__ == "__main__":
    main()

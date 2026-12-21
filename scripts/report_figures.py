"""Figures for the report from the benchmark replays and the human baseline.

Run: .venv/bin/python scripts/report_figures.py [--benchmark-dir DIR] [--human-dir DIR] [--long-dir DIR]
"""

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from svs.config import CameraPerceptionConfig

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "report" / "figures"
TABLES = ROOT / "report" / "tables"
CONFIGS = ("baseline", "camera_320", "camera_1280", "radar_1500", "radar_24000")
CONFIG_LABELS = ("baseline\n640x360, 6000 pts/s", "camera\n320x180", "camera\n1280x720", "radar\n1500 pts/s", "radar\n24000 pts/s")
COLORS = {"radar": "#0072B2", "camera": "#E69F00", "fused": "#009E73"}   # Okabe-Ito, colour-blind safe
RANGES = ("0-1.5", "1.5-3", "3-5", "5-50")
SCENARIO_LABELS = {"slow_jam": "slow jam", "slow_cut_in": "slow cut-in", "fast_jam": "fast jam", "fast_cut_in": "fast cut-in"}
SETTING_LABELS = ("Baseline", "Camera 320×180", "Camera 1280×720", "Radar 1500 pts/s", "Radar 24000 pts/s")
# (table header, driving.csv column, number format); each cell is the median over the runs of one setting
DRIVING_COLUMNS = (("Jerk [m/s³]", "jerk_rms_mps3", "{:.2f}"), ("Ego / lead acc.", "accel_vs_lead", "{:.2f}"),
                   ("Brake p95 [m/s²]", "decel_p95_mps2", "{:.2f}"), ("Cycles / min", "accel_cycles_per_min", "{:.1f}"),
                   ("TTC min [s]", "min_ttc_s", "{:.2f}"), ("Energy [kJ/km]", "traction_kj_per_km", "{:.0f}"))

# (table header, human_driving.csv column, number format) of the human comparison table
HUMAN_COLUMNS = (("Jerk [m/s³]", "jerk_rms_mps3", "{:.2f}"), ("Brake p95 [m/s²]", "decel_p95_mps2", "{:.2f}"),
                 ("Cycles / min", "accel_cycles_per_min", "{:.1f}"), ("Mean gap [m]", "mean_gap_m", "{:.1f}"),
                 ("TTC min [s]", "min_ttc_s", "{:.2f}"), ("Time TTC < 2.5 s [s]", "time_critical_s", "{:.1f}"),
                 ("Traction [kJ/km]", "traction_kj_per_km", "{:.0f}"), ("Braked [kJ/km]", "braked_kj_per_km", "{:.0f}"))
SLOW_WINDOW_MAX_M = 70     # windows this short match the speed of our queue
RMSE_RANGE_HEADERS = ("1.5 – 3 m", "3 – 5 m", "beyond 5 m")    # RANGES without the first
FIRST_SIGMA_MODEL_M = 0.08     # the camera model error we started with


def rows(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def number(value):
    return float(value) if value not in ("", "nan", "n/a") else np.nan


def finish(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)


def write_table(name, header, body, caption, table_id):
    """Writes a Markdown table to report/tables/<name>, for the chapter to include.

    The caption and its id go in the same file: Quarkdown only attaches a caption
    written right under the table, so one left in the chapter after .include is plain text.
    """
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in body]
    lines.append(f'"{caption}" {{#{table_id}}}')
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def scenario_rows(runs):
    """One table row per scenario, from driving.csv rows: run count, median jerk and minimum TTC,
    runs with a contact, total contacts and total safety brakes. Scenarios with no run are left out."""
    body = []
    for scenario, label in SCENARIO_LABELS.items():
        group = [r for r in runs if r["scenario"] == scenario]
        if not group:
            continue
        contacts = [int(number(r["contacts"])) for r in group]
        body.append([label, str(len(group)),
                     f"{np.nanmedian([number(r['jerk_rms_mps3']) for r in group]):.2f}",
                     f"{np.nanmedian([number(r['min_ttc_s']) for r in group]):.2f}",
                     str(sum(c > 0 for c in contacts)), str(sum(contacts)),
                     str(int(np.nansum([number(r["safety_brakes"]) for r in group])))])
    return body


def quartile_cell(values, number_format):
    """'median (first quartile – third quartile)' of the values, nan ignored."""
    low, median, high = np.nanpercentile([number(v) for v in values], [25, 50, 75])
    return f"{number_format.format(median)} ({number_format.format(low)} – {number_format.format(high)})"


def slow_windows(human):
    return [r for r in human if number(r["distance_m"]) <= SLOW_WINDOW_MAX_M]


def human_rows(human, system):
    """One row per metric: all human windows, the slow ones, our runs.
    Energy of the slow windows is left out: they cover too few metres to measure it."""
    slow = slow_windows(human)
    return [[header, quartile_cell([r[column] for r in human], number_format),
             "—" if column.endswith("_kj_per_km") else quartile_cell([r[column] for r in slow], number_format),
             quartile_cell([r[column] for r in system], number_format)]
            for header, column, number_format in HUMAN_COLUMNS]


def write_human_table(human_dir):
    human, system = rows(human_dir / "human_driving.csv"), rows(human_dir / "system_driving.csv")
    write_table("human-vs-system.qd", ["Metric", "Humans, all", "Humans, slow", "Our system"], human_rows(human, system),
                f"Median (quartiles): NGSIM drivers ({len(human)} and {len(slow_windows(human))} windows)"
                f" and our {len(system)} baseline runs", "tab-human")


def rmse_cells(by_range_path, mode):
    """Gap RMSE [m] of one mode in every range but the first, from the bias and spread of a by_range.csv."""
    by_range = {(r["mode"], r["range"]): r for r in rows(by_range_path)}
    return [f"{math.hypot(number(by_range[(mode, r)]['bias_m']), number(by_range[(mode, r)]['std_m'])):.3f}"
            for r in RANGES[1:]]


def write_camera_error_table(sweep_dir):
    """Fused gap RMSE for each camera model error; sweep_dir holds one evaluate folder per value, named after it."""
    notes = {FIRST_SIGMA_MODEL_M: " (first version)", CameraPerceptionConfig().sigma_model_m: " (chosen)"}
    body = [[f"{folder.name} m{notes.get(float(folder.name), '')}", *rmse_cells(folder / "by_range.csv", "fused")]
            for folder in sorted(sweep_dir.iterdir(), key=lambda folder: float(folder.name))]
    write_table("camera-error.qd", ["Camera model error", *RMSE_RANGE_HEADERS], body,
                "Fused gap RMSE [m] for each fixed camera error", "tab-floor")


def long_run_rows(runs):
    """One row per scenario, from driving.csv rows: lowest TTC and total contacts. Scenarios with no run are left out."""
    body = []
    for scenario, label in SCENARIO_LABELS.items():
        group = [r for r in runs if r["scenario"] == scenario]
        if group:
            body.append([label, f"{np.nanmin([number(r['min_ttc_s']) for r in group]):.2f}",
                         str(sum(int(number(r["contacts"])) for r in group))])
    return body


def write_long_run_tables(long_dir):
    report = long_dir / "baseline" / "report"
    write_table("long-runs-estimation.qd", ["Sensor", *RMSE_RANGE_HEADERS],
                [[label, *rmse_cells(report / "by_range.csv", mode)]
                 for label, mode in (("Radar", "radar"), ("Fusion", "fused"))],
                "Gap RMSE [m] on the runs of 300 s", "tab-long-estimation")
    write_table("long-runs-driving.qd", ["Scenario", "Min. TTC [s]", "Contacts"],
                long_run_rows(rows(report / "driving.csv")), "Safety on the runs of 300 s", "tab-long-driving")


def write_tables(benchmark_dir):
    """The three benchmark tables of the results chapter, from the same CSV files as the figures."""
    modes = ("radar", "camera", "fused")
    by_range = {(r["mode"], r["range"]): r for r in rows(benchmark_dir / "baseline" / "report" / "by_range.csv")}
    write_table("estimation-by-range.qd", ["True gap", "Frames", "Radar [m]", "Camera [m]", "Fusion [m]"],
                [[r.replace("-", " – ") + " m", by_range[("fused", r)]["frames"],
                  *(f"{number(by_range[(m, r)]['std_m']):.3f}" for m in modes)] for r in RANGES],
                "Standard deviation of the gap error by distance, baseline setting", "tab-range")

    summaries = {c: {r["mode"]: r for r in rows(benchmark_dir / c / "report" / "summary.csv")} for c in CONFIGS}
    write_table("estimation-by-setting.qd",
                ["Setting", "RMSE radar [m]", "RMSE camera [m]", "RMSE fusion [m]",
                 "False warn. camera", "False warn. radar", "False warn. fusion"],
                [[label,
                  *(f"{number(summaries[c][m]['gap_rmse_m']):.2f}" for m in modes),
                  *(summaries[c][m]["false_warnings"] for m in ("camera_raw", "radar", "fused"))]
                 for label, c in zip(SETTING_LABELS, CONFIGS)],
                "Gap error and false warnings by setting (12 runs each; camera warnings are unfiltered)",
                "tab-settings-estimation")

    body = []
    for label, config in zip(SETTING_LABELS, CONFIGS):
        runs = rows(benchmark_dir / config / "report" / "driving.csv")
        medians = [fmt.format(np.nanmedian([number(r[column]) for r in runs])) for _, column, fmt in DRIVING_COLUMNS]
        body.append([label, *medians, str(int(sum(number(r["contacts"]) for r in runs)))])
    write_table("driving-by-setting.qd", ["Setting", *(h for h, _, _ in DRIVING_COLUMNS), "Hits"], body,
                "Driving metrics by setting (medians of 12 runs; hits are totals)", "tab-driving")

    all_runs = [r for config in CONFIGS for r in rows(benchmark_dir / config / "report" / "driving.csv")]
    write_table("driving-by-scenario.qd",
                ["Scenario", "Runs", "Jerk [m/s³]", "Min. TTC [s]", "Runs with a contact", "Contacts", "Safety brakes"],
                scenario_rows(all_runs),
                "Driving metrics by scenario (median over the runs; the other columns are totals)", "tab-scenarios-driving")


def estimation_by_range(benchmark_dir):
    table = {(r["mode"], r["range"]): number(r["std_m"]) for r in rows(benchmark_dir / "baseline" / "report" / "by_range.csv")}
    fig, ax = plt.subplots(figsize=(7, 4))
    width = 0.26
    for i, mode in enumerate(("radar", "camera", "fused")):
        values = [table[(mode, r)] for r in RANGES]
        bars = ax.bar(np.arange(len(RANGES)) + (i - 1) * width, values, width, label=mode, color=COLORS[mode])
        ax.bar_label(bars, labels=[f"{v:.2f}" for v in values], fontsize=7, padding=1)
    ax.set_yscale("log")
    ax.set_xticks(range(len(RANGES)), [f"{r} m" for r in RANGES])
    ax.set_xlabel("True gap to the lead")
    ax.set_ylabel("Gap error, standard deviation (m)")
    ax.set_title("Gap estimation error by distance (lead centred in our lane)", fontsize=10)
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.3)
    finish(fig, "estimation-by-range.png")


def estimation_by_setting(benchmark_dir):
    summary = {c: {r["mode"]: r for r in rows(benchmark_dir / c / "report" / "summary.csv")} for c in CONFIGS}
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    width, x = 0.26, np.arange(len(CONFIGS))
    for i, mode in enumerate(("radar", "camera", "fused")):
        left.bar(x + (i - 1) * width, [number(summary[c][mode]["gap_rmse_m"]) for c in CONFIGS], width, label=mode, color=COLORS[mode])
    left.set_ylabel("Gap RMSE over the whole run (m)")
    left.set_ylim(0, 0.8)
    left.set_title("Gap error by sensor setting", fontsize=10)
    left.legend(frameon=False)
    for i, mode in enumerate(("camera_raw", "fused")):
        values = [number(summary[c][mode]["false_warnings"]) for c in CONFIGS]
        bars = right.bar(x + (i - 0.5) * 0.38, values, 0.38, label="camera alone, unfiltered" if i == 0 else "fused",
                         color=COLORS["camera"] if i == 0 else COLORS["fused"])
        right.bar_label(bars, fontsize=8, padding=1)
    right.set_ylabel("False warnings (12 runs, 18 min)")
    right.set_ylim(0, 110)
    right.set_title("False warnings: camera alone against the fusion", fontsize=10)
    right.legend(frameon=False)
    for ax in (left, right):
        ax.set_xticks(x, CONFIG_LABELS, fontsize=7)
        ax.grid(axis="y", alpha=0.3)
    finish(fig, "estimation-by-setting.png")


def sensor_study_driving(benchmark_dir):
    panels = (("jerk_rms_mps3", "Jerk RMS (m/s³)"), ("accel_vs_lead", "Ego / lead acceleration (RMS ratio)"),
              ("min_ttc_s", "Minimum time to collision (s)"), ("traction_kj_per_km", "Traction energy (kJ/km)"))
    data = {c: rows(benchmark_dir / c / "report" / "driving.csv") for c in CONFIGS}
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))
    rng = np.random.default_rng(0)
    for ax, (name, title) in zip(axes.flat, panels):
        for i, c in enumerate(CONFIGS):
            values = np.array([number(r[name]) for r in data[c]])
            values = values[np.isfinite(values)]
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(values)), values, s=14, color="#56B4E9", alpha=0.8)
            ax.hlines(np.median(values), i - 0.25, i + 0.25, color="black", linewidth=2)
        ax.set_xticks(range(len(CONFIGS)), CONFIG_LABELS, fontsize=7)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Driving metrics by sensor setting (one dot per run, bar = median)", fontsize=11)
    finish(fig, "sensor-study-driving.png")


def human_vs_system(human_dir):
    human = rows(human_dir / "human_driving.csv")
    slow = slow_windows(human)
    groups = (human, slow, rows(human_dir / "system_driving.csv"))
    panels = (("decel_p95_mps2", "How hard it brakes\nm/s², lower is gentler"),
              ("jerk_rms_mps3", "How jerky the ride is\njerk in m/s³, lower is smoother"),
              ("min_ttc_s", "Closest call\nseconds left before a crash, higher is safer"))
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    for ax, (name, title) in zip(axes, panels):
        values = [np.array([number(r[name]) for r in group]) for group in groups]
        medians = [np.median(v[np.isfinite(v)]) for v in values]
        bars = ax.bar(("all\nhumans", "slow\nhumans", "our\nsystem"), medians, color=("#BBBBBB", "#888888", COLORS["radar"]))
        ax.bar_label(bars, labels=[f"{v:.2f}" for v in medians], fontsize=11, padding=2)
        ax.set_title(title, fontsize=11)
        ax.set_ylim(0, max(medians) * 1.15)
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
    finish(fig, "human-vs-system.png")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--benchmark-dir", type=Path, default=ROOT / "outputs" / "benchmark",
                        help="output of scripts/benchmark.sh (default: %(default)s)")
    parser.add_argument("--human-dir", type=Path, default=ROOT / "outputs" / "human",
                        help="output of 'python -m svs human-baseline' (default: %(default)s)")
    parser.add_argument("--long-dir", type=Path, default=ROOT / "outputs" / "long",
                        help="output of the 300 s runs of scripts/benchmark.sh (default: %(default)s)")
    args = parser.parse_args(argv)
    sweep_dir = args.benchmark_dir / "camera_error"
    for folder, producer in ((args.benchmark_dir, "scripts/benchmark.sh"), (sweep_dir, "scripts/benchmark.sh"),
                             (args.human_dir, "python -m svs human-baseline"),
                             (args.long_dir, "OUT=outputs/long SECONDS_PER_RUN=300 SEEDS=1 NAMES=baseline"
                                             " bash scripts/benchmark.sh")):
        if not folder.is_dir():
            parser.error(f"no such folder: {folder} (made by {producer})")
    estimation_by_range(args.benchmark_dir)
    estimation_by_setting(args.benchmark_dir)
    sensor_study_driving(args.benchmark_dir)
    human_vs_system(args.human_dir)
    write_tables(args.benchmark_dir)
    write_human_table(args.human_dir)
    write_camera_error_table(sweep_dir)
    write_long_run_tables(args.long_dir)
    print("figures in", OUT, "tables in", TABLES)


if __name__ == "__main__":
    main()

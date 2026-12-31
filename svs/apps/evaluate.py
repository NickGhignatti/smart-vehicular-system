"""`python -m svs evaluate`: replay recordings in every mode and produce the report material.

Outputs in --out:
- metrics.csv       one row per (recording, mode)
- driving.csv       one row per recording: comfort, safety and energy of the drive
- by_range.csv      gap error (bias, spread) per mode and true-distance bin
- summary.csv/.md   aggregated per mode (the comparison table of the report)
- summary.png       bar charts across modes
- <recording>.png   timeline of every recording (gap, closing speed, TTC, warnings)
"""

import logging
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from svs.apps.common import format_cell, write_csv
from svs.data.recording import Recording
from svs.driving_metrics import driving_row
from svs.evaluation import evaluate_recording, range_metrics, summarize
from svs.fusion.tracker import MODES
from svs.plots import plot_run, plot_summary

log = logging.getLogger(__name__)

SUMMARY_COLUMNS = [
    ("mode", "mode"), ("availability", "availability"), ("gap_rmse_m", "gap RMSE [m]"),
    ("gap_noise_m", "gap noise [m]"), ("rate_rmse_mps", "closing-speed RMSE [m/s]"),
    ("rate_noise_mps", "closing-speed noise [m/s]"), ("warnings", "warnings"),
    ("false_warnings", "false"), ("false_per_min", "false / min"), ("critical_episodes", "critical episodes"),
    ("missed", "missed"), ("latency_s", "mean latency [s]"), ("contacts", "contacts"),
]


def markdown_table(summary):
    lines = ["| " + " | ".join(label for _, label in SUMMARY_COLUMNS) + " |",
             "|" + "---|" * len(SUMMARY_COLUMNS)]
    for row in summary:
        lines.append("| " + " | ".join(format_cell(row[key]) for key, _ in SUMMARY_COLUMNS) + " |")
    return "\n".join(lines)


def _evaluate_one(path, cfg, modes, plot_dir):
    recording = Recording.load(path)
    rows, series = evaluate_recording(recording, cfg, modes)
    if plot_dir:
        plot_run(recording, series, plot_dir / f"{path.stem}.png", ttc_on_s=cfg.warning.ttc_on_s, label_ttc_s=cfg.warning.label_ttc_s)
    return driving_row(recording, cfg), rows, {mode: (s["est_gap"], s["gt_gap"], s["gt_lateral"]) for mode, s in series.items()}


def run(cfg, paths, out_dir, modes=MODES, plots=True):
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, driving = [], []
    estimates = {mode: ([], [], []) for mode in modes}      # estimated gap, true gap, true lateral; all recordings
    evaluate_one = partial(_evaluate_one, cfg=cfg, modes=modes, plot_dir=out_dir if plots else None)
    with ProcessPoolExecutor() as pool:
        for driving_metrics, rec_rows, gaps in pool.map(evaluate_one, paths):
            driving.append(driving_metrics)
            rows.extend(rec_rows)
            for mode, arrays in gaps.items():
                for values, array in zip(estimates[mode], arrays):
                    values.append(array)
            for row in rec_rows:
                log.info("%-24s %-10s gap RMSE %5.2f m  false %d  missed %d/%d", row["recording"], row["mode"],
                         row["gap_rmse_m"], row["false_warnings"], row["missed"], row["critical_episodes"])

    summary = summarize(rows)
    write_csv(rows, out_dir / "metrics.csv")
    write_csv(driving, out_dir / "driving.csv")
    write_csv([{"mode": mode, **row} for mode, parts in estimates.items()
               for row in range_metrics(*(np.concatenate(part) for part in parts))], out_dir / "by_range.csv")
    write_csv(summary, out_dir / "summary.csv")
    table = markdown_table(summary)
    (out_dir / "summary.md").write_text(
        f"# Evaluation summary\n\n{len(paths)} recordings: {', '.join(p.stem for p in paths)}\n\n{table}\n",
        encoding="utf-8")
    if plots:
        plot_summary(summary, out_dir / "summary.png")
    print(table)
    log.info("Report material in %s", out_dir)
    return summary

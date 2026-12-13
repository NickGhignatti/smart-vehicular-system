"""Human drivers in real stop-and-go traffic (NGSIM), scored with the driving metrics of our runs.

Every car-following window of a human follower becomes a Recording (the follower is the "ego",
its leader the "lead"), so comfort, safety and energy use the same code and definitions.
Usage: python -m svs.apps.human_baseline OUTPUT_DIR OUR_RECORDINGS_DIR NGSIM_CSV [NGSIM_CSV ...]
"""

import csv
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from svs.apps.evaluate import write_csv
from svs.config import load_config
from svs.data.recording import FrameData, Recording, RecordingMeta
from svs import driving_metrics as metrics
from svs.sim.ground_truth import LeadTruth, time_to_collision

FT_TO_M = 0.3048
DT_S = 0.1                       # NGSIM frame rate
WINDOW_S = 60.0                  # length of one scored window
STOP_AND_GO_MAX_MPS = 30 / 3.6   # a stop-and-go window never goes faster than this ...
STANDSTILL_MPS = 0.5             # ... and the follower stands still at least once
SMOOTHING_S = 1.0                # NGSIM speeds are noisy: at 0.5 s the noise alone scores as jerk (3.2 vs 1.5 m/s³)
PLOTTED = (("jerk_rms_mps3", "Jerk RMS (m/s³)"), ("decel_p95_mps2", "Braking, 95th percentile (m/s²)"),
           ("accel_cycles_per_min", "Accelerate-brake cycles per minute"), ("mean_gap_m", "Mean gap (m)"),
           ("min_ttc_s", "Minimum time to collision (s)"), ("traction_kj_per_km", "Traction energy (kJ/km)"))


def read_vehicles(path):
    """NGSIM csv -> {vehicle_id: rows sorted by frame}; lengths and positions in metres, speeds in m/s."""
    rows = {}
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            vehicle = int(row["vehicle_id"])
            rows.setdefault(vehicle, []).append((
                int(row["frame_id"]), float(row["local_y"]) * FT_TO_M, float(row["v_length"]) * FT_TO_M,
                float(row["v_vel"]) * FT_TO_M, int(row["lane_id"]), int(row["preceding"]), row["location"]))
    return {vehicle: sorted(series) for vehicle, series in rows.items()}


def _leader_rows(vehicles, follower_rows):
    """The leader's row for each follower row, or None when the leader is not in the data."""
    index = {}
    out = []
    for frame, _, _, _, _, preceding, _ in follower_rows:
        if preceding == 0 or preceding not in vehicles:
            out.append(None)
            continue
        if preceding not in index:
            index[preceding] = {row[0]: row for row in vehicles[preceding]}
        out.append(index[preceding].get(frame))
    return out


def _runs_with_same_leader(follower_rows, leader_rows):
    """Index ranges with consecutive frames, one lane and one leader."""
    start = 0
    for i in range(1, len(follower_rows) + 1):
        broken = (i == len(follower_rows) or leader_rows[i] is None or leader_rows[i - 1] is None
                  or follower_rows[i][0] != follower_rows[i - 1][0] + 1
                  or follower_rows[i][4] != follower_rows[i - 1][4]
                  or follower_rows[i][5] != follower_rows[i - 1][5])
        if broken:
            if i - start > 1 and leader_rows[start] is not None:
                yield start, i
            start = i


def window_recording(follower_rows, leader_rows, location, vehicle):
    """One window as a Recording; the gap is bumper to bumper."""
    frames = []
    for k, (own, lead) in enumerate(zip(follower_rows, leader_rows)):
        gap = lead[1] - own[1] - lead[2]
        rate = lead[3] - own[3]
        truth = LeadTruth(gap_m=gap, lateral_m=0.0, range_rate_mps=rate, ego_speed_mps=own[3],
                          lead_speed_mps=lead[3], ttc_s=time_to_collision(gap, rate) if gap > 0 else 0.0)
        frames.append(FrameData(frame=k, timestamp=k * DT_S, ego_speed_mps=own[3], detections=[],
                                radar_points=np.zeros((0, 4)), truth=truth))
    meta = RecordingMeta(source="ngsim", scenario=location, seed=vehicle, dt=DT_S, camera={},
                         camera_mount_height_m=0.0, camera_bumper_offset_m=0.0, radar_bumper_offset_m=0.0)
    return Recording(meta, frames)


def stop_and_go_windows(vehicles):
    """Yield a Recording for each non-overlapping window of a follower in stop-and-go traffic."""
    size = int(WINDOW_S / DT_S)
    for vehicle, rows in vehicles.items():
        leaders = _leader_rows(vehicles, rows)
        for start, end in _runs_with_same_leader(rows, leaders):
            for first in range(start, end - size + 1, size):
                own, lead = rows[first:first + size], leaders[first:first + size]
                speed = np.array([row[3] for row in own])
                if speed.max() <= STOP_AND_GO_MAX_MPS and speed.min() < STANDSTILL_MPS:
                    yield window_recording(own, lead, own[0][6], vehicle)


def human_rows(paths, cfg):
    rows = []
    for path in paths:
        for recording in stop_and_go_windows(read_vehicles(path)):
            meta = recording.meta
            rows.append({"recording": f"{meta.scenario}_{meta.seed}", "scenario": meta.scenario,
                         **metrics.driving_metrics(recording, cfg)})
    return rows


def _column(rows, name):
    values = np.array([float(row[name]) for row in rows])
    return values[np.isfinite(values)]


def plot_comparison(human, ours, path):
    """One box plot per metric: real human followers against our system."""
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.5))
    labels = [f"Human drivers\n(NGSIM, {len(human)} windows)", f"Our system\n({len(ours)} runs)"]
    for ax, (name, title) in zip(axes.flat, PLOTTED):
        boxes = ax.boxplot([_column(human, name), _column(ours, name)], tick_labels=labels, patch_artist=True,
                           showfliers=False, medianprops={"color": "black"})
        for patch, color in zip(boxes["boxes"], ("#c8c8c8", "#4c78a8")):
            patch.set_facecolor(color)
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def our_rows(recordings_dir, cfg):
    return [{"recording": path.stem, **metrics.driving_metrics(Recording.load(path), cfg)}
            for path in sorted(Path(recordings_dir).glob("*.npz"))]


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) < 3:
        raise SystemExit(__doc__)
    out_dir, recordings_dir, paths = Path(argv[0]), argv[1], argv[2:]
    cfg = load_config()
    metrics.SMOOTHING_S = SMOOTHING_S      # the same smoothing for both, whatever the module default is
    rows, ours = human_rows(paths, cfg), our_rows(recordings_dir, cfg)
    write_csv(rows, out_dir / "human_driving.csv")
    write_csv(ours, out_dir / "system_driving.csv")
    plot_comparison(rows, ours, out_dir / "human_vs_system.png")
    print(f"{len(rows)} stop-and-go windows of {WINDOW_S:.0f} s -> {out_dir}")


if __name__ == "__main__":
    main()

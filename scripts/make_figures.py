"""Rebuilds the images of the design and implementation chapters.

Run from the repository root: python -m scripts.make_figures [RUNS]
RUNS holds the .npz and .mp4 of seed 1 of slow_jam, fast_jam and slow_cut_in, made by
`python -m svs run --scenario NAME --seed 1 --video` (needs CARLA). Without it only the figures
that need no recording are written, and the other images are left as they are.
"""

import argparse
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from svs.config import load_config
from svs.control.acc import coast_distance, speed_cap
from svs.data.recording import Recording
from svs.decision.warning import ForwardCollisionWarning
from svs.fusion.tracker import TrackEstimate
from svs.perception.camera_geometry import PinholeCamera
from svs.perception.radar import adjacent_lane_objects, radar_clusters, to_cartesian
from svs.pipeline import replay

OUT = Path(__file__).resolve().parent.parent / "report" / "figures"
NEW_LEAD_GAP_M = 2.0      # by then the car that cut in is fully ahead of the ego
CFG = load_config()
BLUE, ORANGE, GREY, RED = "#2563eb", "#ea580c", "#64748b", "#dc2626"


def newest(runs, scenario, suffix):
    return sorted(runs.glob(f"{scenario}_1_*{suffix}"))[-1]


def video_frames(runs, scenario, indices):
    video = cv2.VideoCapture(str(newest(runs, scenario, ".mp4")))
    frames = []
    for index in indices:
        video.set(cv2.CAP_PROP_POS_FRAMES, index)
        frames.append(video.read()[1])
    return frames


def save(figure, name):
    figure.tight_layout()
    figure.savefig(OUT / name, dpi=160)
    plt.close(figure)


def first_neighbour_frame(recording):
    """Index of the first frame, after the start-up, where the radar sees the lead and a neighbouring lane."""
    return next(index for index, frame in enumerate(recording.frames)
                if index >= 300 and radar_clusters(frame.radar_points) and adjacent_lane_objects(frame.radar_points))


def cut_in_frames(recording):
    """Frame indices of the three moments of the cut-in figure: beside the ego, moving in, new lead."""
    start_s = next(start for start, _, kind in recording.meta.events if kind == "cut_in")
    beside = round(start_s / recording.meta.dt)
    gap_m = recording.truth_array("gap_m")
    # a negative gap is a car in our lane that is still alongside
    moving_in = beside + int(np.flatnonzero(gap_m[beside:] < 0.0)[0])
    new_lead = moving_in + int(np.flatnonzero(gap_m[moving_in:] >= NEW_LEAD_GAP_M)[0])
    return [beside, moving_in, new_lead]


def screenshots(runs):
    for scenario, name in (("slow_jam", "hud.png"), ("fast_jam", "lead-selection.png")):
        index = first_neighbour_frame(Recording.load(newest(runs, scenario, ".npz")))
        cv2.imwrite(str(OUT / name), video_frames(runs, scenario, [index])[0])
    indices = cut_in_frames(Recording.load(newest(runs, "slow_cut_in", ".npz")))
    a, b, c = video_frames(runs, "slow_cut_in", indices)
    separator = np.full((a.shape[0], 8, 3), 255, np.uint8)
    cv2.imwrite(str(OUT / "cut-in.png"), np.hstack([a, separator, b, separator, c]))


def radar_view(runs):
    recording = Recording.load(newest(runs, "slow_jam", ".npz"))
    frame = recording.frames[first_neighbour_frame(recording)]
    xyz = to_cartesian(frame.radar_points)
    figure, axis = plt.subplots(figsize=(6.4, 4.2))
    axis.add_patch(Rectangle((-1.5, 0), 3.0, 30, color=BLUE, alpha=0.12, label="front corridor (±1.5 m)"))
    axis.scatter(xyz[:, 1], xyz[:, 0], s=6, color=GREY, label="radar points")
    lead = radar_clusters(frame.radar_points)[0]
    axis.scatter(lead.lateral_m, lead.range_m, s=120, marker="X", color=ORANGE, label="lead measurement")
    for i, car in enumerate(adjacent_lane_objects(frame.radar_points)):
        axis.scatter(car.lateral_m, car.range_m, s=120, marker="P", color=RED,
                     label="car in a neighbouring lane" if i == 0 else None)
    axis.set(xlim=(-8, 8), ylim=(0, 30), xlabel="y, to the right [m]", ylabel="x, forward [m]")
    axis.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8)
    save(figure, "radar-top-view.png")


def camera_error():
    mount = CFG.camera
    camera = PinholeCamera(mount.width, mount.height, mount.fov, mount.z, mount.pitch)
    pc = CFG.camera_perception
    distances = np.linspace(3, 45, 100)
    ground = [camera.ground_distance_sigma(camera.cy + camera.f * np.tan(np.arctan(mount.z / d) + camera.pitch),
                                           pc.sigma_px) for d in distances]
    width = [camera.width_distance_sigma(d, camera.f * pc.car_width_m / d, pc.sigma_px,
                                         pc.sigma_car_width_m, pc.car_width_m) for d in distances]
    rp = CFG.radar_perception
    figure, axis = plt.subplots(figsize=(6.4, 3.2))
    axis.plot(distances, ground, color=BLUE, label="camera, ground plane")
    axis.plot(distances, width, color=BLUE, linestyle="--", label="camera, known width")
    axis.plot(distances, rp.sigma_range_m + rp.sigma_range_per_m * distances, color=ORANGE, label="radar")
    axis.set(xlabel="distance [m]", ylabel="1-sigma error [m]")
    axis.legend(fontsize=8)
    save(figure, "distance-error.png")


def filter_zoom(runs):
    recording = Recording.load(newest(runs, "slow_jam", ".npz"))
    results = replay(recording, CFG, "fused")
    window = slice(240, 440)
    t = recording.timestamps()[window] - recording.timestamps()[0]
    shown = results[window]
    figure, axis = plt.subplots(figsize=(6.4, 3.2))
    for attribute, color, label in (("camera_gap", BLUE, "camera"), ("radar_gap", ORANGE, "radar")):
        axis.scatter(t, [getattr(r, attribute).gap_m if getattr(r, attribute) else np.nan for r in shown],
                     s=8, color=color, alpha=0.6, label=label)
    axis.plot(t, [r.estimate.gap_m for r in shown], color="#16a34a", label="Kalman filter (fused)")
    axis.plot(t, recording.truth_array("gap_m")[window], color="black", linestyle=":", label="ground truth")
    axis.set(xlabel="time [s]", ylabel="gap [m]")
    axis.legend(fontsize=8)
    save(figure, "filter-zoom.png")


def warning_stability():
    rng = np.random.default_rng(3)
    t = np.arange(0, 8, 0.05)
    ttc = 2.5 + 1.8 * np.cos(2 * np.pi * t / 8) + rng.normal(0, 0.25, len(t))
    warning = ForwardCollisionWarning(CFG.warning)
    stable = [warning.step(0.05, TrackEstimate("confirmed", gap_m=s * 2.0, gap_rate_mps=-2.0), 5.0).active
              for s in ttc]
    figure, axes = plt.subplots(3, 1, figsize=(6.4, 4), sharex=True, height_ratios=[3, 1, 1])
    axes[0].plot(t, ttc, color="black", linewidth=1)
    axes[0].axhline(CFG.warning.ttc_on_s, color=RED, linestyle=":", label="on below 2.5 s")
    axes[0].axhline(CFG.warning.ttc_off_s, color=GREY, linestyle=":", label="off above 3.2 s")
    axes[0].set_ylabel("TTC [s]")
    axes[0].legend(fontsize=8)
    for axis, active, label in ((axes[1], ttc < CFG.warning.ttc_on_s, "plain\nthreshold"),
                                (axes[2], stable, "our\nwarning")):
        axis.fill_between(t, 0, np.array(active, dtype=float), step="post", color=RED)
        axis.set(yticks=[], ylabel=label)
    axes[2].set_xlabel("time [s]")
    save(figure, "warning-stability.png")


def speed_limit():
    room = np.linspace(0, 60, 200)
    speeds = np.linspace(0, 50 / 3.6, 100)
    figure, (left, right) = plt.subplots(1, 2, figsize=(6.4, 2.8))
    left.plot(speeds * 3.6, [coast_distance(v, CFG.control) for v in speeds], color=BLUE)
    left.set(xlabel="speed [km/h]", ylabel="rolling distance [m]")
    right.plot(room, [speed_cap(r, CFG.control) * 3.6 for r in room], color=ORANGE)
    right.set(xlabel="room to the lead [m]", ylabel="speed cap [km/h]")
    save(figure, "coasting.png")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", type=Path, nargs="?", help="folder with the recordings and videos")
    runs = parser.parse_args(argv).runs
    for build in (camera_error, warning_stability, speed_limit):
        build()
    if runs is None:
        print("no recordings folder: screenshots, radar view and filter zoom left as they are")
        return
    for build in (screenshots, radar_view, filter_zoom):
        build(runs)


if __name__ == "__main__":
    main()

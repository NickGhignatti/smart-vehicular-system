"""Rebuilds the images of the design and implementation chapters.

Run from the repository root: python report/figures/make_figures.py <folder with a run's .npz and .mp4>
"""

import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

sys.path.insert(0, ".")
from svs.config import load_config
from svs.control.acc import coast_distance, speed_cap
from svs.data.recording import Recording
from svs.decision.warning import ForwardCollisionWarning
from svs.fusion.tracker import TrackEstimate
from svs.perception.camera_geometry import PinholeCamera
from svs.perception.radar import _to_cartesian, adjacent_lane_objects, radar_clusters
from svs.pipeline import replay

OUT = Path(__file__).parent
RUNS = Path(sys.argv[1])
CFG = load_config()
BLUE, ORANGE, GREY, RED = "#2563eb", "#ea580c", "#64748b", "#dc2626"


def newest(scenario, suffix):
    return sorted(RUNS.glob(f"{scenario}_1_*{suffix}"))[-1]


def video_frames(scenario, indices):
    video = cv2.VideoCapture(str(newest(scenario, ".mp4")))
    frames = []
    for index in indices:
        video.set(cv2.CAP_PROP_POS_FRAMES, index)
        frames.append(video.read()[1])
    return frames


def save(figure, name):
    figure.tight_layout()
    figure.savefig(OUT / name, dpi=160)
    plt.close(figure)


def screenshots():
    cv2.imwrite(str(OUT / "hud.png"), video_frames("slow_jam", [337])[0])
    cv2.imwrite(str(OUT / "lead-selection.png"), video_frames("fast_jam", [337])[0])
    separator = np.full((360, 8, 3), 255, np.uint8)
    a, b, c = video_frames("slow_cut_in", [787, 1012, 1237])
    cv2.imwrite(str(OUT / "cut-in.png"), np.hstack([a, separator, b, separator, c]))


def radar_view():
    recording = Recording.load(newest("slow_jam", ".npz"))
    # First frame where the radar sees both the lead and a neighbouring lane.
    frame = next(f for f in recording.frames[300:]
                 if radar_clusters(f.radar_points) and adjacent_lane_objects(f.radar_points))
    xyz = _to_cartesian(frame.radar_points)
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
    camera = PinholeCamera(640, 360, 60.0, 1.4, -6.0)
    pc = CFG.camera_perception
    distances = np.linspace(3, 45, 100)
    ground = [camera.ground_distance_sigma(camera.cy + camera.f * np.tan(np.arctan(1.4 / d) - np.radians(6.0)),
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


def filter_zoom():
    recording = Recording.load(newest("slow_jam", ".npz"))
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


if __name__ == "__main__":
    for build in (screenshots, radar_view, camera_error, filter_zoom, warning_stability, speed_limit):
        build()

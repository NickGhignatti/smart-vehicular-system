"""Human drivers in real stop-and-go traffic (NGSIM), scored with the driving metrics of our runs.

Every car-following window of a human follower becomes a Recording (the follower is the "ego",
its leader the "lead"), so comfort, safety and energy use the same code and definitions.
Usage: python -m svs human-baseline OUR_RECORDINGS NGSIM_CSV [NGSIM_CSV ...] [--out DIR]
"""

import csv

import numpy as np

from svs.apps.common import write_csv
from svs.data.recording import FrameData, LeadTruth, Recording, RecordingMeta
from svs.driving_metrics import driving_metrics

FT_TO_M = 0.3048
DT_S = 0.1                       # NGSIM frame rate
MS_PER_FRAME = 100
WINDOW_S = 60.0                  # length of one scored window
STOP_AND_GO_MAX_MPS = 30 / 3.6   # a stop-and-go window never goes faster than this ...
STANDSTILL_MPS = 0.5             # ... and the follower stands still at least once
SMOOTHING_S = 1.0                # NGSIM speeds are noisy: at 0.5 s the noise alone scores as jerk (3.2 vs 1.5 m/s³)


def read_vehicles(path):
    """NGSIM csv -> {vehicle_id: rows sorted by frame}; lengths and positions in metres, speeds in m/s."""
    # vehicle_id and frame_id start again in every recording period: only the clock tells the cars apart.
    rows = {}
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            vehicle = int(row["vehicle_id"])
            rows.setdefault(vehicle, []).append((
                int(row["global_time"]) // MS_PER_FRAME, float(row["local_y"]) * FT_TO_M, float(row["v_length"]) * FT_TO_M,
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
        # local_y goes down for cars driving south.
        gap = abs(lead[1] - own[1]) - lead[2]
        rate = lead[3] - own[3]
        truth = LeadTruth(gap_m=gap, lateral_m=0.0, range_rate_mps=rate, lead_speed_mps=lead[3])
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
                         **driving_metrics(recording, cfg, SMOOTHING_S)})
    return rows


def our_rows(paths, cfg):
    return [{"recording": path.stem, **driving_metrics(Recording.load(path), cfg, SMOOTHING_S)} for path in paths]


def run(cfg, ngsim_paths, our_paths, out_dir):
    """Score the NGSIM windows and our recordings with the same metrics; write both csv files."""
    rows = human_rows(ngsim_paths, cfg)
    if not rows:
        raise SystemExit(f"No stop-and-go window of {WINDOW_S:.0f} s found in {ngsim_paths}")
    out_dir.mkdir(parents=True, exist_ok=True)
    ours = our_rows(our_paths, cfg)
    write_csv(rows, out_dir / "human_driving.csv")
    write_csv(ours, out_dir / "system_driving.csv")
    print(f"{len(rows)} stop-and-go windows of {WINDOW_S:.0f} s -> {out_dir}")


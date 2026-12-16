import csv

import numpy as np

from svs import driving_metrics
from svs.__main__ import main

from svs.apps.human_baseline import FT_TO_M, WINDOW_S, DT_S, read_vehicles, stop_and_go_windows
from tests.synthetic import following_recording


def write_ngsim(path, leader_speed_mps, gap_m=5.0, length_m=4.5):
    """Leader (id 1) drives the given speeds; follower (id 2) holds the same speed gap_m behind it."""
    y_leader = 100.0
    with open(path, "w", newline="") as handle:
        out = csv.writer(handle)
        out.writerow(["vehicle_id", "frame_id", "local_y", "v_length", "v_vel", "lane_id", "preceding", "location"])
        for frame, speed in enumerate(leader_speed_mps, start=1):
            y_leader += speed * DT_S
            for vehicle, y, preceding in ((1, y_leader, 0), (2, y_leader - length_m - gap_m, 1)):
                out.writerow([vehicle, frame, y / FT_TO_M, length_m / FT_TO_M, speed / FT_TO_M, 2, preceding, "i-80"])


def test_a_follower_that_stops_gives_one_window_with_the_gap_between_bumpers(tmp_path):
    frames = int(WINDOW_S / DT_S)
    speed = np.where(np.arange(frames) < frames // 2, 0.0, 3.0)
    write_ngsim(tmp_path / "a.csv", speed, gap_m=5.0)

    windows = list(stop_and_go_windows(read_vehicles(tmp_path / "a.csv")))

    assert len(windows) == 1
    gaps = windows[0].truth_array("gap_m")
    assert np.allclose(gaps, 5.0, atol=0.01)


def test_free_flowing_traffic_is_not_a_window(tmp_path):
    write_ngsim(tmp_path / "b.csv", np.full(int(WINDOW_S / DT_S), 20.0))

    assert list(stop_and_go_windows(read_vehicles(tmp_path / "b.csv"))) == []


def test_command_writes_csv_and_plot_for_both_sides(tmp_path, monkeypatch):
    monkeypatch.setattr(driving_metrics, "SMOOTHING_S", driving_metrics.SMOOTHING_S)   # the command changes it
    frames = int(WINDOW_S / DT_S)
    write_ngsim(tmp_path / "a.csv", np.where(np.arange(frames) < frames // 2, 0.0, 3.0))
    following_recording().save(tmp_path / "following.npz")

    out = tmp_path / "out"
    assert main(["human-baseline", str(tmp_path), str(tmp_path / "a.csv"), "--out", str(out)]) == 0

    assert sorted(p.name for p in out.iterdir()) == ["human_driving.csv", "human_vs_system.png", "system_driving.csv"]

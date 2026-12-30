import csv

import numpy as np
import pytest

from svs import driving_metrics
from svs.__main__ import main

from svs.apps.human_baseline import FT_TO_M, WINDOW_S, DT_S, read_vehicles, stop_and_go_windows
from svs.config import load_config
from svs.data.recording import FrameData, LeadTruth, Recording
from tests.synthetic import following_recording, make_meta


def write_ngsim(path, leader_speed_mps, gaps_m=(5.0,), length_m=4.5, direction=1):
    """Leader (id 1) drives the given speeds; follower (id 2) holds the same speed behind it.
    One recording period, an hour apart, for each gap: the ids start again in every period.
    direction: -1 for a road where local_y goes down as the cars move."""
    with open(path, "w", newline="") as handle:
        out = csv.writer(handle)
        out.writerow(["vehicle_id", "global_time", "local_y", "v_length", "v_vel", "lane_id", "preceding", "location"])
        for period, gap_m in enumerate(gaps_m):
            y_leader = 100.0
            for frame, speed in enumerate(leader_speed_mps, start=1):
                y_leader += direction * speed * DT_S
                time_ms = 1113433135300 + period * 3600_000 + frame * 100
                for vehicle, y, preceding in ((1, y_leader, 0), (2, y_leader - direction * (length_m + gap_m), 1)):
                    out.writerow([vehicle, time_ms, y / FT_TO_M, length_m / FT_TO_M, speed / FT_TO_M, 2, preceding, "i-80"])


def test_a_follower_that_stops_gives_one_window_with_the_gap_between_bumpers(tmp_path):
    frames = int(WINDOW_S / DT_S)
    speed = np.where(np.arange(frames) < frames // 2, 0.0, 3.0)
    write_ngsim(tmp_path / "a.csv", speed)

    windows = list(stop_and_go_windows(read_vehicles(tmp_path / "a.csv")))

    assert len(windows) == 1
    gaps = windows[0].truth_array("gap_m")
    assert np.allclose(gaps, 5.0, atol=0.01)


def test_cars_with_the_same_id_in_two_periods_are_not_mixed(tmp_path):
    write_ngsim(tmp_path / "a.csv", np.zeros(int(WINDOW_S / DT_S)), gaps_m=(5.0, 9.0))

    windows = list(stop_and_go_windows(read_vehicles(tmp_path / "a.csv")))

    assert [np.unique(w.truth_array("gap_m").round(3)).tolist() for w in windows] == [[5.0], [9.0]]


def test_the_gap_is_positive_when_local_y_goes_down(tmp_path):
    frames = int(WINDOW_S / DT_S)
    write_ngsim(tmp_path / "a.csv", np.where(np.arange(frames) < frames // 2, 0.0, 3.0), direction=-1)

    windows = list(stop_and_go_windows(read_vehicles(tmp_path / "a.csv")))

    assert len(windows) == 1
    assert np.allclose(windows[0].truth_array("gap_m"), 5.0, atol=0.01)


def test_free_flowing_traffic_is_not_a_window(tmp_path):
    write_ngsim(tmp_path / "b.csv", np.full(int(WINDOW_S / DT_S), 20.0))

    assert list(stop_and_go_windows(read_vehicles(tmp_path / "b.csv"))) == []


def test_command_writes_a_csv_for_each_side(tmp_path):
    frames = int(WINDOW_S / DT_S)
    write_ngsim(tmp_path / "a.csv", np.where(np.arange(frames) < frames // 2, 0.0, 3.0))
    following_recording().save(tmp_path / "following.npz")

    out = tmp_path / "out"
    assert main(["human-baseline", str(tmp_path), str(tmp_path / "a.csv"), "--out", str(out)]) == 0

    assert sorted(p.name for p in out.iterdir()) == ["human_driving.csv", "system_driving.csv"]


def test_command_without_any_window_stops_with_a_message_and_writes_nothing(tmp_path):
    write_ngsim(tmp_path / "b.csv", np.full(int(WINDOW_S / DT_S), 20.0))
    following_recording().save(tmp_path / "following.npz")

    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="No stop-and-go window"):
        main(["human-baseline", str(tmp_path), str(tmp_path / "b.csv"), "--out", str(out)])

    assert not out.exists()


def test_command_scores_our_runs_over_one_second_and_leaves_the_default_alone(tmp_path):
    recording = Recording(make_meta(dt=0.05))
    for i in range(400):
        speed = 5.0 + np.sin(2 * np.pi * i * 0.05 / 2.0)             # a 2 s wave: the window changes the jerk
        recording.append(FrameData(i, i * 0.05, speed, [], np.empty((0, 4)), LeadTruth(10.0, 0.0, 0.0, speed)))
    recording.save(tmp_path / "wave.npz")
    write_ngsim(tmp_path / "a.csv", np.zeros(int(WINDOW_S / DT_S)))

    main(["human-baseline", str(tmp_path), str(tmp_path / "a.csv"), "--out", str(tmp_path / "out")])

    with open(tmp_path / "out" / "system_driving.csv", newline="") as handle:
        jerk = float(next(csv.DictReader(handle))["jerk_rms_mps3"])
    cfg = load_config()
    assert jerk == pytest.approx(driving_metrics.driving_metrics(recording, cfg, smoothing_s=1.0)["jerk_rms_mps3"], abs=1e-3)
    assert jerk != pytest.approx(driving_metrics.driving_metrics(recording, cfg)["jerk_rms_mps3"], abs=1e-2)
    assert driving_metrics.SMOOTHING_S == 0.5

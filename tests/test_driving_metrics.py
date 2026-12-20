"""Comfort, safety and energy numbers of a drive, on hand-made timelines."""

import math

import numpy as np
import pytest

from svs.config import load_config
from svs.data.recording import FrameData, LeadTruth, Recording, RecordingMeta
from svs.driving_metrics import driving_metrics
from svs.evaluation import evaluate_recording

CFG = load_config()
DT = 0.05
CAMERA = {"width": 640, "height": 360, "fov": 60.0, "pitch": -6.0}


def drive(speeds, brake=0.0, gaps=None, rates=None, collisions=(), safety=(), lead=0.0):
    """A recording where the ego follows the speed profile `speeds` (m/s, one per frame)."""
    n = len(speeds)
    brakes = np.broadcast_to(brake, n)
    gaps = np.broadcast_to(10.0 if gaps is None else gaps, n)
    rates = np.broadcast_to(0.0 if rates is None else rates, n)
    leads = np.broadcast_to(lead, n)
    recording = Recording(RecordingMeta("synthetic", "test", 1, DT, CAMERA, 1.4, 0.6, 0.4))
    for i, speed in enumerate(speeds):
        truth = LeadTruth(float(gaps[i]), 0.0, float(rates[i]), float(speed), float(leads[i]))
        recording.append(FrameData(i, i * DT, float(speed), [], np.empty((0, 4)), truth, collision=i in collisions,
                                   throttle=0.0, brake=float(brakes[i]), safety_brake=i in safety))
    return recording


def seconds(s):
    return np.arange(0.0, s, DT)


def test_constant_speed_is_perfectly_comfortable():
    m = driving_metrics(drive(np.full(200, 5.0)), CFG)
    assert m["jerk_rms_mps3"] == pytest.approx(0.0, abs=1e-9)
    assert m["decel_p95_mps2"] == pytest.approx(0.0, abs=1e-9)
    assert m["accel_cycles_per_min"] == 0.0
    assert m["distance_m"] == pytest.approx(50.0)
    assert m["mean_gap_m"] == pytest.approx(10.0)


def test_steady_braking_shows_its_deceleration_and_brake_time():
    speeds = 10.0 - 2.0 * seconds(4.0)
    m = driving_metrics(drive(speeds, brake=np.where(seconds(4.0) < 1.0, 0.5, 0.0)), CFG)
    assert m["decel_p95_mps2"] == pytest.approx(2.0, abs=0.05)
    assert m["brake_moving_pct"] == pytest.approx(25.0)


def test_each_speed_wave_is_one_accelerate_brake_cycle():
    speeds = 5.0 - 2.0 * np.cos(2 * math.pi * seconds(60.0) / 10.0)       # six waves in one minute
    assert driving_metrics(drive(speeds), CFG)["accel_cycles_per_min"] == pytest.approx(6.0)


def test_jerky_driving_scores_worse_than_smooth_driving():
    t = seconds(20.0)
    smooth, jerky = (5.0 + np.sin(2 * math.pi * t / period) * period / (2 * math.pi) for period in (10.0, 2.0))
    assert (driving_metrics(drive(jerky), CFG)["jerk_rms_mps3"]
            > 3 * driving_metrics(drive(smooth), CFG)["jerk_rms_mps3"])


def test_safety_counts_contacts_close_calls_and_safety_brakes():
    n = 100
    rates = np.where(np.arange(n) < 40, -5.0, 0.0)          # TTC 2 s for 2 s
    m = driving_metrics(drive(np.full(n, 5.0), rates=rates, collisions={80, 81}, safety={10, 11, 30}), CFG)
    assert m["contacts"] == 1
    assert m["min_ttc_s"] == pytest.approx(2.0)
    assert m["time_critical_s"] == pytest.approx(2.0)
    assert m["safety_brakes"] == 2


@pytest.mark.parametrize("collisions, expected", [((), 0), ({80, 81}, 1)])
def test_both_tables_count_a_contact_only_when_the_sensor_fires(collisions, expected):
    gaps = np.where(np.arange(100) < 50, -0.5, 0.08)      # alongside, then stopped 8 cm behind
    recording = drive(np.zeros(100), gaps=gaps, collisions=collisions)
    rows, _ = evaluate_recording(recording, CFG, modes=("fused",))
    assert rows[0]["contacts"] == driving_metrics(recording, CFG)["contacts"] == expected


def test_a_car_alongside_is_not_a_gap_to_the_lead():
    gaps = np.where(np.arange(100) < 50, -0.8, 6.0)
    m = driving_metrics(drive(np.full(100, 2.0), gaps=gaps, rates=-1.0), CFG)
    assert m["mean_gap_m"] == pytest.approx(6.0) and m["min_ttc_s"] == pytest.approx(6.0)


def test_comfort_and_energy_stop_at_the_first_contact():
    speeds = np.concatenate([np.full(100, 10.0), np.zeros(100)])
    m = driving_metrics(drive(speeds, collisions={100}), CFG)
    assert m["distance_m"] == pytest.approx(50.0) and m["jerk_rms_mps3"] == pytest.approx(0.0, abs=1e-9)


def test_mean_gap_and_brake_time_stop_at_the_first_contact():
    after = np.arange(200) >= 100
    m = driving_metrics(drive(np.full(200, 5.0), brake=np.where(after, 1.0, 0.0),
                              gaps=np.where(after, 0.0, 10.0), collisions={100}), CFG)
    assert m["mean_gap_m"] == pytest.approx(10.0)
    assert m["brake_moving_pct"] == 0.0


def test_energy_at_constant_speed_is_the_road_load():
    # 1850 kg, rolling 0.010, drag area 0.51 m2 at 10 m/s: 181.5 N + 30.6 N = 212 N -> 212 kJ per km
    m = driving_metrics(drive(np.full(400, 10.0)), CFG)
    assert m["traction_kj_per_km"] == pytest.approx(212.1, abs=0.5)
    assert m["braked_kj_per_km"] == 0.0


def test_hard_braking_throws_energy_away():
    m = driving_metrics(drive(15.0 - 3.0 * seconds(5.0)), CFG)
    assert m["braked_kj_per_km"] > 3000.0 and m["traction_kj_per_km"] < 50.0


def test_unknown_pedals_give_unknown_numbers():
    recording = drive(np.full(100, 5.0), brake=math.nan)
    m = driving_metrics(recording, CFG)
    assert math.isnan(m["brake_moving_pct"]) and math.isnan(m["safety_brakes"])


def test_energy_per_km_needs_some_distance():
    m = driving_metrics(drive(np.full(100, 0.4)), CFG)                   # 2 m
    assert math.isnan(m["traction_kj_per_km"]) and m["distance_m"] == pytest.approx(2.0)


def wave(amplitude):
    return 5.0 - amplitude * np.cos(2 * math.pi * seconds(30.0) / 10.0)


def test_half_the_speed_wave_of_the_lead_is_half_its_acceleration():
    m = driving_metrics(drive(wave(1.0), lead=wave(2.0)), CFG)
    assert m["accel_vs_lead"] == pytest.approx(0.5, abs=0.01)


def test_a_new_lead_is_not_an_acceleration_of_the_old_one():
    first = np.arange(600) < 300
    m = driving_metrics(drive(wave(2.0), lead=wave(2.0) + np.where(first, 0.0, 3.0),
                              gaps=np.where(first, 10.0, 6.0)), CFG)
    assert m["accel_vs_lead"] == pytest.approx(1.0, abs=0.02)


def test_a_lead_at_steady_speed_gives_no_ratio():
    assert math.isnan(driving_metrics(drive(wave(1.0), lead=5.0), CFG)["accel_vs_lead"])

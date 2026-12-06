"""Regression tests for issue #3: ego rear-ends a stopped lead right after a curve (Town06).

What went wrong, and the test that pins each fix:
- the fused gap coasted through zero to -10.8 m               -> test_gap_never_goes_negative_*
- the fused track was never confirmed: the camera was blind    -> test_urgent_*
- the real lead at 9.8 m was gated out by a track on clutter   -> test_closer_vehicle_*
- the hard braking at the end broke the constant-velocity filter -> test_ego_braking_*
- the straight sensor corridors lost the lead in the bend      -> test_curved_corridor_*
- end to end, on the synthetic replica of the Town06 bend      -> test_curve_stop_*
"""

import dataclasses
import math

import numpy as np
import pytest

from svs.config import FusionConfig, RadarPerceptionConfig, load_config, with_overrides
from svs.data.recording import FrameData, Recording
from svs.decision.warning import ForwardCollisionWarning
from svs.config import WarningConfig
from svs.evaluation import evaluate_recording, series
from svs.fusion.measurements import GapMeasurement, vehicle_like
from svs.fusion.tracker import LeadTracker
from svs.perception.lead_selector import LeadSelector
from svs.perception.radar import RadarMeasurement, extract_radar_measurements, path_lateral
from svs.pipeline import path_curvature, replay
from svs.synth import generate
from tests.synthetic import CAMERA, car_detection
from tests.test_pipeline_and_data import make_meta

DT = 0.05
CFG = FusionConfig()


def cam(gap, sigma=0.8):
    return GapMeasurement("camera", gap, sigma, 0.0)


def radar(gap, rate, vehicle=True, sigma=0.15):
    return GapMeasurement("radar", gap, sigma, 0.0, rate, 0.15, vehicle)


# --- tracker: physical limits ---------------------------------------------------------------

def test_gap_never_goes_negative_while_coasting_into_the_lead():
    t = LeadTracker(CFG, "fused")
    gap = 6.0
    for _ in range(10):
        gap -= 9.0 * DT
        t.step(DT, camera=cam(gap), radar=radar(gap, -9.0))
    gaps = [t.step(DT).gap_m for _ in range(25)]          # contact: both sensors lose the lead
    est = t.step(DT)
    assert min(g for g in gaps if g is not None) >= 0.0
    assert est.gap_rate_mps is None or est.gap_rate_mps >= 0.0     # no closing speed through the lead
    w = ForwardCollisionWarning(WarningConfig())
    assert w.step(DT, est, 0.0).ttc_s == math.inf


# --- tracker: emergency radar-only confirmation ---------------------------------------------

def run_radar_only(gap, rate, frames=6, vehicle=True, camera=None):
    t = LeadTracker(CFG, "fused")
    est = None
    for _ in range(frames):
        est = t.step(DT, camera=camera(gap) if camera else None, radar=radar(gap, rate, vehicle))
        gap += rate * DT
    return est


def test_urgent_close_fast_closing_vehicle_is_confirmed_without_the_camera():
    est = run_radar_only(9.8, -8.2)                       # the Town06 lead: TTC 1.2 s
    assert est.confirmed and est.radar_only


def test_urgent_rule_keeps_ghosts_far_and_slow_targets_tentative():
    assert not run_radar_only(9.8, -8.2, vehicle=False).confirmed      # ghost / guardrail
    assert not run_radar_only(30.0, -8.2, frames=10).confirmed         # TTC 3.7 s: camera must confirm
    assert not run_radar_only(10.0, -1.0, frames=10).confirmed         # slow: no emergency
    # The camera sees a car in our lane 15 m beyond the radar target: the track follows the camera's car.
    est = run_radar_only(9.8, -8.2, frames=10, camera=lambda g: cam(g + 15.0))
    assert not est.radar_only and est.rejected == ("radar",)
    off = dataclasses.replace(CFG, urgent_confirm=False)
    t = LeadTracker(off, "fused")
    assert not any(t.step(DT, radar=radar(9.8 - 8.2 * DT * k, -8.2)).confirmed for k in range(10))


def test_radar_only_flag_clears_when_the_camera_confirms():
    t = LeadTracker(CFG, "fused")
    gap = 12.0
    for _ in range(4):
        est = t.step(DT, radar=radar(gap, -7.0))
        gap -= 7.0 * DT
    assert est.radar_only
    est = t.step(DT, camera=cam(gap), radar=radar(gap, -7.0))
    assert est.confirmed and not est.radar_only


# --- tracker: a closer vehicle takes over ------------------------------------------------------

def test_closer_vehicle_replaces_a_tentative_clutter_track_at_once():
    t = LeadTracker(CFG, "fused")
    for k in range(4):                                    # guardrail ahead, stationary, ego at 8 m/s
        t.step(DT, radar=radar(32.0 - 8 * DT * k, -8.0, vehicle=False))
    est = t.step(DT, radar=radar(9.8, -8.2))             # the stopped lead appears
    assert est.gap_m == pytest.approx(9.8, abs=0.2) and est.status == "tentative"


def test_closer_vehicle_replaces_a_confirmed_track_after_three_frames():
    t = LeadTracker(CFG, "radar")
    for _ in range(10):
        t.step(DT, radar=radar(30.0, 0.0))
    gap, frames = 12.0, 0
    while t.step(DT, radar=radar(gap, -2.0)).gap_m > 20.0:
        gap -= 2.0 * DT
        frames += 1
    assert frames + 1 == CFG.reinit_closer_after          # vs reinit_after (6) before issue #3


def test_closer_radar_target_does_not_replace_a_track_the_camera_vouches_for():
    t = LeadTracker(CFG, "fused")
    for _ in range(10):
        t.step(DT, camera=cam(30.0), radar=radar(30.0, 0.0))
    for _ in range(5):
        est = t.step(DT, camera=cam(30.0), radar=radar(15.0, 0.0))   # e.g. a car in the next lane, in a curve
    assert est.gap_m == pytest.approx(30.0, abs=0.5)


# --- tracker: known ego acceleration -------------------------------------------------------------

def test_ego_braking_hard_is_followed_without_gating_out_the_radar():
    cfgs = {"with": CFG, "without": dataclasses.replace(CFG, use_ego_accel=False)}
    rejected = {}
    for name, cfg in cfgs.items():
        t = LeadTracker(cfg, "radar")
        gap, rate = 10.0, -8.0                            # stopped lead, ego at 8 m/s
        for _ in range(5):
            t.step(DT, radar=radar(gap, rate), ego_accel=0.0)
            gap += rate * DT
        rejected[name] = 0
        while rate < 0:                                   # ego brakes at 7 m/s^2
            rate = min(0.0, rate + 7.0 * DT)
            gap += rate * DT
            est = t.step(DT, radar=radar(gap, rate), ego_accel=-7.0)
            rejected[name] += bool(est.rejected)
    assert rejected["with"] == 0
    assert rejected["without"] > 0


# --- perception: curved corridors -----------------------------------------------------------------

def test_path_lateral_is_the_turning_circle():
    assert path_lateral(10.0, 0.0) == 0.0
    assert float(path_lateral(10.0, 1 / 25)) == pytest.approx(25 - math.sqrt(25 ** 2 - 10 ** 2))
    assert float(path_lateral(10.0, -1 / 25)) == pytest.approx(-(25 - math.sqrt(25 ** 2 - 10 ** 2)))
    assert math.isinf(float(path_lateral(30.0, 1 / 25)))      # beyond a quarter turn


def test_path_curvature_from_yaw_rate():
    cfg = load_config().path
    assert path_curvature(0.32, 8.0, cfg) == pytest.approx(0.04)
    assert path_curvature(0.32, 1.0, cfg) == 0.0                   # too slow: straight corridor
    assert path_curvature(5.0, 8.0, cfg) == pytest.approx(cfg.max_curvature)
    assert path_curvature(0.32, 8.0, dataclasses.replace(cfg, use_yaw_rate=False)) == 0.0


def lead_points(x, y, n=12, top=0.4, velocity=-8.0):
    xs = np.full(n, x)
    ys = y + np.linspace(-0.8, 0.8, n)
    zs = np.linspace(-0.6, top, n)
    depth = np.sqrt(xs ** 2 + ys ** 2 + zs ** 2)
    return np.column_stack([depth, np.arctan2(ys, xs), np.arcsin(zs / depth), np.full(n, velocity)])


def rail_points(x, y, n=8):
    xs = np.full(n, x)
    ys = y + np.linspace(-2.0, 2.0, n)
    zs = np.full(n, -0.4)
    depth = np.sqrt(xs ** 2 + ys ** 2 + zs ** 2)
    return np.column_stack([depth, np.arctan2(ys, xs), np.arcsin(zs / depth), np.full(n, -8.0)])


def test_curved_corridor_radar_keeps_the_lead_and_drops_the_rail_ahead():
    k = 1 / 25
    lead_y = float(path_lateral(14.0, k))                 # lead on the bend, 4 m to the right
    points = np.vstack([lead_points(14.0, lead_y), rail_points(12.0, 0.0)])   # rail straight ahead
    straight = extract_radar_measurements(points)
    curved = extract_radar_measurements(points, curvature=k)
    assert straight.range_m == pytest.approx(12.0, abs=0.3)   # the rail is "the lead"
    assert curved.range_m == pytest.approx(14.0, abs=0.3) and curved.top_m > 0.1


def test_curved_corridor_camera_selects_the_lead_on_the_bend():
    k = 1 / 25
    lead = car_detection(CAMERA, 15.0, lateral_m=float(path_lateral(15.0, k)))
    assert LeadSelector(CAMERA).update([lead]) is None
    assert LeadSelector(CAMERA).update([lead], curvature=k) == lead


def test_vehicle_like_radar_measurement():
    cfg = RadarPerceptionConfig()
    car = RadarMeasurement(15.0, -8.0, 0.0, n_points=20, top_m=0.4)
    rail = RadarMeasurement(15.0, -8.0, 0.0, n_points=20, top_m=-0.2)
    ghost = RadarMeasurement(15.0, -8.0, 0.0, n_points=3, top_m=-0.1)
    touching = RadarMeasurement(0.9, -1.0, 0.0, n_points=20, top_m=0.06)   # FOV reaches 0.08 m up there
    assert vehicle_like(car, cfg) and vehicle_like(touching, cfg)
    assert not vehicle_like(rail, cfg) and not vehicle_like(ghost, cfg)
    assert not vehicle_like(RadarMeasurement(15.0, -8.0, 0.0, 20), cfg)     # height unknown


# --- recordings ------------------------------------------------------------------------------------

def test_recording_v2_fields_roundtrip_and_v1_files_still_load(tmp_path):
    rec = Recording(make_meta())
    rec.append(FrameData(1, 0.0, 5.0, [], np.empty((0, 4)), None, ego_yaw_rate_rps=0.2,
                         ego_pose=(1.0, 2.0, 90.0), lead_pose=(3.0, 4.0, 91.0),
                         ego_lane_offset_m=0.3, lead_lane_offset_m=-0.1, collision=True))
    path = rec.save(tmp_path / "v2.npz")
    f = Recording.load(path).frames[0]
    assert (f.ego_yaw_rate_rps, f.ego_pose, f.lead_pose, f.collision) == (0.2, (1.0, 2.0, 90.0), (3.0, 4.0, 91.0), True)
    assert (f.ego_lane_offset_m, f.lead_lane_offset_m) == (pytest.approx(0.3), pytest.approx(-0.1))
    # A format-1 file (before issue #3) has none of the new arrays.
    with np.load(path) as z:
        old = {k: z[k] for k in z.files if k not in ("ego_yaw_rate", "ego_pose", "lead_pose", "ego_lane_offset",
                                                      "lead_lane_offset", "collision")}
    np.savez_compressed(tmp_path / "v1.npz", **old)
    f = Recording.load(tmp_path / "v1.npz").frames[0]
    assert f.ego_yaw_rate_rps == 0.0 and not f.collision and math.isnan(f.ego_pose[0])


# --- end to end on the synthetic Town06 bend -------------------------------------------------------

OLD_BEHAVIOUR = {"path.use_yaw_rate": False, "fusion.urgent_confirm": False,
                 "fusion.reinit_closer_after": 1000, "fusion.use_ego_accel": False}


@pytest.fixture(scope="module")
def curve_recordings():
    return [generate("curve_stop", seed, load_config(), 30.0) for seed in (1, 2)]


def critical_window(s):
    first = np.where(s["gt_ttc"] < 2.5)[0][0]
    contact = np.where(s["gt_gap"] < 3.0)[0][0]
    return first, contact


def test_curve_stop_scenario_is_the_issue(curve_recordings):
    for rec in curve_recordings:
        s = series(rec, replay(rec, load_config(), "fused"))
        first, near = critical_window(s)
        assert s["camera_gap"][first:near + 1].size and np.isnan(s["camera_gap"][first:near + 1]).all()   # camera blind
        assert np.nanmin(s["gt_gap"]) < 1.5                                     # a near miss for the driver
        old = series(rec, replay(rec, with_overrides(load_config(), OLD_BEHAVIOUR), "fused"))
        assert not old["warning"][first - 20:near + 1].any()                    # before the fix: silent


def test_curve_stop_fused_warns_in_time_and_stays_physical(curve_recordings):
    cfg = load_config()
    for rec in curve_recordings:
        s = series(rec, replay(rec, cfg, "fused"))
        first, near = critical_window(s)
        assert s["warning"][first:near].any()                                   # warned before the gap was < 3 m
        assert s["radar_only"][first:near].any()                                # ... on the radar alone
        assert np.nanmin(s["est_gap"]) >= 0.0
        err = np.abs(s["est_gap"] - s["gt_gap"])
        assert np.nanmax(err) < 2.0                                             # never confirmed on the guardrail
        rows, _ = evaluate_recording(rec, cfg, modes=("fused",))
        assert rows[0]["false_warnings"] == 0 and rows[0]["missed"] == 0


# --- camera height (the +2.5 m camera bias of the Town06 runs) -------------------------------------

def test_calibrate_recovers_a_wrong_camera_height(tmp_path):
    """Recordings measured the camera 0.3 m too high (car not yet resting on the road): the
    ground-plane distance came out ~20% long. calibrate must suggest the true height (not the overhang),
    and applying it must remove the bias."""
    from svs.apps import calibrate
    rec = generate("approach", 1, load_config(), 40.0)
    rec.meta.camera_mount_height_m = 1.7                    # true: 1.4 (CameraConfig.z)
    path = rec.save(tmp_path / "approach.npz")
    suggest, checks = calibrate.run(load_config(), [path], tmp_path / "cal")
    assert suggest["camera_perception.mount_height_m"] == pytest.approx(1.4, abs=0.05)
    assert "camera_perception.bottom_to_rear_m" not in suggest   # lead-car property, never fitted
    assert any("camera height" in c for c in checks)
    fixed = with_overrides(load_config(), {k: v for k, v in suggest.items() if k.startswith("camera_perception")})
    s = series(rec, replay(rec, fixed, "camera"))
    err = s["camera_gap"] - s["gt_gap"]
    assert abs(np.nanmedian(err)) < 0.3
    again, checks = calibrate.run(fixed, [path], tmp_path / "cal2")
    assert "camera_perception.mount_height_m" not in again   # consistent now


# --- radar association with the track --------------------------------------------------------------

def test_radar_measures_the_tracked_lead_behind_low_clutter():
    from svs.perception.radar import radar_clusters
    from svs.pipeline import Pipeline
    cfg = with_overrides(load_config(), {"radar_perception.ghosts_per_minute": 0.0,
                                         "radar_perception.frame_dropout": 0.0})
    lead = lead_points(30.0, 0.0, velocity=0.0)
    clutter = rail_points(15.0, 0.0)
    clusters = radar_clusters(np.vstack([lead, clutter]))
    assert [round(c.range_m) for c in clusters] == [15, 30]
    pipe = Pipeline(cfg, make_meta(), "radar", seed=1)
    for i in range(20):                                    # track established on the lead
        pipe.step(FrameData(i, i * DT, 8.0, [], lead))
    r = pipe.step(FrameData(20, 1.0, 8.0, [], np.vstack([lead, clutter])))
    assert r.radar_gap.gap_m == pytest.approx(30.0 - 0.4, abs=0.5)    # not the rail at 15 m
    car = lead_points(15.0, 0.0, velocity=-8.0)            # a nearer *vehicle* still wins
    r = pipe.step(FrameData(21, 1.05, 8.0, [], np.vstack([lead, car])))
    assert r.radar_gap.gap_m == pytest.approx(15.0 - 0.4, abs=0.5)

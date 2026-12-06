"""Synthetic "curve_stop" scenario: the Town06 edge case of issue #3, reproducible offline.

A straight road, then a right-hand bend (radius CURVE_RADIUS_M, quarter turn), then a
straight again. The lead drives through the bend and stops just after it, out of sight of a
straight sensor corridor; the ego driver is distracted and keeps going. On the way:
- the guardrail on the outside of the bend is straight ahead of the ego before it turns:
  stationary radar clutter in the corridor at ~15-40 m;
- the camera is blind for 4 s around the stop (glare / occlusion), so the radar must carry
  the warning alone.
Expected from the pipeline: warning before the gap drops below ~3 m, the fused gap never
negative, and no confirmed track on the guardrail.

Unlike svs.synth (a 1-D world), vehicles here live on a 2-D centre line (arc length s); each
frame they are transformed into the ego frame and rendered with svs.synth's camera and radar
models through "proxy" vehicles at the ego-frame position. The ego yaw rate (curvature x
speed, with a steering lag) is recorded for the curved corridors. Ground truth is measured
along the lane, as in the CARLA runner.
"""

import math
from dataclasses import asdict

import numpy as np

from svs.data.recording import FrameData, Recording, RecordingMeta
from svs.perception.camera_geometry import PinholeCamera
from svs.scenarios import DriverModel, Event, make_scenario
from svs.sim.ground_truth import LeadTruth, time_to_collision
from svs.synth import EGO_HALF_LENGTH, LANE_WIDTH, Vehicle, _polar, _render_camera, _render_radar, _sensor_offsets

STRAIGHT_M = 100.0               # straight before the bend
CURVE_RADIUS_M = 25.0
CURVE_LENGTH_M = CURVE_RADIUS_M * math.pi / 2
CRUISE_MPS = 8.0                 # ~29 km/h, like the CARLA run
LEAD_DECEL_MPS2 = 3.0
STAND_S = 6.0                    # how long the lead stays stopped before driving on
RAIL_OFFSET_M = LANE_WIDTH / 2 + 2.0   # guardrail from the lane centre (both sides)
RAIL_SPACING_M = 0.5
RAIL_RETURN_P = 0.35             # chance that a rail post returns a detection in a frame
YAW_LAG_S = 0.3                  # steering / yaw response lag of the ego


def road_pose(s):
    """(x, y, heading_rad, curvature) of the centre line at arc length s (right turn: +y)."""
    if s <= STRAIGHT_M:
        return s, 0.0, 0.0, 0.0
    u = s - STRAIGHT_M
    if u <= CURVE_LENGTH_M:
        a = u / CURVE_RADIUS_M
        return STRAIGHT_M + CURVE_RADIUS_M * math.sin(a), CURVE_RADIUS_M * (1 - math.cos(a)), a, 1.0 / CURVE_RADIUS_M
    return STRAIGHT_M + CURVE_RADIUS_M, CURVE_RADIUS_M + (u - CURVE_LENGTH_M), math.pi / 2, 0.0


def to_ego_frame(ego_s, s, lateral=0.0):
    """Ego-frame (forward, right) position of the point at arc length s, `lateral` right of the centre."""
    ex, ey, eh, _ = road_pose(ego_s)
    x, y, h, _ = road_pose(s)
    x, y = x - lateral * math.sin(h), y + lateral * math.cos(h)
    dx, dy = x - ex, y - ey
    return dx * math.cos(eh) + dy * math.sin(eh), -dx * math.sin(eh) + dy * math.cos(eh)


def _rail_points(rc, ego_s, ego_speed, rng):
    """Radar detections of the guardrails (stationary, low) in the radar frame."""
    rows = []
    for side in (-1.0, 1.0):
        s_values = np.arange(max(0.0, ego_s - 5.0), ego_s + rc.range + 40.0, RAIL_SPACING_M)
        s_values = s_values[rng.random(len(s_values)) < RAIL_RETURN_P]
        for s in s_values:
            fwd, right = to_ego_frame(ego_s, s, side * RAIL_OFFSET_M)
            x = fwd - rc.x                                  # radar frame
            if 1.0 < x < rc.range:
                rows.append((x, right, rng.uniform(0.3, 0.8) - rc.z))
    if not rows:
        return np.empty((0, 4))
    xs, ys, zs = (np.array(c) for c in zip(*rows))
    points = _polar(xs, ys, zs, -ego_speed)
    half_az, half_el = math.radians(rc.horizontal_fov / 2), math.radians(rc.vertical_fov / 2)
    return points[(np.abs(points[:, 1]) <= half_az) & (np.abs(points[:, 2]) <= half_el)]


def _timeline(gap0):
    """When the lead stops and drives on, given the initial gap (lead rear - ego front)."""
    stop_s = STRAIGHT_M + CURVE_LENGTH_M + 8.0
    lead0 = EGO_HALF_LENGTH + gap0
    brake_s = stop_s - CRUISE_MPS ** 2 / (2 * LEAD_DECEL_MPS2)
    t_stop = (brake_s - lead0) / CRUISE_MPS + CRUISE_MPS / LEAD_DECEL_MPS2
    return stop_s, brake_s, t_stop


def generate_curve_stop(seed, cfg, duration_s=60.0):
    dt = cfg.carla.fixed_delta_seconds
    plan = make_scenario("curve_stop", seed, duration_s, dt)
    rng = np.random.default_rng(seed + 20_000)
    camera = PinholeCamera.from_config(cfg.camera)
    camera_offset, radar_offset = _sensor_offsets(cfg)

    stop_s, brake_s, t_stop = _timeline(plan.initial_gap_m)
    plan.events = [Event(3.0, t_stop + STAND_S, "distraction"),
                   Event(t_stop - 0.5, t_stop + 3.5, "camera_occlusion")]
    driver = DriverModel(plan)
    meta = RecordingMeta(
        source="synthetic", scenario="curve_stop", seed=seed, dt=dt, camera=asdict(cfg.camera),
        camera_mount_height_m=cfg.camera.z, camera_bumper_offset_m=camera_offset,
        radar_bumper_offset_m=radar_offset, detector="instance",
        events=[e.as_list() for e in plan.events],
        notes="Synthetic curve + stopped lead (issue #3); development only, not a result.")
    recording = Recording(meta)

    ego_s, ego_speed, ego_accel, yaw_rate = 0.0, plan.ego_initial_speed_mps, 0.0, 0.0
    lead_s, lead_speed = EGO_HALF_LENGTH + plan.initial_gap_m, CRUISE_MPS
    stopped_at = None
    for i in range(int(round(duration_s / dt))):
        t = i * dt
        # --- lead: cruise, brake to a stop after the bend, stand, drive on ---
        if stopped_at is None and lead_s >= brake_s:
            lead_speed = max(0.0, lead_speed - LEAD_DECEL_MPS2 * dt)
            if lead_speed == 0.0:
                stopped_at = t
        elif stopped_at is not None and t - stopped_at > STAND_S:
            lead_speed = min(CRUISE_MPS, lead_speed + 1.5 * dt)
        lead_s += lead_speed * dt

        # --- ground truth, along the lane ---
        gap = lead_s - (ego_s + EGO_HALF_LENGTH)
        rate = lead_speed - ego_speed
        fwd, right = to_ego_frame(ego_s, lead_s)
        truth = LeadTruth(gap, right, rate, ego_speed, lead_speed, time_to_collision(gap, rate))

        # --- sensors, through a proxy at the lead's ego-frame position ---
        heading_diff = road_pose(lead_s)[2] - road_pose(ego_s)[2]
        proxy = Vehicle(fwd, right, lead_speed * math.cos(heading_diff), "lead")
        occlusion = next((("camera_occlusion", e.value) for e in plan.events_of("camera_occlusion") if e.active(t)), None)
        detections = _render_camera(camera, [proxy], 0.0, camera_offset, occlusion)
        radar = _render_radar(cfg, [proxy], 0.0, ego_speed, radar_offset, rng)
        clutter = _rail_points(cfg.radar, ego_s, ego_speed, rng)
        points = np.vstack([p for p in (radar, clutter) if len(p)]) if len(radar) or len(clutter) else np.empty((0, 4))

        ex, ey, eh, curvature = road_pose(ego_s)
        lx, ly, lh, _ = road_pose(lead_s)
        yaw_rate += (curvature * ego_speed - yaw_rate) * dt / YAW_LAG_S
        recording.append(FrameData(i, round(t, 6), ego_speed, detections, points, truth,
                                   ego_yaw_rate_rps=yaw_rate,
                                   ego_pose=(ex, ey, math.degrees(eh)), lead_pose=(lx, ly, math.degrees(lh)),
                                   ego_lane_offset_m=0.0, lead_lane_offset_m=0.0, collision=gap <= 0.0))

        # --- ego driver (distracted: keeps its speed until TTC < wake_up_ttc_s) ---
        desired = driver.accel(t, ego_speed, gap, lead_speed)
        ego_accel += (desired - ego_accel) * dt / 0.3
        ego_speed = max(0.0, ego_speed + ego_accel * dt)
        if gap <= 0.0:                      # contact: the cars stop together
            ego_speed = min(ego_speed, lead_speed)
        ego_s += ego_speed * dt
    return recording

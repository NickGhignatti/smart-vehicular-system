"""How the ego was driven: comfort, safety and energy of one recording.

Everything is computed from the recorded speed, pedals, collision sensor and ground truth, the
same way for every run. Comfort and energy stop at the first contact (the runner then slams
the brake and stays put). A negative gap is a car alongside, not a lead: it is ignored.
Add a metric to its group; add a group to `driving_metrics`.
"""

import math

import numpy as np

from svs.evaluation import contact_mask, segments

SMOOTHING_S = 0.5            # moving average on the speed: CARLA physics shakes from frame to frame
CYCLE_ACCEL_MPS2 = 0.2       # smaller accelerations are neither "accelerating" nor "braking"
MOVING_MPS = 0.1
MIN_DISTANCE_M = 10.0        # per-km figures of a car that barely moved mean nothing
NEW_LEAD_JUMP_M = 1.0        # a gap that jumps this much in one frame belongs to another car
# A real mid-size saloon (Tesla Model 3), because CARLA's own resistances are unrealistic.
MASS_KG, ROLLING_COEFFICIENT, DRAG_AREA_M2 = 1850.0, 0.010, 0.51
GRAVITY_MPS2, AIR_DENSITY_KGPM3 = 9.81, 1.2


def _smooth_and_derive(speed, dt, smoothing_s):
    width = max(1, int(round(smoothing_s / dt)))
    if len(speed) <= width:
        return speed[:0], speed[:0]
    padded = np.pad(speed, (width // 2, width - 1 - width // 2), mode="edge")
    smooth = np.convolve(padded, np.ones(width) / width, mode="valid")
    return smooth, np.gradient(smooth, dt)


def _frames_before_contact(recording):
    hits = np.flatnonzero(contact_mask(recording))
    return int(hits[0]) if len(hits) else len(recording)


def _speed_accel(recording, smoothing_s):
    """Smoothed ego speed and its derivative, up to the first contact."""
    speed = np.array([f.ego_speed_mps for f in recording], dtype=float)
    return _smooth_and_derive(speed[:_frames_before_contact(recording)], recording.meta.dt, smoothing_s)


def _gap_and_ttc(recording):
    gap = recording.truth_array("gap_m")
    ahead = np.nan_to_num(gap, nan=-1.0) >= 0.0
    ttc = np.nan_to_num(recording.truth_array("ttc_s"), nan=math.inf, posinf=math.inf)
    return np.where(ahead, gap, np.nan), np.where(ahead, ttc, math.inf)


def _accel_vs_lead(recording, smoothing_s):
    """RMS acceleration of the ego over the lead's: below 1 the ego damps the queue wave."""
    dt, end = recording.meta.dt, _frames_before_contact(recording)
    gap = _gap_and_ttc(recording)[0][:end]
    speeds = [np.array([f.ego_speed_mps for f in recording], dtype=float)[:end],
              recording.truth_array("lead_speed_mps")[:end]]
    new_lead = np.flatnonzero(~(np.abs(np.diff(gap)) < NEW_LEAD_JUMP_M)) + 1      # also where there is no lead
    ego, lead = ([_smooth_and_derive(part, dt, smoothing_s)[1] for part in np.split(speed, new_lead)] for speed in speeds)
    ego, lead = np.concatenate(ego), np.concatenate(lead)
    lead_rms = np.sqrt(np.mean(lead ** 2)) if len(lead) else 0.0
    return float(np.sqrt(np.mean(ego ** 2)) / lead_rms) if lead_rms > CYCLE_ACCEL_MPS2 else math.nan


def comfort_metrics(recording, smoothing_s):
    dt = recording.meta.dt
    speed, accel = _speed_accel(recording, smoothing_s)
    end = _frames_before_contact(recording)
    gap = _gap_and_ttc(recording)[0][:end]
    gap = gap[~np.isnan(gap)]
    out = {"mean_gap_m": float(gap.mean()) if len(gap) else math.nan,
           "accel_vs_lead": _accel_vs_lead(recording, smoothing_s)}
    if len(speed) < 2:
        return {**out, "jerk_rms_mps3": math.nan, "decel_p95_mps2": math.nan,
                "accel_cycles_per_min": math.nan, "brake_moving_pct": math.nan}
    moving = speed > MOVING_MPS
    # A cycle is one switch from accelerating to braking.
    phases = np.sign(accel[np.abs(accel) > CYCLE_ACCEL_MPS2])
    cycles = int(np.sum((phases[:-1] > 0) & (phases[1:] < 0)))
    brake = np.array([f.brake for f in recording], dtype=float)[:end]
    brake_moving = brake[np.array([f.ego_speed_mps for f in recording])[:end] > MOVING_MPS]
    known = len(brake_moving) and not np.isnan(brake_moving).any()
    return {
        **out,
        "jerk_rms_mps3": float(np.sqrt(np.mean(np.gradient(accel, dt) ** 2))),
        "decel_p95_mps2": float(np.percentile(np.maximum(-accel[moving], 0.0), 95)) if moving.any() else 0.0,
        "accel_cycles_per_min": cycles / (len(accel) * dt / 60.0),
        "brake_moving_pct": float(100.0 * np.mean(brake_moving > 0.0)) if known else math.nan,
    }


def safety_metrics(recording, cfg):
    t = recording.timestamps()
    _, ttc = _gap_and_ttc(recording)
    pedals_known = any(not math.isnan(f.brake) for f in recording)
    return {
        "contacts": len(segments(contact_mask(recording), t)),
        "min_ttc_s": float(ttc.min()) if len(ttc) else math.inf,
        "time_critical_s": float(np.sum(ttc < cfg.warning.label_ttc_s) * recording.meta.dt),
        "safety_brakes": len(segments([f.safety_brake for f in recording], t)) if pedals_known else math.nan,
    }


def energy_metrics(recording, smoothing_s):
    """Energy at the wheels of a real car driving the recorded speed: for comparisons, not litres."""
    dt = recording.meta.dt
    speed, accel = _speed_accel(recording, smoothing_s)
    distance = float(np.sum(speed) * dt)
    if distance < MIN_DISTANCE_M:
        return {"distance_m": distance, "traction_kj_per_km": math.nan, "braked_kj_per_km": math.nan}
    resistance = MASS_KG * GRAVITY_MPS2 * ROLLING_COEFFICIENT + 0.5 * AIR_DENSITY_KGPM3 * DRAG_AREA_M2 * speed ** 2
    force = MASS_KG * accel + np.where(speed > MOVING_MPS, resistance, 0.0)
    per_km = dt / 1000.0 / (distance / 1000.0)
    return {
        "distance_m": distance,
        "traction_kj_per_km": float(np.sum(np.maximum(force, 0.0) * speed) * per_km),
        "braked_kj_per_km": float(np.sum(np.maximum(-force, 0.0) * speed) * per_km),
    }


def driving_row(recording, cfg):
    """One table row: which run (scenario, sensors) and its driving metrics."""
    meta = recording.meta
    return {"recording": f"{meta.scenario}_{meta.seed}", "scenario": meta.scenario,
            "camera_width": meta.camera.get("width", math.nan),
            "radar_points_per_s": meta.radar.get("points_per_second", math.nan),
            **driving_metrics(recording, cfg)}


def driving_metrics(recording, cfg, smoothing_s=SMOOTHING_S):
    """All the groups of one recording as a flat dict; cfg: AppConfig, smoothing_s: speed averaging window."""
    return {**comfort_metrics(recording, smoothing_s), **safety_metrics(recording, cfg),
            **energy_metrics(recording, smoothing_s)}

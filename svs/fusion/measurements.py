"""Camera and radar readings expressed in one frame, ready for the Kalman filter.

Common reference: the gap is bumper to bumper (ego front bumper -> lead rear), as the
ground truth. The radar measures from its own mount (RadarMeasurement.range_m), so its
range is shifted by the distance between the radar and the ego front bumper. Lateral
positions are relative to the ego centerline, positive to the right, for both sensors
(both are mounted on the centerline).
"""

import math
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class GapMeasurement:
    source: str                        # "camera" or "radar"
    gap_m: float
    sigma_gap_m: float
    lateral_m: float
    rate_mps: Optional[float] = None   # radar only: d(gap)/dt, negative = closing in
    sigma_rate_mps: Optional[float] = None
    # The object looks like a vehicle: always for the camera (the detector says so), for the
    # radar when the cluster has enough points reaching above the mount (not a guardrail/ghost).
    vehicle_like: bool = True


def from_camera(m, sigma_scale=1.0):
    """CameraMeasurement -> GapMeasurement (already bumper-to-bumper)."""
    if m is None:
        return None
    return GapMeasurement("camera", m.gap_m, m.sigma_m * sigma_scale, m.lateral_m)


def from_radar(m, bumper_offset_m, cfg, vertical_fov_deg, sigma_scale=1.0):
    """RadarMeasurement -> GapMeasurement.

    bumper_offset_m: how far the ego front bumper is ahead of the radar.
    cfg: RadarPerceptionConfig (noise model and minimum number of points).
    """
    if m is None or m.n_points < cfg.min_points:
        return None
    sigma_gap = (cfg.sigma_range_m + cfg.sigma_range_per_m * m.range_m) * sigma_scale
    return GapMeasurement(
        "radar",
        gap_m=m.range_m - bumper_offset_m - cfg.range_bias_m,
        sigma_gap_m=sigma_gap,
        lateral_m=m.lateral_m,
        rate_mps=m.range_rate_mps,
        sigma_rate_mps=cfg.sigma_rate_mps * sigma_scale,
        vehicle_like=vehicle_like(m, cfg, vertical_fov_deg),
    )


def vehicle_like(m, cfg, vertical_fov_deg):
    """RadarMeasurement that looks like a vehicle: enough points, some above the radar mount.

    The height needed is capped by what the radar can see at that range (half of its upper
    field of view), so a lead a metre ahead still counts; it stays > 0, so returns that are
    all below the mount (guardrail, road, manhole, ghost) never do.
    """
    visible = m.range_m * math.tan(math.radians(vertical_fov_deg / 2))
    need = min(cfg.vehicle_min_top_m, 0.5 * visible)
    return bool(m.n_points >= cfg.vehicle_min_points and m.top_m >= need)
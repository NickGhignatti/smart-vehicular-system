"""
Utilities for radar perception.
"""

import math
from dataclasses import dataclass

import numpy as np

# column layout of the (N, 4) points built by radar_to_array()
DEPTH, AZIMUTH, ALTITUDE, VELOCITY = range(4)

# Default gating limits, in meters, in the sensor frame (the radar is mounted ~1 m above ground).
MIN_RANGE_M = 1.0
CORRIDOR_HALF_WIDTH_M = 1.5
MIN_HEIGHT_M = -0.8  # below this the detection is most likely the road surface
DEFAULT_PERCENTILE = 10
CLUSTER_DEPTH_M = 3.0
TOP_PERCENTILE = 90


@dataclass
class RadarMeasurement:
    """
    One reading of the lead vehicle, in the radar frame (x forward, y right, metres).

    Attributes:
        range_m: distance along x to the nearest return. Not the ray length: a lead at 5 deg
            off-axis is cos(5 deg) closer along x than along the ray.
        range_rate_mps: change of range_m over time. Negative = closing in, positive = opening.
            Same sign as CARLA's radar velocity (verified on 0.9.16: negative when closing in).
        lateral_m: y of the lead, positive to the right of the radar axis. Radar angular
            resolution is coarse and the returns are not the vehicle centre, so expect it noisy.
        n_points: detections used for the reading. More points, more trust.
        top_m: height of the highest returns (90th percentile of z) relative to the radar. A car
            reaches above the radar mount (~1 m), a guardrail, the road or a manhole does not:
            together with n_points it tells a vehicle from low clutter.
    """

    range_m: float
    range_rate_mps: float
    lateral_m: float
    n_points: int
    top_m: float = math.nan

def extract_radar_measurements(points, percentile=DEFAULT_PERCENTILE, curvature=0.0) -> RadarMeasurement | None:
    """
    Summarises the vehicle in front of the radar as one RadarMeasurement.

    Args:
        points: (N, 4) array [depth, azimuth, altitude, velocity], as radar_to_array() gives.
        percentile: which percentile of x counts as the range. Low values ignore ghosts closer
            than the vehicle but follow its nearest edge.
        curvature: curvature of the ego's predicted path (1/m, positive = turning right), e.g.
            yaw rate / speed. The corridor bends along the path (see path_lateral), so in a curve
            it keeps the lead and leaves out the guardrail straight ahead.

    Returns:
        None when no detection is inside the front corridor, so the caller can skip the update.

    Steps: keep the detections inside the front corridor, keep the ones within CLUSTER_DEPTH_M
    of the nearest return (the lead only), then take the median velocity and y.

    Limits:
        - Doppler gives the speed along the ray. Dividing by cos(azimuth) * cos(altitude) gives
          the speed along x only if the relative velocity points along x. A lead that moves
          sideways (cut-in) is read wrong.
        - If most corridor points belong to a far vehicle, the percentile lands on it and the
          far vehicle is read instead of the lead.
    """

    clusters = radar_clusters(points, percentile, curvature, max_clusters=1)
    return clusters[0] if clusters else None


def radar_clusters(points, percentile=DEFAULT_PERCENTILE, curvature=0.0, max_clusters=4) -> list:
    """
    All objects in the front corridor, nearest first, as RadarMeasurements (up to max_clusters).

    The first one is what extract_radar_measurements returns; the next ones are found the same
    way on the corridor points left beyond it. The tracker uses them when the nearest object is
    not the tracked lead (a ghost or a guardrail in front of it), see svs.pipeline.
    """
    if len(points) == 0:
        return []
    cartesian: np.ndarray = _to_cartesian(points)
    mask: np.ndarray = _front_corridor_mask(cartesian, curvature=curvature)
    xyz, pts = cartesian[mask], points[mask]
    clusters = []
    while len(pts) and len(clusters) < max_clusters:
        near = _nearest_vehicle_mask(xyz, percentile)
        clusters.append(_measure(xyz[near], pts[near], percentile))
        xyz, pts = xyz[~near], pts[~near]
    return clusters


def adjacent_lane_objects(points, curvature=0.0, percentile=DEFAULT_PERCENTILE, inner_m=2.0, outer_m=5.5) -> list:
    """Nearest object in each neighbouring lane (left / right of the predicted path), as
    RadarMeasurements; lateral_m tells the side. The front radar sees them from ~10 m ahead."""
    if len(points) == 0:
        return []
    xyz = _to_cartesian(points)
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    off = y - path_lateral(x, curvature)
    objects = []
    for side in (-1.0, 1.0):
        mask = (x > MIN_RANGE_M) & (z > MIN_HEIGHT_M) & (side * off > inner_m) & (side * off < outer_m)
        if mask.sum() >= 3:
            near = _nearest_vehicle_mask(xyz[mask], percentile)
            objects.append(_measure(xyz[mask][near], points[mask][near], percentile))
    return objects


def _measure(front_xyz, front_points, percentile) -> RadarMeasurement:
    """One RadarMeasurement from the points of one object."""
    # Radial velocity -> longitudinal one.
    longitudinal_velocity = front_points[:, VELOCITY] / (
        np.cos(front_points[:, ALTITUDE]) * np.cos(front_points[:, AZIMUTH]))

    return RadarMeasurement(
        range_m=float(np.percentile(front_xyz[:, 0], percentile)),
        range_rate_mps=float(np.median(longitudinal_velocity)),
        lateral_m=float(np.median(front_xyz[:, 1])),
        n_points=len(front_points),
        top_m=float(np.percentile(front_xyz[:, 2], TOP_PERCENTILE)),
    )

def path_lateral(x, curvature):
    """Lateral offset y (positive right) of the ego's predicted path at distance x ahead.

    The path is the circle of the current curvature (constant yaw rate and speed), tangent to
    the ego heading: y = (1 - sqrt(1 - (k x)^2)) / k, ~ k x^2 / 2 for gentle curves. Beyond a
    quarter turn (|k x| >= 1) the circle never reaches that x: returns +-inf (nothing matches).
    """
    x = np.asarray(x, dtype=float)
    if curvature == 0.0:
        return np.zeros_like(x)
    kx = np.abs(curvature * x)
    with np.errstate(invalid="ignore"):
        y = np.where(kx < 1.0, (1.0 - np.sqrt(np.clip(1.0 - kx ** 2, 0.0, None))) / abs(curvature), np.inf)
    return np.sign(curvature) * y


def _to_cartesian(points) -> np.ndarray:
    """
    Converts radar detections from polar to cartesian coordinates.
    """
    depth = points[:, DEPTH]
    azimuth = points[:, AZIMUTH]
    altitude = points[:, ALTITUDE]

    horizontal = depth * np.cos(altitude)
    return np.column_stack((
        horizontal * np.cos(azimuth),
        horizontal * np.sin(azimuth),
        depth * np.sin(altitude),
    ))


def _front_corridor_mask(xyz, min_range_m=MIN_RANGE_M, half_width_m=CORRIDOR_HALF_WIDTH_M,
                         min_height_m=MIN_HEIGHT_M, curvature=0.0) -> np.ndarray:
    """
    Boolean mask of the detections inside the corridor in front of the ego (bent along the
    predicted path when curvature != 0).
    """
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    centre = path_lateral(x, curvature)
    return (x > min_range_m) & (np.abs(y - centre) < half_width_m) & (z > min_height_m)


def _nearest_vehicle_mask(xyz, percentile, depth_m=CLUSTER_DEPTH_M) -> np.ndarray:
    """
    Boolean mask of the detections within depth_m behind the nearest return, i.e. the lead only.
    """
    x = xyz[:, 0]
    return x < np.percentile(x, percentile) + depth_m

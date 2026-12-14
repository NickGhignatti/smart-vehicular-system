"""Unit tests for svs.perception.radar, on synthetic detections (no simulator needed).

Run from the project root:  python -m pytest tests/perception/test_radar.py
(importing svs.perception.radar still imports `carla` through svs.sim.sensors, so the
package must be installed, but no server is required).
"""

import numpy as np
import pytest

from svs.perception.radar import (RadarMeasurement, _front_corridor_mask, _to_cartesian, adjacent_lane_objects,
                                  extract_radar_measurements)


def make_points(*rows):
    """Build an (N, 4) array [depth, azimuth, altitude, velocity] from (depth, az_deg, alt_deg, vel)."""
    return np.array(
        [(depth, np.radians(az), np.radians(alt), vel) for depth, az, alt, vel in rows],
        dtype=np.float64,
    ).reshape(-1, 4)


# adjacent_lane_objects


def test_one_object_per_neighbouring_lane_and_not_our_lane():
    az = np.degrees(np.arctan2(3.5, 20.0))           # 20 m ahead, 3.5 m to the side
    pts = make_points(*[(20.3, az + d, 2.0, -5.0) for d in (-0.5, 0.0, 0.5)],     # right neighbour
                      *[(25.2, -8.0 + d, 2.0, 0.0) for d in (-0.5, 0.0, 0.5)],   # left neighbour
                      *[(15.0, d, 2.0, -1.0) for d in (-1.0, 0.0, 1.0)])         # lead in our lane
    objects = sorted(adjacent_lane_objects(pts), key=lambda m: m.lateral_m)
    assert len(objects) == 2
    left, right = objects
    assert left.lateral_m < -2.0
    assert right.lateral_m == pytest.approx(3.5, abs=0.3)
    assert right.range_rate_mps == pytest.approx(-5.0, abs=0.2)
    assert adjacent_lane_objects(make_points((15.0, 0.0, 2.0, -1.0))) == []


# _to_cartesian


def test_straight_ahead_point():
    xyz = _to_cartesian(make_points((20.0, 0.0, 0.0, 0.0)))
    np.testing.assert_allclose(xyz, [[20.0, 0.0, 0.0]], atol=1e-9)


def test_azimuth_moves_point_sideways():
    xyz = _to_cartesian(make_points((30.0, 5.0, 0.0, 0.0)))
    np.testing.assert_allclose(xyz, [[29.8858, 2.6147, 0.0]], atol=1e-3)


def test_altitude_moves_point_up():
    xyz = _to_cartesian(make_points((10.0, 0.0, 10.0, 0.0)))
    np.testing.assert_allclose(xyz, [[9.8481, 0.0, 1.7365]], atol=1e-3)


def test_preserves_distance_from_sensor():
    points = make_points((12.0, 7.0, -3.0, 0.0), (45.0, -14.0, 4.0, 0.0), (3.0, 1.0, 0.5, 0.0))
    xyz = _to_cartesian(points)
    np.testing.assert_allclose(np.linalg.norm(xyz, axis=1), points[:, 0], atol=1e-9)


def test_shape_and_row_order():
    points = make_points((10.0, 0.0, 0.0, 0.0), (20.0, 0.0, 0.0, 0.0), (30.0, 0.0, 0.0, 0.0))
    xyz = _to_cartesian(points)
    assert xyz.shape == (3, 3)
    np.testing.assert_allclose(xyz[:, 0], [10.0, 20.0, 30.0], atol=1e-9)


def test_to_cartesian_does_not_modify_input():
    points = make_points((12.0, 7.0, -3.0, 1.5))
    before = points.copy()
    _to_cartesian(points)
    np.testing.assert_array_equal(points, before)


# _front_corridor_mask


def test_real_life_scene():
    points = make_points(
        (23.0, 1.0, -1.0, 0.0),    # lead rear bumper          -> keep
        (23.2, -2.0, 1.5, 0.0),    # lead rear window          -> keep
        (18.0, 12.0, 0.0, 0.0),    # car in the next lane      -> drop (|y| too large)
        (12.7, 0.0, -4.5, 0.0),    # road surface              -> drop (z too low)
        (25.0, 14.0, 0.0, 0.0),    # guardrail                 -> drop (|y| too large)
        (0.6, 0.0, 0.0, 0.0),      # reflection on own hood    -> drop (too close)
    )
    mask = _front_corridor_mask(_to_cartesian(points))
    assert mask.tolist() == [True, True, False, False, False, False]


def test_returns_one_boolean_per_point():
    mask = _front_corridor_mask(_to_cartesian(make_points((10, 0, 0, 0), (20, 0, 0, 0))))
    assert mask.shape == (2,)
    assert mask.dtype == bool


def test_lateral_limit_is_symmetric():
    # y = 20 * sin(az): +-3 deg -> +-1.05 m (inside), +-6 deg -> +-2.09 m (outside).
    points = make_points((20, 3, 0, 0), (20, -3, 0, 0), (20, 6, 0, 0), (20, -6, 0, 0))
    mask = _front_corridor_mask(_to_cartesian(points))
    assert mask.tolist() == [True, True, False, False]


def test_corridor_has_constant_width_with_distance():
    # Same lateral offset (1.0 m) at 5 m and 40 m: both must be kept, unlike a fixed angle cone.
    xyz = np.array([[5.0, 1.0, 0.0], [40.0, 1.0, 0.0]])
    assert _front_corridor_mask(xyz).tolist() == [True, True]


def test_custom_limits():
    xyz = np.array([[10.0, 1.0, 0.0]])
    assert _front_corridor_mask(xyz, half_width_m=1.5)[0]
    assert not _front_corridor_mask(xyz, half_width_m=0.5)[0]


def test_empty_input():
    mask = _front_corridor_mask(np.empty((0, 3)))
    assert mask.shape == (0,)


# extract_radar_measurements


def lead_points(velocity=4.2):
    """Points on a lead 23-25 m ahead, straight in front of the sensor."""
    return [(23.0, 0.0, 0.0, velocity), (23.1, 0.0, 0.0, velocity), (23.4, 0.0, 0.0, velocity),
            (24.0, 0.0, 0.0, velocity), (25.0, 0.0, 0.0, velocity)]


def test_empty_array_returns_none():
    assert extract_radar_measurements(np.empty((0, 4))) is None


def test_no_point_in_corridor_returns_none():
    points = make_points((18.0, 12.0, 0.0, 1.0), (25.0, 14.0, 0.0, 1.0), (0.5, 0.0, 0.0, 1.0))
    assert extract_radar_measurements(points) is None


def test_returns_radar_measurement():
    result = extract_radar_measurements(make_points(*lead_points()))
    assert isinstance(result, RadarMeasurement)


def test_percentile_zero_gives_nearest_point():
    result = extract_radar_measurements(make_points(*lead_points()), percentile=0)
    assert result.range_m == pytest.approx(23.0, abs=1e-6)


def test_percentile_fifty_gives_median():
    result = extract_radar_measurements(make_points(*lead_points()), percentile=50)
    assert result.range_m == pytest.approx(23.4, abs=1e-6)


def test_default_percentile_is_between_nearest_point_and_median():
    result = extract_radar_measurements(make_points(*lead_points()))
    assert 23.0 <= result.range_m <= 23.4


def test_range_is_longitudinal_not_ray_length():
    # depth 10 m at 5 deg (y = 0.87 m, inside the corridor): forward distance is 10 * cos(5 deg).
    points = make_points((10.0, 5.0, 0.0, 0.0))
    result = extract_radar_measurements(points, percentile=50)
    assert result.range_m == pytest.approx(10.0 * np.cos(np.radians(5.0)), abs=1e-6)


def test_range_rate_has_carla_velocity_sign():
    # CARLA velocity is negative when closing in, like range_rate: passed through unchanged.
    closing = extract_radar_measurements(make_points(*lead_points(velocity=-4.2)))
    opening = extract_radar_measurements(make_points(*lead_points(velocity=2.0)))
    assert closing.range_rate_mps == pytest.approx(-4.2, abs=1e-6)
    assert opening.range_rate_mps == pytest.approx(2.0, abs=1e-6)


def test_range_rate_zero_when_same_speed():
    result = extract_radar_measurements(make_points(*lead_points(velocity=0.0)))
    assert result.range_rate_mps == pytest.approx(0.0, abs=1e-9)


def test_range_rate_corrects_projection_on_axis():
    # Lead closing in at 4.2 m/s along the road, seen at different angles inside the corridor:
    # the radial velocity is 4.2 * cos(angle), the corrected longitudinal one must be 4.2.
    rows = [(25.0, az, 0.0, -4.2 * np.cos(np.radians(az))) for az in (-3.0, 0.0, 2.0, 3.0)]
    result = extract_radar_measurements(make_points(*rows))
    assert result.range_rate_mps == pytest.approx(-4.2, abs=1e-6)


def test_range_rate_is_robust_to_a_spurious_velocity():
    rows = lead_points(velocity=-4.2) + [(24.0, 0.0, 0.0, -40.0)]
    result = extract_radar_measurements(make_points(*rows))
    assert result.range_rate_mps == pytest.approx(-4.2, abs=1e-6)


def test_points_outside_corridor_do_not_affect_measurement():
    clean = extract_radar_measurements(make_points(*lead_points()))
    clutter = [
        (18.0, 12.0, 0.0, 99.0),   # next lane
        (12.7, 0.0, -4.5, 99.0),   # road
        (25.0, 14.0, 0.0, 99.0),   # guardrail
        (0.6, 0.0, 0.0, 99.0),     # own hood
    ]
    noisy = extract_radar_measurements(make_points(*(lead_points() + clutter)))
    assert noisy == clean


def test_vehicle_behind_the_lead_does_not_affect_measurement():
    # more points than the lead, own velocity and y (45 m * sin(1.5 deg) = 1.18 m, inside the corridor)
    far_vehicle = [(45.0, 1.5, 0.0, -2.0)] * 6
    clean = extract_radar_measurements(make_points(*lead_points()))
    both = extract_radar_measurements(make_points(*(lead_points() + far_vehicle)))
    assert both == clean


def test_n_points_counts_only_corridor_detections():
    rows = lead_points() + [(18.0, 12.0, 0.0, 1.0), (0.6, 0.0, 0.0, 1.0)]
    result = extract_radar_measurements(make_points(*rows))
    assert result.n_points == 5


def test_lateral_is_median_and_keeps_its_sign():
    # y = 20 * sin(3 deg) = 1.047 m, all on the same side.
    rows = [(20.0, 3.0, 0.0, 0.0)] * 3
    result = extract_radar_measurements(make_points(*rows))
    assert result.lateral_m == pytest.approx(20.0 * np.sin(np.radians(3.0)), abs=1e-6)

    mirrored = extract_radar_measurements(make_points(*[(20.0, -3.0, 0.0, 0.0)] * 3))
    assert mirrored.lateral_m == pytest.approx(-result.lateral_m, abs=1e-9)


def test_values_are_plain_python_numbers():
    result = extract_radar_measurements(make_points(*lead_points()))
    assert type(result.range_m) is float
    assert type(result.range_rate_mps) is float
    assert type(result.lateral_m) is float
    assert type(result.n_points) is int


def test_extract_does_not_modify_input():
    points = make_points(*lead_points())
    before = points.copy()
    extract_radar_measurements(points)
    np.testing.assert_array_equal(points, before)

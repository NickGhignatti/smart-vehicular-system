"""Radar noise model: noise, dropouts and ghosts."""

import dataclasses

import numpy as np
import pytest

from svs.config import RadarPerceptionConfig
from svs.perception.radar import extract_radar_measurements
from svs.perception.radar_noise import RadarDegrader


def lead_points(depth=20.0, n=10, closing=2.0):
    az = np.linspace(-0.03, 0.03, n)
    return np.column_stack([np.full(n, depth), az, np.zeros(n), np.full(n, closing)])


def test_radar_degrader_noise_dropout_and_ghosts():
    quiet = RadarPerceptionConfig(point_depth_noise_m=0.0, point_velocity_noise_mps=0.0, frame_dropout=0.0,
                                  ghosts_per_minute=0.0, target_depth_noise_m=0.0, target_velocity_noise_mps=0.0)
    pts = lead_points()
    assert np.array_equal(RadarDegrader(quiet).apply(pts, 5.0, 0.05), pts)
    always_drop = dataclasses.replace(quiet, frame_dropout=1.0)
    assert len(RadarDegrader(always_drop).apply(pts, 5.0, 0.05)) == 0

    ghosts = dataclasses.replace(quiet, ghosts_per_minute=6000.0, ghost_duration_s=0.5)
    deg = RadarDegrader(ghosts, np.random.default_rng(1))
    deg.apply(pts, 8.0, 0.05)                                  # ghost spawns
    first = deg._ghost[0]
    out = deg.apply(pts, 8.0, 0.05)
    assert len(out) > len(pts)
    assert deg._ghost[0] == pytest.approx(first - 8.0 * 0.05)  # stationary: approaches at ego speed
    ghost = out[len(pts):]
    assert np.all(ghost[:, 3] < -7.0)                           # CARLA sign: negative when closing in


def test_radar_target_noise_does_not_average_away_with_more_points():
    """One error per target and frame: 10 or 100 points, the measured range is as noisy."""
    cfg = RadarPerceptionConfig(target_depth_noise_m=0.10, frame_dropout=0.0, ghosts_per_minute=0.0)

    def spread(points):
        deg = RadarDegrader(cfg, np.random.default_rng(5))
        return np.std([extract_radar_measurements(deg.apply(lead_points(n=points), 0.0, 0.05)).range_m
                       for _ in range(400)])

    assert spread(10) == pytest.approx(0.10, abs=0.02)
    assert spread(100) == pytest.approx(0.10, abs=0.02)


def test_radar_ghost_hijacks_nearest_cluster():
    """Why radar-only false warnings happen: a closer stationary ghost wins the extraction."""
    ghosts = RadarPerceptionConfig(point_depth_noise_m=0.0, point_velocity_noise_mps=0.0, frame_dropout=0.0,
                                   ghosts_per_minute=6000.0, target_depth_noise_m=0.0, target_velocity_noise_mps=0.0)
    deg = RadarDegrader(ghosts, np.random.default_rng(3))
    for _ in range(3):
        out = deg.apply(lead_points(depth=45.0, closing=0.0), 8.0, 0.05)
    m = extract_radar_measurements(out)
    assert m.range_m < 41 and m.range_rate_mps < -7

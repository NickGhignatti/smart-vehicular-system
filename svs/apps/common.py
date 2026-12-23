"""Helpers shared by the CLI apps: video, mount geometry, CSV output."""

import csv
import logging
import math

import cv2

log = logging.getLogger(__name__)


def format_cell(value):
    if isinstance(value, float):
        return "n/a" if math.isnan(value) else f"{value:.3f}"
    return str(value)


def write_csv(rows, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: format_cell(v) for k, v in row.items()})


def open_video_writer(path, fps, width, height):
    path.parent.mkdir(parents=True, exist_ok=True)
    log.info("Recording to %s", path)
    return cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))


def settle(sim, sync, seconds=1.0):
    """Tick for `seconds` so freshly spawned cars (dropped from 0.3 m) rest on the road.

    Measuring the camera height right after spawning read ~1.7 m instead of 1.4 m: the ground
    distance came out ~20% too long.
    """
    dt = sim.world.get_settings().fixed_delta_seconds or 0.05
    for _ in range(max(1, int(round(seconds / dt)))):
        sync.get(sim.tick())


def camera_height_above_road(world, camera):
    """Measured camera height over the road surface (call after `settle`)."""
    location = camera.get_transform().location
    waypoint = world.get_map().get_waypoint(location, project_to_road=True)
    return location.z - waypoint.transform.location.z


def bumper_offset(ego, sensor_x):
    """How far the ego front bumper is ahead of a sensor mounted at x=sensor_x."""
    bb = ego.bounding_box
    return bb.location.x + bb.extent.x - sensor_x

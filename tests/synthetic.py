"""Synthetic scenes for offline tests: a car is a 3D box standing on the road."""

import itertools

import numpy as np

from svs.data.recording import FrameData, Recording, RecordingMeta
from svs.perception.camera_geometry import PinholeCamera
from svs.perception.detector import Detection
from svs.sim.ground_truth import LeadTruth, time_to_collision

# The project camera: 640x360, FOV 60, Lab4 mount (1.4 m high, pitch -6).
CAMERA = PinholeCamera(width=640, height=360, fov_deg=60.0, mount_height_m=1.4, pitch_deg=-6.0)


def car_box(camera, distance_m, lateral_m=0.0, width_m=1.85, height_m=1.5, length_m=4.5, clip=True):
    """Pixel box of a car whose rear face is distance_m ahead of the camera (horizontally).

    The box sits flat on the road, so the bottom edge of its image is exactly the rear face:
    tests use bottom_to_rear_m=0 to match.
    """
    xs = (distance_m, distance_m + length_m)
    ys = (lateral_m - width_m / 2, lateral_m + width_m / 2)
    zs = (-camera.mount_height_m, -camera.mount_height_m + height_m)
    corners = np.array(list(itertools.product(xs, ys, zs)))
    uv = camera.project(corners)
    x1, y1 = uv.min(axis=0)
    x2, y2 = uv.max(axis=0)
    if clip:
        x1, x2 = np.clip([x1, x2], 0, camera.width)
        y1, y2 = np.clip([y1, y2], 0, camera.height)
    return (float(x1), float(y1), float(x2), float(y2))


def car_detection(camera, distance_m, lateral_m=0.0, noise_px=0.0, rng=None, **kwargs):
    box = np.array(car_box(camera, distance_m, lateral_m, **kwargs))
    if noise_px > 0:
        box = box + rng.normal(0.0, noise_px, size=4)
    return Detection(tuple(float(c) for c in box), 1.0, "car")


def make_meta(**overrides):
    """RecordingMeta for the project camera; any field can be overridden."""
    fields = dict(source="synthetic", scenario="test", seed=1, dt=0.05,
                  camera=dict(width=640, height=360, fov=60.0, pitch=-6.0, x=1.8, z=1.4),
                  camera_mount_height_m=1.4, camera_bumper_offset_m=0.6, radar_bumper_offset_m=0.4)
    fields.update(overrides)
    return RecordingMeta(**fields)


def following_recording(seconds=25.0, dt=0.05, ego_speed=5.0):
    """Ego following a lead whose gap swings between 10 and 20 m."""
    recording = Recording(make_meta(source="carla", scenario="following", dt=dt))
    for i in range(int(seconds / dt)):
        t = i * dt
        gap, rate = 15.0 + 5.0 * np.sin(0.4 * t), 2.0 * np.cos(0.4 * t)
        points = np.column_stack([np.full(10, gap + 0.4), np.linspace(-0.03, 0.03, 10),
                                  np.linspace(-0.01, 0.01, 10), np.full(10, rate)])
        truth = LeadTruth(gap, 0.0, rate, ego_speed, ego_speed + rate, time_to_collision(gap, rate))
        recording.append(FrameData(i, round(t, 6), ego_speed, [car_detection(CAMERA, gap + 0.6)], points, truth))
    return recording

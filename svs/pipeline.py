"""The whole per-frame processing chain, shared by live CARLA runs and offline replays.

Per frame:
1. camera: clean boxes + noise -> lead box -> CameraMeasurement (gap, sigma); CutInWatch watches the other boxes;
2. radar: points + degradation -> objects in the corridor (radar_clusters) -> the one to measure;
3. estimator (Kalman filter or raw baseline) -> TrackEstimate;
4. ForwardCollisionWarning reads the estimate; GapController reads the estimate, the cars in the
   neighbouring lanes (adjacent_lane_objects) and the cut-in flag.

Both sensors select the lead inside a lane corridor bent along the ego's predicted path
(curvature = yaw rate / speed, see path_curvature), so a lead in a curve is not lost.

Perception (noise, detection, measurements) does not depend on the mode, and every random
source is seeded per run: replaying one recording in camera / radar / fused mode gives all
modes exactly the same measurements, so differences come from the estimator alone.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from svs.control.acc import ControlCommand, GapController
from svs.decision.warning import ForwardCollisionWarning, WarningState
from svs.fusion.measurements import GapMeasurement, from_camera, from_radar, vehicle_like
from svs.fusion.tracker import TrackEstimate, make_estimator
from svs.perception.camera_geometry import PinholeCamera
from svs.perception.camera_tracker import CameraMeasurement, FrontCameraTracker
from svs.perception.cut_in import CutInWatch
from svs.perception.detector import perturb_detections
from svs.perception.radar import RadarMeasurement, adjacent_lane_objects, radar_clusters
from svs.perception.radar_noise import RadarDegrader


def path_curvature(yaw_rate_rps, speed_mps, cfg):
    """Curvature (1/m, positive right) of the ego's predicted path; cfg: PathConfig."""
    if not cfg.use_yaw_rate or speed_mps < cfg.min_speed_mps or not np.isfinite(yaw_rate_rps):
        return 0.0
    return float(np.clip(yaw_rate_rps / speed_mps, -cfg.max_curvature, cfg.max_curvature))


@dataclass(frozen=True)
class StepResult:
    timestamp: float
    camera: Optional[CameraMeasurement]      # raw camera measurement (before the filter)
    radar: Optional[RadarMeasurement]        # raw radar measurement (before the filter)
    camera_gap: Optional[GapMeasurement]
    radar_gap: Optional[GapMeasurement]
    estimate: TrackEstimate
    warning: WarningState
    command: ControlCommand
    detections: list                         # boxes after the noise model (for drawing)
    curvature: float = 0.0                   # predicted-path curvature used by the corridors
    cut_in: bool = False                     # letting a car in from the side (svs.perception.cut_in)


class Pipeline:
    def __init__(self, cfg, meta, mode="fused", seed=0):
        """
        cfg: AppConfig; meta: RecordingMeta (camera geometry and sensor offsets of the run);
        mode: one of svs.fusion.tracker.MODES; seed: noise seed (use the same for every mode).
        """
        self.cfg = cfg
        self.meta = meta
        self.mode = mode
        self.radar_vertical_fov_deg = meta.radar.get("vertical_fov", cfg.radar.vertical_fov)
        cam = meta.camera
        pc = cfg.camera_perception
        height = pc.mount_height_m if pc.mount_height_m > 0 else meta.camera_mount_height_m
        self.camera_model = PinholeCamera(int(cam["width"]), int(cam["height"]), float(cam["fov"]),
                                          height, float(cam["pitch"]))
        noisy = meta.detector == "instance"   # real detectors (YOLO) already have their own noise
        self._rng_camera, rng_radar = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
        self._noise_px = pc.instance_noise_px if noisy else 0.0
        self._miss_rate = pc.instance_miss_rate if noisy else 0.0
        self.camera_tracker = FrontCameraTracker(self.camera_model, pc, meta.camera_bumper_offset_m)
        self.cut_in = CutInWatch(self.camera_model, pc)
        self.radar_degrader = RadarDegrader(cfg.radar_perception, rng_radar)
        self.estimator = make_estimator(mode, cfg.fusion)
        self.warning = ForwardCollisionWarning(cfg.warning)
        self.controller = GapController(cfg.control)
        self._previous_speed = None

    def step(self, frame, dt=None):
        """frame: svs.data.recording.FrameData; returns a StepResult."""
        dt = self.meta.dt if dt is None else dt
        cfg = self.cfg

        curvature = path_curvature(frame.ego_yaw_rate_rps, frame.ego_speed_mps, cfg.path)
        # Recordings keep the boxes clean, so the noise can change without re-running the simulator.
        detections = perturb_detections(frame.detections, self.camera_model.width, self.camera_model.height,
                                        self._noise_px, self._miss_rate, self._rng_camera)
        camera = self.camera_tracker.update(frame.frame, frame.timestamp, detections, curvature)
        cut_in = self.cut_in.update(dt, detections, self.camera_tracker.lead,
                                    frame.ego_speed_mps, frame.ego_yaw_rate_rps)
        points = self.radar_degrader.apply(frame.radar_points, frame.ego_speed_mps, dt)
        clusters = radar_clusters(points, curvature=curvature)
        radar, radar_gap = self._associate_radar(clusters, dt)
        camera_gap = from_camera(camera, cfg.fusion.camera_sigma_scale)

        # Ego acceleration from the speed sensor: a known input of the Kalman prediction.
        ego_accel = 0.0 if self._previous_speed is None else (frame.ego_speed_mps - self._previous_speed) / dt
        self._previous_speed = frame.ego_speed_mps
        estimate = self.estimator.step(dt, camera=camera_gap, radar=radar_gap, ego_accel=ego_accel)
        warning = self.warning.step(dt, estimate, frame.ego_speed_mps)
        neighbours = [m for m in adjacent_lane_objects(points, curvature=curvature)
                      if vehicle_like(m, cfg.radar_perception, self.radar_vertical_fov_deg)]
        command = self.controller.step(dt, estimate, frame.ego_speed_mps, neighbours, cut_in)
        return StepResult(frame.timestamp, camera, radar, camera_gap, radar_gap, estimate, warning, command,
                          detections, curvature, cut_in)

    def _radar_gap(self, m):
        return from_radar(m, self.meta.radar_bumper_offset_m, self.cfg.radar_perception,
                          self.radar_vertical_fov_deg, self.cfg.fusion.radar_sigma_scale)

    def _associate_radar(self, clusters, dt):
        """Pick the radar object to measure: the nearest one, unless it does not look like a vehicle
        (ghost, guardrail) and a farther one matches the tracked lead's prediction. A nearer
        *vehicle* always wins (cut-in, stopped car): the tracker decides whether it is the new lead."""
        if not clusters:
            return None, None
        nearest = (clusters[0], self._radar_gap(clusters[0]))
        predicted = self.estimator.predicted_gap(dt)
        if predicted is None or len(clusters) == 1 or (nearest[1] is not None and nearest[1].vehicle_like):
            return nearest
        for m in clusters[1:]:
            g = self._radar_gap(m)
            if g is not None and g.vehicle_like and abs(g.gap_m - predicted) <= 3.0 * g.sigma_gap_m + 1.0:
                return m, g
        return nearest


def replay(recording, cfg, mode, seed=None):
    """Run the pipeline over a whole recording (open loop); returns the list of StepResults."""
    seed = recording.meta.seed if seed is None else seed
    pipeline = Pipeline(cfg, recording.meta, mode, seed)
    return [pipeline.step(frame) for frame in recording]

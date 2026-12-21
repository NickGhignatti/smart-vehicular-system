"""Recorded runs: the per-frame sensor inputs and ground truth of one scenario.

Recording once and replaying offline is what makes the camera / radar / fused comparison
fair (every mode sees the same frames) and lets us tune without the simulator.

What is stored is the *input* of the pipeline, before any noise model:
- clean camera boxes (instance-segmentation detector) or real detector boxes (YOLO);
- raw radar detections [depth, azimuth, altitude, velocity];
- ego speed (the "ego-vehicle speed" sensor of the assignment) and yaw rate (to bend the
  sensors' lane corridor along the predicted path in curves);
- ground truth (evaluation only) and the collision sensor.
Noise, dropouts and ghosts are applied at replay time, with a seed.

File format: one numpy .npz (no pickle). Variable-length data (boxes, radar points) is
stored flat with an index array: the items of frame i are rows index[i]:index[i+1].
"""

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from svs.decision.warning import time_to_collision
from svs.perception.detector import Detection

TRUTH_MIN_CLOSING_MPS = 0.1


@dataclass(frozen=True)
class LeadTruth:
    gap_m: float           # bumper-to-bumper distance along the ego heading
    lateral_m: float       # lateral distance from the ego and its lead
    range_rate_mps: float  # d(gap)/dt: negative = closing in, positive = opening
    lead_speed_mps: float

    @property
    def ttc_s(self):
        """Infinite for a negative gap: a car partly alongside is not a lead ahead."""
        if self.gap_m < 0.0:
            return math.inf
        return time_to_collision(self.gap_m, -self.range_rate_mps, TRUTH_MIN_CLOSING_MPS)


@dataclass
class RecordingMeta:
    source: str                      # "carla"
    scenario: str
    seed: int
    dt: float
    camera: dict                     # width, height, fov, pitch, x, z (CameraConfig fields)
    camera_mount_height_m: float     # measured camera height above the road
    camera_bumper_offset_m: float    # ego front bumper ahead of the camera
    radar_bumper_offset_m: float     # ego front bumper ahead of the radar
    detector: str = "instance"       # how the boxes were produced
    # Time windows [t_start, t_end, kind] of scripted events (cut-in), used to annotate plots.
    events: list = field(default_factory=list)
    notes: str = ""
    radar: dict = field(default_factory=dict)      # RadarConfig fields of the run


@dataclass
class FrameData:
    frame: int
    timestamp: float
    ego_speed_mps: float
    detections: list                 # list[Detection], clean
    radar_points: np.ndarray         # (N, 4) [depth, azimuth, altitude, velocity]
    truth: Optional[LeadTruth] = None
    ego_yaw_rate_rps: float = 0.0    # rad/s, positive = turning right (same side as radar / camera y)
    collision: bool = False          # the ego collision sensor fired in this frame
    throttle: float = math.nan       # pedals applied to the ego in this frame (NaN: not recorded)
    brake: float = math.nan
    safety_brake: bool = False       # the runner's ground-truth safety brake overrode the driver


class Recording:
    def __init__(self, meta, frames=None):
        self.meta = meta
        self.frames = list(frames or [])

    def __len__(self):
        return len(self.frames)

    def __iter__(self):
        return iter(self.frames)

    def append(self, frame):
        self.frames.append(frame)

    @property
    def duration_s(self):
        return len(self.frames) * self.meta.dt

    def truth_array(self, name):
        """Ground-truth field over time as a float array (NaN where unknown)."""
        return np.array([getattr(f.truth, name) if f.truth is not None else np.nan for f in self.frames])

    def timestamps(self):
        return np.array([f.timestamp for f in self.frames])

    # --- persistence ---------------------------------------------------------------------

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        frames = self.frames

        det_index = np.cumsum([0] + [len(f.detections) for f in frames])
        boxes = [d.box for f in frames for d in f.detections]
        radar_index = np.cumsum([0] + [len(f.radar_points) for f in frames])
        radar = [np.asarray(f.radar_points, dtype=np.float32).reshape(-1, 4) for f in frames]

        def truth(name):
            return np.array([getattr(f.truth, name) if f.truth else np.nan for f in frames], dtype=np.float64)

        np.savez_compressed(
            path,
            meta_json=np.array(json.dumps(asdict(self.meta))),
            frame=np.array([f.frame for f in frames], dtype=np.int64),
            timestamp=np.array([f.timestamp for f in frames], dtype=np.float64),
            ego_speed=np.array([f.ego_speed_mps for f in frames], dtype=np.float64),
            det_index=det_index.astype(np.int64),
            det_boxes=np.array(boxes, dtype=np.float32).reshape(-1, 4),
            det_scores=np.array([d.score for f in frames for d in f.detections], dtype=np.float32),
            det_labels=np.array([d.label for f in frames for d in f.detections], dtype="<U16"),
            radar_index=radar_index.astype(np.int64),
            radar_points=np.vstack(radar) if radar else np.empty((0, 4), dtype=np.float32),
            gt_gap=truth("gap_m"),
            gt_lateral=truth("lateral_m"),
            gt_range_rate=truth("range_rate_mps"),
            gt_lead_speed=truth("lead_speed_mps"),
            ego_yaw_rate=np.array([f.ego_yaw_rate_rps for f in frames], dtype=np.float64),
            collision=np.array([f.collision for f in frames], dtype=bool),
            throttle=np.array([f.throttle for f in frames], dtype=np.float64),
            brake=np.array([f.brake for f in frames], dtype=np.float64),
            safety_brake=np.array([f.safety_brake for f in frames], dtype=bool),
        )
        return path

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as npz:
            z = dict(npz)   # NpzFile decompresses the whole array on every z[key]
            stored = json.loads(str(z["meta_json"]))
            meta = RecordingMeta(**stored)
            frames = []
            di, ri = z["det_index"], z["radar_index"]
            boxes, scores, labels = z["det_boxes"], z["det_scores"], z["det_labels"]
            radar = z["radar_points"]
            yaw_rate, collision = z["ego_yaw_rate"], z["collision"]
            throttle, brake, safety = z["throttle"], z["brake"], z["safety_brake"]
            for i in range(len(z["frame"])):
                dets = [Detection(tuple(float(c) for c in boxes[k]), float(scores[k]), str(labels[k]))
                        for k in range(di[i], di[i + 1])]
                gap = float(z["gt_gap"][i])
                truth = None
                if not math.isnan(gap):
                    rate = float(z["gt_range_rate"][i])
                    truth = LeadTruth(gap, float(z["gt_lateral"][i]), rate, float(z["gt_lead_speed"][i]))
                frames.append(FrameData(int(z["frame"][i]), float(z["timestamp"][i]), float(z["ego_speed"][i]),
                                        dets, radar[ri[i]:ri[i + 1]].astype(np.float64), truth,
                                        float(yaw_rate[i]), bool(collision[i]), float(throttle[i]),
                                        float(brake[i]), bool(safety[i])))
        return cls(meta, frames)

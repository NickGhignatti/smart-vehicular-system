"""Vehicle detectors for the front camera.

- InstanceSegmentationDetector: built on CARLA's `sensor.camera.instance_segmentation`.
  It sees exactly which pixels belong to which vehicle (so occlusion is handled for free).
- ReplayDetector: adds pixel noise and random misses to those boxes, so they behave like a
  real detector's.
- YoloDetector: a pretrained YOLO on the RGB image (optional, needs `ultralytics`).
"""

from dataclasses import dataclass

import numpy as np

# CARLA 0.9.14+ semantic tags (CityScapes palette) for road vehicles.
VEHICLE_TAGS = {14: "car", 15: "truck", 16: "bus"}


@dataclass(frozen=True)
class Detection:
    box: tuple  # (x1, y1, x2, y2) in pixels, x2/y2 exclusive
    score: float
    label: str

    @property
    def width(self):
        return self.box[2] - self.box[0]

    @property
    def height(self):
        return self.box[3] - self.box[1]

    @property
    def center_u(self):
        return (self.box[0] + self.box[2]) / 2.0

    @property
    def bottom_v(self):
        return float(self.box[3])


def iou(a, b):
    """Intersection over union of two (x1, y1, x2, y2) boxes."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def decode_instance_image(bgra):
    """CARLA instance-segmentation image -> (semantic tag, instance id) per pixel.

    The red channel holds the semantic tag; green and blue together encode the instance id.
    """
    tags = bgra[:, :, 2]
    ids = bgra[:, :, 1].astype(np.int32) + (bgra[:, :, 0].astype(np.int32) << 8)
    return tags, ids


def perturb_detections(detections, width, height, noise_px, miss_rate, rng, border_px=1.0):
    """Make perfect boxes look like a real detector's: Gaussian edge noise and random misses.

    Edges that touch the image border stay on it: a truncated object is still truncated, so
    the distance estimation keeps refusing to use that edge.
    """
    limits = np.array([0.0, 0.0, width, height])
    out = []
    for det in detections:
        if miss_rate > 0 and rng.random() < miss_rate:
            continue
        box = np.array(det.box, dtype=float)
        on_border = np.abs(box - limits) <= border_px
        if noise_px > 0:
            box = np.where(on_border, box, box + rng.normal(0.0, noise_px, size=4))
        box = np.clip(box, 0, [width, height, width, height])
        out.append(Detection(tuple(float(x) for x in box), det.score, det.label))
    return out


class InstanceSegmentationDetector:

    def __init__(self, min_pixels=40):
        self.min_pixels = min_pixels

    def clean_boxes(self, instance_bgra):
        """Exact box of every visible vehicle (only its visible pixels, so occlusion is handled)."""
        tags, ids = decode_instance_image(instance_bgra)
        vehicle = np.isin(tags, list(VEHICLE_TAGS))
        detections = []
        for instance_id in np.unique(ids[vehicle]):
            rows, cols = np.nonzero(vehicle & (ids == instance_id))
            if rows.size < self.min_pixels:
                continue
            box = (float(cols.min()), float(rows.min()), float(cols.max() + 1), float(rows.max() + 1))
            label = VEHICLE_TAGS[int(np.bincount(tags[rows, cols]).argmax())]
            detections.append(Detection(box, 1.0, label))
        return detections


class ReplayDetector:
    """Detector for recorded runs: the boxes come with the frame (images["detections"]).

    Recordings store clean boxes; the same noise/miss model as the live detector is applied
    here, so the detector noise can be changed without re-running the simulator.
    """
    def __init__(self, width, height, noise_px=0.0, miss_rate=0.0, rng=None):
        self.width = width
        self.height = height
        self.noise_px = noise_px
        self.miss_rate = miss_rate
        self.rng = rng if rng is not None else np.random.default_rng()

    def detect(self, images):
        return perturb_detections(images["detections"], self.width, self.height,
                                  self.noise_px, self.miss_rate, self.rng)


class YoloDetector:
    # COCO class ids.
    CLASSES = {2: "car", 5: "bus", 7: "truck"}

    def __init__(self, cfg):
        """cfg: CameraPerceptionConfig (yolo_model, yolo_confidence)."""
        try:
            from ultralytics import YOLO
        except ImportError as err:
            raise ImportError("YOLO detector needs: pip install -r requirements-yolo.txt") from err
        self.model = YOLO(cfg.yolo_model)
        self.confidence = cfg.yolo_confidence

    def detect(self, images):
        result = self.model(images["rgb"], conf=self.confidence, classes=list(self.CLASSES), verbose=False)[0]
        boxes = result.boxes
        return [
            Detection(tuple(float(x) for x in xyxy), float(score), self.CLASSES[int(cls)])
            for xyxy, score, cls in zip(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy())
        ]

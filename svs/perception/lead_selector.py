"""Pick the lead vehicle among the camera detections: the nearest one in our lane.

Like the radar "front corridor" (keep only what is straight ahead), applied to boxes
instead of points. The gate is on the box edge nearest to our path, not its
centre, so a car cutting in (or clipped by the image border) is a candidate as soon as its flank
is in our lane. A small hysteresis keeps the choice stable: the box
that was the lead in the previous frame gets a slightly wider corridor, so a lead
drifting near the lane edge does not flicker in and out. In a curve the corridor bends
along the ego's predicted path (curvature = yaw rate / speed), as the radar corridor does.
"""

from svs.perception.detector import iou
from svs.perception.radar import path_lateral


def box_ground_distance(det, camera, border_px):
    """Ground-plane distance of a box, or None when its bottom edge is cut off or above the horizon."""
    if det.box[3] < camera.height - border_px:
        return camera.ground_distance(det.bottom_v)
    return None


def rough_distance(det, camera, car_width_m, border_px):
    """Quick distance used only to sort and gate boxes (ground plane, else width)."""
    d = box_ground_distance(det, camera, border_px)
    return d if d is not None else camera.width_distance(det.width, car_width_m)


class LeadSelector:
    def __init__(self, camera, cfg):
        """camera: PinholeCamera; cfg: CameraPerceptionConfig (the lane, box and car-size settings)."""
        self.camera = camera
        self.cfg = cfg

        self.previous = None  # last selected Detection
        self.misses = 0

    def update(self, detections, curvature=0.0):
        """Return the lead Detection for this frame, or None.

        curvature: of the ego's predicted path, 1/m, positive = turning right (0 = straight corridor).
        """
        best, best_d = None, float("inf")
        for det in detections:
            if det.width < self.cfg.min_box_px or det.height < self.cfg.min_box_px:
                continue
            d = rough_distance(det, self.camera, self.cfg.car_width_m, self.cfg.border_px)
            if d is None or d <= 0:
                continue

            gate = self.cfg.lane_half_width_m
            if self.previous is not None and iou(det.box, self.previous.box) >= self.cfg.lead_min_iou:
                gate += self.cfg.lane_margin_m
            # inner edge, not centre: a car squeezing in counts once its flank is in our lane;
            # that edge is the car's nose, car_length_m further than the rear face
            far = d + self.cfg.car_length_m
            path = float(path_lateral(d, curvature))     # where the car's rear is on our path
            left, right = (self.camera.lateral_offset(u, far) - path for u in (det.box[0], det.box[2]))
            if (0.0 if left <= 0.0 <= right else min(abs(left), abs(right))) > gate - self.cfg.intrusion_m:
                continue

            if d < best_d:
                best, best_d = det, d

        if best is None:
            self.misses += 1
            if self.misses > self.cfg.max_misses:
                self.previous = None
            return None

        self.previous = best
        self.misses = 0
        return best

"""Camera-only "let it in" trigger: a car right beside us is coming into our lane.

We only have a front camera and a front radar, so a car that squeezes in from the side at walking
pace is seen late and its distance is unreliable (box cut by the image border). This uses no
distance: it watches the inner edge of each nearby box (the one facing our lane) and fires when
that edge moves towards the image centre, fast and steadily, while we are slow. Then the controller
stops gently and waits hold_s: by then the car is in front of us and the fused estimate follows it
(releasing as soon as the camera picks it as lead is too early: the filter still holds the old lead).

What else moves the inner edge, and how it is ruled out:
- we catch up with a slower car beside us: its edge moves outwards (the box grows away from us);
- a car beside us drives away: its bottom rises in the image (not_shrinking);
- we steer: the shift from our own rotation (f * yaw_rate * dt) is subtracted;
- detector noise: the edge speed is smoothed and must hold for `frames` frames in a row;
- our current lead: it is already in our lane, the gap controller handles it.
"""

from svs.perception.detector import iou


class CutInWatch:
    def __init__(self, camera, cfg):
        """camera: PinholeCamera; cfg: CameraPerceptionConfig (cut_in_* fields)."""
        self.camera = camera
        self.cfg = cfg
        self.min_speed_pxps = cfg.cut_in_speed_pxps * camera.width / 640
        self.tracks = []        # dicts: box, side, speed (px/s inwards, smoothed), frames
        self.timer = 0.0        # time left to wait for the car we are letting in

    def update(self, dt, detections, lead, ego_speed_mps, yaw_rate_rps):
        """Returns True while we should be letting a car in. lead: the camera's lead Detection or None."""
        cfg, cam = self.cfg, self.camera
        rotation = cam.f * yaw_rate_rps * dt     # turning right moves the whole image left
        tracks = []
        for det in detections:
            if det.width < cfg.min_box_px or det.height < cfg.min_box_px:
                continue
            side = 1 if det.center_u > cam.cx else -1        # +1: car on our right
            inner = det.box[0] if side > 0 else det.box[2]
            prev = max((t for t in self.tracks if t["side"] == side), default=None,
                       key=lambda t: iou(t["box"], det.box))
            if prev is None or iou(prev["box"], det.box) < cfg.cut_in_min_iou:
                tracks.append({"box": det.box, "side": side, "speed": 0.0, "frames": 0})
                continue
            prev_inner = prev["box"][0] if side > 0 else prev["box"][2]
            inward = -side * (inner - prev_inner + rotation) / dt
            speed = prev["speed"] + cfg.cut_in_smoothing * (inward - prev["speed"])
            bottom = det.box[3]
            close = bottom >= cam.height - cfg.border_px or (cam.ground_distance(bottom) or 1e9) < cfg.cut_in_range_m
            not_shrinking = bottom >= prev["box"][3] - cfg.sigma_px
            is_lead = lead is not None and iou(lead.box, det.box) >= cfg.cut_in_min_iou
            moving_in = speed > self.min_speed_pxps and close and not_shrinking and not is_lead
            frames = prev["frames"] + 1 if moving_in else 0
            if frames >= cfg.cut_in_frames and ego_speed_mps < cfg.cut_in_max_speed_mps:
                self.timer = cfg.cut_in_hold_s
            tracks.append({"box": det.box, "side": side, "speed": speed, "frames": frames})
        self.tracks = tracks
        self.timer = max(0.0, self.timer - dt)
        return self.timer > 0.0

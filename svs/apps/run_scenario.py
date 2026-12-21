"""`python -m svs run`: one scenario in CARLA with the full pipeline live.

Every frame: sensors -> clean boxes + radar points -> FrameData (saved) -> Pipeline.step
-> HUD widget. Vehicles:
- lead: follows the scenario speed profile (svs.scenarios), lane keeping;
- ego: the GapController drives using the --mode estimate (closed loop);
- the rest of the queue, and in the cut-in scenarios one adjacent car that changes into our lane.
A safety brake applies full brake when the ground-truth gap is below 1 m; it is logged and counted
(the cut-in scenarios trigger it). A collision sensor on the ego records real contacts.
Scripted vehicles slow down before bends (LaneKeeper.curve_speed).

Ground truth follows the ego lane through curves and junctions (centre line ahead from the
map, svs.sim.traffic.lane_route), and the frames also store the ego yaw rate (for the curved
sensor corridors).

The recording is saved to OUTPUT_DIR/recordings/carla/ (also on Ctrl+C).
"""

import dataclasses
import logging
import math
import time
from dataclasses import asdict

import carla
import cv2
import numpy as np

from svs.apps.common import bumper_offset, camera_height_above_road, open_video_writer, settle
from svs.apps.evaluate import write_csv
from svs.data.recording import FrameData, Recording, RecordingMeta
from svs.driving_metrics import driving_row
from svs.hud import draw_warning_hud
from svs.perception.detector import InstanceSegmentationDetector, YoloDetector
from svs.pipeline import Pipeline
from svs.scenarios import make_scenario
from svs.sim.ground_truth import nearest_lead_truth, speed_mps
from svs.sim.sensors import SensorSync, image_to_bgr, image_to_bgra, radar_to_array, spawn_camera, spawn_radar
from svs.sim.session import CarlaSession
from svs.sim.spawn import actor_name, follow_spectator
from svs.sim.traffic import LaneKeeper, lane_route
from svs.sim.traffic_queue import TrafficQueue

log = logging.getLogger(__name__)

SAFETY_GAP_M = 1.0
STANDING_SPEED_MPS = 0.1     # below this the ego counts as stopped
TRUTH_HORIZON_M = 100.0      # how far ahead along the lane the ground truth looks for the lead


def _weather(name):
    preset = getattr(carla.WeatherParameters, name, None)
    if preset is None:
        raise SystemExit(f"Unknown weather preset {name!r} (see carla.WeatherParameters, e.g. ClearNoon, HardRainNoon)")
    return preset


def run(cfg, scenario="slow_jam", seed=42, seconds=90.0, mode="fused",
        detector_name=None, weather="ClearNoon", display=True, video=False, metrics=False):
    pcfg = cfg.camera_perception
    if detector_name:
        pcfg = dataclasses.replace(pcfg, detector=detector_name)
        cfg = dataclasses.replace(cfg, camera_perception=pcfg)
    dt = cfg.carla.fixed_delta_seconds
    plan = make_scenario(scenario, seed, seconds, dt)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = cfg.output_dir / "recordings" / "carla" / f"{scenario}_{seed}_{stamp}.npz"
    recording = None

    with CarlaSession(cfg.carla) as sim:
        world, carla_map = sim.world, sim.world.get_map()
        world.set_weather(_weather(weather))

        traffic = TrafficQueue(sim, plan, seed)
        ego = traffic.ego
        ego_lane = LaneKeeper(carla_map, ego)
        # Sensors: RGB (+ aligned instance segmentation) camera and radar.
        sync = SensorSync(timeout=cfg.sensor_timeout)
        rgb_camera = sim.track(spawn_camera(world, ego, cfg.camera))
        sync.add("rgb", rgb_camera)
        if pcfg.detector == "instance":
            sync.add("instance", sim.track(spawn_camera(world, ego, cfg.camera, role_name="svs_front_instance",
                                                        blueprint="sensor.camera.instance_segmentation")))
            clean_detector, yolo = InstanceSegmentationDetector(pcfg.instance_min_pixels), None
        else:
            clean_detector, yolo = None, YoloDetector(pcfg)
        sync.add("radar", sim.track(spawn_radar(world, ego, cfg.radar)))
        collisions = CollisionLog(sim.track(spawn_collision_sensor(world, ego)))
        settle(sim, sync)          # cars rest on the road before measuring the camera height

        meta = RecordingMeta(
            source="carla", scenario=scenario, seed=seed, dt=dt, camera=asdict(cfg.camera),
            camera_mount_height_m=camera_height_above_road(world, rgb_camera),
            camera_bumper_offset_m=bumper_offset(ego, cfg.camera.x),
            radar_bumper_offset_m=bumper_offset(ego, cfg.radar.x),
            detector=pcfg.detector, events=list(plan.events), radar=asdict(cfg.radar),
            notes=f"map={carla_map.name} weather={weather} mode={mode} "
                  f"carla={sim.client.get_server_version()}")
        log.info("Camera %.2f m above road; bumper offsets camera %.2f m, radar %.2f m",
                 meta.camera_mount_height_m, meta.camera_bumper_offset_m, meta.radar_bumper_offset_m)
        recording = Recording(meta)
        pipeline = Pipeline(cfg, meta, mode, seed=seed)
        view = HudView(cfg, mode, has_window=display, video_path=out.with_suffix(".mp4") if video else None)

        traffic.prepare_cut_in(meta)
        previous_yaw = ego.get_transform().rotation.yaw
        log_every = int(round(1.0 / dt))
        try:
            for step in range(len(plan.lead_speed)):
                frame = sim.tick()
                data = sync.get(frame)
                t = step * dt
                ego_v = speed_mps(ego)
                ego_tf = ego.get_transform()
                yaw_rate = math.radians((ego_tf.rotation.yaw - previous_yaw + 180.0) % 360.0 - 180.0) / dt
                previous_yaw = ego_tf.rotation.yaw
                lane_wp = ego_lane.lane_waypoint()
                if lane_wp is not None:
                    # Start the centre line a bit behind the ego so its own projection is on it.
                    start = (lane_wp.previous(5.0) or [lane_wp])[0]
                    route = lane_route(start, TRUTH_HORIZON_M + 5.0, lane_id=ego_lane.lane_id)
                    half = 0.5 * lane_wp.lane_width
                    truth = nearest_lead_truth(ego, traffic.vehicles, half, route_xy=route)
                else:
                    truth = nearest_lead_truth(ego, traffic.vehicles)
                collided = collisions.since(frame, t)

                # --- perception input ---
                if data.get("instance") is not None:
                    detections = clean_detector.clean_boxes(image_to_bgra(data["instance"]))
                elif yolo is not None and data.get("rgb") is not None:
                    detections = yolo.detect({"rgb": image_to_bgr(data["rgb"])})
                else:
                    detections = []
                points = radar_to_array(data["radar"]) if data.get("radar") is not None else np.empty((0, 4))
                frame_data = FrameData(
                    frame, round(t, 6), ego_v, detections, points, truth, ego_yaw_rate_rps=yaw_rate,
                    collision=collided)
                recording.append(frame_data)
                result = pipeline.step(frame_data, dt)

                traffic.step(t, dt, truth, float(plan.lead_speed[step]))

                drive_ego(ego_lane, result.command, frame_data, collisions.has_crashed)
                follow_spectator(sim.spectator, ego.get_transform())

                if step % log_every == 0:
                    _log_status(t, frame_data, result, mode)
                if not view.show(data.get("rgb"), result, truth):
                    break
        except KeyboardInterrupt:
            log.info("Interrupted")
        finally:
            view.close()
            if recording is not None and len(recording):
                recording.save(out)
                log.info("Recording (%d frames, %.0f s) saved to %s", len(recording), recording.duration_s, out)
                if metrics:
                    row = driving_row(recording, cfg)
                    write_csv([row], out.with_name(out.stem + "_driving.csv"))
                    for key, value in row.items():
                        log.info("  %-22s %s", key, f"{value:.2f}" if isinstance(value, float) else value)
            safety_brakes = sum(f.safety_brake for f in recording)
            if safety_brakes:
                log.warning("Safety brake used on %d frames (ground-truth gap < %.1f m)", safety_brakes, SAFETY_GAP_M)
            contacts = sum(f.collision for f in recording)
            if contacts:
                log.warning("Collision sensor fired on %d frames (%s)", contacts,
                            ", ".join(f"{name}: {n}" for name, n in collisions.per_actor.items()))
    return out


class HudView:
    """The camera picture with the HUD on it, in a window and/or a video file (or neither)."""

    def __init__(self, cfg, mode, has_window, video_path=None):
        self._warning_cfg = cfg.warning
        self._mode = mode
        self._has_window = has_window
        self._writer = None
        if video_path is not None:
            self._writer = open_video_writer(video_path, 1.0 / cfg.carla.fixed_delta_seconds,
                                             cfg.camera.width, cfg.camera.height)

    def show(self, image, result, truth):
        """Draw one frame; image: carla.Image, or None if it did not arrive (nothing is drawn).
        False when the user asked to quit with the q key."""
        if image is None or not (self._has_window or self._writer is not None):
            return True
        hud = draw_warning_hud(image_to_bgr(image), result, self._mode, self._warning_cfg, truth)
        if self._writer is not None:
            self._writer.write(hud)
        if not self._has_window:
            return True
        cv2.imshow("svs run", hud)
        return cv2.waitKey(1) & 0xFF != ord("q")

    def close(self):
        if self._writer is not None:
            self._writer.release()
        if self._has_window:
            cv2.destroyAllWindows()


def _log_status(t, frame_data, result, mode):
    truth, estimate = frame_data.truth, result.estimate
    log.info("t=%5.1f ego %4.1f km/h | truth gap %s | %s gap %s TTC %s%s%s", t, frame_data.ego_speed_mps * 3.6,
             f"{truth.gap_m:5.1f}" if truth else "  -- ", mode,
             f"{estimate.gap_m:5.1f}" if estimate.confirmed else "  -- ", f"{result.warning.ttc_s:4.1f}",
             " (radar only)" if estimate.radar_only else "", "  WARNING" if result.warning.active else "")


def choose_pedals(command, truth, ego_speed_mps, has_crashed):
    """(throttle, brake, is_safety_brake) for this frame.

    The driver's command holds unless the true gap is below SAFETY_GAP_M while moving, or the ego
    has touched something: then full brake. Only the first case counts as a safety brake.
    """
    is_safety_brake = truth is not None and truth.gap_m < SAFETY_GAP_M and ego_speed_mps > STANDING_SPEED_MPS
    if is_safety_brake or has_crashed:       # after a contact stay stopped, as real cars do
        return 0.0, 1.0, is_safety_brake
    return command.throttle, command.brake, False


def drive_ego(ego_lane, command, frame_data, has_crashed):
    """Apply the pedals and the steering to the ego, and note the pedals in frame_data."""
    throttle, brake, is_safety_brake = choose_pedals(
        command, frame_data.truth, frame_data.ego_speed_mps, has_crashed)
    frame_data.throttle, frame_data.brake, frame_data.safety_brake = throttle, brake, is_safety_brake
    ego_lane.vehicle.apply_control(carla.VehicleControl(throttle=throttle, brake=brake, steer=ego_lane.steer()))


def spawn_collision_sensor(world, parent):
    bp = world.get_blueprint_library().find("sensor.other.collision")
    return world.spawn_actor(bp, carla.Transform(), attach_to=parent)


class CollisionLog:
    """Frames in which the ego collision sensor fired (events come asynchronously, by frame)."""

    def __init__(self, sensor):
        self._events = []
        self.per_actor = {}         # actor name -> frames in contact
        # Read the event inside the callback: CARLA sensor data is not meant to outlive it.
        sensor.listen(lambda event: self._events.append((event.frame, actor_name(event.other_actor), _impact(event))))

    @property
    def has_crashed(self):
        """True from the first contact returned by `since` on."""
        return bool(self.per_actor)

    def since(self, frame, t=0.0):
        """True if a collision was reported up to `frame` and not yet returned; logs the first
        contact with each actor (who, and whether the impulse is longitudinal or lateral)."""
        hit = [e for e in self._events if e[0] <= frame]
        self._events = [e for e in self._events if e[0] > frame]
        names = {}
        for _, name, impact in hit:
            names.setdefault(name, impact)
        for name, impact in names.items():
            if name not in self.per_actor:
                log.warning("t=%.1f s: collision with %s%s", t, name, impact)
            self.per_actor[name] = self.per_actor.get(name, 0) + 1
        return bool(hit)


def _impact(event):
    """', front/rear impact, impulse N N*s' in the ego frame."""
    imp, tf = event.normal_impulse, event.transform
    fwd, right = tf.get_forward_vector(), tf.get_right_vector()
    lon, lat = imp.x * fwd.x + imp.y * fwd.y, imp.x * right.x + imp.y * right.y
    kind = "front/rear" if abs(lon) >= abs(lat) else ("side (from the left)" if lat < 0 else "side (from the right)")
    return f", {kind} impact, impulse {math.hypot(lon, lat):.0f} N*s"

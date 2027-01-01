"""`python -m svs run`: one scenario in CARLA with the full pipeline live.

Every frame: sensors -> clean boxes + radar points -> FrameData (saved) -> Pipeline.step
-> HUD widget. Vehicles:
- lead: follows the scenario speed profile (svs.scenarios), lane keeping;
- ego: the GapController drives using the --mode estimate (closed loop); with --wheel a person can take
  over (svs.sim.steering_wheel), and then the system only warns;
- the rest of the queue, and in the cut-in scenarios one adjacent car that changes into our lane.
A safety brake applies full brake when the ground-truth gap is below 1 m; it is logged and counted
(the cut-in scenarios trigger it). A collision sensor on the ego records real contacts.
Scripted vehicles slow down before bends (LaneKeeper.curve_speed).

Ground truth follows the ego lane through curves and junctions (centre line ahead from the
map, svs.sim.traffic.lane_route), and the frames also store the ego yaw rate (for the curved
sensor corridors).

The recording is saved to OUTPUT_DIR/recordings/carla/, or to its partial/ subfolder when the run is
cut short (Ctrl+C, q in the window, an error).
"""

import dataclasses
import logging
import math
import time
from dataclasses import asdict

import carla
import cv2
import numpy as np

from svs.apps.common import bumper_offset, camera_height_above_road, open_video_writer, settle, write_csv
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
from svs.sim.steering_wheel import open_steering_wheel
from svs.sim.traffic import LaneKeeper, angle_diff_deg, lane_route
from svs.sim.traffic_queue import TrafficQueue

log = logging.getLogger(__name__)

SAFETY_GAP_M = 1.0
STANDING_SPEED_MPS = 0.1     # below this the ego counts as stopped
ROUTE_START_BEHIND_M = 5.0
TRUTH_HORIZON_M = 100.0      # how far ahead along the lane the ground truth looks for the lead


def _weather(name):
    preset = getattr(carla.WeatherParameters, name, None)
    if preset is None:
        raise SystemExit(f"Unknown weather preset {name!r} (see carla.WeatherParameters, e.g. ClearNoon, HardRainNoon)")
    return preset


def run(cfg, scenario="slow_jam", seed=42, seconds=90.0, mode="fused",
        detector_name=None, weather="ClearNoon", display=True, video=False, metrics=False, wheel=False):
    """Drive one scenario and return the path of its recording (saved also on Ctrl+C or an error)."""
    if detector_name:
        cfg = dataclasses.replace(
            cfg, camera_perception=dataclasses.replace(cfg.camera_perception, detector=detector_name))
    dt = cfg.carla.fixed_delta_seconds
    log_every_frames = int(round(1.0 / dt))
    plan = make_scenario(scenario, seed, seconds, dt)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = cfg.output_dir / "recordings" / "carla" / f"{scenario}_{seed}_{stamp}.npz"
    steering_wheel = open_steering_wheel(cfg.wheel) if wheel else None
    driver = "wheel" if wheel else "acc"

    with CarlaSession(cfg.carla) as sim:
        sim.world.set_weather(_weather(weather))
        traffic = TrafficQueue(sim, plan, seed)
        ego_lane = LaneKeeper(sim.world.get_map(), traffic.ego)
        sensors = EgoSensors(sim, cfg, ego_lane, traffic.vehicles, needs_picture=display or video)
        meta = _recording_meta(sim, cfg, plan, sensors, notes=f"weather={weather} mode={mode} driver={driver}")
        traffic.prepare_cut_in(meta)
        recording = Recording(meta)
        pipeline = Pipeline(cfg, meta, mode, seed=seed)
        view = HudView(cfg, mode, has_window=display, video_path=out.with_suffix(".mp4") if video else None)
        try:
            frame_end_s = time.monotonic() + dt
            for step, lead_speed_mps in enumerate(plan.lead_speed):
                t = step * dt
                frame_data, image = sensors.read(sim.tick(), t)
                recording.append(frame_data)
                result = pipeline.step(frame_data, dt)
                traffic.step(t, dt, frame_data.truth, float(lead_speed_mps))
                person = steering_wheel.read() if steering_wheel else None
                drive_ego(ego_lane, result.command, frame_data, sensors.collisions.has_crashed, person)
                follow_spectator(sim.spectator, traffic.ego.get_transform())
                if step % log_every_frames == 0:
                    _log_status(t, frame_data, result, mode)
                if not view.show(image, result, frame_data.truth, person is not None):
                    break
                if steering_wheel:       # a person cannot drive faster than real time
                    time.sleep(max(0.0, frame_end_s - time.monotonic()))
                    frame_end_s = max(frame_end_s, time.monotonic()) + dt
        except KeyboardInterrupt:
            log.info("Interrupted")
        finally:
            view.close()
            if len(recording) == len(plan.lead_speed):
                _save(recording, out, cfg, metrics)
            elif len(recording):      # evaluate and benchmark.sh must not take it for a whole run
                video_path, out = out.with_suffix(".mp4"), out.parent / "partial" / out.name
                _save(recording, out, cfg, metrics)
                if video:
                    video_path.rename(out.with_suffix(".mp4"))
            _warn_about_contacts(recording, sensors.collisions)
    return out


class EgoSensors:
    """The camera, radar and collision sensor of the ego, read together once per frame.

    Creating it also waits for the cars to rest on the road, so the camera height can be measured.
    """

    def __init__(self, sim, cfg, ego_lane, vehicles, needs_picture):
        """ego_lane: LaneKeeper of the ego; vehicles: the actors that can be its lead;
        needs_picture: False skips the RGB camera, unless the detector uses it."""
        self.ego = ego_lane.vehicle
        self._ego_lane = ego_lane
        self._vehicles = vehicles
        self._dt = cfg.carla.fixed_delta_seconds
        self._clean_detector = self._yolo = None
        self._sync = SensorSync(timeout=cfg.sensor_timeout)
        uses_instance = cfg.camera_perception.detector == "instance"
        if needs_picture or not uses_instance:
            self.camera = sim.track(spawn_camera(sim.world, self.ego, cfg.camera))
            self._sync.add("rgb", self.camera)
        if uses_instance:
            # Same mount as the RGB camera, so either one gives the camera height.
            self.camera = sim.track(spawn_camera(
                sim.world, self.ego, cfg.camera, role_name="svs_front_instance",
                blueprint="sensor.camera.instance_segmentation"))
            self._sync.add("instance", self.camera)
            self._clean_detector = InstanceSegmentationDetector(cfg.camera_perception.instance_min_pixels)
        else:
            self._yolo = YoloDetector(cfg.camera_perception)
        self._sync.add("radar", sim.track(spawn_radar(sim.world, self.ego, cfg.radar)))
        self.collisions = CollisionLog(sim.track(spawn_collision_sensor(sim.world, self.ego)))
        settle(sim, self._sync)
        self._previous_yaw_deg = self.ego.get_transform().rotation.yaw

    def read(self, frame, t):
        """(FrameData, RGB image) of the world frame; the image is None if it did not arrive in time or
        there is no RGB camera.
        Call it once per tick: the yaw rate is the change since the previous call."""
        data = self._sync.get(frame)
        points = radar_to_array(data["radar"]) if data["radar"] is not None else np.empty((0, 4))
        frame_data = FrameData(
            frame, round(t, 6), speed_mps(self.ego), self._detect(data), points,
            _truth_in_lane(self._ego_lane, self._vehicles), ego_yaw_rate_rps=self._yaw_rate_rps(),
            collision=self.collisions.since(frame, t))
        return frame_data, data.get("rgb")

    def _detect(self, data):
        if data.get("instance") is not None:
            return self._clean_detector.detect(image_to_bgra(data["instance"]))
        if self._yolo is not None and data["rgb"] is not None:
            return self._yolo.detect(image_to_bgr(data["rgb"]))
        return []

    def _yaw_rate_rps(self):
        yaw_deg = self.ego.get_transform().rotation.yaw
        turned_deg = angle_diff_deg(yaw_deg, self._previous_yaw_deg)
        self._previous_yaw_deg = yaw_deg
        return math.radians(turned_deg) / self._dt


def _truth_in_lane(ego_lane, vehicles):
    """LeadTruth of the nearest vehicle ahead along the ego lane, or None."""
    waypoint = ego_lane.lane_waypoint()
    if waypoint is None:
        return nearest_lead_truth(ego_lane.vehicle, vehicles)
    # start behind the ego so its own projection is on the centre line
    start = (waypoint.previous(ROUTE_START_BEHIND_M) or [waypoint])[0]
    route = lane_route(start, TRUTH_HORIZON_M + ROUTE_START_BEHIND_M, lane_id=ego_lane.lane_id)
    return nearest_lead_truth(ego_lane.vehicle, vehicles, 0.5 * waypoint.lane_width, route_xy=route)


def _recording_meta(sim, cfg, plan, sensors, notes):
    meta = RecordingMeta(
        source="carla", scenario=plan.name, seed=plan.seed, dt=plan.dt, camera=asdict(cfg.camera),
        camera_mount_height_m=camera_height_above_road(sim.world, sensors.camera),
        camera_bumper_offset_m=bumper_offset(sensors.ego, cfg.camera.x),
        radar_bumper_offset_m=bumper_offset(sensors.ego, cfg.radar.x),
        detector=cfg.camera_perception.detector, events=list(plan.events), radar=asdict(cfg.radar),
        notes=f"map={sim.world.get_map().name} {notes} carla={sim.client.get_server_version()}")
    log.info("Camera %.2f m above road; bumper offsets camera %.2f m, radar %.2f m",
             meta.camera_mount_height_m, meta.camera_bumper_offset_m, meta.radar_bumper_offset_m)
    return meta


def _save(recording, out, cfg, metrics):
    recording.save(out)
    log.info("Recording (%d frames, %.0f s) saved to %s", len(recording), recording.duration_s, out)
    if not metrics:
        return
    row = driving_row(recording, cfg)
    write_csv([row], out.with_name(out.stem + "_driving.csv"))
    for key, value in row.items():
        log.info("  %-22s %s", key, f"{value:.2f}" if isinstance(value, float) else value)


def _warn_about_contacts(recording, collisions):
    safety_brakes = sum(frame_data.safety_brake for frame_data in recording)
    if safety_brakes:
        log.warning("Safety brake used on %d frames (ground-truth gap < %.1f m)", safety_brakes, SAFETY_GAP_M)
    contacts = sum(frame_data.collision for frame_data in recording)
    if contacts:
        log.warning("Collision sensor fired on %d frames (%s)", contacts,
                    ", ".join(f"{name}: {frames}" for name, frames in collisions.per_actor.items()))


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

    def show(self, image, result, truth, person_drives=False):
        """Draw one frame; image: carla.Image, or None if it did not arrive (nothing is drawn).
        False when the user asked to quit with the q key."""
        if image is None or not (self._has_window or self._writer is not None):
            return True
        hud = draw_warning_hud(image_to_bgr(image), result, self._mode, self._warning_cfg, truth, person_drives)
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


def drive_ego(ego_lane, command, frame_data, has_crashed, person=None):
    """Apply the pedals and the steering to the ego, and note the pedals in frame_data.

    person: DriverInput of who is at the wheel, or None when the ACC drives.
    """
    if person is not None:
        ego_lane.keep_current_lane()
        throttle, brake, steer, is_safety_brake = person.throttle, person.brake, person.steer, False
    else:
        throttle, brake, is_safety_brake = choose_pedals(
            command, frame_data.truth, frame_data.ego_speed_mps, has_crashed)
        steer = ego_lane.steer()
    frame_data.throttle, frame_data.brake, frame_data.safety_brake = throttle, brake, is_safety_brake
    ego_lane.vehicle.apply_control(carla.VehicleControl(throttle=throttle, brake=brake, steer=steer))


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

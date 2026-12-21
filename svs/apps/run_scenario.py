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
sensor corridors), ego / lead poses and their offset from the lane centre.

The recording is saved to OUTPUT_DIR/recordings/carla/ (also on Ctrl+C).
"""

import dataclasses
import logging
import math
import random
import time
from dataclasses import asdict

import carla
import cv2
import numpy as np

from svs.apps.common import bumper_offset, camera_height_above_road, open_video_writer, settle
from svs.apps.evaluate import write_csv
from svs.control.speed import AccelToSpeed, SpeedController
from svs.data.recording import FrameData, Recording, RecordingMeta
from svs.driving_metrics import driving_row
from svs.hud import draw_warning_hud
from svs.perception.detector import InstanceSegmentationDetector, YoloDetector
from svs.pipeline import Pipeline
from svs.scenarios import ADJACENT_SLOTS, QUEUE_AHEAD, QUEUE_BEHIND, follower_driver, make_scenario
from svs.sim.cut_in_scenario import CutInScenario
from svs.sim.ground_truth import lead_truth, nearest_lead_truth, speed_mps
from svs.sim.sensors import SensorSync, image_to_bgr, image_to_bgra, radar_to_array, spawn_camera, spawn_radar
from svs.sim.session import CarlaSession
from svs.sim.spawn import actor_name, follow_spectator, pick_vehicle_bp, spawn_column
from svs.sim.traffic import (LaneKeeper, adjacent_lane, lane_route, lateral_offset_from_lane, spawn_in_lane)

log = logging.getLogger(__name__)

SAFETY_GAP_M = 1.0
ADJACENT_SPEED_FACTOR = 0.85     # the adjacent lane crawls a bit slower than ours
TRUTH_HORIZON_M = 100.0      # how far ahead along the lane the ground truth looks for the lead
TRAFFIC_HALF_WIDTH_M = 2.2   # a traffic car sees what overlaps its side, e.g. a car halfway through a lane change
TRAFFIC_MODELS = ("vehicle.audi.a2", "vehicle.nissan.micra", "vehicle.toyota.prius")


class ScriptedVehicle:
    """A vehicle driven by a speed target + lane keeping."""

    def __init__(self, carla_map, actor, lane_id=None):
        self.actor = actor
        self.speed = SpeedController()
        self.reference = AccelToSpeed()
        self.lane = LaneKeeper(carla_map, actor, lane_id)

    def drive(self, dt, target_speed):
        target_speed = min(target_speed, self.lane.curve_speed())
        throttle, brake = self.speed.step(dt, speed_mps(self.actor), target_speed)
        self.actor.apply_control(carla.VehicleControl(throttle=throttle, brake=brake, steer=self.lane.steer()))

    def drive_accel(self, dt, accel):
        """For drivers that output an acceleration (IDM)."""
        self.drive(dt, self.reference.step(dt, accel, speed_mps(self.actor)))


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
    rng = np.random.default_rng(seed)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = cfg.output_dir / "recordings" / "carla" / f"{scenario}_{seed}_{stamp}.npz"
    recording = None
    writer = None

    with CarlaSession(cfg.carla) as sim:
        world, carla_map = sim.world, sim.world.get_map()
        world.set_weather(_weather(weather))

        spacing = plan.initial_gap_m + 4.5
        ego, column, start_wp = spawn_column(world, random.Random(seed), QUEUE_AHEAD, gap_m=spacing)
        sim.track(ego)
        for car in column:
            sim.track(car)
        lead = column[-1]                      # the car right in front of the ego
        vehicles = list(column)
        lead_driver = ScriptedVehicle(carla_map, column[0])     # only the leader follows the profile
        followers = [(ScriptedVehicle(carla_map, car), follower_driver(plan, i))
                     for i, car in enumerate(column) if i > 0]
        traffic, cut_in_car = _spawn_traffic(world, carla_map, plan, start_wp, sim, vehicles, rng, spacing)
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
        if video:
            writer = open_video_writer(out.with_suffix(".mp4"), 1.0 / dt, cfg.camera.width, cfg.camera.height)

        cut_in = CutInScenario(carla_map, ego, lead, cut_in_car, plan, meta)
        safety_brakes = 0
        previous_yaw = ego.get_transform().rotation.yaw
        contacts = 0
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
                    truth = nearest_lead_truth(ego, vehicles, half, route_xy=route)
                else:
                    truth = nearest_lead_truth(ego, vehicles)
                collided = collisions.since(frame, t)
                contacts += collided

                # --- perception input ---
                if data.get("instance") is not None:
                    detections = clean_detector.clean_boxes(image_to_bgra(data["instance"]))
                elif yolo is not None and data.get("rgb") is not None:
                    detections = yolo.detect({"rgb": image_to_bgr(data["rgb"])})
                else:
                    detections = []
                points = radar_to_array(data["radar"]) if data.get("radar") is not None else np.empty((0, 4))
                lead_tf = lead.get_transform()
                frame_data = FrameData(
                    frame, round(t, 6), ego_v, detections, points, truth, ego_yaw_rate_rps=yaw_rate,
                    ego_pose=(ego_tf.location.x, ego_tf.location.y, ego_tf.rotation.yaw),
                    lead_pose=(lead_tf.location.x, lead_tf.location.y, lead_tf.rotation.yaw),
                    ego_lane_offset_m=lateral_offset_from_lane(carla_map, ego_tf.location),
                    lead_lane_offset_m=lateral_offset_from_lane(carla_map, lead_tf.location),
                    collision=collided)
                recording.append(frame_data)
                result = pipeline.step(frame_data, dt)

                # --- scripted traffic ---
                lead_driver.drive(dt, float(plan.lead_speed[step]))
                for (car, car_driver), ahead in zip(followers, column):      # column[k] is in front of followers[k]
                    seen = lead_truth(car.actor, ahead)
                    car.drive_accel(dt, car_driver.accel(speed_mps(car.actor), seen.gap_m, seen.lead_speed_mps))
                for car, car_driver in traffic:
                    ahead = _car_ahead(car.actor, [ego, *vehicles])
                    car.drive_accel(dt, car_driver.accel(speed_mps(car.actor), ahead.gap_m if ahead else None,
                                                         ahead.lead_speed_mps if ahead else 0.0))
                cut_in.step(t, dt, truth, ADJACENT_SPEED_FACTOR * float(plan.lead_speed[step]))

                # --- ego ---
                throttle, brake = result.command.throttle, result.command.brake
                if truth is not None and truth.gap_m < SAFETY_GAP_M and ego_v > 0.1:
                    throttle, brake = 0.0, 1.0
                    safety_brakes += 1
                    frame_data.safety_brake = True
                if contacts:    # post-collision brake (as on real cars): after any contact, brake and stay stopped
                    throttle, brake = 0.0, 1.0
                frame_data.throttle, frame_data.brake = throttle, brake
                ego.apply_control(carla.VehicleControl(throttle=throttle, brake=brake, steer=ego_lane.steer()))
                follow_spectator(sim.spectator, ego.get_transform())

                # --- display ---
                if step % log_every == 0:
                    e = result.estimate
                    log.info("t=%5.1f ego %4.1f km/h | truth gap %s | %s gap %s TTC %s%s%s", t, ego_v * 3.6,
                             f"{truth.gap_m:5.1f}" if truth else "  -- ", mode,
                             f"{e.gap_m:5.1f}" if e.confirmed else "  -- ", f"{result.warning.ttc_s:4.1f}",
                             " (radar only)" if e.radar_only else "", "  WARNING" if result.warning.active else "")
                if (display or writer is not None) and data.get("rgb") is not None:
                    hud = draw_warning_hud(image_to_bgr(data["rgb"]), result, mode, cfg.warning, truth)
                    if writer is not None:
                        writer.write(hud)
                    if display:
                        cv2.imshow("svs run", hud)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
        except KeyboardInterrupt:
            log.info("Interrupted")
        finally:
            if writer is not None:
                writer.release()
            if display:
                cv2.destroyAllWindows()
            if recording is not None and len(recording):
                recording.save(out)
                log.info("Recording (%d frames, %.0f s) saved to %s", len(recording), recording.duration_s, out)
                if metrics:
                    row = driving_row(recording, cfg)
                    write_csv([row], out.with_name(out.stem + "_driving.csv"))
                    for key, value in row.items():
                        log.info("  %-22s %s", key, f"{value:.2f}" if isinstance(value, float) else value)
            if safety_brakes:
                log.warning("Safety brake used on %d frames (ground-truth gap < %.1f m)", safety_brakes, SAFETY_GAP_M)
            if contacts:
                log.warning("Collision sensor fired on %d frames (%s)", contacts,
                            ", ".join(f"{name}: {n}" for name, n in collisions.per_actor.items()))
    return out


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


def _car_ahead(car, pool, radius_m=40.0):
    """Truth of the nearest vehicle ahead of `car` in its lane (its heading axis), among pool."""
    here = car.get_location()
    near = [v for v in pool if v is not car and v.get_location().distance(here) < radius_m]
    return nearest_lead_truth(car, near, TRAFFIC_HALF_WIDTH_M)


def _spawn_traffic(world, carla_map, plan, start_wp, sim, vehicles, rng, spacing):
    """QUEUE_BEHIND cars behind the ego, and a queue in one adjacent lane.

    Returns ([(ScriptedVehicle, DriverModel)], front car of the adjacent queue or None): that car is
    driven by CutInScenario. Cars that cannot be spawned are skipped with a warning.
    """
    traffic = []
    cut_in_car = None

    def spawn(role, offset, lane_wp=None):
        bp = pick_vehicle_bp(world, role, TRAFFIC_MODELS, rng)
        actor = spawn_in_lane(world, bp, start_wp, offset, lane_wp)
        if actor is None:
            log.warning("Could not spawn %s (%+.0f m from the ego)", role, offset)
            return None
        sim.track(actor)
        vehicles.append(actor)
        return ScriptedVehicle(carla_map, actor, lane_wp.lane_id if lane_wp else None)

    for k in range(1, QUEUE_BEHIND + 1):
        car = spawn(f"svs_behind_{k}", -spacing * k)
        if car is not None:
            traffic.append((car, follower_driver(plan, 100 + k)))
    lane = adjacent_lane(start_wp)
    if lane is None:
        log.warning("No adjacent lane: no queue beside the ego")
    else:
        first, last = ADJACENT_SLOTS
        queue = [spawn(f"svs_queue_{lane.lane_id}_{slot}", (slot + 0.5) * spacing, lane)
                 for slot in range(last, first - 1, -1)]                       # front to back
        queue = [car for car in queue if car is not None]
        if queue:
            cut_in_car = queue[0]
            traffic += [(car, follower_driver(plan, 200 + i)) for i, car in enumerate(queue) if i > 0]
    log.info("Traffic: %d more cars behind and beside the ego", len(traffic) + (cut_in_car is not None))
    return traffic, cut_in_car

"""`python -m svs run`: one scenario in CARLA with the full pipeline live.

Every frame: sensors -> clean boxes + radar points -> FrameData (saved) -> Pipeline.step
-> HUD widget. Vehicles:
- lead: follows the scenario speed profile (svs.scenarios), lane keeping;
- ego: the GapController drives using the --mode estimate (closed loop);
- the rest of the queue, and in the cut-in scenarios one adjacent car that changes into our lane.
A safety brake on the ground-truth gap (< 1 m) prevents crashes from ruining a run; it is
logged, and should never trigger. A collision sensor on the ego records real contacts.
Scripted vehicles slow down before bends (LaneKeeper.curve_speed).

Ground truth follows the ego lane through curves and junctions (centre line ahead from the
map, svs.sim.traffic.lane_route), and the frames also store the ego yaw rate (for the curved
sensor corridors), ego / lead poses and their offset from the lane centre (issue #3).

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
from svs.control.acc import accel_to_pedals
from svs.control.speed import AccelToSpeed, SpeedController
from svs.data.recording import FrameData, Recording, RecordingMeta
from svs.driving_metrics import driving_row
from svs.hud import draw_warning_hud
from svs.perception.detector import InstanceSegmentationDetector, YoloDetector
from svs.pipeline import Pipeline
from svs.scenarios import (ADJACENT_SLOTS, CUT_IN_DURATION_S, QUEUE_AHEAD, QUEUE_BEHIND, SLOW_SCENARIOS, DriverModel, DriverParams,
                           follower_driver, human_accel, make_scenario)
from svs.sim.ground_truth import lead_truth, nearest_lead_truth, speed_mps
from svs.sim.sensors import SensorSync, image_to_bgr, image_to_bgra, radar_to_array, spawn_camera, spawn_radar
from svs.sim.session import CarlaSession
from svs.sim.spawn import follow_spectator, pick_vehicle_bp, spawn_column
from svs.sim.traffic import (LaneKeeper, adjacent_lane, lane_route, lateral_offset_from_lane, spawn_in_lane)

log = logging.getLogger(__name__)

SAFETY_GAP_M = 1.0
ADJACENT_SPEED_FACTOR = 0.85     # the adjacent lane crawls a bit slower than ours
CUT_IN_LANE_ENTRY_S = 3.5    # time the cutter takes to be in our lane (~3-4 s on Town06)
CUT_IN_MAX_WAIT_S = 45.0     # after the planned start, give up if no gap opens (queue gaps fit rarely)
# The queue creeps and the ego's gap peaks at ~6 m: a car squeezes in with little free on each side.
CUT_IN_MIN_GAP_M, CUT_IN_MIN_EGO_SPEED = 5.5, 0.5
SLOW_CUT_IN_CLEARANCE_M, FAST_CUT_IN_CLEARANCE_M = 0.5, 1.0
# fast_cut_in: the cutter's rear starts this far ahead of our bumper, so the 60 deg camera sees its corner
# as soon as it crosses the lane line (closer, it is beside the ego: front-sensor blind spot).
FAST_CUT_IN_VISIBLE_M = 3.0
# While waiting, the cutter holds its rear this far ahead of our bumper (m), at this speed gain (1/s).
SLOW_CUT_IN_HOLD_M, FAST_CUT_IN_HOLD_M, CUT_IN_HOLD_GAIN = 0.0, 3.5, 0.8
TRUTH_HORIZON_M = 100.0      # how far ahead along the lane the ground truth looks for the lead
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
        detector_name=None, weather="ClearNoon", display=True, video=False, driver="acc", metrics=False):
    pcfg = cfg.camera_perception
    if detector_name:
        pcfg = dataclasses.replace(pcfg, detector=detector_name)
        cfg = dataclasses.replace(cfg, camera_perception=pcfg)
    dt = cfg.carla.fixed_delta_seconds
    plan = make_scenario(scenario, seed, seconds, dt)
    rng = np.random.default_rng(seed)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    name = f"{scenario}_{seed}" + ("" if driver == "acc" else f"_{driver}")
    out = cfg.output_dir / "recordings" / "carla" / f"{name}_{stamp}.npz"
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
        traffic = _spawn_traffic(world, carla_map, plan, start_wp, sim, vehicles, rng, spacing)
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
            clean_detector, yolo = None, YoloDetector(pcfg.yolo_model, pcfg.yolo_confidence)
        sync.add("radar", sim.track(spawn_radar(world, ego, cfg.radar)))
        collisions = CollisionLog(sim.track(spawn_collision_sensor(world, ego)))
        settle(sim, sync)          # cars rest on the road before measuring the camera height

        meta = RecordingMeta(
            source="carla", scenario=scenario, seed=seed, dt=dt, camera=asdict(cfg.camera),
            camera_mount_height_m=camera_height_above_road(world, rgb_camera),
            camera_bumper_offset_m=bumper_offset(ego, cfg.camera.x),
            radar_bumper_offset_m=bumper_offset(ego, cfg.radar.x),
            detector=pcfg.detector, events=list(plan.events), driver=driver, radar=asdict(cfg.radar),
            notes=f"map={carla_map.name} weather={weather} mode={mode} "
                  f"carla={sim.client.get_server_version()}")
        log.info("Camera %.2f m above road; bumper offsets camera %.2f m, radar %.2f m",
                 meta.camera_mount_height_m, meta.camera_bumper_offset_m, meta.radar_bumper_offset_m)
        recording = Recording(meta)
        # The same driver for every run of a seed, a different one from the traffic cars.
        human = follower_driver(plan, 300) if driver == "idm" else None
        pipeline = Pipeline(cfg, meta, mode, seed=seed)
        if video:
            writer = open_video_writer(out.with_suffix(".mp4"), 1.0 / dt, cfg.camera.width, cfg.camera.height)

        cut_in_start = next((start for start, _, kind in plan.events if kind == "cut_in"), None)
        cutter = None
        # The car cutting in accepts a short gap (else it brakes in mid-merge, beside the ego).
        cut_in_driver = DriverModel(DriverParams(time_gap=0.5, min_gap=1.0, max_accel=1.0, comfort_decel=1.5), dt)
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
                    start = (lane_wp.previous(5.0) or [lane_wp])[0] if hasattr(lane_wp, "previous") else lane_wp
                    route = lane_route(start, TRUTH_HORIZON_M + 5.0, lane_id=ego_lane.lane_id)
                    half = 0.5 * getattr(lane_wp, "lane_width", 3.5)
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
                    if car_driver is None:      # front of the adjacent queue
                        if cut_in_start is not None and t >= cut_in_start:      # the cutter, waiting for its gap
                            car.drive(dt, _hold_beside_speed(scenario, ego, car))
                        else:
                            car.drive(dt, ADJACENT_SPEED_FACTOR * float(plan.lead_speed[step]))
                    else:
                        ahead = _car_ahead(car.actor, [ego, *vehicles])
                        car.drive_accel(dt, car_driver.accel(speed_mps(car.actor), ahead.gap_m if ahead else None,
                                                             ahead.lead_speed_mps if ahead else 0.0))
                if cut_in_start is not None and t >= cut_in_start:
                    cutter = _start_cut_in(carla_map, scenario, ego, traffic, truth, ego_v)
                    if cutter is not None:
                        traffic[:] = [(c, d) for c, d in traffic if c is not cutter]
                        log.info("t=%.1f s: cut_in by %s from the adjacent queue (ego %.1f km/h)",
                                 t, _actor_name(cutter.actor), ego_v * 3.6)
                        # The recording keeps the real cut-in window, not the planned one.
                        meta.events = [[t, t + CUT_IN_DURATION_S, "cut_in"]]
                        cut_in_start = None
                    elif t > cut_in_start + CUT_IN_MAX_WAIT_S:
                        log.warning("No gap for the cut-in within %.0f s of t=%.1f s; skipped",
                                    CUT_IN_MAX_WAIT_S, cut_in_start)
                        cut_in_start = None
                if cutter is not None:      # follows the car ahead of the ego, also before it is in our lane
                    own = lead_truth(cutter.actor, lead)
                    ahead = own.gap_m > -1.0
                    cutter.drive_accel(dt, cut_in_driver.accel(speed_mps(cutter.actor), own.gap_m if ahead else None,
                                                               own.lead_speed_mps if ahead else 0.0))

                # --- ego ---
                throttle, brake = result.command.throttle, result.command.brake
                if human is not None:       # same acceleration -> pedals mapping as our controller
                    accel = human_accel(human, ego_v, truth)
                    standing = ego_v < 0.1 and accel <= 0.0
                    throttle, brake = (0.0, 0.6) if standing else accel_to_pedals(accel, cfg.control, ego_v)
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
                    if cutter is not None:
                        ctf = cutter.actor.get_transform()
                        fwd, right = ego_tf.get_forward_vector(), ego_tf.get_right_vector()
                        dx, dy = ctf.location.x - ego_tf.location.x, ctf.location.y - ego_tf.location.y
                        cwp = cutter.lane.lane_waypoint()
                        log.debug("cut_in car: %+.1f m ahead, %+.1f m right of the ego, %.1f km/h, lane %s -> %s",
                                  dx * fwd.x + dy * fwd.y, dx * right.x + dy * right.y, speed_mps(cutter.actor) * 3.6,
                                  getattr(cwp, "lane_id", None), cutter.lane.lane_id)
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
        sensor.listen(lambda event: self._events.append((event.frame, _actor_name(event.other_actor), _impact(event))))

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


def _actor_name(actor):
    role = getattr(actor, "attributes", {}).get("role_name", "")
    type_id = getattr(actor, "type_id", "?")
    return f"{role} ({type_id})" if role else type_id


def _impact(event):
    """', front/rear impact, impulse N N*s' in the ego frame, or '' when the event has no impulse."""
    imp, tf = getattr(event, "normal_impulse", None), getattr(event, "transform", None)
    if imp is None or tf is None:
        return ""
    fwd, right = tf.get_forward_vector(), tf.get_right_vector()
    lon, lat = imp.x * fwd.x + imp.y * fwd.y, imp.x * right.x + imp.y * right.y
    kind = "front/rear" if abs(lon) >= abs(lat) else ("side (from the left)" if lat < 0 else "side (from the right)")
    return f", {kind} impact, impulse {math.hypot(lon, lat):.0f} N*s"


def _cut_in_gap(truth, ego_v):
    """Gap to cut into now (m), or None: wait for a moving gap the car fits in."""
    if truth is None or ego_v < CUT_IN_MIN_EGO_SPEED or truth.gap_m < CUT_IN_MIN_GAP_M:
        return None
    return truth.gap_m


def _hold_beside_speed(scenario, ego, car):
    """Speed that keeps the car's rear at the scenario's hold distance from our bumper."""
    hold = SLOW_CUT_IN_HOLD_M if scenario in SLOW_SCENARIOS else FAST_CUT_IN_HOLD_M
    return max(0.0, speed_mps(ego) + CUT_IN_HOLD_GAIN * (hold - lead_truth(ego, car.actor).gap_m))


def _start_cut_in(carla_map, scenario, ego, traffic, truth, ego_v):
    """The front adjacent car, now changing into our lane, or None while it does not fit."""
    gap = _cut_in_gap(truth, ego_v)
    car = next((car for car, driver in traffic if driver is None), None)
    if gap is None or car is None or not _fits(ego, car, gap, scenario in SLOW_SCENARIOS, truth.lead_speed_mps):
        return None
    car.lane.follow = LaneKeeper(carla_map, ego)       # steer into our lane: the cut-in
    car.lane.lane_id = car.lane.follow.lane_id
    return car


def _fits(ego, car, gap, slow, lead_v):
    """True if the adjacent car fits in the ego gap once in our lane.

    slow: it may start half alongside the ego (front-sensor blind spot); fast: it starts visible.
    """
    rel = lead_truth(ego, car.actor)
    if not 2.0 < abs(rel.lateral_m) < 5.0:              # the lane right next to the ego
        return False
    clearance_m = SLOW_CUT_IN_CLEARANCE_M if slow else FAST_CUT_IN_CLEARANCE_M
    length = 2.0 * car.actor.bounding_box.extent.x
    ahead = rel.gap_m + (speed_mps(car.actor) - speed_mps(ego)) * CUT_IN_LANE_ENTRY_S   # once in our lane
    if slow:
        room, front, rear_min = gap, ahead, -0.5 * length
    else:
        # It must fit now, and its front must clear the lead, which moves on: count only ~1 s of it,
        # in stop-and-go the lead does not keep its speed for the whole merge.
        room = gap + max(0.0, lead_v - speed_mps(car.actor)) * 1.0
        front, rear_min = rel.gap_m, FAST_CUT_IN_VISIBLE_M
    # ahead < clearance: too slow, the ego would reach it while it changes lane.
    return rel.gap_m >= rear_min and ahead >= clearance_m and front + length <= room - clearance_m


def _car_ahead(car, pool, radius_m=40.0):
    """Truth of the nearest vehicle ahead of `car` in its lane (its heading axis), among pool."""
    here = car.get_location()
    return nearest_lead_truth(car, [v for v in pool if v is not car and v.get_location().distance(here) < radius_m])


def _spawn_traffic(world, carla_map, plan, start_wp, sim, vehicles, rng, spacing):
    """QUEUE_BEHIND cars behind the ego, and a queue in one adjacent lane.

    Returns [(ScriptedVehicle, DriverModel or None)]; None marks the front car of the adjacent queue,
    which follows the lead profile. Cars that cannot be spawned are skipped with a warning.
    """
    traffic = []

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
        traffic += [(car, None if i == 0 else follower_driver(plan, 200 + i)) for i, car in enumerate(queue)]
    log.info("Traffic: %d more cars behind and beside the ego", len(traffic))
    return traffic

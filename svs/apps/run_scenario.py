"""`python -m svs run`: one scenario in CARLA with the full pipeline live.

Every frame: sensors -> clean boxes + radar points -> FrameData (saved) -> Pipeline.step
-> HUD widget. Vehicles:
- lead: follows the scenario speed profile (svs.scenarios), lane keeping;
- ego, --control warn: the scripted IDM driver (with distraction windows) drives, and the
  pipeline only warns; this is the recording to `evaluate` (all modes are compared on it);
- ego, --control acc: the GapController drives using the --mode estimate (closed loop);
- overtake / cut-in cars when the scenario has those events.
A safety brake on the ground-truth gap (< 1 m) prevents crashes from ruining a run; it is
logged, and should never trigger in warn runs. A collision sensor on the ego records real
contacts. Scripted vehicles slow down before bends (LaneKeeper.curve_speed).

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
from svs.control.acc import WarningAssist
from svs.control.speed import AccelToSpeed, SpeedController
from svs.data.recording import FrameData, Recording, RecordingMeta
from svs.hud import draw_warning_hud
from svs.perception.detector import InstanceSegmentationDetector, YoloDetector
from svs.pipeline import Pipeline
from svs.scenarios import (HIGHWAY_ADJACENT_SLOTS, NEIGHBOR_OFFSETS_M, QUEUE_SCENARIOS, SLOW_SCENARIOS, NEIGHBOR_SPEED_FACTOR, DriverModel, DriverParams, approach_accel,
                           follower_driver,
                            make_scenario)
from svs.sim.ground_truth import lead_truth, nearest_lead_truth, speed_mps
from svs.sim.sensors import SensorSync, image_to_bgr, image_to_bgra, radar_to_array, spawn_camera, spawn_radar
from svs.sim.session import CarlaSession
from svs.sim.spawn import follow_spectator, pick_vehicle_bp, spawn_column
from svs.sim.traffic import (LaneKeeper, adjacent_lane, driving_waypoint, lane_route, lateral_offset_from_lane,
                              spawn_in_lane)

log = logging.getLogger(__name__)

SAFETY_GAP_M = 1.0
CUT_IN_MIN_GAP_M = 12.0      # bumper gap ego -> car ahead the cutter needs (car + ~3.5 m on each side)
CUT_IN_MIN_EGO_SPEED = 2.0   # m/s: cut in while the traffic moves, not into a standing queue
CUT_IN_LANE_ENTRY_S = 3.5    # time the cutter takes to be in our lane (~3-4 s on Town06; checked by cut_in_possible)
CUT_IN_MAX_WAIT_S = 30.0     # after the planned start, give up if no gap opens
# Slow scenarios: the queue creeps at ~1.5 m/s and the ego's gap peaks at ~6 m: a car squeezes in with
# ~0.5 m free on each side (_pick_cutter checks it with the real car length and speeds).
SLOW_CUT_IN_MIN_GAP_M, SLOW_CUT_IN_MIN_EGO_SPEED, SLOW_CUT_IN_CLEARANCE_M = 5.5, 0.5, 0.5
# fast_cut_in: the cutter's rear starts this far ahead of our bumper, so the 60 deg camera sees its corner
# as soon as it crosses the lane line (closer, it is beside the ego: front-sensor blind spot).
QUEUE_CUT_IN_VISIBLE_M = 3.0
TRUTH_HORIZON_M = 100.0     # how far ahead along the lane the ground truth looks for the lead
CAR_LENGTH_M = 4.5
CUT_IN_CLEARANCE_M = 1.0    # free space the cutter needs in front of and behind it


class ScriptedVehicle:
    """A vehicle driven by a speed target + lane keeping."""

    def __init__(self, carla_map, actor, lane_id=None, initial_speed=None):
        self.actor = actor
        self.speed = SpeedController()
        # initial_speed: a velocity set at spawn is not always visible in get_velocity() before the first tick.
        self.reference = AccelToSpeed(speed_mps(actor) if initial_speed is None else initial_speed)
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


def run(cfg, scenario="stop_and_go", seed=42, seconds=90.0, mode="fused", control="warn",
        detector_name=None, weather="ClearNoon", display=True, video=False):
    pcfg = cfg.camera_perception
    if detector_name:
        pcfg = dataclasses.replace(pcfg, detector=detector_name)
        cfg = dataclasses.replace(cfg, camera_perception=pcfg)
    dt = cfg.carla.fixed_delta_seconds
    plan = make_scenario(scenario, seed, seconds, dt)
    rng = np.random.default_rng(seed)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = cfg.output_dir / "recordings" / "carla" / f"{scenario}_{seed}_{control}_{stamp}.npz"
    recording = None
    writer = None

    with CarlaSession(cfg.carla) as sim:
        world, carla_map = sim.world, sim.world.get_map()
        world.set_weather(_weather(weather))

        v0 = plan.ego_initial_speed_mps
        ego, column, start_wp = spawn_column(world, random.Random(seed), plan.n_ahead, gap_m=plan.initial_gap_m + 4.5,
                                             straight_len_m=150.0, speed_mps=v0)
        sim.track(ego)
        for car in column:
            sim.track(car)
        lead = column[-1]                      # the car right in front of the ego
        vehicles = list(column)
        lead_driver = ScriptedVehicle(carla_map, column[0], initial_speed=v0)     # only the leader follows the profile
        followers = [(ScriptedVehicle(carla_map, car, initial_speed=v0), follower_driver(plan, i))
                     for i, car in enumerate(column) if i > 0]
        neighbors = _spawn_neighbors(world, carla_map, plan, start_wp, sim, vehicles, rng)
        traffic = _spawn_highway_traffic(world, carla_map, plan, start_wp, sim, vehicles, rng, plan.initial_gap_m + 4.5)
        assist = WarningAssist(cfg.control)
        ego_lane = LaneKeeper(carla_map, ego)
        ego_speed_ctrl = SpeedController()
        ego_reference = AccelToSpeed(v0)
        driver = DriverModel(plan)
        if scenario == "approach":
            lead.apply_control(carla.VehicleControl(brake=1.0, hand_brake=True))

        # Sensors: RGB (+ aligned instance segmentation) camera and radar.
        sync = SensorSync(timeout=cfg.sensor_timeout)
        rgb_camera = sim.track(spawn_camera(world, ego, cfg.camera))
        sync.add("rgb", rgb_camera)
        if pcfg.detector == "instance":
            sync.add("instance", sim.track(spawn_camera(world, ego, cfg.camera, role_name="svs_front_instance",
                                                        blueprint="sensor.camera.instance_segmentation")))
            clean_detector, yolo = InstanceSegmentationDetector(pcfg.instance_min_pixels, 0.0, 0.0), None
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
            detector=pcfg.detector, events=[e.as_list() for e in plan.events], replay_events=True,
            notes=f"map={carla_map.name} weather={weather} control={control} mode={mode} "
                  f"carla={sim.client.get_server_version()}")
        log.info("Camera %.2f m above road; bumper offsets camera %.2f m, radar %.2f m",
                 meta.camera_mount_height_m, meta.camera_bumper_offset_m, meta.radar_bumper_offset_m)
        recording = Recording(meta)
        pipeline = Pipeline(cfg, meta, mode, seed=seed, with_control=control == "acc")
        if video:
            writer = open_video_writer(out.with_suffix(".mp4"), 1.0 / dt, cfg.camera.width, cfg.camera.height)

        others = {}            # role -> ScriptedVehicle
        # In a queue the car cutting in accepts a short gap (else it brakes in mid-merge, beside the ego).
        cut_in_driver = DriverModel(dataclasses.replace(plan, events=[]),
                                    DriverParams(time_gap=0.5, min_gap=1.0, max_accel=1.0, comfort_decel=1.5)
                                    if plan.name in QUEUE_SCENARIOS else None)
        safety_brakes = 0
        accel_log = []          # (commanded, actual) in --control acc, to check the pedal mapping
        previous_v = speed_mps(ego)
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
                    driver_view = truth
                    cutter = others.get("cut_in")
                    if cutter is not None:      # indicator on: the driver lets it in as soon as it is ahead
                        merging = lead_truth(ego, cutter.actor)
                        if merging.gap_m > -1.0 and (driver_view is None or merging.gap_m < driver_view.gap_m):
                            driver_view = merging
                else:
                    truth = driver_view = nearest_lead_truth(ego, vehicles)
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
                if scenario != "approach":      # the parked lead keeps its hand brake
                    lead_driver.drive(dt, float(plan.lead_speed[step]))
                for (car, car_driver), ahead in zip(followers, column):      # column[k] is in front of followers[k]
                    seen = lead_truth(car.actor, ahead)
                    car.drive_accel(dt, car_driver.accel(t, speed_mps(car.actor), seen.gap_m, seen.lead_speed_mps))
                for car in neighbors:
                    car.drive(dt, NEIGHBOR_SPEED_FACTOR * float(plan.lead_speed[step]))
                pool = [ego, *vehicles]
                for car, car_driver in traffic:
                    if car_driver is None:      # front of an adjacent queue: the stop-and-go profile, a bit slower
                        car.drive(dt, NEIGHBOR_SPEED_FACTOR * float(plan.lead_speed[step]))
                    else:
                        ahead = _car_ahead(car.actor, pool)
                        car.drive_accel(dt, car_driver.accel(t, speed_mps(car.actor), ahead.gap_m if ahead else None,
                                                             ahead.lead_speed_mps if ahead else 0.0))
                _update_events(world, carla_map, plan, t, ego, lead, vehicles, others, sim, rng, ego_v, truth, meta,
                               traffic)
                for role, car in others.items():
                    if car is None:
                        continue
                    if role == "overtake":
                        car.drive(dt, ego_v + 3.0)
                    else:   # cut-in car: follows the car ahead of the ego, also before it is in our lane
                        own = lead_truth(car.actor, lead)
                        ahead = own.gap_m > -1.0
                        car.drive_accel(dt, cut_in_driver.accel(t, speed_mps(car.actor), own.gap_m if ahead else None,
                                                                own.lead_speed_mps if ahead else 0.0))

                # --- ego ---
                if control == "acc":
                    cmd = result.command
                    throttle, brake = cmd.throttle, cmd.brake
                    if cmd.reason in ("cruise", "brake") and ego_v > 1.0:
                        accel_log.append((cmd.accel_mps2, (ego_v - previous_v) / dt))
                else:
                    gap = driver_view.gap_m if driver_view else None          # what the scripted driver reacts to
                    lead_v = driver_view.lead_speed_mps if driver_view else 0.0
                    accel = approach_accel(gap, ego_v) if scenario == "approach" else driver.accel(t, ego_v, gap, lead_v)
                    target = min(ego_reference.step(dt, accel, ego_v), ego_lane.curve_speed())
                    throttle, brake = ego_speed_ctrl.step(dt, ego_v, target)
                    if control == "assist":
                        throttle, brake = assist.step(dt, result.warning.active, throttle, brake)
                previous_v = ego_v
                if truth is not None and truth.gap_m < SAFETY_GAP_M and ego_v > 0.1:
                    throttle, brake = 0.0, 1.0
                    safety_brakes += 1
                if contacts:    # post-collision brake (as on real cars): after any contact, brake and stay stopped
                    throttle, brake = 0.0, 1.0
                ego.apply_control(carla.VehicleControl(throttle=throttle, brake=brake, steer=ego_lane.steer()))
                follow_spectator(sim.spectator, ego.get_transform())

                # --- display ---
                if step % log_every == 0:
                    cutter = others.get("cut_in")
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
                    if control == "assist" and assist.accel < 0:
                        cv2.putText(hud, f"ASSIST: braking {assist.accel:+.1f} m/s2", (16, hud.shape[0] - 16),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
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
            if safety_brakes:
                log.warning("Safety brake used on %d frames (ground-truth gap < %.1f m)", safety_brakes, SAFETY_GAP_M)
            if contacts:
                log.warning("Collision sensor fired on %d frames (%s)", contacts,
                            ", ".join(f"{name}: {n}" for name, n in collisions.per_actor.items()))
            if accel_log:
                pedal_mapping_report(np.array(accel_log), cfg.control)
            if control == "assist":
                log.info("Assist active on %d frames (%.1f s)", assist.active_frames, assist.active_frames * dt)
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


def pedal_mapping_report(log_array, ccfg, lag_frames=6):
    """Compare commanded vs actual acceleration and suggest pedal gains (ControlConfig TUNE values).

    The actual acceleration lags the command (powertrain / brake build-up), so it is compared
    with the command lag_frames earlier. Ratio < 1: the car responds less than asked -> raise the gain.
    """
    cmd, actual = log_array[:-lag_frames, 0], log_array[lag_frames:, 1]
    lines = []
    for name, sel, key in (("accelerating", cmd > 0.3, "throttle_per_mps2"), ("braking", cmd < -0.5, "brake_per_mps2")):
        if sel.sum() < 20:
            lines.append(f"{name}: not enough samples")
            continue
        ratio = float(np.median(actual[sel] / cmd[sel]))
        current = getattr(ccfg, key)
        lines.append(f"{name}: actual/commanded = {ratio:.2f} -> suggest --set control.{key}={current / max(ratio, 0.1):.3f}")
    log.info("Pedal mapping check (%d samples): %s", len(log_array), "; ".join(lines))


def _spawn_neighbors(world, carla_map, plan, start_wp, sim, vehicles, rng):
    """plan.neighbor_cars cars in the adjacent lane around the ego start (skipped with a warning if impossible)."""
    if not plan.neighbor_cars:
        return []
    side = adjacent_lane(start_wp)
    if side is None:
        log.warning("No adjacent lane for the neighbour cars; skipped")
        return []
    speed = NEIGHBOR_SPEED_FACTOR * plan.ego_initial_speed_mps
    cars = []
    for offset in NEIGHBOR_OFFSETS_M[:plan.neighbor_cars]:
        bp = pick_vehicle_bp(world, "svs_neighbor", ("vehicle.audi.a2", "vehicle.nissan.micra"), rng)
        actor = spawn_in_lane(world, bp, start_wp, offset, side, speed_mps=speed)
        if actor is None:
            log.warning("Could not spawn the neighbour car at %+.0f m", offset)
            continue
        sim.track(actor)
        vehicles.append(actor)
        cars.append(ScriptedVehicle(carla_map, actor, side.lane_id, initial_speed=speed))
    return cars


def cut_in_possible(gap_m, cutter_speed, ego_speed, lane_entry_s):
    """Whether a car fits in the middle of the gap and the ego does not reach it before it is in the lane."""
    room = (gap_m - CAR_LENGTH_M) / 2
    return room >= CUT_IN_CLEARANCE_M and room + (cutter_speed - ego_speed) * lane_entry_s >= CUT_IN_CLEARANCE_M


def _cut_in_gap(t, event, truth, ego_v, slow=False):
    """Gap to cut into now (m), or None: from the planned start on, wait for a moving gap the car fits in."""
    min_gap, min_v = (SLOW_CUT_IN_MIN_GAP_M, SLOW_CUT_IN_MIN_EGO_SPEED) if slow else (CUT_IN_MIN_GAP_M, CUT_IN_MIN_EGO_SPEED)
    if t < event.t_start or truth is None or ego_v < min_v or truth.gap_m < min_gap:
        return None
    if not slow and not cut_in_possible(truth.gap_m, _cut_in_speed(truth, ego_v), ego_v, CUT_IN_LANE_ENTRY_S):
        return None
    return truth.gap_m


def _cut_in_speed(truth, ego_v):
    """The cutter moves with the traffic: never slower than the ego, or the ego runs into it while it changes lane."""
    return max(truth.lead_speed_mps, ego_v)


def _record_cut_in(meta, event, t):
    """The recording keeps the real cut-in window, not the planned one."""
    if meta is not None:
        meta.events = [[t, t + event.t_end - event.t_start, k, v] if k == "cut_in" else [s, e, k, v]
                       for s, e, k, v in meta.events]


def _pick_cutter(ego, traffic, gap, clearance_m=1.5, squeeze=False, alongside=True, lead_v=None):
    """The adjacent-queue car that fits in the ego gap (clearance_m free in front and behind),
    nearest to the middle of it; None if no car is there. squeeze (slow/fast queues): judged where it
    will be once in our lane; alongside (slow only): it may start half alongside the ego, in the
    front sensors' blind spot. Without it, its rear must already be ahead of our bumper."""
    best, best_err, ego_v = None, math.inf, speed_mps(ego)
    for car, _ in traffic:
        rel = lead_truth(ego, car.actor)
        length = 2.0 * car.actor.bounding_box.extent.x
        if not 2.0 < abs(rel.lateral_m) < 5.0:              # the lane right next to the ego
            continue
        ahead = rel.gap_m + (speed_mps(car.actor) - ego_v) * CUT_IN_LANE_ENTRY_S   # once in our lane
        if squeeze:
            # Visible (not alongside): it must fit now, not only once we have rolled past it.
            # Visible start: its front must clear the lead by the time it is in our lane (the lead moves on).
            # Only ~1 s of it: in stop-and-go the lead does not keep its speed for the whole merge.
            room = gap if alongside or lead_v is None else gap + max(0.0, lead_v - speed_mps(car.actor)) * 1.0
            front = ahead if alongside else rel.gap_m
            rear_min = -0.5 * length if alongside else QUEUE_CUT_IN_VISIBLE_M
            if rel.gap_m < rear_min or ahead < clearance_m or front + length > room - clearance_m:
                continue
        elif rel.gap_m < clearance_m or rel.gap_m + length > gap - clearance_m:
            continue
        if ahead < clearance_m:
            continue                                        # too slow: the ego would reach it while it changes lane
        err = abs((ahead if squeeze else rel.gap_m) + 0.5 * length - 0.5 * gap)
        if err < best_err:
            best, best_err = car, err
    return best


def _car_ahead(car, pool, radius_m=40.0):
    """Truth of the nearest vehicle ahead of `car` in its lane (its heading axis), among pool."""
    here = car.get_location()
    return nearest_lead_truth(car, [v for v in pool if v is not car and v.get_location().distance(here) < radius_m])


def _same_direction_lanes(waypoint):
    """The driving lanes right next to `waypoint`, same direction."""
    return [n for n in (waypoint.get_left_lane(), waypoint.get_right_lane())
            if n is not None and n.lane_type == carla.LaneType.Driving and n.lane_id * waypoint.lane_id > 0]


def _spawn_highway_traffic(world, carla_map, plan, start_wp, sim, vehicles, rng, spacing):
    """Highway scenarios: plan.n_behind IDM cars behind the ego, and a queue in one adjacent lane.

    Returns [(ScriptedVehicle, DriverModel or None)]; None marks the front car of an adjacent queue,
    which follows the stop-and-go profile. Cars that cannot be spawned are skipped with a warning.
    """
    v0, traffic = plan.ego_initial_speed_mps, []

    def spawn(role, offset, lane_wp=None):
        bp = pick_vehicle_bp(world, role, ("vehicle.audi.a2", "vehicle.nissan.micra", "vehicle.toyota.prius"), rng)
        actor = spawn_in_lane(world, bp, start_wp, offset, lane_wp, speed_mps=v0)
        if actor is None:
            log.warning("Could not spawn %s (%+.0f m from the ego)", role, offset)
            return None
        sim.track(actor)
        vehicles.append(actor)
        return ScriptedVehicle(carla_map, actor, lane_wp.lane_id if lane_wp else None, initial_speed=v0)

    for k in range(1, plan.n_behind + 1):
        car = spawn(f"svs_behind_{k}", -spacing * k)
        if car is not None:
            traffic.append((car, follower_driver(plan, 100 + k)))
    if plan.adjacent_columns:
        first, last = HIGHWAY_ADJACENT_SLOTS
        for lane in _same_direction_lanes(start_wp)[:1]:      # one side only: 3 cars beside the ego
            queue = [spawn(f"svs_queue_{lane.lane_id}_{slot}", (slot + 0.5) * spacing, lane)
                     for slot in range(last, first - 1, -1)]                       # front to back
            queue = [car for car in queue if car is not None]
            traffic += [(car, None if i == 0 else follower_driver(plan, 200 + i)) for i, car in enumerate(queue)]
    if traffic:
        log.info("Highway traffic: %d more cars behind and beside the ego", len(traffic))
    return traffic


def _update_events(world, carla_map, plan, t, ego, lead, vehicles, others, sim, rng, ego_v, truth=None, meta=None,
                   traffic=None):
    """Spawn the overtaking car when its event starts, the cut-in car when a gap opens after its start."""
    ego_wp = driving_waypoint(carla_map, ego.get_location())
    for event in plan.events:
        if event.kind not in ("overtake", "cut_in") or event.kind in others:
            continue
        if event.kind == "overtake" and not event.active(t):
            continue
        if event.kind == "cut_in":
            queue = plan.name in QUEUE_SCENARIOS       # slow/fast queues: crawling gaps, smaller limits
            gap = _cut_in_gap(t, event, truth, ego_v, queue)
            if gap is None:
                if t > event.t_start + CUT_IN_MAX_WAIT_S * (1.5 if queue else 1.0):    # queues: gaps fit rarely
                    log.warning("No gap for the cut-in within %.0f s of t=%.1f s; skipped",
                                CUT_IN_MAX_WAIT_S * (1.5 if queue else 1.0), event.t_start)
                    others[event.kind] = None
                continue
            if plan.adjacent_columns:          # highway: a car of the adjacent queue changes lane, none is spawned
                # Only slow_cut_in squeezes in from alongside (front-sensor blind spot); fast starts visible.
                slow = plan.name in SLOW_SCENARIOS        # fast: 1 m before the lead, QUEUE_CUT_IN_VISIBLE_M behind
                car = _pick_cutter(ego, traffic or [], gap, SLOW_CUT_IN_CLEARANCE_M if slow else 1.0,
                                   squeeze=queue, alongside=slow, lead_v=truth.lead_speed_mps)
                if car is None:
                    continue
                traffic[:] = [(c, d) for c, d in traffic if c is not car]
                car.lane.follow = LaneKeeper(carla_map, ego)
                car.lane.lane_id = car.lane.follow.lane_id
                others[event.kind] = car
                log.info("t=%.1f s: cut_in by %s from the adjacent queue, %.1f m gap (ego %.1f km/h)",
                         t, getattr(car.actor, "attributes", {}).get("role_name", "?"), gap, ego_v * 3.6)
                _record_cut_in(meta, event, t)
                continue
        side = adjacent_lane(ego_wp)
        if side is None:
            log.warning("No adjacent lane for the %s event at t=%.1f s; skipped", event.kind, t)
            others[event.kind] = None          # marker: do not retry every frame
            continue
        bp = pick_vehicle_bp(world, f"svs_{event.kind}", ("vehicle.audi.a2", "vehicle.nissan.micra"), rng)
        if event.kind == "overtake":
            actor = spawn_in_lane(world, bp, ego_wp, -10.0, side, speed_mps=ego_v + 3.0)
        else:
            # Centred in the free gap, at the speed of the car ahead.
            ego_half = getattr(getattr(ego, "bounding_box", None), "extent", carla.Vector3D(2.4, 0, 0)).x
            actor = spawn_in_lane(world, bp, ego_wp, ego_half + 0.5 * gap, side, speed_mps=_cut_in_speed(truth, ego_v))
        if actor is None:
            if event.kind == "cut_in":
                continue                       # something in the adjacent lane: try again next frame
            log.warning("Could not spawn the %s car at t=%.1f s", event.kind, t)
            others[event.kind] = None
            continue
        sim.track(actor)
        vehicles.append(actor)
        if event.kind == "cut_in":
            car = ScriptedVehicle(carla_map, actor, side.lane_id, initial_speed=_cut_in_speed(truth, ego_v))
            car.lane.follow = LaneKeeper(carla_map, ego)       # steer into our lane: the cut-in
            car.lane.lane_id = car.lane.follow.lane_id
        else:
            car = ScriptedVehicle(carla_map, actor, side.lane_id)
        others[event.kind] = car
        if event.kind == "cut_in":
            log.info("t=%.1f s: cut_in car spawned in a %.1f m gap (ego %.1f km/h)", t, gap, ego_v * 3.6)
            _record_cut_in(meta, event, t)
        else:
            log.info("t=%.1f s: %s car spawned", t, event.kind)

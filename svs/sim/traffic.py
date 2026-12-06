"""CARLA traffic helpers for the scenario runner: lane keeping, adjacent lanes, spawning.

Steering follows Lab3's waypoint route exercise (aim at a waypoint ahead in the desired
lane), with the pure-pursuit law instead of a gain on the heading error: the steering angle
is the one that drives the car on the circle through the aim point. A plain gain oversteers
in curves and the car settles on the inside of the bend (it cut corners onto the sidewalk on
Town06, issue #3). Changing the desired lane id makes the vehicle change lane (cut-in).

`curve_speed` caps the speed before bends (lateral acceleration limit), like a driver would.
"""

import logging
import math

import carla

log = logging.getLogger(__name__)


def driving_waypoint(carla_map, location):
    return carla_map.get_waypoint(location, project_to_road=True, lane_type=carla.LaneType.Driving)


def adjacent_lane(waypoint):
    """A neighbouring driving lane in the same direction, or None."""
    for neighbour in (waypoint.get_left_lane(), waypoint.get_right_lane()):
        if (neighbour is not None and neighbour.lane_type == carla.LaneType.Driving
                and neighbour.lane_id * waypoint.lane_id > 0):
            return neighbour
    return None


def lane_with_id(waypoint, lane_id, max_steps=4):
    """Walk sideways from `waypoint` to the lane with `lane_id` (same road), or None."""
    if waypoint.lane_id == lane_id:
        return waypoint
    for step in ("get_left_lane", "get_right_lane"):
        wp = waypoint
        for _ in range(max_steps):
            wp = getattr(wp, step)()
            if wp is None:
                break
            if wp.lane_id == lane_id:
                return wp
    return None


def next_in_lane(waypoint, distance_m, lane_id):
    """The waypoint distance_m ahead, choosing at junctions the branch whose lane id is closest
    to lane_id and, among those, the straightest one (the rule LaneKeeper steers by, so routes and
    driving agree, and ego, lead and other cars all take the same branch). None at a dead end."""
    ahead = waypoint.next(distance_m)
    if not ahead:
        return None
    if len(ahead) == 1:
        return ahead[0]
    yaw = waypoint.transform.rotation.yaw

    def turn(w):
        # Branches share their first metres (same lane id and heading on Town06): compare where they end.
        end = (w.next_until_lane_end(5.0) or [w])[-1]
        return abs((end.transform.rotation.yaw - yaw + 180.0) % 360.0 - 180.0)

    return min(ahead, key=lambda w: (abs(w.lane_id - lane_id), turn(w)))


def lane_route(waypoint, horizon_m=80.0, step_m=2.0, lane_id=None):
    """Centre line [(x, y), ...] of the lane ahead of `waypoint`, horizon_m long (shorter at a dead end)."""
    lane_id = waypoint.lane_id if lane_id is None else lane_id
    points, wp, travelled = [], waypoint, 0.0
    while wp is not None:
        loc = wp.transform.location
        points.append((loc.x, loc.y))
        if travelled >= horizon_m:
            break
        wp = next_in_lane(wp, step_m, lane_id)
        travelled += step_m
    return points


def lateral_offset_from_lane(carla_map, location):
    """Signed distance (m, positive right) of `location` from the centre of its driving lane, or nan."""
    wp = driving_waypoint(carla_map, location)
    if wp is None:
        return math.nan
    centre, right = wp.transform.location, wp.transform.get_right_vector()
    return (location.x - centre.x) * right.x + (location.y - centre.y) * right.y


class LaneKeeper:
    """Pure-pursuit lane keeping on the lane with `lane_id` (default: the vehicle's current lane).

    lookahead = clip(lookahead_time_s * speed, min, max) along the lane; steering angle
    delta = atan(2 L sin(alpha) / d) (L wheelbase, alpha angle to the aim point seen from the
    rear axle, d distance to it), normalized by the vehicle's maximum steering angle.
    """

    def __init__(self, carla_map, vehicle, lane_id=None, lookahead_time_s=0.8, min_lookahead_m=5.0,
                 max_lookahead_m=20.0, max_steer=0.8):
        self.map = carla_map
        self.vehicle = vehicle
        self.lane_id = lane_id if lane_id is not None else driving_waypoint(carla_map, vehicle.get_location()).lane_id
        self.lookahead_time_s = lookahead_time_s
        self.min_lookahead_m = min_lookahead_m
        self.max_lookahead_m = max_lookahead_m
        self.max_steer = max_steer
        self._entry = None          # last lane waypoint outside a junction
        self.follow = None          # another LaneKeeper whose lane this vehicle moves into (cut-in)
        extent = getattr(getattr(vehicle, "bounding_box", None), "extent", None)
        half_length = extent.x if extent is not None else 2.3
        self.wheelbase_m = 1.2 * half_length                 # ~2.9 m for a 4.8 m long car
        self.rear_axle_m = 0.5 * self.wheelbase_m            # behind the vehicle origin
        self.max_steer_angle_rad = math.radians(_max_steer_angle_deg(vehicle))

    def lane_waypoint(self):
        """Waypoint of the vehicle's position in the lane it keeps (its current lane if that one is gone)."""
        location = self.vehicle.get_location()
        if getattr(self, "follow", None) is not None:
            return self._followed_lane_waypoint(location)
        wp = driving_waypoint(self.map, location)
        if wp is None:
            return None
        wp = lane_with_id(wp, self.lane_id) or wp
        if not getattr(wp, "is_junction", False) or self._entry is None:
            self._entry = wp
            return wp
        # Junction roads overlap and get_waypoint may return a turning one (Town06, issue #3):
        # stay on the branch next_in_lane picks from where the vehicle entered the junction.
        best, best_d, cur, inside = wp, math.inf, self._entry, False
        for _ in range(100):                            # 1 m steps, junctions are shorter than 100 m
            cur = next_in_lane(cur, 1.0, self.lane_id)
            if cur is None:
                break
            d = cur.transform.location.distance(location)
            if d < best_d:
                best, best_d = cur, d
            if inside and not cur.is_junction:          # past the junction exit
                break
            inside = inside or cur.is_junction
        return best

    def _followed_lane_waypoint(self, location):
        """The followed vehicle's lane at our position along it. By geometry, not lane id: next to
        each other, two lanes of the same direction can have ids of opposite sign (Town06)."""
        base = self.follow.lane_waypoint()
        if base is None:
            return None
        origin, forward = base.transform.location, base.transform.get_forward_vector()
        ahead = (location.x - origin.x) * forward.x + (location.y - origin.y) * forward.y
        if ahead > 0.5:
            return next_in_lane(base, ahead, self.follow.lane_id) or base
        if ahead < -0.5:
            return (base.previous(-ahead) or [base])[0]
        return base

    def steer(self):
        tf = self.vehicle.get_transform()
        wp = self.lane_waypoint()
        if wp is None:
            return 0.0
        v = self.vehicle.get_velocity()
        lookahead = min(self.max_lookahead_m, max(self.min_lookahead_m, self.lookahead_time_s * math.hypot(v.x, v.y)))
        aim = next_in_lane(wp, lookahead, self.lane_id)
        if aim is None:
            return 0.0
        target = aim.transform.location
        forward = tf.get_forward_vector()
        rear_x = tf.location.x - forward.x * self.rear_axle_m
        rear_y = tf.location.y - forward.y * self.rear_axle_m
        dx, dy = target.x - rear_x, target.y - rear_y
        distance = math.hypot(dx, dy) or 1.0
        # Signed angle from the heading to the aim point; CARLA is left-handed, so positive = right.
        sin_alpha = (forward.x * dy - forward.y * dx) / (distance * (math.hypot(forward.x, forward.y) or 1.0))
        delta = math.atan2(2.0 * self.wheelbase_m * sin_alpha, distance)
        return max(-self.max_steer, min(self.max_steer, delta / self.max_steer_angle_rad))

    def curve_speed(self, max_lateral_accel_mps2=2.5, preview_m=30.0, step_m=3.0, max_speed_mps=40.0):
        """Highest speed that keeps the lateral acceleration below the limit on the next preview_m of lane."""
        wp = self.lane_waypoint()
        if wp is None:
            return max_speed_mps
        yaws, travelled = [wp.transform.rotation.yaw], 0.0
        while travelled < preview_m:
            wp = next_in_lane(wp, step_m, self.lane_id)
            if wp is None:
                break
            yaws.append(wp.transform.rotation.yaw)
            travelled += step_m
        curvature = max((abs((b - a + 180.0) % 360.0 - 180.0) for a, b in zip(yaws, yaws[1:])), default=0.0)
        curvature = math.radians(curvature) / step_m
        if curvature < 1e-4:
            return max_speed_mps
        return min(max_speed_mps, math.sqrt(max_lateral_accel_mps2 / curvature))


def _max_steer_angle_deg(vehicle, default=70.0):
    """Maximum front-wheel steering angle of a CARLA vehicle (deg); default when unavailable."""
    try:
        wheels = vehicle.get_physics_control().wheels
        return float(max(w.max_steer_angle for w in wheels)) or default
    except Exception:            # fakes, or a server that does not expose physics control
        return default


def spawn_in_lane(world, blueprint, reference_wp, offset_m, lane_wp=None, speed_mps=0.0, lift=0.3):
    """Spawn `blueprint` offset_m ahead (negative: behind) of reference_wp, in lane_wp's lane.

    Starts at speed_mps along the lane. Returns the actor or None.
    """
    base = lane_wp or reference_wp
    candidates = base.next(offset_m) if offset_m > 0 else base.previous(-offset_m) if offset_m < 0 else [base]
    for wp in candidates:
        tf = carla.Transform(wp.transform.location + carla.Location(z=lift), wp.transform.rotation)
        actor = world.try_spawn_actor(blueprint, tf)
        if actor is not None:
            if speed_mps > 0:
                fwd = wp.transform.get_forward_vector()
                actor.set_target_velocity(carla.Vector3D(fwd.x * speed_mps, fwd.y * speed_mps, 0.0))
            return actor
    return None

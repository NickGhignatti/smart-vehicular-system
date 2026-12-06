"""Ground-truth gap, lateral offset, range-rate and TTC from the simulator state, used for evaluation only."""

import math
from dataclasses import dataclass


def _dot(a, b):
    return a.x * b.x + a.y * b.y + a.z * b.z


def speed_mps(actor):
    v = actor.get_velocity()
    return math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z)


def time_to_collision(gap_m, range_rate_mps, min_closing_mps=0.1):
    """TTC = gap / closing speed while closing (negative range-rate), otherwise infinite."""
    if range_rate_mps < -min_closing_mps:
        return gap_m / -range_rate_mps
    return math.inf


@dataclass(frozen=True)
class LeadTruth:
    gap_m: float           # bumper-to-bumper distance along the ego heading
    lateral_m: float       # lateral distance from the ego and its lead
    range_rate_mps: float  # d(gap)/dt: negative = closing in, positive = opening
    ego_speed_mps: float
    lead_speed_mps: float
    ttc_s: float


def lead_truth(ego, lead):
    """Truth for one ego/lead pair, measured on the ego heading axis (through the ego origin).

    lateral_m has the same sign as the radar y, and the two are comparable only while the
    radar sits on that axis with no yaw (true for RadarConfig today); otherwise convert first.
    """
    ego_tf = ego.get_transform()
    forward = ego_tf.get_forward_vector()

    offset = lead.get_location() - ego_tf.location

    longitudinal = _dot(offset, forward)
    lateral = _dot(offset, ego_tf.get_right_vector())
    gap = longitudinal - ego.bounding_box.extent.x - lead.bounding_box.extent.x
    range_rate = _dot(lead.get_velocity() - ego.get_velocity(), forward)

    return LeadTruth(
        gap_m=gap,
        lateral_m=lateral,
        range_rate_mps=range_rate,
        ego_speed_mps=speed_mps(ego),
        lead_speed_mps=speed_mps(lead),
        ttc_s=time_to_collision(gap, range_rate),
    )


def nearest_lead_truth(ego, vehicles, lane_half_width_m=1.5, min_gap_m=-1.0, in_lane=None, route_xy=None):
    """Truth for the nearest vehicle ahead in the ego lane, among `vehicles` (None if none).

    With several vehicles around (overtaking car, cut-in), "the lead" is whichever is
    closest ahead within the lane at that moment.
    - Default (straight roads): a vehicle is in the lane when its lateral offset from the ego
      heading axis is within lane_half_width_m; or when in_lane(vehicle) says so.
    - route_xy (centre line of the ego lane ahead, svs.sim.traffic.lane_route): in the lane
      means within lane_half_width_m of that line, and gap and range-rate are measured ALONG
      the lane (route_lead_truth). This is the definition for curves and junctions: a lead in
      our lane can be meters off the heading axis, a car in the next lane can be right on it,
      and a stopped car around a bend is as far as the road to it, not as its projection.
    """
    best = None
    for vehicle in vehicles:
        if route_xy is not None:
            truth = route_lead_truth(ego, vehicle, route_xy, lane_half_width_m)
            same_lane = truth is not None
        else:
            truth = lead_truth(ego, vehicle)
            same_lane = abs(truth.lateral_m) <= lane_half_width_m or (in_lane is not None and in_lane(vehicle))
        if same_lane and truth.gap_m >= min_gap_m:
            if best is None or truth.gap_m < best.gap_m:
                best = truth
    return best


def project_on_polyline(polyline_xy, point_xy):
    """Closest point of the polyline to point_xy: (distance, arc length s, unit tangent (ux, uy)).

    (inf, 0, (1, 0)) for an empty polyline.
    """
    px, py = point_xy
    if len(polyline_xy) == 1:
        (x, y), = polyline_xy
        return math.hypot(px - x, py - y), 0.0, (1.0, 0.0)
    best, travelled = (math.inf, 0.0, (1.0, 0.0)), 0.0
    for (x1, y1), (x2, y2) in zip(polyline_xy, polyline_xy[1:]):
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        u = 0.0 if length == 0 else max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / length ** 2))
        d = math.hypot(px - (x1 + u * dx), py - (y1 + u * dy))
        if d < best[0]:
            tangent = (dx / length, dy / length) if length else best[2]
            best = (d, travelled + u * length, tangent)
        travelled += length
    return best


def distance_to_polyline(polyline_xy, point_xy):
    """Shortest 2-D distance from point_xy to the polyline [(x, y), ...] (inf if it is empty)."""
    return project_on_polyline(polyline_xy, point_xy)[0]


def route_lead_truth(ego, vehicle, route_xy, lane_half_width_m=1.75):
    """Truth for `vehicle` measured along the ego lane centre line route_xy; None if it is not on it.

    gap = (s_vehicle - s_ego) - both half lengths, range-rate = difference of the speeds along
    the lane tangent at each car. lateral_m stays the offset from the ego heading axis (what the
    sensors see), as in lead_truth. On a straight lane this equals lead_truth.
    """
    loc, ego_loc = vehicle.get_location(), ego.get_location()
    distance, s_vehicle, (tx, ty) = project_on_polyline(route_xy, (loc.x, loc.y))
    if distance > lane_half_width_m:
        return None
    _, s_ego, (ex, ey) = project_on_polyline(route_xy, (ego_loc.x, ego_loc.y))
    gap = s_vehicle - s_ego - ego.bounding_box.extent.x - vehicle.bounding_box.extent.x
    v, ve = vehicle.get_velocity(), ego.get_velocity()
    range_rate = (v.x * tx + v.y * ty) - (ve.x * ex + ve.y * ey)
    return LeadTruth(
        gap_m=gap,
        lateral_m=lead_truth(ego, vehicle).lateral_m,
        range_rate_mps=range_rate,
        ego_speed_mps=speed_mps(ego),
        lead_speed_mps=speed_mps(vehicle),
        ttc_s=time_to_collision(gap, range_rate),
    )


def route_lane_check(route_xy, half_width_m):
    """in_lane predicate: the vehicle is within half_width_m of the centre line of the ego lane
    ahead (route_xy). Unlike comparing (road_id, lane_id), it follows the lane through curves and
    junctions, where the ids change."""
    def in_lane(vehicle):
        loc = vehicle.get_location()
        return distance_to_polyline(route_xy, (loc.x, loc.y)) <= half_width_m
    return in_lane

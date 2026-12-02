"""Lane keeping (pure pursuit) and lane routes on a fake road with a curve (no simulator).

Issue #3: on Town06 the scripted cars cut the corner onto the sidewalk. The road here is a
straight along +x followed by a right-hand curve of radius R (CARLA is left-handed: +y is
right), like a junction exit.
"""

import math
from types import SimpleNamespace as NS

import carla
import pytest

from svs.sim.ground_truth import distance_to_polyline, nearest_lead_truth, route_lane_check
from svs.sim.traffic import LaneKeeper, lane_route, lateral_offset_from_lane
from tests import fake_carla

R = 25.0                 # curve radius, m
STRAIGHT = 60.0          # straight before the curve, from x = -60 to 0
ARC = R * math.pi / 2    # quarter turn, then a straight going +y


def centre(s):
    """(x, y, yaw_deg) of the lane centre at arc length s (s = 0 at x = -STRAIGHT)."""
    s -= STRAIGHT
    if s <= 0:
        return s, 0.0, 0.0
    if s <= ARC:
        a = s / R
        return R * math.sin(a), R * (1 - math.cos(a)), math.degrees(a)
    return R, R + (s - ARC), 90.0


def project(x, y, step=0.05):
    """Arc length of the centre point closest to (x, y) (brute force, fine for tests)."""
    total = STRAIGHT + ARC + 200.0
    best = min(range(int(total / 1.0)), key=lambda i: math.hypot(*(a - b for a, b in zip(centre(i * 1.0)[:2], (x, y)))))
    s0 = best * 1.0
    return min((s0 + k * step for k in range(-int(1 / step), int(1 / step) + 1)),
               key=lambda s: math.hypot(centre(s)[0] - x, centre(s)[1] - y))


class CurveWaypoint:
    lane_id, road_id, lane_width = -1, 1, 3.5
    lane_type = carla.LaneType.Driving

    def __init__(self, s):
        self.s = max(0.0, s)
        x, y, yaw = centre(self.s)
        self.transform = carla.Transform(carla.Location(x=x, y=y), carla.Rotation(yaw=yaw))

    def next(self, d):
        return [CurveWaypoint(self.s + d)]

    def get_left_lane(self):
        return None

    def get_right_lane(self):
        return None


class CurveMap:
    def get_waypoint(self, location, project_to_road=True, lane_type=None):
        return CurveWaypoint(project(location.x, location.y))


def make_car(s, speed, lateral=0.0):
    x, y, yaw = centre(s)
    car = fake_carla.FakeVehicle(NS(), fake_carla.FakeBlueprint("vehicle.tesla.model3"),
                                 carla.Transform(carla.Location(x=x, y=y), carla.Rotation(yaw=yaw)))
    car.x -= lateral * math.sin(math.radians(yaw))     # along the right vector (positive = right)
    car.y += lateral * math.cos(math.radians(yaw))
    car.v = speed
    return car


def drive(car, keeper, seconds, dt=0.05):
    offsets = []
    for _ in range(int(seconds / dt)):
        car.control = carla.VehicleControl(steer=keeper.steer())
        v = car.v
        car.physics(dt)
        car.v = v                       # constant speed: only steering is under test
        offsets.append(lateral_offset_from_lane(keeper.map, car.get_location()))
    return offsets


def test_pure_pursuit_stays_in_lane_through_the_curve():
    carla_map = CurveMap()
    car = make_car(20.0, speed=8.0)
    keeper = LaneKeeper(carla_map, car)
    offsets = drive(car, keeper, seconds=16.0)          # straight, quarter turn, straight
    assert car.yaw == pytest.approx(90.0, abs=5.0)      # it took the turn
    assert max(abs(o) for o in offsets) < 0.6           # never near the lane edge (1.75 m)


def test_pure_pursuit_recovers_an_offset_without_overshoot():
    carla_map = CurveMap()
    car = make_car(0.0, speed=8.0, lateral=1.5)
    keeper = LaneKeeper(carla_map, car)
    offsets = drive(car, keeper, seconds=6.0)
    assert abs(offsets[-1]) < 0.1
    assert min(offsets) > -0.5                          # no swing to the other side


def test_curve_speed_limits_lateral_acceleration():
    carla_map = CurveMap()
    straight = LaneKeeper(carla_map, make_car(0.0, speed=8.0))      # 60 m before the bend
    before_bend = LaneKeeper(carla_map, make_car(50.0, speed=8.0))   # 10 m before it
    assert straight.curve_speed() == pytest.approx(40.0)
    assert before_bend.curve_speed(max_lateral_accel_mps2=2.5) == pytest.approx(math.sqrt(2.5 * R), rel=0.1)


def test_lane_route_follows_the_curve_and_the_truth_finds_the_lead_on_it():
    route = lane_route(CurveWaypoint(50.0), horizon_m=60.0)
    assert len(route) == 31
    assert route[-1][1] > 20.0                          # it turned with the road
    in_lane = route_lane_check(route, 1.75)
    ego = make_car(50.0, speed=8.0)                     # 10 m before the bend, heading +x
    lead = make_car(STRAIGHT + ARC + 5.0, speed=0.0)    # stopped just after the bend: far off the ego axis
    other = make_car(STRAIGHT + ARC + 5.0, speed=0.0, lateral=-3.5)   # next to it, one lane over
    assert in_lane(lead) and not in_lane(other)
    truth = nearest_lead_truth(ego, [other, lead], in_lane=in_lane)
    assert truth is not None and truth.lateral_m > 20.0
    assert nearest_lead_truth(ego, [lead]) is None      # the old axis-only check loses it


def test_distance_to_polyline():
    line = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)]
    assert distance_to_polyline(line, (5.0, 2.0)) == pytest.approx(2.0)
    assert distance_to_polyline(line, (12.0, 5.0)) == pytest.approx(2.0)
    assert distance_to_polyline(line, (-3.0, 4.0)) == pytest.approx(5.0)
    assert distance_to_polyline([(1.0, 1.0)], (4.0, 5.0)) == pytest.approx(5.0)
    assert distance_to_polyline([], (0.0, 0.0)) == math.inf


def test_route_truth_measures_the_gap_along_the_lane():
    route = lane_route(CurveWaypoint(45.0), horizon_m=100.0)
    ego = make_car(50.0, speed=8.0)
    lead_s = STRAIGHT + ARC + 5.0
    lead = make_car(lead_s, speed=0.0)
    other = make_car(lead_s - 10.0, speed=0.0, lateral=-3.5)          # next lane: never the lead
    truth = nearest_lead_truth(ego, [other, lead], lane_half_width_m=1.75, route_xy=route)
    half = lead.bounding_box.extent.x
    assert truth.gap_m == pytest.approx(lead_s - 50.0 - 2 * half, abs=0.3)   # road distance, not projection
    assert truth.range_rate_mps == pytest.approx(-8.0, abs=0.05)
    assert truth.ttc_s == pytest.approx(truth.gap_m / 8.0, rel=0.01)
    # On a straight stretch it is the same as the heading-axis truth.
    straight = lane_route(CurveWaypoint(0.0), horizon_m=50.0)
    ego0 = make_car(5.0, speed=8.0)
    lead0 = make_car(30.0, speed=5.0)
    assert nearest_lead_truth(ego0, [lead0], route_xy=straight).gap_m == pytest.approx(
        nearest_lead_truth(ego0, [lead0]).gap_m, abs=1e-6)


def test_next_in_lane_takes_the_straight_branch_at_a_junction():
    """Town06: right-turn and straight branches share lane id and initial heading (issue #3)."""
    from types import SimpleNamespace as NS
    from svs.sim.traffic import next_in_lane

    def wp(yaw, lane_id=-3, branches=(), end=None):
        w = NS(lane_id=lane_id, transform=NS(rotation=NS(yaw=yaw)))
        w.next = lambda d: list(branches)
        w.next_until_lane_end = lambda d: [end or w]
        return w

    right = wp(0.2, end=wp(-47.6))
    straight = wp(0.2, end=wp(0.2))
    other_lane = wp(0.2, lane_id=-2, end=wp(0.2))
    assert next_in_lane(wp(0.2, branches=[right, straight]), 2.0, -3) is straight
    assert next_in_lane(wp(0.2, branches=[other_lane, right]), 2.0, -3) is right   # lane id still wins


def test_lane_waypoint_stays_on_the_straight_branch_inside_a_junction():
    """get_waypoint returns the overlapping right-turn road inside the junction; the keeper ignores it."""
    from types import SimpleNamespace as NS
    from svs.sim.traffic import LaneKeeper

    def wp(x, y, yaw=0.0, junction=False, nxt=None):
        w = NS(lane_id=-3, is_junction=junction,
               transform=NS(location=carla.Location(x=x, y=y), rotation=NS(yaw=yaw)))
        w.next = lambda d: [nxt(w.transform.location.x + d)] if nxt else []
        w.next_until_lane_end = lambda d: [w]
        return w

    straight = lambda x: wp(x, 0.0, junction=10.0 <= x <= 40.0, nxt=straight)
    turning = wp(20.0, 1.5, yaw=-30.0, junction=True)       # what get_waypoint returns at x=20
    car = NS(location=carla.Location(x=5.0, y=0.0))
    carla_map = NS(get_waypoint=lambda loc, **kw: turning if loc.x >= 10.0 else straight(loc.x))
    keeper = LaneKeeper.__new__(LaneKeeper)
    keeper.map, keeper.vehicle, keeper.lane_id, keeper._entry = carla_map, NS(get_location=lambda: car.location), -3, None
    assert keeper.lane_waypoint().transform.location.x == 5.0
    car.location = carla.Location(x=20.0, y=0.0)
    got = keeper.lane_waypoint()
    assert got is not turning and got.transform.location.y == 0.0 and abs(got.transform.location.x - 20.0) < 1.0

"""Every scripted car of a scenario: the queue ahead of the ego, the cars behind and the lane beside.

The front car follows the scenario speed profile and each other car follows the one ahead of it.
In the cut-in scenarios the front car of the adjacent queue changes into our lane.
"""

import logging
import random

import carla
import numpy as np

from svs.control.speed import AccelToSpeed, SpeedController
from svs.scenarios import ADJACENT_SLOTS, QUEUE_AHEAD, QUEUE_BEHIND, follower_driver
from svs.sim.cut_in_scenario import CutInScenario
from svs.sim.ground_truth import lead_truth, nearest_lead_truth, speed_mps
from svs.sim.spawn import pick_vehicle_bp, spawn_column
from svs.sim.traffic import LaneKeeper, adjacent_lane, spawn_in_lane

log = logging.getLogger(__name__)

CAR_LENGTH_M = 4.5           # added to the bumper gap to get the distance between two spawn points
ADJACENT_SPEED_FACTOR = 0.85     # the adjacent lane crawls a bit slower than ours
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


class TrafficQueue:
    """Spawns the ego and all the cars around it, then drives every car except the ego.

    The ego is spawned here because its place is a slot of the queue. All actors are tracked by the
    session, which destroys them. Cars that cannot be spawned are skipped with a warning.
    """

    def __init__(self, sim, plan, seed):
        self.plan = plan
        self._sim = sim
        self._map = sim.world.get_map()
        self._spacing_m = plan.initial_gap_m + CAR_LENGTH_M
        self._rng = np.random.default_rng(seed)
        self.ego, self._column, self._start_waypoint = spawn_column(
            sim.world, random.Random(seed), QUEUE_AHEAD, gap_m=self._spacing_m)
        for actor in (self.ego, *self._column):
            sim.track(actor)
        self.vehicles = list(self._column)     # every car except the ego
        self._leader = ScriptedVehicle(self._map, self._column[0])     # only the leader follows the profile
        self._followers = [(ScriptedVehicle(self._map, car), follower_driver(plan, i))
                           for i, car in enumerate(self._column) if i > 0]
        behind = self._spawn_behind()
        self._cut_in_car, beside = self._spawn_beside()
        self._others = behind + beside
        self._cut_in = None
        log.info("Traffic: %d more cars behind and beside the ego",
                 len(self._others) + (self._cut_in_car is not None))

    def prepare_cut_in(self, meta):
        """Call once before `step`. meta: its events get the real cut-in window when the car merges."""
        self._cut_in = CutInScenario(self._map, self.ego, self._column[-1], self._cut_in_car, self.plan, meta)

    def step(self, t, dt, truth, lead_speed_mps):
        """Drive every car for one frame. truth: LeadTruth of the ego's lead (None if none);
        lead_speed_mps: speed of the front car in the scenario profile."""
        self._leader.drive(dt, lead_speed_mps)
        for (car, driver), ahead in zip(self._followers, self._column):      # _column[k] is in front of _followers[k]
            seen = lead_truth(car.actor, ahead)
            car.drive_accel(dt, driver.accel(speed_mps(car.actor), seen.gap_m, seen.lead_speed_mps))
        for car, driver in self._others:
            ahead = _car_ahead(car.actor, [self.ego, *self.vehicles])
            car.drive_accel(dt, driver.accel(speed_mps(car.actor), ahead.gap_m if ahead else None,
                                             ahead.lead_speed_mps if ahead else 0.0))
        self._cut_in.step(t, dt, truth, ADJACENT_SPEED_FACTOR * lead_speed_mps)

    def _spawn_behind(self):
        cars = [(self._spawn(f"svs_behind_{k}", -self._spacing_m * k), follower_driver(self.plan, 100 + k))
                for k in range(1, QUEUE_BEHIND + 1)]
        return [(car, driver) for car, driver in cars if car is not None]

    def _spawn_beside(self):
        """(front car or None, [(car, driver)] behind it) of the queue in one adjacent lane."""
        lane = adjacent_lane(self._start_waypoint)
        if lane is None:
            log.warning("No adjacent lane: no queue beside the ego")
            return None, []
        first, last = ADJACENT_SLOTS
        queue = [self._spawn(f"svs_queue_{lane.lane_id}_{slot}", (slot + 0.5) * self._spacing_m, lane)
                 for slot in range(last, first - 1, -1)]                       # front to back
        queue = [car for car in queue if car is not None]
        if not queue:
            return None, []
        return queue[0], [(car, follower_driver(self.plan, 200 + i)) for i, car in enumerate(queue) if i > 0]

    def _spawn(self, role, offset_m, lane_waypoint=None):
        blueprint = pick_vehicle_bp(self._sim.world, role, TRAFFIC_MODELS, self._rng)
        actor = spawn_in_lane(self._sim.world, blueprint, self._start_waypoint, offset_m, lane_waypoint)
        if actor is None:
            log.warning("Could not spawn %s (%+.0f m from the ego)", role, offset_m)
            return None
        self._sim.track(actor)
        self.vehicles.append(actor)
        return ScriptedVehicle(self._map, actor, lane_waypoint.lane_id if lane_waypoint else None)


def _car_ahead(car, pool, radius_m=40.0):
    """Truth of the nearest vehicle ahead of `car` in its lane (its heading axis), among pool."""
    here = car.get_location()
    near = [v for v in pool if v is not car and v.get_location().distance(here) < radius_m]
    return nearest_lead_truth(car, near, TRAFFIC_HALF_WIDTH_M)

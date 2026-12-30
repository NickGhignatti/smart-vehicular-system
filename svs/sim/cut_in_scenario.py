"""The car beside us: it crawls in the adjacent queue and, in the cut-in scenarios, merges ahead of the ego."""

import logging

from svs.scenarios import CUT_IN_DURATION_S, SLOW_SCENARIOS, DriverModel, DriverParams
from svs.sim.ground_truth import half_length_m, lead_truth, speed_mps
from svs.sim.spawn import actor_name
from svs.sim.traffic import LaneKeeper

log = logging.getLogger(__name__)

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


class CutInScenario:
    """Drives the front car of the adjacent queue, one step per frame.

    It crawls with its queue until the planned cut-in time, then waits beside the ego for a gap it
    fits in, merges and follows the lead. It gives up after CUT_IN_MAX_WAIT_S without a gap.
    Kept apart from the runner so that only this class knows in which of those phases the car is.
    """

    def __init__(self, carla_map, ego, lead, car, plan, meta):
        """car: ScriptedVehicle, or None when it could not be spawned; lead: the actor ahead of the ego;
        meta: its events get the real cut-in window, replacing the planned one."""
        self.carla_map = carla_map
        self.ego = ego
        self.lead = lead
        self.car = car
        self.scenario = plan.name
        self.meta = meta
        self.start_s = next((start for start, _, kind in plan.events if kind == "cut_in"), None)
        self.is_merging = False
        # The car cutting in accepts a short gap (else it brakes in mid-merge, beside the ego).
        self.driver = DriverModel(DriverParams(time_gap=0.5, min_gap=1.0, max_accel=1.0, comfort_decel=1.5), plan.dt)

    def step(self, t, dt, truth, queue_speed_mps):
        """truth: LeadTruth of the ego's lead (None if none); queue_speed_mps: speed before the cut-in."""
        if not self.is_merging:
            if self.start_s is not None and t >= self.start_s:
                self._wait_for_gap(t, dt, truth)
            elif self.car is not None:
                self.car.drive(dt, queue_speed_mps)
        if self.is_merging:      # also on the frame the merge starts
            self._merge(t, dt)

    def _wait_for_gap(self, t, dt, truth):
        if self.car is not None:
            self.car.drive(dt, _hold_beside_speed(self.scenario, self.ego, self.car))
            if _start_cut_in(self.carla_map, self.scenario, self.ego, self.car, truth):
                log.info("t=%.1f s: cut_in by %s from the adjacent queue (ego %.1f km/h)",
                         t, actor_name(self.car.actor), speed_mps(self.ego) * 3.6)
                # The recording keeps the real cut-in window, not the planned one.
                self.meta.events = [[t, t + CUT_IN_DURATION_S, "cut_in"]]
                self.is_merging = True
                return
        if t > self.start_s + CUT_IN_MAX_WAIT_S:
            log.warning("No gap for the cut-in within %.0f s of t=%.1f s; skipped", CUT_IN_MAX_WAIT_S, self.start_s)
            self.start_s = None

    def _merge(self, t, dt):
        """Follow the car ahead of the ego, also before being in our lane."""
        own = lead_truth(self.car.actor, self.lead)
        ahead = own.gap_m > -1.0
        self.car.drive_accel(dt, self.driver.accel(speed_mps(self.car.actor), own.gap_m if ahead else None,
                                                   own.lead_speed_mps if ahead else 0.0))
        if round(t / dt) % round(1.0 / dt) == 0:      # once a second
            self._log_position()

    def _log_position(self):
        ego_tf, car_tf = self.ego.get_transform(), self.car.actor.get_transform()
        forward, right = ego_tf.get_forward_vector(), ego_tf.get_right_vector()
        dx, dy = car_tf.location.x - ego_tf.location.x, car_tf.location.y - ego_tf.location.y
        waypoint = self.car.lane.lane_waypoint()
        log.debug("cut_in car: %+.1f m ahead, %+.1f m right of the ego, %.1f km/h, lane %s -> %s",
                  dx * forward.x + dy * forward.y, dx * right.x + dy * right.y, speed_mps(self.car.actor) * 3.6,
                  waypoint.lane_id if waypoint is not None else None, self.car.lane.lane_id)


def _cut_in_gap(truth, ego_speed_mps):
    """Gap to cut into now (m), or None: wait for a moving gap the car fits in."""
    if truth is None or ego_speed_mps < CUT_IN_MIN_EGO_SPEED or truth.gap_m < CUT_IN_MIN_GAP_M:
        return None
    return truth.gap_m


def _hold_beside_speed(scenario, ego, car):
    """Speed that keeps the car's rear at the scenario's hold distance from our bumper."""
    hold = SLOW_CUT_IN_HOLD_M if scenario in SLOW_SCENARIOS else FAST_CUT_IN_HOLD_M
    return max(0.0, speed_mps(ego) + CUT_IN_HOLD_GAIN * (hold - lead_truth(ego, car.actor).gap_m))


def _start_cut_in(carla_map, scenario, ego, car, truth):
    """Turn the car into our lane if it fits now; True when it did."""
    gap = _cut_in_gap(truth, speed_mps(ego))
    if gap is None or not _fits(ego, car, gap, scenario in SLOW_SCENARIOS, truth.lead_speed_mps):
        return False
    car.lane.follow = LaneKeeper(carla_map, ego)       # steer into our lane: the cut-in
    car.lane.lane_id = car.lane.follow.lane_id
    return True


def _fits(ego, car, gap, slow, lead_speed_mps):
    """True if the adjacent car fits in the ego gap once in our lane.

    slow: it may start half alongside the ego (front-sensor blind spot); fast: it starts visible.
    """
    relative = lead_truth(ego, car.actor)
    if not 2.0 < abs(relative.lateral_m) < 5.0:              # the lane right next to the ego
        return False
    clearance_m = SLOW_CUT_IN_CLEARANCE_M if slow else FAST_CUT_IN_CLEARANCE_M
    length = 2.0 * half_length_m(car.actor)
    # once in our lane
    ahead = relative.gap_m + (speed_mps(car.actor) - speed_mps(ego)) * CUT_IN_LANE_ENTRY_S
    if slow:
        # Where it is now counts too: it may stop turning in, with our queue right beside it.
        room, front, rear_min = gap, max(relative.gap_m, ahead), -0.5 * length
    else:
        # It must fit now, and its front must clear the lead, which moves on: count only ~1 s of it,
        # in stop-and-go the lead does not keep its speed for the whole merge.
        room = gap + max(0.0, lead_speed_mps - speed_mps(car.actor)) * 1.0
        front, rear_min = relative.gap_m, FAST_CUT_IN_VISIBLE_M
    # ahead < clearance: too slow, the ego would reach it while it changes lane.
    return relative.gap_m >= rear_min and ahead >= clearance_m and front + length <= room - clearance_m

"""Stop-and-go traffic controller: few, gentle pedal changes (comfort, consumption).

Each frame it picks one action, returned in ControlCommand.reason. The first rule that applies wins
(room = gap - standstill_gap, closing = how fast the gap shrinks):
    hold       stopped with room < start_gap (the lead must move off first), or stopped and not asked to move
    emergency  TTC below emergency_ttc_s: brake up to emergency_decel, without the jerk limit
    yield      a car beside us is coming into our lane (svs.perception.cut_in) while we are slow: slow down
               at coast_decel and hold until it is our lead, then follow it as usual
    brake      closing^2 / 2 room is more than releasing the throttle gives (e.g. the lead stops abruptly)
    coast      the rolling distance coast_distance(v_ego) + pedal lag reaches room (as if the lead stopped
               now): release the throttle and roll to a stop about standstill_gap behind it. At speed the
               release is eased (partial throttle), so it never slows down harder than coast_decel.
               If the lead keeps going the room opens again and the car drives on.
    cruise     otherwise: drive towards speed_cap(room), the fastest speed from which releasing the
               throttle still stops within room (cruise_speed in a queue, up to max_speed with room);
               without a lead, creep at cruise_speed
The brake is (almost) never used outside hold, brake and emergency.

Neighbouring lanes: we do not sweep past a slow or stopped lane, where someone may pull out in
front of us. For each car there the cap eases (at most 0.8 coast_decel) down to its speed +
neighbour_margin (never below cruise_speed), reached when it is neighbour_ahead m ahead, and stays
there until we have passed it by neighbour_behind m. Seen by the front radar from ~10 m ahead,
then dead-reckoned.

The acceleration is limited to [-comfort_decel, max_accel] and by a jerk limit, so the slow-down is
gentle; only emergency may brake harder. It is turned into throttle / brake with a linear map.
"""

import math
from dataclasses import dataclass

import numpy as np

from svs.decision.warning import time_to_collision


@dataclass(frozen=True)
class ControlCommand:
    accel_mps2: float
    throttle: float
    brake: float
    reason: str   # "cruise", "coast", "brake", "emergency", "hold", "yield"


PEDAL_LAG_S = 0.35
STOPPED_MPS = 0.1          # slower than this counts as standing still (0.3 stopped ~2 m short)
HOLD_BRAKE = 0.6           # brake pedal while standing still
COAST_HYSTERESIS_M = 1.0   # extra room before the throttle comes back after a release
NEIGHBOUR_EASE = 0.8       # share of coast_decel used to slow down for a neighbour
SAME_CAR_M = 4.0           # a measurement this close to a known neighbour is the same car
ONCOMING_MPS = -1.0        # slower than this: driving towards us
MIN_ROOM_M = 0.1           # keeps the needed deceleration finite when there is no room left
MIN_EASE_M = 0.5           # same, for the distance to a neighbour


def accel_to_pedals(accel, cfg, speed_mps=0.0):
    """Desired acceleration -> (throttle, brake) in [0, 1].

    Released, the car slows down by itself by speed / coast_time (CARLA coast-down): decelerations
    up to that (+0.2) come from easing off the throttle, only beyond it from the brake.
    """
    roll = speed_mps / cfg.coast_time_s
    if accel >= -roll - 0.2:
        hold = cfg.throttle_bias + cfg.throttle_per_mps * speed_mps      # throttle that keeps the speed
        if accel >= 0:
            throttle = hold + cfg.throttle_per_mps2 * accel
        elif roll > cfg.coast_decel_mps2:     # releasing at once would be abrupt: ease off, holding .. released
            throttle = hold * (1.0 + accel / roll)
        else:                                  # slow: releasing is gentle, do it at once (rolls the planned way)
            throttle = 0.0
        return float(np.clip(throttle, 0.0, 1.0)), 0.0
    return 0.0, float(np.clip((-accel - roll) * cfg.brake_per_mps2, 0.0, 1.0))


def release_accel(speed_mps, cfg):
    """Acceleration when releasing the throttle, eased to at most coast_decel: no brake."""
    return -min(speed_mps / cfg.coast_time_s, cfg.coast_decel_mps2)


def coast_distance(speed_mps, cfg):
    """Distance to a stop when releasing from speed_mps, eased to at most coast_decel."""
    v_eased = cfg.coast_decel_mps2 * cfg.coast_time_s      # above this a full release would slow down harder
    if speed_mps <= v_eased:
        return speed_mps * cfg.coast_time_s
    return (speed_mps ** 2 - v_eased ** 2) / (2.0 * cfg.coast_decel_mps2) + v_eased * cfg.coast_time_s


def speed_cap(room_m, cfg):
    """Fastest speed whose coast_distance + (pedal lag + margin) * v fits in room_m: no brake needed."""
    a, tau, t = cfg.coast_decel_mps2, cfg.coast_time_s, PEDAL_LAG_S + cfg.release_margin_s
    v_eased = a * tau
    if room_m <= v_eased * (tau + t):
        v = room_m / (tau + t)
    else:      # v^2 / 2a + t v + (v_eased tau - v_eased^2 / 2a) = room
        c = v_eased * tau - v_eased ** 2 / (2.0 * a) - room_m
        v = a * (-t + math.sqrt(t * t - 2.0 * c / a))
    return float(np.clip(v, cfg.cruise_speed_mps, cfg.max_speed_mps))


@dataclass
class Neighbour:
    """A car in a lane beside ours, dead-reckoned while the radar does not see it."""
    ahead_m: float
    speed_mps: float
    side: float              # sign of the lateral position
    unseen_s: float = 0.0


class GapController:
    def __init__(self, cfg):
        self.cfg = cfg
        self.accel = 0.0
        self.coasting = False
        self.neighbours = []

    def step(self, dt, estimate, ego_speed_mps, neighbours=(), cut_in=False):
        """neighbours: RadarMeasurements of cars in the neighbouring lanes (adjacent_lane_objects);
        cut_in: a car beside us is coming into our lane (CutInWatch)."""
        self.watch_neighbours(dt, neighbours, ego_speed_mps)
        lead = estimate if estimate is not None and estimate.confirmed else None
        if lead is not None and self.must_wait(lead, ego_speed_mps):
            self.coasting = False
            return self._hold()

        accel, reason = self._choose_action(lead, ego_speed_mps, cut_in)
        self.accel = self._limit(accel, reason, dt)
        if ego_speed_mps < STOPPED_MPS and self.accel <= 0.0:      # rolled to the stop
            return self._hold()
        throttle, brake = accel_to_pedals(self.accel, self.cfg, ego_speed_mps)
        return ControlCommand(self.accel, throttle, brake, reason)

    def _choose_action(self, lead, ego_speed_mps, cut_in):
        """(acceleration, reason) of the first rule that applies, before the comfort limits."""
        brake_accel = None
        if lead is not None:
            self.coasting = self.keep_coasting(lead, ego_speed_mps)
            if self.is_emergency(lead):
                return -self.cfg.emergency_decel_mps2, "emergency"
            brake_accel = self.brake_accel(lead, ego_speed_mps)

        if brake_accel is not None:
            accel, reason = brake_accel, "brake"
        elif lead is not None and self.coasting:
            accel, reason = release_accel(ego_speed_mps, self.cfg), "coast"
        else:
            accel, reason = self.cruise_accel(lead, ego_speed_mps), "cruise"
        if cut_in:      # never gentler than what the lead already asks for
            return min(accel, -self.cfg.coast_decel_mps2), "yield"
        return accel, reason

    def must_wait(self, lead, ego_speed_mps):
        """Stopped, and the lead has not moved off enough yet."""
        return ego_speed_mps < STOPPED_MPS and self._room(lead) < self.cfg.start_gap_m

    def is_emergency(self, lead):
        return time_to_collision(lead.gap_m, -(lead.gap_rate_mps or 0.0)) < self.cfg.emergency_ttc_s

    def brake_accel(self, lead, ego_speed_mps):
        """Acceleration that ends the closing at room 0, or None when releasing the throttle is enough."""
        closing_mps = max(0.0, -(lead.gap_rate_mps or 0.0))
        needed = closing_mps ** 2 / (2.0 * max(self._room(lead), MIN_ROOM_M))
        enough = max(self.cfg.brake_from_mps2, -release_accel(ego_speed_mps, self.cfg))
        return -needed if needed > enough else None

    def keep_coasting(self, lead, ego_speed_mps):
        """Whether rolling to a stop takes all the room, as if the lead stopped now."""
        rolls = coast_distance(ego_speed_mps, self.cfg) + ego_speed_mps * PEDAL_LAG_S
        # Once released, keep rolling unless the lead has clearly pulled away (no throttle pulses).
        return rolls >= self._room(lead) - (COAST_HYSTERESIS_M if self.coasting else 0.0)

    def cruise_accel(self, lead, ego_speed_mps):
        """Drive towards the speed cap, easing off for the neighbours; never needs the brake."""
        cfg = self.cfg
        cap = cfg.cruise_speed_mps if lead is None else speed_cap(self._room(lead), cfg)
        ease_off = 0.0
        for neighbour in self.neighbours:
            slow = max(cfg.cruise_speed_mps, neighbour.speed_mps + cfg.neighbour_margin_mps)
            ahead = max(0.0, neighbour.ahead_m - cfg.neighbour_ahead_m)      # room to ease down to it
            cap = min(cap, math.sqrt(slow ** 2 + 2.0 * NEIGHBOUR_EASE * cfg.coast_decel_mps2 * ahead))
            if ego_speed_mps > slow:
                ease_off = max(ease_off, (ego_speed_mps ** 2 - slow ** 2) / (2.0 * max(ahead, MIN_EASE_M)))
        accel = cfg.k_speed * (cap - ego_speed_mps)
        if ease_off > 0.0:
            accel = min(accel, -ease_off)
        return max(accel, release_accel(ego_speed_mps, cfg))

    def watch_neighbours(self, dt, measurements, ego_speed_mps):
        cfg = self.cfg
        for neighbour in self.neighbours:              # dead reckoning: they keep their speed
            neighbour.ahead_m += (neighbour.speed_mps - ego_speed_mps) * dt
            neighbour.unseen_s += dt
        for m in measurements:
            seen = Neighbour(m.range_m, ego_speed_mps + m.range_rate_mps, math.copysign(1.0, m.lateral_m))
            if seen.speed_mps < ONCOMING_MPS:          # oncoming traffic: not a lane we share
                continue
            for i, known in enumerate(self.neighbours):
                if known.side == seen.side and abs(known.ahead_m - seen.ahead_m) < SAME_CAR_M:
                    self.neighbours[i] = seen
                    break
            else:
                self.neighbours.append(seen)
        self.neighbours = [n for n in self.neighbours
                           if n.ahead_m > -cfg.neighbour_behind_m and n.unseen_s < cfg.neighbour_memory_s]

    def _room(self, lead):
        return lead.gap_m - self.cfg.standstill_gap_m

    def _limit(self, accel, reason, dt):
        """Comfort limits on acceleration and jerk; only an emergency skips them."""
        if reason == "emergency":
            return accel
        cfg = self.cfg
        accel = np.clip(accel, -cfg.comfort_decel_mps2, cfg.max_accel_mps2)
        jerk_step = cfg.max_jerk_mps3 * dt
        return float(np.clip(accel, self.accel - jerk_step, self.accel + jerk_step))

    def _hold(self):
        """Standing still: hold the brake, as a driver would."""
        self.accel = 0.0
        return ControlCommand(0.0, 0.0, HOLD_BRAKE, "hold")

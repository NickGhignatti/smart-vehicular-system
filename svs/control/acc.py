"""Stop-and-go traffic controller: few, gentle pedal changes (comfort, consumption).

With a confirmed lead (closing = how fast the gap shrinks, room = gap - standstill_gap):
    wait    stopped and room < start_gap: hold the brake (the lead must move off first)
    drive   towards speed_cap(room): the fastest speed from which releasing the throttle still stops
            within room if the lead stopped now (cruise_speed in a queue, up to max_speed with room)
    coast   once the rolling distance coast_distance(v_ego) + pedal lag reaches room (as if the lead
            stopped now), the throttle is released and the car rolls to a stop about at
            standstill_gap; at speed the release is eased (partial throttle) so it never slows down
            harder than coast_decel. If the lead keeps going the room opens again and it drives on.
            The brake is (almost) never used.
    brake   only if closing^2 / 2 room exceeds what releasing gives (e.g. the lead stops abruptly)
Without a lead: creep towards cruise_speed.
Cut-in (svs.perception.cut_in): a car beside us is coming into our lane while we are slow: stop at
coast_decel and hold until it is our lead ("let it in"), then follow it as usual.
Neighbouring lanes: we do not sweep past a slow or stopped lane, where someone may pull out in
front of us. For each car there the cap eases (at most 0.8 coast_decel) down to its speed +
neighbour_margin (never below cruise_speed), reached when it is neighbour_ahead m ahead, and stays
there until we have passed it by neighbour_behind m. Seen by the front radar from ~10 m ahead,
then dead-reckoned.

limited to [-comfort_decel, max_accel] and by a jerk limit, so the slow-down is gentle.
Only when TTC drops below emergency_ttc_s may it brake harder (up to emergency_decel),
without the jerk limit. The acceleration is turned into throttle / brake with a simple
linear map (Lab3 cruise control did the same with fixed steps).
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


class GapController:
    def __init__(self, cfg):
        self.cfg = cfg
        self.accel = 0.0
        self.coasting = False
        self.neighbours = []    # [x ahead m, speed m/s, side, seconds since seen]

    def _watch_neighbours(self, dt, measurements, ego_speed_mps):
        cfg = self.cfg
        for n in self.neighbours:              # dead reckoning: they keep their speed
            n[0] += (n[1] - ego_speed_mps) * dt
            n[3] += dt
        for m in measurements:
            side, speed = math.copysign(1.0, m.lateral_m), ego_speed_mps + m.range_rate_mps
            if speed < -1.0:                   # oncoming traffic: not a lane we share
                continue
            same = [n for n in self.neighbours if n[2] == side and abs(n[0] - m.range_m) < 4.0]
            if same:
                same[0][:] = [m.range_m, speed, side, 0.0]
            else:
                self.neighbours.append([m.range_m, speed, side, 0.0])
        self.neighbours = [n for n in self.neighbours
                           if n[0] > -cfg.neighbour_behind_m and n[3] < cfg.neighbour_memory_s]

    def step(self, dt, estimate, ego_speed_mps, neighbours=(), cut_in=False):
        """neighbours: RadarMeasurements of cars in the neighbouring lanes (adjacent_lane_objects);
        cut_in: a car beside us is coming into our lane (CutInWatch)."""
        cfg = self.cfg
        self._watch_neighbours(dt, neighbours, ego_speed_mps)
        cap = cfg.cruise_speed_mps
        lower, reason, emergency = -cfg.comfort_decel_mps2, "cruise", False
        ease = -min(ego_speed_mps / cfg.coast_time_s, cfg.coast_decel_mps2)    # slowing down without the brake
        if estimate is not None and estimate.confirmed:
            cap = speed_cap(estimate.gap_m - cfg.standstill_gap_m, cfg)
        ease_off = 0.0                                           # decel planned for the neighbours
        for x, speed, *_ in self.neighbours:
            slow = max(cfg.cruise_speed_mps, speed + cfg.neighbour_margin_mps)
            ahead = max(0.0, x - cfg.neighbour_ahead_m)          # room to ease down to it
            cap = min(cap, math.sqrt(slow ** 2 + 1.6 * cfg.coast_decel_mps2 * ahead))
            if ego_speed_mps > slow:
                ease_off = max(ease_off, (ego_speed_mps ** 2 - slow ** 2) / (2.0 * max(ahead, 0.5)))
        target = max(cfg.k_speed * (cap - ego_speed_mps), ease)
        if ease_off > 0.0:
            target = max(min(target, -ease_off), ease)

        if estimate is not None and estimate.confirmed:
            rate = estimate.gap_rate_mps or 0.0
            room = estimate.gap_m - cfg.standstill_gap_m
            if ego_speed_mps < 0.1 and room < cfg.start_gap_m:
                self.accel, self.coasting = 0.0, False
                return ControlCommand(0.0, 0.0, 0.6, "hold")
            needed = max(0.0, -rate) ** 2 / (2.0 * max(room, 0.1))      # decel that ends the closing at room 0
            # Coast as if the lead stopped now (own speed): released early enough, rolling does the stop.
            rolls = coast_distance(ego_speed_mps, cfg) + ego_speed_mps * PEDAL_LAG_S
            # Once released, keep rolling unless the lead has clearly pulled away (no throttle pulses).
            self.coasting = rolls >= room - (1.0 if self.coasting else 0.0)
            if needed > max(cfg.brake_from_mps2, -ease):
                target, reason = -needed, "brake"
            elif self.coasting:
                target, reason = ease, "coast"     # released (eased at speed): the car rolls, no brake
            if time_to_collision(estimate.gap_m, -rate) < cfg.emergency_ttc_s:
                target = lower = -cfg.emergency_decel_mps2
                reason, emergency = "emergency", True
        if cut_in and not emergency:
            target, reason = min(target, -cfg.coast_decel_mps2), "yield"

        target = float(np.clip(target, lower, cfg.max_accel_mps2))
        if not emergency:
            step = cfg.max_jerk_mps3 * dt
            target = float(np.clip(target, self.accel - step, self.accel + step))
        self.accel = target

        if ego_speed_mps < 0.1 and target <= 0.0:      # roll to the stop, then hold (0.3 stopped ~2 m short)
            # Standing still behind the lead: hold the brake, as a driver would.
            self.accel = 0.0
            return ControlCommand(0.0, 0.0, 0.6, "hold")

        throttle, brake = accel_to_pedals(target, cfg, ego_speed_mps)
        return ControlCommand(target, throttle, brake, reason)


class WarningAssist:
    """Driver assistance on a forward-collision warning: release the throttle, then brake gently.

    The driver keeps the pedals until the warning is on. Then the throttle is cut and the commanded
    deceleration ramps down at max_jerk to comfort_decel (the first few frames are coasting only:
    accel_to_pedals gives no brake above -0.2 m/s^2). The driver can always brake harder; when the
    warning clears the pedals go back to the driver.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.accel = 0.0
        self.active_frames = 0

    def step(self, dt, warning_active, throttle, brake):
        if not warning_active:
            self.accel = 0.0
            return throttle, brake
        self.active_frames += 1
        self.accel = max(self.accel - self.cfg.max_jerk_mps3 * dt, -self.cfg.comfort_decel_mps2)
        _, assist_brake = accel_to_pedals(self.accel, self.cfg)
        return 0.0, max(brake, assist_brake)

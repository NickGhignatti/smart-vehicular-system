"""Stop-and-go traffic controller: few, gentle pedal changes (comfort, consumption).

With a confirmed lead (closing = how fast the gap shrinks, room = gap - standstill_gap):
    wait    stopped and room < start_gap: hold the brake (the lead must move off first)
    creep   towards cruise_speed while there is room
    coast   once the rolling distance v_ego * (coast_time + 0.5 s of pedal lag) reaches room
            (as if the lead stopped now), the throttle is
            released and the car rolls to a stop about at standstill_gap; if the lead keeps going the
            room opens again and it creeps on. In the queue the brake is (almost) never used.
    brake   only if closing^2 / 2 room exceeds brake_from (e.g. the lead stops abruptly)
Without a lead: creep towards cruise_speed.

limited to [-comfort_decel, max_accel] and by a jerk limit, so the slow-down is gentle.
Only when TTC drops below emergency_ttc_s may it brake harder (up to emergency_decel),
without the jerk limit. The acceleration is turned into throttle / brake with a simple
linear map (Lab3 cruise control did the same with fixed steps).
"""

from dataclasses import dataclass

import numpy as np

from svs.decision.warning import time_to_collision


@dataclass(frozen=True)
class ControlCommand:
    accel_mps2: float
    throttle: float
    brake: float
    reason: str   # "cruise", "coast", "brake", "emergency", "hold"


def accel_to_pedals(accel, cfg):
    """Desired acceleration -> (throttle, brake) in [0, 1]."""
    if accel >= -0.2:
        # Small decelerations come from rolling resistance with the throttle released.
        throttle = cfg.throttle_bias + cfg.throttle_per_mps2 * accel if accel >= 0 else 0.0
        return float(np.clip(throttle, 0.0, 1.0)), 0.0
    return 0.0, float(np.clip(-accel * cfg.brake_per_mps2, 0.0, 1.0))


class GapController:
    def __init__(self, cfg):
        self.cfg = cfg
        self.accel = 0.0
        self.coasting = False

    def reset(self):
        self.accel = 0.0
        self.coasting = False

    def step(self, dt, estimate, ego_speed_mps):
        cfg = self.cfg
        target = cfg.k_speed * (cfg.cruise_speed_mps - ego_speed_mps)
        lower, reason, emergency = -cfg.comfort_decel_mps2, "cruise", False

        if estimate is not None and estimate.confirmed:
            rate = estimate.gap_rate_mps or 0.0
            room = estimate.gap_m - cfg.standstill_gap_m
            if ego_speed_mps < 0.1 and room < cfg.start_gap_m:
                self.accel, self.coasting = 0.0, False
                return ControlCommand(0.0, 0.0, 0.6, "hold")
            needed = max(0.0, -rate) ** 2 / (2.0 * max(room, 0.1))      # decel that ends the closing at room 0
            # Coast as if the lead stopped now (own speed): released early enough, rolling does the stop.
            rolls = ego_speed_mps * (cfg.coast_time_s + 0.35)           # rolling distance + 0.35 s of pedal lag
            # Once released, keep rolling unless the lead has clearly pulled away (no throttle pulses).
            self.coasting = rolls >= room - (1.0 if self.coasting else 0.0)
            if needed > cfg.brake_from_mps2:
                target, reason = -needed, "brake"
            elif self.coasting:
                target, reason = -0.1, "coast"     # >= -0.2: accel_to_pedals releases both pedals, the car rolls
            if time_to_collision(estimate.gap_m, -rate) < cfg.emergency_ttc_s:
                target = lower = -cfg.emergency_decel_mps2
                reason, emergency = "emergency", True

        target = float(np.clip(target, lower, cfg.max_accel_mps2))
        if not emergency:
            step = cfg.max_jerk_mps3 * dt
            target = float(np.clip(target, self.accel - step, self.accel + step))
        self.accel = target

        if ego_speed_mps < 0.1 and target <= 0.0:      # roll to the stop, then hold (0.3 stopped ~2 m short)
            # Standing still behind the lead: hold the brake, as a driver would.
            self.accel = 0.0
            return ControlCommand(0.0, 0.0, 0.6, "hold")

        throttle, brake = accel_to_pedals(target, cfg)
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

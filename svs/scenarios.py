"""Stop-and-go queue scenarios of the CARLA runner (no CARLA here).

A stalled motorway queue: QUEUE_AHEAD cars ahead of the ego and QUEUE_BEHIND behind it in its lane,
and a short queue in one adjacent lane of the same direction. The leader creeps a few metres and
stops, over and over; every other car follows the one in front with its own IDM driver.

    slow_jam      bumper to bumper (1-2 m), creeps of 5-10 m at walking pace
    slow_cut_in   slow_jam + a car of the adjacent queue squeezing in front of the ego
    fast_jam      the same queue a bit looser: 3-5 m gaps, moves of 10-20 m up to ~11 km/h
    fast_cut_in   fast_jam + a car of the adjacent queue changing lane into the gap in front of the ego
"""

import math
from dataclasses import dataclass, field

import numpy as np

SLOW_SCENARIOS = ("slow_jam", "slow_cut_in")
FAST_SCENARIOS = ("fast_jam", "fast_cut_in")
SCENARIOS = SLOW_SCENARIOS + FAST_SCENARIOS
# Kept small on purpose: with ~32 cars a 90 s run took ~400 s; 7 cars still give a stop-and-go queue.
QUEUE_AHEAD = 2                  # cars ahead of the ego, leader included
QUEUE_BEHIND = 1
ADJACENT_SLOTS = (-1, 1)         # adjacent queue: car slots (column spacing) behind/ahead of the ego
CRAWL_GAP_M = (1.0, 2.0)         # slow: bumper gaps at a stop
CRAWL_MOVE_M = (5.0, 10.0)       # distance of each creep of the leader
CRAWL_ACCEL_MPS2 = 0.4           # leader accel = decel: 10 m peak at 2 m/s (~7 km/h)
CRAWL_WAIT_S = (2.0, 4.0)
FAST_GAP_M = (3.0, 5.0)
FAST_MOVE_M = (10.0, 20.0)
FAST_ACCEL_MPS2 = 0.5            # 20 m peak at ~3.2 m/s (~11 km/h)
CUT_IN_START_S = (25.0, 40.0)
CUT_IN_DURATION_S = 3.0


@dataclass
class ScenarioPlan:
    name: str
    seed: int
    duration_s: float
    dt: float
    lead_speed: np.ndarray            # target lead speed per frame, m/s
    initial_gap_m: float
    events: list = field(default_factory=list)      # [t_start, t_end, kind], stored in the recording


def _crawl_profile(n, dt, rng, accel, move_m):
    """Leader speed: wait, then a triangular speed bump covering move_m, repeated."""
    speed, i = np.zeros(n), 0
    while i < n:
        i += int(rng.uniform(*CRAWL_WAIT_S) / dt)                 # standing still
        peak = math.sqrt(accel * rng.uniform(*move_m))      # up and down at accel covers peak^2 / accel
        ramp = np.arange(0.0, peak, accel * dt)
        bump = np.concatenate([ramp, ramp[::-1]])[: max(0, n - i)]
        speed[i:i + len(bump)] = bump
        i += len(bump)
    return speed


def make_scenario(name, seed, duration_s=90.0, dt=0.05):
    if name not in SCENARIOS:
        raise ValueError(f"Unknown scenario {name!r}; choose from {SCENARIOS}")
    rng = np.random.default_rng(seed)
    n = int(round(duration_s / dt))
    slow = name in SLOW_SCENARIOS
    profile = (_crawl_profile(n, dt, rng, CRAWL_ACCEL_MPS2, CRAWL_MOVE_M) if slow
               else _crawl_profile(n, dt, rng, FAST_ACCEL_MPS2, FAST_MOVE_M))
    gap = float(rng.uniform(*(CRAWL_GAP_M if slow else FAST_GAP_M)))
    plan = ScenarioPlan(name, seed, duration_s, dt, profile, initial_gap_m=gap)
    if name.endswith("cut_in"):
        start = float(rng.uniform(*CUT_IN_START_S))
        plan.events.append([start, start + CUT_IN_DURATION_S, "cut_in"])
    return plan


# --- traffic driver ---------------------------------------------------------------------

@dataclass(frozen=True)
class DriverParams:
    """Intelligent Driver Model (Treiber 2000), a standard human car-following model."""
    time_gap: float
    min_gap: float
    max_accel: float
    comfort_decel: float
    desired_speed: float = 30 / 3.6
    max_decel: float = 7.0
    reaction_s: float = 0.4
    # Standing in a queue, wait until the gap ahead has opened this much over min_gap before moving off.
    # Without it, at 1-2 m gaps the IDM accel hovers around 0 and the car lurches on and off.
    start_gap_m: float = 0.0


class DriverModel:
    """IDM driver of a traffic car."""

    def __init__(self, params, dt):
        self.p = params
        self._delay = max(1, int(round(params.reaction_s / dt)))
        self._seen = []

    def accel(self, speed, gap, lead_speed):
        """Desired acceleration given what the driver perceives (gap = None: no lead)."""
        p = self.p
        # Perception with reaction delay.
        self._seen.append((gap, lead_speed))
        gap, lead_speed = self._seen[-self._delay] if len(self._seen) >= self._delay else self._seen[0]

        free = p.max_accel * (1.0 - (speed / p.desired_speed) ** 4)
        if gap is None:
            return free
        if speed < 0.1 and gap - p.min_gap < p.start_gap_m:
            return -p.comfort_decel             # stopped: keep the foot on the brake until there is room
        dv = speed - lead_speed
        s_star = p.min_gap + max(0.0, speed * p.time_gap + speed * dv / (2 * math.sqrt(p.max_accel * p.comfort_decel)))
        a = p.max_accel * (1.0 - (speed / p.desired_speed) ** 4 - (s_star / max(gap, 0.5)) ** 2)
        return float(np.clip(a, -p.max_decel, p.max_accel))


def human_accel(driver, speed, truth):
    """Acceleration of the "human" ego driver (--driver idm); truth: LeadTruth or None."""
    if truth is not None and truth.gap_m < 0.0:      # a car alongside, squeezing in: let it in
        return -driver.p.comfort_decel
    gap, lead_speed = (None, 0.0) if truth is None else (truth.gap_m, truth.lead_speed_mps)
    return driver.accel(speed, gap, lead_speed)


def follower_params(plan, i):
    """IDM parameters of queue car i (1 = right behind the leader): seeded, a bit different per car."""
    r = np.random.default_rng([plan.seed, i])
    if plan.name in SLOW_SCENARIOS:
        return DriverParams(time_gap=float(r.uniform(0.8, 1.2)), min_gap=float(r.uniform(*CRAWL_GAP_M)),
                            max_accel=0.6, comfort_decel=1.0, reaction_s=float(r.uniform(0.3, 0.7)),
                            start_gap_m=float(r.uniform(0.8, 1.5)))
    return DriverParams(time_gap=float(r.uniform(1.0, 1.4)), min_gap=float(r.uniform(*FAST_GAP_M)),
                        max_accel=0.8, comfort_decel=1.2, reaction_s=float(r.uniform(0.3, 0.7)),
                        start_gap_m=float(r.uniform(1.0, 2.0)))


def follower_driver(plan, i):
    return DriverModel(follower_params(plan, i), plan.dt)

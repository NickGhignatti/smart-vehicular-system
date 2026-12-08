"""Queue scenarios: leader profile and IDM column (no CARLA needed)."""

import math

import numpy as np
import pytest

from svs.scenarios import (SCENARIOS, DriverModel, DriverParams, follower_driver, follower_params, human_accel,
                           make_scenario)
from svs.sim.ground_truth import LeadTruth

CAR_LENGTH_M = 4.5
CARS = 3


def simulate_column(plan):
    """Car 0 follows the plan's lead profile, car i follows car i-1. Returns (speeds, gaps), (frames, cars)."""
    dt = plan.dt
    drivers = [None] + [follower_driver(plan, i) for i in range(1, CARS)]
    x = [-(plan.initial_gap_m + CAR_LENGTH_M) * i for i in range(CARS)]
    v = [0.0] * CARS
    speeds, gaps = np.zeros((len(plan.lead_speed), CARS)), np.full((len(plan.lead_speed), CARS), np.nan)
    for k, target in enumerate(plan.lead_speed):
        a = [0.0] + [drivers[i].accel(v[i], x[i - 1] - x[i] - CAR_LENGTH_M, v[i - 1]) for i in range(1, CARS)]
        v[0] = float(target)
        for i in range(1, CARS):
            v[i] = max(0.0, v[i] + a[i] * dt)
        for i in range(CARS):
            x[i] += v[i] * dt
        speeds[k] = v
        gaps[k, 1:] = [x[i - 1] - x[i] - CAR_LENGTH_M for i in range(1, CARS)]
    return speeds, gaps


def test_scenarios_are_seeded_and_only_cut_ins_have_events():
    for name in SCENARIOS:
        a, b = make_scenario(name, 7), make_scenario(name, 7)
        assert np.array_equal(a.lead_speed, b.lead_speed) and a.events == b.events
        assert [kind for *_, kind in a.events] == (["cut_in"] if name.endswith("cut_in") else [])
    with pytest.raises(ValueError):
        make_scenario("highway", 1)


def test_follower_params_are_seeded_and_differ_per_car():
    plan = make_scenario("slow_jam", 3)
    assert follower_params(plan, 2) == follower_params(plan, 2)
    assert follower_params(plan, 1) != follower_params(plan, 2)


def creeps(plan):
    """Distance of every complete move of the leader, m."""
    v = plan.lead_speed
    edges = np.flatnonzero(np.diff((v > 0).astype(int)))
    return [v[s + 1:e + 1].sum() * plan.dt for s, e in zip(edges[::2], edges[1::2])]


def starts_per_car(speeds):
    return [int(np.sum(np.diff((s > 0.05).astype(int)) == 1)) for s in speeds.T]


def test_slow_jam_creeps_a_few_metres_bumper_to_bumper():
    plan = make_scenario("slow_jam", 5)
    assert 1.0 <= plan.initial_gap_m <= 2.0
    assert plan.lead_speed.max() <= 2.1                                 # walking pace
    moves = creeps(plan)
    assert len(moves) >= 5 and all(4.0 <= m <= 10.5 for m in moves)     # over and over, at most ~10 m
    speeds, gaps = simulate_column(plan)
    assert np.nanmin(gaps) > 0.5 and np.nanmax(gaps) < 7.0              # tight, and nobody touches
    starts = starts_per_car(speeds)
    assert max(starts) <= starts[0] + 1                                 # one start per creep: no lurching


def test_fast_jam_is_the_same_queue_a_bit_looser():
    plan = make_scenario("fast_jam", 5)
    assert 3.0 <= plan.initial_gap_m <= 5.0
    assert plan.lead_speed.max() <= 3.3                                 # ~11 km/h at most
    moves = creeps(plan)
    assert len(moves) >= 4 and all(9.0 <= m <= 20.5 for m in moves)
    speeds, gaps = simulate_column(plan)
    assert np.nanmin(gaps) > 1.5 and np.nanmax(gaps) < 15.0
    starts = starts_per_car(speeds)
    assert max(starts) <= starts[0] + 1


def test_human_brakes_gently_for_a_car_alongside():
    driver = DriverModel(DriverParams(time_gap=1.0, min_gap=1.5, max_accel=0.8, comfort_decel=1.2), 0.05)
    assert human_accel(driver, 3.0, LeadTruth(-0.8, 2.0, 0.0, 3.0, 3.0, math.inf)) == -1.2
    assert human_accel(driver, 3.0, None) > 0.0

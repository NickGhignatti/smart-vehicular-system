import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

from svs.config import ControlConfig
from svs.control.acc import (PEDAL_LAG_S, GapController, Neighbour, accel_to_pedals, coast_distance,
                             speed_cap)
from svs.fusion.tracker import TrackEstimate

DT = 0.05
CFG = ControlConfig()


def run(lead_speed_fn, seconds=60.0, gap0=30.0, v0=8.0, lag_s=0.3):
    """Closed loop on a point-mass ego whose acceleration follows the command with a lag."""
    ctrl = GapController(CFG)
    gap, v, a = gap0, v0, 0.0
    log = []
    for k in range(int(seconds / DT)):
        v_lead = lead_speed_fn(k * DT)
        est = TrackEstimate("confirmed", gap_m=gap, gap_rate_mps=v_lead - v)
        cmd = ctrl.step(DT, est, v)
        a += (cmd.accel_mps2 - a) * DT / lag_s      # coast commands the rolling deceleration (eased at speed)
        if v < 0.3 and cmd.reason == "hold":       # the brake holds the car
            a, v = min(a, 0.0), 0.0
        v = max(0.0, v + a * DT)
        gap += (v_lead - v) * DT
        log.append((gap, v, cmd.accel_mps2, cmd.reason))
    return log


def test_yields_gently_to_a_cut_in_then_holds():
    ctrl, v, log = GapController(CFG), 1.5, []
    for _ in range(60):
        cmd = ctrl.step(DT, None, v, cut_in=True)
        v = max(0.0, v + cmd.accel_mps2 * DT)
        log.append(cmd)
    assert log[0].reason == "yield" and log[-1].reason == "hold"
    assert min(c.accel_mps2 for c in log) >= -CFG.coast_decel_mps2


def test_creeps_behind_a_slow_lead_without_closing_in():
    log = run(lambda t: 1.0, gap0=6.0, v0=0.0)
    gaps = np.array([g for g, *_ in log])
    assert gaps.min() > CFG.standstill_gap_m - 0.5 and log[-1][1] <= CFG.cruise_speed_mps + 0.1


def test_speed_grows_with_room_up_to_max_speed_behind_fast_lead():
    log = run(lambda t: 20.0, seconds=90.0)
    speeds = np.array([v for _, v, _, _ in log])
    assert speeds.max() <= CFG.max_speed_mps + 0.2
    assert speeds[-1] == pytest.approx(CFG.max_speed_mps, abs=0.2) and log[-1][3] == "cruise"


def test_speed_cap_lets_releasing_stop_in_the_room():
    assert speed_cap(1.0, CFG) == CFG.cruise_speed_mps            # queue: creep
    assert speed_cap(500.0, CFG) == CFG.max_speed_mps
    rooms = np.linspace(1.0, 120.0, 120)
    caps = np.array([speed_cap(r, CFG) for r in rooms])
    assert np.all(np.diff(caps) >= 0)
    t = PEDAL_LAG_S + CFG.release_margin_s
    inside = (caps > CFG.cruise_speed_mps) & (caps < CFG.max_speed_mps)
    for room, v in zip(rooms[inside], caps[inside]):
        assert coast_distance(v, CFG) + v * t == pytest.approx(room, rel=1e-6)


@pytest.mark.parametrize("lead_decel", [3.0, 8.0])
def test_lead_stops_from_speed_ego_stops_without_brake(lead_decel):
    # Lead cruises at 10 m/s, then brakes to a stop at t=30 s; the ego follows at its speed cap.
    log = run(lambda t: 10.0 if t < 30.0 else max(0.0, 10.0 - lead_decel * (t - 30.0)), seconds=70.0, gap0=40.0)
    gaps = np.array([g for g, *_ in log])
    accels = np.array([a for _, _, a, _ in log])
    reasons = {r for *_, r in log}
    assert max(v for _, v, _, _ in log[400:600]) > 7.0           # drives well above cruise_speed with room
    assert "brake" not in reasons and "emergency" not in reasons
    assert accels.min() >= -CFG.coast_decel_mps2 - 1e-9          # eased release: comfortable
    assert gaps.min() > CFG.standstill_gap_m - 0.5
    assert log[-1][1] < 0.05 and gaps[-1] < CFG.standstill_gap_m + 4.0


def test_stop_and_go_queue_one_smooth_start_per_creep():
    # Lead creeps: 0.4 m/s^2 up to 2 m/s and down again (10 m), then waits 6 s; 5 times.
    def lead(t):
        t = t % 16.0
        return min(0.4 * t, max(0.0, 4.0 - 0.4 * t)) if t < 10 else 0.0
    log = run(lead, seconds=80.0, gap0=3.0, v0=0.0)
    gaps = np.array([g for g, *_ in log])
    speeds = np.array([v for _, v, _, _ in log])
    accels = np.array([a for _, _, a, _ in log])
    moving = speeds > 0.05                            # rolling at walking pace without stopping is fine
    starts = np.flatnonzero(np.diff(moving.astype(int)) == 1)
    assert 1 <= len(starts) <= 5                      # at most one move-off per creep: no lurching
    assert all(gaps[k] >= CFG.standstill_gap_m + CFG.start_gap_m - 0.5 for k in starts)   # waited for room
    assert gaps.min() > CFG.standstill_gap_m - 0.5    # stops about at standstill_gap...
    stops = np.flatnonzero(np.diff((speeds > 0.05).astype(int)) == -1)
    assert len(stops) >= 3 and all(gaps[k + 1] < CFG.standstill_gap_m + 1.5 for k in stops)   # ...not far short
    assert "brake" not in {r for *_, r in log}                               # no real braking in the queue
    assert accels.min() >= -CFG.comfort_decel_mps2 - 1e-9   # gentle: no emergency needed
    driving = np.array([r != "hold" for *_, r in log])
    jumps = np.abs(np.diff(accels))[driving[1:] & driving[:-1]]       # at "hold" the car is stopped
    assert jumps.max() <= CFG.max_jerk_mps3 * DT + 1e-9


def test_slows_down_beside_a_stopped_neighbour_lane_then_drives_on():
    ctrl = GapController(CFG)
    gap, v, a, x_n = 30.0, 8.0, 0.0, 60.0          # lead far and fast, a car stopped 60 m ahead on our right
    log = []
    for k in range(int(80 / DT)):
        seen = [SimpleNamespace(range_m=x_n, range_rate_mps=-v, lateral_m=3.5)] if 10.0 < x_n < 80.0 else []
        cmd = ctrl.step(DT, TrackEstimate("confirmed", gap_m=gap, gap_rate_mps=15.0 - v), v, seen)
        a += (cmd.accel_mps2 - a) * DT / 0.3
        v = max(0.0, v + a * DT)
        gap += (15.0 - v) * DT
        x_n -= v * DT
        log.append((x_n, v, cmd.accel_mps2, cmd.reason))
    beside = [v for x, v, *_ in log if -CFG.neighbour_behind_m < x < 5.0]
    assert beside and max(beside) <= CFG.cruise_speed_mps + CFG.neighbour_margin_mps   # past it slowly
    assert log[-1][1] > 10.0                                     # passed: drives on with the room it has
    assert {r for *_, r in log} <= {"cruise", "coast"}            # never brakes for it
    assert min(a for _, _, a, _ in log) >= -CFG.coast_decel_mps2 - 1e-9


def test_emergency_braking_only_when_ttc_is_small():
    ctrl = GapController(CFG)
    cmd = ctrl.step(DT, TrackEstimate("confirmed", gap_m=5.0, gap_rate_mps=-8.0), 10.0)  # TTC 0.6 s
    assert cmd.reason == "emergency" and cmd.accel_mps2 == -CFG.emergency_decel_mps2
    ctrl = GapController(CFG)
    cmd = ctrl.step(DT, TrackEstimate("confirmed", gap_m=12.0, gap_rate_mps=-2.0), 10.0)
    assert cmd.reason != "emergency" and cmd.accel_mps2 >= -CFG.max_jerk_mps3 * DT - 1e-9


def test_releases_the_throttle_when_closing_in_slowly():
    ctrl = GapController(CFG)
    for _ in range(20):    # lead stopped, 1.5 m of room at 1 m/s: 0.33 m/s^2 needed, rolling is enough
        cmd = ctrl.step(DT, TrackEstimate("confirmed", gap_m=CFG.standstill_gap_m + 1.5, gap_rate_mps=-1.0), 1.0)
    assert cmd.reason == "coast" and cmd.throttle == 0.0 and cmd.brake == 0.0
    hold = GapController(CFG).step(DT, TrackEstimate("confirmed", gap_m=CFG.standstill_gap_m + 2.0,
                                                          gap_rate_mps=0.5), 0.0)
    assert hold.reason == "hold"                      # the lead moves off, but there is no room yet


def test_cruise_without_lead_and_hold_at_standstill():
    ctrl = GapController(CFG)
    for _ in range(100):
        cmd = ctrl.step(DT, None, 1.0)
    assert cmd.reason == "cruise" and cmd.throttle > 0 and cmd.brake == 0
    hold = GapController(CFG).step(DT, TrackEstimate("confirmed", gap_m=3.0, gap_rate_mps=0.0), 0.0)
    assert hold.reason == "hold" and hold.brake > 0


def test_unconfirmed_track_is_ignored():
    ctrl = GapController(dataclasses.replace(CFG, max_jerk_mps3=100.0))
    cmd = ctrl.step(DT, TrackEstimate("tentative", gap_m=3.0, gap_rate_mps=-5.0), 5.0)
    assert cmd.reason == "cruise"


def lead(room_m, gap_rate_mps=0.0):
    return TrackEstimate("confirmed", gap_m=CFG.standstill_gap_m + room_m, gap_rate_mps=gap_rate_mps)


def radar_car(range_m, range_rate_mps=0.0, lateral_m=3.5):
    return SimpleNamespace(range_m=range_m, range_rate_mps=range_rate_mps, lateral_m=lateral_m)


def test_rule_wait_for_room_only_when_stopped_close_to_the_lead():
    ctrl = GapController(CFG)
    assert ctrl.must_wait(lead(2.4), 0.0)
    assert not ctrl.must_wait(lead(2.6), 0.0)      # start_gap is 2.5 m
    assert not ctrl.must_wait(lead(2.4), 1.0)


def test_rule_emergency_below_the_ttc_limit():
    ctrl = GapController(CFG)
    assert ctrl.is_emergency(lead(3.0, gap_rate_mps=-5.0))          # 5 m at 5 m/s: 1.0 s
    assert not ctrl.is_emergency(lead(4.5, gap_rate_mps=-5.0))      # 1.3 s


def test_rule_brake_only_when_rolling_is_not_enough():
    ctrl = GapController(CFG)
    assert ctrl.brake_accel(lead(4.0, gap_rate_mps=-4.0), 4.0) == pytest.approx(-2.0)     # 4^2 / (2 * 4)
    assert ctrl.brake_accel(lead(16.0, gap_rate_mps=-4.0), 4.0) is None
    assert ctrl.brake_accel(lead(4.0, gap_rate_mps=2.0), 4.0) is None                     # lead pulls away


def test_rule_coast_keeps_rolling_until_the_lead_is_clearly_away():
    ctrl = GapController(CFG)
    # At 1 m/s the car needs 2.4 m to roll out + 0.35 m of pedal lag = 2.75 m.
    assert ctrl.keep_coasting(lead(2.7), 1.0) and not ctrl.keep_coasting(lead(3.0), 1.0)
    ctrl.coasting = True                           # already released: 1 m more before driving on
    assert ctrl.keep_coasting(lead(3.0), 1.0) and not ctrl.keep_coasting(lead(3.8), 1.0)


def test_rule_cruise_eases_off_for_a_slow_neighbour():
    ctrl = GapController(CFG)
    assert ctrl.cruise_accel(lead(200.0), 10.0) > 0.0
    ctrl.neighbours = [Neighbour(ahead_m=50.0, speed_mps=0.0, side=1.0)]
    # 40 m to go from 10 m/s down to 15 km/h (4.17 m/s): (10^2 - 4.17^2) / (2 * 40)
    assert ctrl.cruise_accel(lead(200.0), 10.0) == pytest.approx(-1.033, abs=1e-3)


def test_neighbours_are_matched_moved_and_forgotten():
    ctrl = GapController(CFG)
    ctrl.watch_neighbours(DT, [radar_car(20.0), radar_car(20.0, lateral_m=-3.5),
                               radar_car(40.0, range_rate_mps=-15.0)], 10.0)     # the last one is oncoming
    assert [(n.ahead_m, n.speed_mps, n.side) for n in ctrl.neighbours] == [(20.0, 10.0, 1.0), (20.0, 10.0, -1.0)]
    ctrl.watch_neighbours(DT, [radar_car(22.0, range_rate_mps=-10.0)], 10.0)     # same car, new measurement
    assert [(n.ahead_m, n.speed_mps) for n in ctrl.neighbours] == [(22.0, 0.0), (20.0, 10.0)]
    ctrl.watch_neighbours(1.0, [], 10.0)                                        # unseen: keeps its speed
    assert [n.ahead_m for n in ctrl.neighbours] == [12.0, 20.0]
    ctrl.watch_neighbours(2.0, [], 10.0)                                        # 8 m behind us: passed
    assert [n.side for n in ctrl.neighbours] == [-1.0]
    ctrl.watch_neighbours(CFG.neighbour_memory_s, [], 10.0)                     # unseen for too long
    assert ctrl.neighbours == []


def test_pedal_mapping():
    assert accel_to_pedals(0.0, CFG) == (CFG.throttle_bias, 0.0)
    assert accel_to_pedals(-0.1, CFG) == (0.0, 0.0)
    throttle, brake = accel_to_pedals(-2.0, CFG)
    assert throttle == 0.0 and brake == pytest.approx(2.0 * CFG.brake_per_mps2)
    assert accel_to_pedals(100.0, CFG) == (1.0, 0.0)
    v = 10.0
    roll, hold = v / CFG.coast_time_s, CFG.throttle_bias + CFG.throttle_per_mps * v
    assert accel_to_pedals(0.0, CFG, v) == pytest.approx((hold, 0.0))           # holds the speed
    assert accel_to_pedals(-roll / 2, CFG, v) == pytest.approx((hold / 2, 0.0))  # eases off
    assert accel_to_pedals(-roll, CFG, v) == pytest.approx((0.0, 0.0))           # fully released
    assert accel_to_pedals(-roll - 1.0, CFG, v) == pytest.approx((0.0, CFG.brake_per_mps2))
    assert accel_to_pedals(-0.1, CFG, 2.0) == (0.0, 0.0)          # slow: released at once, as it rolls gently

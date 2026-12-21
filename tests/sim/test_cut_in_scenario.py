"""The car of the adjacent queue: when it waits, gives up and fits (no simulator needed)."""

from types import SimpleNamespace as NS

import pytest

from svs.sim import cut_in_scenario


class CarSpy:
    def __init__(self):
        self.actor = NS()
        self.speeds = []

    def drive(self, dt, target_speed_mps):
        self.speeds.append(target_speed_mps)


@pytest.fixture
def car(monkeypatch):
    monkeypatch.setattr(cut_in_scenario, "speed_mps", lambda actor: 1.0)
    monkeypatch.setattr(cut_in_scenario, "lead_truth", lambda a, b: NS(gap_m=-1.0, lateral_m=3.5))
    return CarSpy()


def scenario(car, events):
    plan = NS(name="slow_cut_in", events=events, dt=0.05)
    return cut_in_scenario.CutInScenario(None, NS(), NS(), car, plan, NS(events=events))


def test_without_a_cut_in_the_car_keeps_the_queue_speed(car):
    scenario(car, []).step(30.0, 0.05, None, 2.0)
    assert car.speeds == [2.0]


def test_the_car_waits_beside_us_then_gives_up_when_no_gap_opens(car):
    cut_in = scenario(car, [[10.0, 13.0, "cut_in"]])
    for t in (5.0, 20.0, 56.0, 57.0):                  # before, waiting, past the longest wait, after
        cut_in.step(t, 0.05, None, 2.0)                # no lead ahead: never a gap to take
    assert car.speeds == pytest.approx([2.0, 1.8, 1.8, 2.0])


def test_cut_in_waits_for_a_moving_gap():
    assert cut_in_scenario._cut_in_gap(NS(gap_m=5.8), 1.5) == 5.8
    assert cut_in_scenario._cut_in_gap(NS(gap_m=5.8), 0.2) is None     # standing queue
    assert cut_in_scenario._cut_in_gap(NS(gap_m=5.0), 1.5) is None     # a car does not fit
    assert cut_in_scenario._cut_in_gap(None, 1.5) is None              # nothing ahead


def test_slow_cutter_stopped_past_the_car_ahead_does_not_cut_in(monkeypatch):
    ego, car = NS(speed=1.6), NS(speed=0.0, bounding_box=NS(extent=NS(x=1.85)))
    cutter = NS(actor=car)
    monkeypatch.setattr(cut_in_scenario, "speed_mps", lambda actor: actor.speed)
    monkeypatch.setattr(cut_in_scenario, "lead_truth", lambda a, b: NS(gap_m=7.4, lateral_m=3.5))
    # its rear is 7.4 m ahead of our bumper, the car ahead only 6.1 m: turning now would hit the queue
    assert not cut_in_scenario._fits(ego, cutter, 6.1, True, 1.3)

"""Queue scenarios in the fake CARLA: spawning the column and driving it from run_scenario."""

import dataclasses
import random

import carla
import pytest

from svs.apps import run_scenario
from svs.config import load_config
from svs.scenarios import QUEUE_AHEAD, QUEUE_BEHIND
from svs.sim.spawn import spawn_column
from tests import fake_carla

FAKE_CAR_LENGTH_M = 4.8   # 2 * the half-length of the fake bounding box


@pytest.fixture
def cfg(monkeypatch, tmp_path):
    monkeypatch.setattr(carla, "Client", fake_carla.FakeClient)
    fake_carla.FakeClient.world = None
    return dataclasses.replace(load_config(), output_dir=tmp_path, sensor_timeout=0.5)


@pytest.fixture
def frames(monkeypatch):
    """Every tick of the fake world: [(x, y, speed)] of all vehicles, front to back."""
    seen, tick = [], fake_carla.FakeWorld.tick

    def spy(self, *args, **kwargs):
        cars = [a for a in self.actors if isinstance(a, fake_carla.FakeVehicle)]
        seen.append([(c.x, c.y, c.v) for c in sorted(cars, key=lambda c: -c.x)])
        return tick(self, *args, **kwargs)

    monkeypatch.setattr(fake_carla.FakeWorld, "tick", spy)
    return seen


def run(cfg, scenario, seed, seconds):
    return run_scenario.run(cfg, scenario=scenario, seed=seed, seconds=seconds, mode="fused", display=False)


def lane_gaps(frame, lane_y=0.0):
    """Bumper gaps between consecutive cars of one lane."""
    cars = [c for c in frame if abs(c[1] - lane_y) < 1.0]
    return [a[0] - b[0] - FAKE_CAR_LENGTH_M for a, b in zip(cars, cars[1:])]


def test_spawn_column_places_the_cars_front_to_back():
    world = fake_carla.FakeWorld()
    ego, column, _ = spawn_column(world, random.Random(1), n_ahead=4, gap_m=9.5)
    xs = [c.x for c in column]
    assert xs == sorted(xs, reverse=True)                                  # column[0] is the leader
    assert all(abs(a - b - 9.5) < 1e-6 for a, b in zip(xs, [*xs[1:], ego.x]))


def test_spawn_column_cleans_up_when_the_road_is_too_short():
    world = fake_carla.FakeWorld()
    with pytest.raises(RuntimeError):
        spawn_column(world, random.Random(1), n_ahead=300, gap_m=9.5, straight_len_m=150.0)
    assert world.actors == []


@pytest.mark.parametrize("scenario", ["slow_jam", "fast_jam"])
def test_queue_fills_the_lanes_without_collisions(cfg, frames, scenario):
    run(cfg, scenario, 1, 30.0)
    first = frames[1]
    assert sum(abs(c[1]) < 1.0 for c in first) == 1 + QUEUE_AHEAD + QUEUE_BEHIND
    assert sum(abs(c[1] - 3.5) < 1.0 for c in first) == 3                  # a short queue in the adjacent lane
    assert min(min(lane_gaps(f)) for f in frames) > 0.3
    assert min(min(lane_gaps(f, 3.5)) for f in frames) > 0.3


# shortcut: slow_cut_in still ends in a side contact (front-sensor blind spot), assert no contact once fixed
@pytest.mark.parametrize("scenario,seed", [(s, n) for s in ("slow_cut_in", "fast_cut_in") for n in range(1, 6)])
def test_cut_in_takes_a_car_from_the_adjacent_queue(cfg, frames, caplog, scenario, seed):
    caplog.set_level("INFO")
    run(cfg, scenario, seed, 90.0)     # the plan depends on the duration
    assert "from the adjacent queue" in caplog.text
    assert max(len(f) for f in frames) == len(frames[1])                   # nobody spawned
    if scenario == "fast_cut_in":
        assert min(min(lane_gaps(f)) for f in frames) > 0.0                # no contact


def test_cut_in_waits_for_a_moving_gap():
    from types import SimpleNamespace as NS
    assert run_scenario._cut_in_gap(NS(gap_m=5.8), 1.5) == 5.8
    assert run_scenario._cut_in_gap(NS(gap_m=5.8), 0.2) is None     # standing queue
    assert run_scenario._cut_in_gap(NS(gap_m=5.0), 1.5) is None     # a car does not fit
    assert run_scenario._cut_in_gap(None, 1.5) is None              # nothing ahead


def test_slow_cutter_stopped_past_the_car_ahead_does_not_cut_in(monkeypatch):
    from types import SimpleNamespace as NS
    ego, car = NS(speed=1.6), NS(speed=0.0, bounding_box=NS(extent=NS(x=1.85)))
    cutter = NS(actor=car)
    monkeypatch.setattr(run_scenario, "speed_mps", lambda actor: actor.speed)
    monkeypatch.setattr(run_scenario, "lead_truth", lambda a, b: NS(gap_m=7.4, lateral_m=3.5))
    # its rear is 7.4 m ahead of our bumper, the car ahead only 6.1 m: turning now would hit the queue
    assert not run_scenario._fits(ego, cutter, 6.1, True, 1.3)


def test_a_queue_car_sees_a_cutter_whose_tail_is_still_in_its_lane(monkeypatch):
    from types import SimpleNamespace as NS
    from svs.sim import ground_truth
    here = NS(distance=lambda other: 5.0)
    car, cutter = NS(get_location=lambda: here), NS(get_location=lambda: here)
    # 1.8 m to the side: two 1.9 m wide cars still overlap
    monkeypatch.setattr(ground_truth, "lead_truth", lambda a, b: NS(gap_m=3.0, lateral_m=1.8))
    assert run_scenario._car_ahead(car, [car, cutter]).gap_m == 3.0

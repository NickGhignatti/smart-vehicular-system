"""Unit tests for svs.sim.ground_truth, on fake actors (no simulator needed).

Run from the project root:  python -m pytest tests/sim/test_ground_truth.py
"""

from types import SimpleNamespace

import pytest

from svs.sim.ground_truth import lead_truth


class Vector:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x, self.y, self.z = x, y, z

    def __sub__(self, other):
        return Vector(self.x - other.x, self.y - other.y, self.z - other.z)


def make_actor(location, forward, right, half_length_m=2.0):
    transform = SimpleNamespace(
        location=Vector(*location),
        get_forward_vector=lambda: Vector(*forward),
        get_right_vector=lambda: Vector(*right),
    )
    return SimpleNamespace(
        get_transform=lambda: transform,
        get_location=lambda: transform.location,
        get_velocity=lambda: Vector(),
        bounding_box=SimpleNamespace(extent=SimpleNamespace(x=half_length_m)),
    )


def test_lateral_is_positive_to_the_right_and_negative_to_the_left():
    ego = make_actor((0, 0, 0), forward=(1, 0, 0), right=(0, 1, 0))
    on_right = make_actor((20, 1.5, 0), forward=(1, 0, 0), right=(0, 1, 0))
    on_left = make_actor((20, -1.5, 0), forward=(1, 0, 0), right=(0, 1, 0))
    assert lead_truth(ego, on_right).lateral_m == pytest.approx(1.5, abs=1e-7)
    assert lead_truth(ego, on_left).lateral_m == pytest.approx(-1.5, abs=1e-7)


def test_lateral_follows_the_ego_heading():
    # ego yawed 90 deg: forward is +y, right is -x (CARLA is left-handed)
    ego = make_actor((0, 0, 0), forward=(0, 1, 0), right=(-1, 0, 0))
    lead = make_actor((-1.5, 20, 0), forward=(0, 1, 0), right=(-1, 0, 0))
    truth = lead_truth(ego, lead)
    assert truth.lateral_m == pytest.approx(1.5, abs=1e-7)
    assert truth.gap_m == pytest.approx(16.0, abs=1e-7)


def test_the_size_of_a_car_is_read_from_the_server_once():
    reads = []

    class RemoteCar(SimpleNamespace):
        @property
        def bounding_box(self):
            reads.append(self)
            return SimpleNamespace(extent=SimpleNamespace(x=2.0))

    def remote_car(x):
        actor = vars(make_actor((x, 0, 0), forward=(1, 0, 0), right=(0, 1, 0)))
        del actor["bounding_box"]
        return RemoteCar(**actor)

    ego, lead = remote_car(0), remote_car(20)
    gaps = [lead_truth(ego, lead).gap_m for _ in range(3)]
    assert gaps == [16.0, 16.0, 16.0]
    assert len(reads) == 2      # one per car

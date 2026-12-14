"""Speed controller and speed reference."""

import pytest

from svs.control.speed import AccelToSpeed, SpeedController


def test_speed_controller_and_reference():
    ctrl = SpeedController()
    throttle, brake = ctrl.step(0.05, 2.0, 8.0)
    assert throttle > 0.3 and brake == 0.0
    throttle, brake = ctrl.step(0.05, 8.0, 2.0)
    assert throttle == 0.0 and brake > 0.0
    assert SpeedController().step(0.05, 0.0, 0.0) == (0.0, 0.8)    # hold at standstill
    ref = AccelToSpeed(5.0)
    assert ref.step(0.05, -2.0, 5.0) == pytest.approx(4.9)
    assert ref.step(1.0, 5.0, 0.0) <= 2.0                         # cannot run away from reality

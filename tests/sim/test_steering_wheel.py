"""Who drives: the person from the first touch of wheel or pedals, the ACC again after the auto button."""

import pytest

from svs.config import WheelConfig
from svs.sim.steering_wheel import DriverInput, SteeringWheel

CFG = WheelConfig()
RELEASED, PRESSED = 1.0, -1.0          # what a pedal axis reads


class FakeJoystick:
    def __init__(self):
        self.axes = {CFG.steer_axis: 0.0, CFG.throttle_axis: RELEASED, CFG.brake_axis: RELEASED}
        self.auto_button = False

    def get_axis(self, axis):
        return self.axes[axis]

    def get_button(self, button):
        return button == CFG.auto_button and self.auto_button


@pytest.fixture
def joystick():
    return FakeJoystick()


@pytest.fixture
def wheel(joystick):
    return SteeringWheel(CFG, joystick, refresh=lambda: None)


def test_the_acc_drives_until_the_person_touches_something(wheel):
    assert wheel.read() is None


@pytest.mark.parametrize("axis, value, expected", [
    (CFG.throttle_axis, PRESSED, DriverInput(throttle=1.0, brake=0.0, steer=0.0)),
    (CFG.brake_axis, 0.5, DriverInput(throttle=0.0, brake=0.25, steer=0.0)),
    (CFG.steer_axis, -0.3, DriverInput(throttle=0.0, brake=0.0, steer=-0.3)),
])
def test_touching_a_pedal_or_the_wheel_takes_over(wheel, joystick, axis, value, expected):
    wheel.read()
    joystick.axes[axis] = value
    assert wheel.read() == expected


def test_releasing_everything_does_not_give_the_car_back(wheel, joystick):
    joystick.axes[CFG.brake_axis] = PRESSED
    wheel.read()
    joystick.axes[CFG.brake_axis] = RELEASED
    assert wheel.read() == DriverInput(0.0, 0.0, 0.0)


def test_the_button_gives_the_car_back_only_with_the_pedals_released(wheel, joystick):
    joystick.axes[CFG.brake_axis] = PRESSED
    wheel.read()
    joystick.auto_button = True
    assert wheel.read() is not None
    joystick.axes[CFG.brake_axis] = RELEASED
    assert wheel.read() is None


def test_a_wheel_left_turned_does_not_take_over_again(wheel, joystick):
    wheel.read()
    joystick.axes[CFG.steer_axis] = 0.4
    assert wheel.read() is not None
    joystick.auto_button = True
    assert wheel.read() is None
    joystick.auto_button = False
    assert wheel.read() is None


def test_a_pedal_that_has_not_reported_yet_counts_as_released(wheel, joystick):
    joystick.axes[CFG.throttle_axis] = joystick.axes[CFG.brake_axis] = 0.0
    assert wheel.read() is None

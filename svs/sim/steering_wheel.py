"""A person at a real steering wheel: reads wheel and pedals, and decides who drives.

The person takes over by touching a pedal or the wheel, as in a real car with ACC. Only the auto button
gives the car back: if releasing the pedals were enough, the ACC could speed up while the person slows down.
"""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class DriverInput:
    throttle: float      # 0..1
    brake: float         # 0..1
    steer: float         # -1..1, positive = right


class SteeringWheel:
    def __init__(self, cfg, joystick, refresh):
        """cfg: WheelConfig; joystick: pygame Joystick; refresh: called before each read to get new values."""
        self.cfg = cfg
        self._joystick = joystick
        self._refresh = refresh
        self._person_drives = False
        self._rest_steer = None          # where the wheel was when the ACC started driving
        self._reported_axes = set()

    def read(self):
        """The person's DriverInput, or None while the ACC drives."""
        cfg = self.cfg
        self._refresh()
        steer = self._joystick.get_axis(cfg.steer_axis)
        throttle, brake = self._pedal(cfg.throttle_axis), self._pedal(cfg.brake_axis)
        is_pedal_pressed = max(throttle, brake) > cfg.takeover_pedal
        if self._rest_steer is None:
            self._rest_steer = steer
        if not self._person_drives:
            self._person_drives = is_pedal_pressed or abs(steer - self._rest_steer) > cfg.takeover_steer
        elif self._joystick.get_button(cfg.auto_button) and not is_pedal_pressed:
            self._person_drives, self._rest_steer = False, steer
        return DriverInput(throttle, brake, steer) if self._person_drives else None

    def _pedal(self, axis):
        """Pedal axis (1 released, -1 pressed) as 0..1."""
        value = self._joystick.get_axis(axis)
        # An axis can read 0 until its first movement: that is not a half-pressed pedal.
        if value != 0.0:
            self._reported_axes.add(axis)
        return (1.0 - value) / 2.0 if axis in self._reported_axes else 0.0


def open_steering_wheel(cfg):
    """SteeringWheel on the first connected device; exits with a message when there is none."""
    # The window belongs to OpenCV, not to pygame: without these two, no input arrives.
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", "1")
    try:
        import pygame
    except ImportError as err:
        raise SystemExit("--wheel needs: pip install -r requirements-wheel.txt") from err
    pygame.display.init()
    pygame.joystick.init()
    if pygame.joystick.get_count() == 0:
        raise SystemExit("No steering wheel found: is it connected to this computer?")
    return SteeringWheel(cfg, pygame.joystick.Joystick(0), refresh=pygame.event.pump)

import dataclasses

import pytest

from svs.config import CameraPerceptionConfig
from svs.perception.cut_in import CutInWatch
from svs.perception.detector import Detection
from tests.synthetic import CAMERA, car_detection

DT = 0.05
CFG = CameraPerceptionConfig()
SLOW = 1.5      # m/s, walking pace: the rule is on


def shifted(det, du):
    x1, y1, x2, y2 = det.box
    return Detection((x1 + du, y1, x2 + du, y2), 1.0, "car")


def run(boxes, speed=SLOW, yaw_rate=0.0, lead=lambda k: None, camera=CAMERA):
    watch = CutInWatch(camera, CFG)
    return [watch.update(DT, [b], lead(k), speed, yaw_rate) for k, b in enumerate(boxes)]


def sliding_in(frames=20, lateral_speed=2.5, camera=CAMERA):
    """A car 3 m ahead on our right, steering into our lane at lateral_speed m/s."""
    return [car_detection(camera, 3.0, lateral_m=3.5 - lateral_speed * k * DT) for k in range(frames)]


def test_car_sliding_into_our_lane_triggers():
    on = run(sliding_in())
    assert not any(on[:CFG.cut_in_frames]) and on[-1]


def test_car_from_the_left_triggers_too():
    boxes = [car_detection(CAMERA, 3.0, lateral_m=-3.5 + 2.5 * k * DT) for k in range(20)]
    assert run(boxes)[-1]


@pytest.mark.parametrize("width, height", [(320, 180), (640, 360), (1280, 720)])
@pytest.mark.parametrize("lateral_speed, triggers", [(1.3, False), (2.5, True)])
def test_the_same_movement_gives_the_same_answer_at_every_resolution(width, height, lateral_speed, triggers):
    camera = dataclasses.replace(CAMERA, width=width, height=height)
    assert any(run(sliding_in(lateral_speed=lateral_speed, camera=camera), camera=camera)) == triggers


def test_not_when_we_are_fast():
    assert not any(run(sliding_in(), speed=30 / 3.6))


def test_catching_up_with_a_car_beside_us_does_not_trigger():
    boxes = [car_detection(CAMERA, 8.0 - 1.0 * k * DT, lateral_m=3.5) for k in range(40)]   # box grows outwards
    assert not any(run(boxes))


def test_car_beside_us_driving_away_does_not_trigger():
    boxes = [car_detection(CAMERA, 3.0 + 3.0 * k * DT, lateral_m=3.5) for k in range(40)]
    assert not any(run(boxes))


def test_our_own_rotation_does_not_trigger():
    yaw = 0.4                                              # turning right: the image slides left
    still = car_detection(CAMERA, 5.0, lateral_m=3.5)
    boxes = [shifted(still, -CAMERA.f * yaw * DT * k) for k in range(30)]
    assert run(boxes, yaw_rate=0.0)[-1]        # without compensation it would fire
    assert not any(run(boxes, yaw_rate=yaw))


def test_waits_hold_s_then_releases():
    boxes = sliding_in(frames=20)
    boxes += [boxes[-1]] * int(CFG.cut_in_hold_s / DT + 5)    # it stops half-way in
    on = run(boxes)
    first = on.index(True)
    assert all(on[first:first + int(CFG.cut_in_hold_s / DT) - 1]) and not on[-1]


def test_our_lead_does_not_trigger():
    boxes = sliding_in()
    assert not any(run(boxes, lead=lambda k: boxes[k]))


def test_detector_noise_alone_does_not_trigger():
    import numpy as np
    rng = np.random.default_rng(0)
    boxes = [car_detection(CAMERA, 4.0, lateral_m=3.5, noise_px=CFG.sigma_px, rng=rng) for _ in range(400)]
    assert not any(run(boxes))

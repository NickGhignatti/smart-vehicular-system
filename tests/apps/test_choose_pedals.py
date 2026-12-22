"""The ego pedals: the driver's command, the ground-truth safety brake and the brake after a contact."""

from types import SimpleNamespace

import pytest

from svs.apps.run_scenario import choose_pedals
from svs.data.recording import LeadTruth

DRIVER_THROTTLE, DRIVER_BRAKE = 0.4, 0.0


@pytest.mark.parametrize("gap_m, ego_speed_mps, has_crashed, expected", [
    (10.0, 5.0, False, (DRIVER_THROTTLE, DRIVER_BRAKE, False)),
    (0.5, 5.0, False, (0.0, 1.0, True)),
    (0.5, 0.0, False, (DRIVER_THROTTLE, DRIVER_BRAKE, False)),       # already standing: nothing to brake
    (10.0, 5.0, True, (0.0, 1.0, False)),
])
def test_choose_pedals(command, gap_m, ego_speed_mps, has_crashed, expected):
    truth = LeadTruth(gap_m, lateral_m=0.0, range_rate_mps=0.0, lead_speed_mps=0.0)
    assert choose_pedals(command, truth, ego_speed_mps, has_crashed) == expected


def test_choose_pedals_follows_the_driver_without_a_lead(command):
    assert choose_pedals(command, None, 5.0, False) == (DRIVER_THROTTLE, DRIVER_BRAKE, False)


@pytest.fixture
def command():
    return SimpleNamespace(throttle=DRIVER_THROTTLE, brake=DRIVER_BRAKE)

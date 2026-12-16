"""Config overrides."""

import pytest

from svs.config import load_config, with_overrides

CFG = load_config()


def test_unknown_detector_is_rejected_with_the_valid_values():
    with pytest.raises(ValueError, match=r"instance.*yolo"):
        with_overrides(CFG, {"camera_perception.detector": "instanc"})
    assert with_overrides(CFG, {"camera_perception.detector": "yolo"}).camera_perception.detector == "yolo"


def test_with_overrides_casts_and_validates():
    c = with_overrides(CFG, {"fusion.sigma_accel_mps2": "2.5", "warning.on_frames": "4",
                             "fusion.fused_confirm_requires_camera": "false"})
    assert (c.fusion.sigma_accel_mps2, c.warning.on_frames, c.fusion.fused_confirm_requires_camera) == (2.5, 4, False)
    assert with_overrides(CFG, {"fusion.sigma_accel_mps2": 2}).fusion.sigma_accel_mps2 == 2.0   # JSON int into float


@pytest.mark.parametrize("key, value", [
    ("fusion.nope", 1),                          # unknown key
    ("camera.width", "abc"),                     # bad string
    ("camera.width", 640.5),                     # JSON float into int would truncate
    ("camera.width", True),                      # bool is not a number
    ("fusion.use_ego_accel", "treu"),            # typo would read as False
])
def test_wrong_override_names_the_key(key, value):
    with pytest.raises(ValueError, match=key):
        with_overrides(CFG, {key: value})

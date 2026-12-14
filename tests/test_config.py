"""Config overrides."""

import pytest

from svs.config import load_config, with_overrides

CFG = load_config()


def test_with_overrides_casts_and_validates():
    c = with_overrides(CFG, {"fusion.sigma_accel_mps2": "2.5", "warning.on_frames": "4",
                             "fusion.fused_confirm_requires_camera": "false"})
    assert (c.fusion.sigma_accel_mps2, c.warning.on_frames, c.fusion.fused_confirm_requires_camera) == (2.5, 4, False)
    with pytest.raises(KeyError):
        with_overrides(CFG, {"fusion.nope": 1})

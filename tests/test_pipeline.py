"""The shared pipeline and its HUD."""

import math

import numpy as np
import pytest

from svs.config import load_config
from svs.pipeline import Pipeline, replay
from tests.synthetic import following_recording, make_meta

CFG = load_config()


@pytest.fixture(scope="module")
def following():
    return following_recording()


def test_all_modes_see_identical_measurements(following):
    rec = following
    runs = {mode: replay(rec, CFG, mode) for mode in ("camera", "radar", "fused")}
    for a, b in zip(runs["camera"], runs["fused"]):
        assert a.camera_gap == b.camera_gap and a.radar_gap == b.radar_gap
    assert replay(rec, CFG, "fused")[-1].estimate == runs["fused"][-1].estimate   # deterministic


def test_pipeline_outputs_commands(following):
    p = Pipeline(CFG, following.meta, "fused", seed=1)
    results = [p.step(f) for f in following.frames[:100]]
    assert all(r.command is not None for r in results)
    assert any(r.estimate.confirmed for r in results)


def test_radar_vertical_fov_comes_from_the_recording():
    meta = make_meta(source="carla", scenario="following", dt=0.05, radar={"vertical_fov": 30.0})
    assert Pipeline(CFG, meta, "fused").radar_vertical_fov_deg == 30.0


def test_radar_vertical_fov_falls_back_to_config_for_old_recordings():
    meta = make_meta(source="carla", scenario="following", dt=0.05)
    assert Pipeline(CFG, meta, "fused").radar_vertical_fov_deg == CFG.radar.vertical_fov


def test_hud_draws_on_any_step(following):
    from svs.hud import draw_warning_hud
    p = Pipeline(CFG, following.meta, "fused", seed=1)
    for f in following.frames[:30]:
        img = np.zeros((360, 640, 3), np.uint8)
        draw_warning_hud(img, p.step(f), "fused", CFG.warning, f.truth)
    assert img.any()
    assert not math.isnan(float(img.mean()))

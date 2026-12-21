"""Recording format: what is saved is what loads."""

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from svs.data.recording import FrameData, LeadTruth, Recording
from svs.perception.detector import Detection
from tests.synthetic import make_meta


def test_recording_roundtrip(tmp_path):
    rec = Recording(make_meta(events=[[1.0, 2.0, "cut_in"]]))
    rec.append(FrameData(1, 0.0, 5.0, [Detection((1, 2, 3, 4), 0.9, "car")],
                         np.array([[10.0, 0.1, 0.0, -1.0]]), LeadTruth(9.0, 0.1, -1.0, 5.0, 4.0)))
    rec.append(FrameData(2, 0.05, 5.0, [], np.empty((0, 4)), None))
    loaded = Recording.load(rec.save(tmp_path / "r.npz"))
    assert loaded.meta == rec.meta
    a, b = loaded.frames
    assert a.detections == [Detection((1.0, 2.0, 3.0, 4.0), pytest.approx(0.9), "car")]
    assert a.radar_points.tolist() == [[10.0, pytest.approx(0.1), 0.0, -1.0]]
    assert a.truth.gap_m == 9.0 and a.truth.ttc_s == pytest.approx(9.0)
    assert b.truth is None and b.detections == [] and b.radar_points.shape == (0, 4)


def test_truth_ttc_touching_is_zero_alongside_is_infinite():
    assert LeadTruth(0.0, 0.0, 0.0, 5.0, 5.0).ttc_s == 0.0
    assert LeadTruth(-0.5, 0.0, -1.0, 6.0, 5.0).ttc_s == math.inf


def test_recording_keeps_pedals_and_radar_settings(tmp_path):
    rec = Recording(make_meta(radar={"points_per_second": 6000}))
    rec.append(FrameData(1, 0.0, 5.0, [], np.empty((0, 4)), throttle=0.3, brake=0.1, safety_brake=True))
    loaded = Recording.load(rec.save(tmp_path / "r.npz"))
    assert loaded.meta.radar == {"points_per_second": 6000}
    frame = loaded.frames[0]
    assert (frame.throttle, frame.brake, frame.safety_brake) == (0.3, 0.1, True)


def test_recording_without_pedals_still_loads(tmp_path):
    rec = Recording(make_meta())
    rec.append(FrameData(1, 0.0, 5.0, [], np.empty((0, 4))))
    path = rec.save(tmp_path / "r.npz")
    with np.load(path) as npz:
        old = {k: v for k, v in npz.items() if k not in ("throttle", "brake", "safety_brake")}
    np.savez(path, **old)
    frame = Recording.load(path).frames[0]
    assert math.isnan(frame.brake) and frame.safety_brake is False


def test_recording_does_not_need_the_simulator_layer():
    # fresh interpreter: other tests have already imported svs.sim in this one
    code = "import sys\nsys.modules['svs.sim'] = None\nimport svs.data.recording\n"
    result = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).parents[2],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr

import numpy as np

from scripts import make_figures
from svs.data.recording import LeadTruth
from tests.synthetic import following_recording


def test_without_recordings_only_the_figures_that_need_none_are_written(tmp_path, monkeypatch):
    monkeypatch.setattr(make_figures, "OUT", tmp_path)
    make_figures.main([])
    assert sorted(p.name for p in tmp_path.iterdir()) == ["coasting.png", "distance-error.png",
                                                          "warning-stability.png"]


def test_cut_in_frames_are_the_start_the_move_in_and_the_new_lead():
    recording = following_recording(seconds=6.0)
    recording.meta.events = [[1.0, 4.0, "cut_in"]]
    for index, frame in enumerate(recording.frames):
        gap_m = 8.0 if index < 40 else -0.8 if index < 80 else 2.5
        frame.truth = LeadTruth(gap_m, 0.0, 0.0, 5.0, 5.0, np.inf)
    assert make_figures.cut_in_frames(recording) == [20, 40, 80]


def test_neighbour_frame_is_the_first_with_a_car_in_the_next_lane():
    recording = following_recording(seconds=20.0)
    car_beside = np.tile([10.0, 0.35, 0.0, 0.0], (5, 1))     # 10 m ahead, 3.4 m to the right
    for frame in recording.frames[310:]:
        frame.radar_points = np.vstack([frame.radar_points, car_beside])
    assert make_figures.first_neighbour_frame(recording) == 310

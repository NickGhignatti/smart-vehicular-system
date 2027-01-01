"""Smoke tests of the simulator apps against tests/fake_carla.py (no CARLA server).

They catch crashes and wiring mistakes before a real (and scarce) simulator session.
"""

import dataclasses
import itertools
from types import SimpleNamespace as NS

import carla
import numpy as np
import pytest

from svs.config import load_config
from svs.data.recording import Recording
from svs.sim.steering_wheel import DriverInput
from tests import fake_carla
from tests.synthetic import following_recording


@pytest.fixture
def cfg(monkeypatch, tmp_path):
    monkeypatch.setattr(carla, "Client", fake_carla.FakeClient)
    fake_carla.FakeClient.world = None
    return dataclasses.replace(load_config(), output_dir=tmp_path, sensor_timeout=0.5)


@pytest.mark.parametrize("scenario", ["slow_jam", "fast_jam"])
def test_run_app_saves_a_usable_recording(cfg, scenario):
    from svs.apps import run_scenario
    path = run_scenario.run(cfg, scenario=scenario, seed=3, seconds=8.0,
                            mode="fused", display=False, video=True)
    rec = Recording.load(path)
    assert rec.meta.source == "carla"
    assert len(rec) >= int(8.0 / rec.meta.dt) - 1
    assert sum(len(f.detections) for f in rec) > 0                        # the instance camera saw the lead
    assert sum(len(f.radar_points) for f in rec) > 0
    gt = rec.truth_array("gap_m")
    assert np.isfinite(gt).mean() > 0.9
    assert path.with_suffix(".mp4").exists()
    assert fake_carla.FakeClient.world.actors == []


def test_every_frame_has_sensor_data_with_a_short_world_step(cfg):
    from svs.apps import run_scenario
    cfg = dataclasses.replace(cfg, carla=dataclasses.replace(cfg.carla, fixed_delta_seconds=0.025), sensor_timeout=0.01)
    rec = Recording.load(run_scenario.run(cfg, scenario="slow_jam", seed=3, seconds=2.0, display=False))
    assert sum(not f.detections for f in rec) == 0
    assert sum(len(f.radar_points) == 0 for f in rec) == 0


@pytest.mark.parametrize("detector, video, cameras", [
    ("instance", False, ["instance_segmentation"]),
    ("instance", True, ["rgb", "instance_segmentation"]),
    ("yolo", False, ["rgb"])])
def test_a_run_spawns_only_the_cameras_it_uses(cfg, monkeypatch, detector, video, cameras):
    from svs.apps import run_scenario
    spawned, spawn = [], fake_carla.FakeWorld.spawn_actor

    def spy(self, bp, *args, **kwargs):
        spawned.append(bp.id)
        return spawn(self, bp, *args, **kwargs)

    monkeypatch.setattr(fake_carla.FakeWorld, "spawn_actor", spy)
    monkeypatch.setattr(run_scenario, "YoloDetector", lambda cfg: NS(detect=lambda image: []))
    path = run_scenario.run(cfg, seed=3, seconds=1.0, detector_name=detector, display=False, video=video)
    assert [i for i in spawned if "camera" in i] == [f"sensor.camera.{name}" for name in cameras]
    assert Recording.load(path).meta.camera_mount_height_m == pytest.approx(1.4)


class ScriptedWheel:
    """The ACC drives for the first second, then the person does for as long as `person` says."""

    def __init__(self, person, first=20, last=10 ** 9):
        self.person, self.frames, self.first, self.last = person, itertools.count(), first, last

    def read(self):
        return self.person if self.first <= next(self.frames) < self.last else None


def run_with_wheel(cfg, monkeypatch, wheel, **kwargs):
    from svs.apps import run_scenario
    monkeypatch.setattr(run_scenario, "open_steering_wheel", lambda cfg: wheel)
    monkeypatch.setattr(run_scenario.time, "sleep", lambda seconds: None)
    return Recording.load(run_scenario.run(cfg, seed=3, display=False, wheel=True, **kwargs))


def test_the_person_at_the_wheel_replaces_the_acc_and_still_gets_warned(cfg, monkeypatch):
    from svs.pipeline import replay
    wheel = ScriptedWheel(DriverInput(throttle=0.8, brake=0.0, steer=0.0))
    rec = run_with_wheel(cfg, monkeypatch, wheel, scenario="fast_jam", seconds=4.0)
    assert [f.throttle for f in rec][20:] == [0.8] * 60          # also after hitting the car ahead
    assert not any(f.safety_brake for f in rec)
    assert any(f.collision for f in rec)
    assert any(step.warning.active for step in replay(rec, cfg, "fused"))
    assert "driver=wheel" in rec.meta.notes


def test_the_truth_follows_the_person_into_the_next_lane(cfg, monkeypatch):
    lanes = []
    from svs.apps import run_scenario
    drive = run_scenario.drive_ego

    def spy(ego_lane, *args):
        drive(ego_lane, *args)
        lanes.append((ego_lane.lane_id, fake_carla.FakeMap().get_waypoint(ego_lane.vehicle.get_location()).lane_id))

    monkeypatch.setattr(run_scenario, "drive_ego", spy)
    run_with_wheel(cfg, monkeypatch, ScriptedWheel(DriverInput(0.8, 0.0, 0.15)), scenario="fast_jam", seconds=5.0)
    assert lanes[-1][1] == -2                    # it did change lane
    assert all(kept == actual for kept, actual in lanes)


def test_with_a_wheel_the_run_does_not_go_faster_than_real_time(cfg, monkeypatch):
    from svs.apps import run_scenario
    clock = [0.0]
    monkeypatch.setattr(run_scenario, "open_steering_wheel", lambda cfg: ScriptedWheel(None))
    monkeypatch.setattr(run_scenario.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(run_scenario.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    run_scenario.run(cfg, seed=3, seconds=2.0, display=False, wheel=True)
    assert clock[0] == pytest.approx(2.0)


def test_q_in_the_window_stops_the_run_and_keeps_the_recording(cfg, monkeypatch):
    from svs.apps import run_scenario
    monkeypatch.setattr(run_scenario.cv2, "imshow", lambda *args: None)
    monkeypatch.setattr(run_scenario.cv2, "waitKey", lambda *args: ord("q"))
    monkeypatch.setattr(run_scenario.cv2, "destroyAllWindows", lambda: None)
    path = run_scenario.run(cfg, scenario="slow_jam", seed=3, seconds=8.0, display=True)
    assert len(Recording.load(path)) == 1


def test_a_run_cut_short_is_kept_apart_from_the_whole_ones(cfg, monkeypatch):
    from svs.apps import run_scenario
    tick, ticks = fake_carla.FakeWorld.tick, itertools.count()

    def dying_tick(self, *args):
        if next(ticks) >= 60:
            raise RuntimeError("time-out while waiting for the simulator")
        return tick(self, *args)

    monkeypatch.setattr(fake_carla.FakeWorld, "tick", dying_tick)
    with pytest.raises(RuntimeError):
        run_scenario.run(cfg, scenario="slow_jam", seed=3, seconds=8.0, display=False, video=True, metrics=True)
    runs = cfg.output_dir / "recordings" / "carla"
    assert [p.name for p in runs.iterdir()] == ["partial"]                 # evaluate and benchmark.sh read only `runs`
    assert sorted(p.suffix for p in (runs / "partial").iterdir()) == [".csv", ".mp4", ".npz"]


def test_session_restores_the_shared_server_when_interrupted(cfg):
    from svs.sim.session import CarlaSession
    with pytest.raises(KeyboardInterrupt):
        with CarlaSession(cfg.carla) as session:
            world = session.world
            bp = world.get_blueprint_library().find("vehicle.tesla.model3")
            session.track(world.spawn_actor(bp, world.get_map().get_spawn_points()[0]))
            assert world.settings.synchronous_mode
            raise KeyboardInterrupt
    assert world.actors == []
    assert world.settings.synchronous_mode is False
    assert world.settings.fixed_delta_seconds is None


def test_evaluate_on_fake_recording(cfg):
    from svs.apps import evaluate, run_scenario
    path = run_scenario.run(cfg, scenario="fast_jam", seed=1, seconds=20.0, display=False)
    summary = evaluate.run(cfg, [path], cfg.output_dir / "report", plots=True)
    fused = next(r for r in summary if r["mode"] == "fused")
    assert fused["availability"] > 0.8 and fused["gap_rmse_m"] < 1.5
    assert (cfg.output_dir / "report" / "summary.md").exists()
    assert "jerk_rms_mps3" in (cfg.output_dir / "report" / "driving.csv").read_text()
    assert "1.5-3" in (cfg.output_dir / "report" / "by_range.csv").read_text()


def test_evaluate_keeps_the_recordings_in_the_given_order(tmp_path):
    from svs.apps import evaluate
    paths = [following_recording(seconds).save(tmp_path / f"{seconds}.npz") for seconds in (30.0, 2.0)]     # the slowest first
    evaluate.run(load_config(), paths, tmp_path / "report", modes=["fused"], plots=False)
    header, *rows = (tmp_path / "report" / "metrics.csv").read_text().splitlines()
    column = header.split(",").index("duration_s")
    assert [float(row.split(",")[column]) for row in rows] == [30.0, 2.0]


def test_run_app_with_metrics_records_the_pedals_and_scores_the_drive(cfg):
    from svs.apps import run_scenario
    path = run_scenario.run(cfg, scenario="fast_jam", seed=2, seconds=20.0, display=False, metrics=True)
    rec = Recording.load(path)
    assert rec.meta.radar["points_per_second"] == 6000
    assert max(f.throttle for f in rec) > 0.0 and max(f.brake for f in rec) > 0.0
    header, row = path.with_name(path.stem + "_driving.csv").read_text().splitlines()
    values = dict(zip(header.split(","), row.split(",")))
    assert values["scenario"] == "fast_jam" and float(values["distance_m"]) > 5.0


def test_calibrate_camera_sigma_scale_is_stable_when_reapplied(tmp_path):
    """Applying calibration.json and calibrating again must suggest the same scale, not compound it."""
    from svs.apps import calibrate
    from svs.config import with_overrides
    cfg = load_config()
    path = following_recording(30.0).save(tmp_path / "following.npz")
    first, _ = calibrate.run(cfg, [path], tmp_path / "cal1")
    scale = {"fusion.camera_sigma_scale": first["fusion.camera_sigma_scale"]}
    second, _ = calibrate.run(with_overrides(cfg, scale), [path], tmp_path / "cal2")
    assert second["fusion.camera_sigma_scale"] == pytest.approx(first["fusion.camera_sigma_scale"], abs=0.01)


@pytest.mark.filterwarnings("error::RuntimeWarning")          # a wrong height leaves a sensor with no updates
def test_calibrate_recovers_a_wrong_camera_height(tmp_path):
    from svs.apps import calibrate
    recording = following_recording(30.0)
    recording.meta.camera_mount_height_m = 1.7              # the boxes are drawn from 1.4 m
    suggest, checks = calibrate.run(load_config(), [recording.save(tmp_path / "high.npz")], tmp_path / "cal")
    assert suggest["camera_perception.mount_height_m"] == pytest.approx(1.4, abs=0.05)
    assert any("camera height" in c for c in checks)


def test_offline_cli_end_to_end(tmp_path):
    """calibrate -> tune -> evaluate --config-file, through the real entrypoint."""
    from svs.__main__ import main
    path = str(following_recording().save(tmp_path / "following.npz"))
    assert main(["calibrate", path, "--out", str(tmp_path / "cal")]) == 0
    assert main(["--set", "warning.on_frames=2", "tune", path, "--quick", "--out", str(tmp_path / "tune")]) == 0
    assert main(["--config-file", str(tmp_path / "cal" / "calibration.json"), "evaluate", path,
                 "--no-plots", "--out", str(tmp_path / "report")]) == 0
    assert "fused" in (tmp_path / "report" / "summary.md").read_text()
    with pytest.raises(SystemExit):
        main(["evaluate", str(tmp_path / "nothing_here*.npz")])


def test_spawn_falls_back_to_a_shorter_straight(cfg, monkeypatch):
    """Town06 has no 250 m straight lane: spawning must use a shorter one instead of failing."""
    import random
    from svs.sim.spawn import spawn_ego_and_lead
    monkeypatch.setattr(fake_carla, "ROAD_LENGTH", 200.0)
    world = fake_carla.FakeClient().get_world()
    ego, lead, start = spawn_ego_and_lead(world, random.Random(1), gap_m=25.0, straight_len_m=250.0)
    assert start.x == pytest.approx(20.0) and lead.x > ego.x

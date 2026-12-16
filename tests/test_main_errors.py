import sys
import types

import pytest

import svs.__main__ as cli
from svs.apps import evaluate


def boom(*args, **kwargs):
    raise RuntimeError("boom")


def test_offline_command_lets_runtime_error_through(monkeypatch):
    monkeypatch.setattr(cli, "_recordings", lambda paths: [])
    monkeypatch.setattr(evaluate, "run", boom)
    with pytest.raises(RuntimeError, match="boom"):
        cli.main(["evaluate", "clip.npz"])


def test_bad_config_value_exits_with_a_short_message():
    with pytest.raises(SystemExit, match=r"error: .*instance.*yolo"):
        cli.main(["--set", "camera_perception.detector=instanc", "evaluate", "clip.npz"])


def test_run_command_reports_runtime_error_and_returns_one(monkeypatch):
    fake_run_scenario = types.SimpleNamespace(run=boom)
    monkeypatch.setitem(sys.modules, "svs.apps.run_scenario", fake_run_scenario)
    monkeypatch.setattr("svs.apps.run_scenario", fake_run_scenario, raising=False)
    assert cli.main(["run"]) == 1

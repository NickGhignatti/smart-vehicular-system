"""The offline commands only read recordings, so they must import without CARLA."""

import subprocess
import sys
from pathlib import Path

OFFLINE_MODULES = ("svs.__main__", "svs.pipeline", "svs.apps.evaluate", "svs.apps.tune", "svs.apps.calibrate")


def test_offline_modules_import_without_carla():
    # fresh interpreter: other tests have already imported carla in this one
    imports = "".join(f"import {module}\n" for module in OFFLINE_MODULES)
    code = f"import sys\nsys.modules['carla'] = None\n{imports}"
    result = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).parents[1],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr

"""Import rules between folders: CARLA stays in sim, the pure layers never reach back up."""

import ast
from pathlib import Path

SVS_ROOT = Path(__file__).parents[1] / "svs"
CARLA_ALLOWED = (SVS_ROOT / "sim", SVS_ROOT / "apps" / "run_scenario.py")
PURE_LAYERS = ("perception", "fusion", "decision", "control", "data")
FORBIDDEN_FOR_PURE_LAYERS = ("svs.sim", "svs.apps")


def imported_module_names(path: Path) -> set[str]:
    """Every module a file imports, also inside functions. `from a import b` counts as `a.b`."""
    names = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"{path}: use absolute imports so the rules can be checked"
            names.update(f"{node.module}.{alias.name}" for alias in node.names)
    return names


def is_under(module: str, package: str) -> bool:
    return module == package or module.startswith(package + ".")


def test_only_sim_and_run_scenario_import_carla():
    for path in SVS_ROOT.rglob("*.py"):
        if any(path == allowed or allowed in path.parents for allowed in CARLA_ALLOWED):
            continue
        assert not any(is_under(name, "carla") for name in imported_module_names(path)), path


def test_pure_layers_do_not_import_sim_or_apps():
    for layer in PURE_LAYERS:
        for path in (SVS_ROOT / layer).rglob("*.py"):
            forbidden = [name for name in imported_module_names(path)
                         if any(is_under(name, package) for package in FORBIDDEN_FOR_PURE_LAYERS)]
            assert not forbidden, f"{path}: {forbidden}"

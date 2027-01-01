"""Command-line entrypoint: `python -m svs <command>`.

Simulator commands (need a CARLA server):
  run         a scenario with the full pipeline live: HUD, warning, ACC drives the ego; saves a recording

Offline commands (no simulator):
  evaluate    replay recordings in every mode: metrics table + report figures
  calibrate   sensor bias / noise from recordings -> suggested config values
  tune        grid search of fusion / warning parameters on recordings
  human-baseline  score real human drivers (NGSIM) with the same metrics, against our recordings

Any config value can be changed without editing code:
  --set fusion.sigma_accel_mps2=2.0 --set warning.ttc_on_s=2.2
  --config-file calibration.json --config-file best.json   (later files win, --set wins over files)
"""

import argparse
import dataclasses
import glob
import logging
import sys
from pathlib import Path

from svs.config import DETECTORS, load_config, load_overrides_file, with_overrides
from svs.fusion.tracker import MODES
from svs.scenarios import SCENARIOS


def _recordings(patterns):
    """Expand files, directories (all .npz inside) and globs (PowerShell does not expand them)."""
    paths = []
    for pattern in patterns:
        p = Path(pattern)
        if p.is_dir():
            paths.extend(sorted(p.glob("*.npz")))
        elif any(ch in pattern for ch in "*?["):
            paths.extend(Path(x) for x in sorted(glob.glob(pattern)))
        else:
            paths.append(p)
    missing = [str(p) for p in paths if not p.exists()]
    if missing or not paths:
        raise SystemExit(f"No recordings found for {patterns}" + (f" (missing: {missing})" if missing else ""))
    return paths


def build_parser():
    parser = argparse.ArgumentParser(prog="python -m svs", description="Lead-vehicle sensor fusion in CARLA")
    parser.add_argument("--host", help="CARLA server host (overrides CARLA_HOST)")
    parser.add_argument("--port", type=int, help="CARLA server port (overrides CARLA_PORT)")
    parser.add_argument("--town", help="map to load, e.g. Town04 (overrides CARLA_TOWN)")
    parser.add_argument("--set", action="append", default=[], metavar="SECTION.FIELD=VALUE",
                        help="override a config value, e.g. --set fusion.sigma_accel_mps2=2.0 (repeatable)")
    parser.add_argument("--config-file", type=Path, action="append", default=[],
                        help="JSON of config overrides (from calibrate / tune); repeatable, later files win")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="scenario with the live pipeline; saves a recording for evaluate")
    run.add_argument("--scenario", choices=SCENARIOS, default="slow_jam")
    run.add_argument("--seed", type=int, default=None, help="scenario seed (default: SEED from .env)")
    run.add_argument("--seconds", type=float, default=90.0, help="simulated duration")
    run.add_argument("--mode", choices=MODES, default="fused", help="estimator shown on the HUD / used by the controller")
    run.add_argument("--detector", choices=DETECTORS, help="override CameraPerceptionConfig.detector")
    run.add_argument("--weather", default="ClearNoon", help="carla.WeatherParameters preset, e.g. HardRainNoon")
    run.add_argument("--no-display", action="store_true", help="no OpenCV window (headless)")
    run.add_argument("--video", action="store_true", help="also save the HUD video (demo deliverable)")
    run.add_argument("--metrics", action="store_true", help="print and save comfort / safety / energy metrics")
    run.add_argument("--wheel", action="store_true",
                     help="a person can take over with a steering wheel (needs requirements-wheel.txt)")

    evaluate = sub.add_parser("evaluate", help="metrics + figures for recordings, all modes")
    evaluate.add_argument("recordings", nargs="+", help=".npz files, directories or globs")
    evaluate.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    evaluate.add_argument("--out", type=Path, help="default: OUTPUT_DIR/report")
    evaluate.add_argument("--no-plots", action="store_true")
    calibrate = sub.add_parser("calibrate", help="sensor bias/noise from recordings -> suggested config")
    calibrate.add_argument("recordings", nargs="+", help="best: `run --scenario fast_jam` recordings")
    calibrate.add_argument("--out", type=Path, help="default: OUTPUT_DIR/calibration")

    tune = sub.add_parser("tune", help="grid search of fusion / warning parameters")
    tune.add_argument("recordings", nargs="+", help="the TUNING set (keep separate test recordings!)")
    tune.add_argument("--out", type=Path, help="default: OUTPUT_DIR/tuning")
    tune.add_argument("--quick", action="store_true", help="smaller grid")

    human = sub.add_parser("human-baseline", help="score real human drivers (NGSIM) against our recordings")
    human.add_argument("recordings", help="our recordings: a .npz file, a directory or a glob")
    human.add_argument("ngsim_csv", nargs="+", help="NGSIM trajectory csv files")
    human.add_argument("--out", type=Path, help="default: OUTPUT_DIR/human")
    return parser


def build_config(args):
    cfg = load_config()
    overrides = {k: v for k, v in (("host", args.host), ("port", args.port), ("town", args.town)) if v is not None}
    if overrides:
        cfg = dataclasses.replace(cfg, carla=dataclasses.replace(cfg.carla, **overrides))
    for path in args.config_file:
        cfg = with_overrides(cfg, load_overrides_file(path))
    pairs = {}
    for item in args.set:
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"--set expects SECTION.FIELD=VALUE, got {item!r}")
        pairs[key.strip()] = value.strip()
    return with_overrides(cfg, pairs) if pairs else cfg


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        cfg = build_config(args)
    except ValueError as err:
        raise SystemExit(f"error: {err}")

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else cfg.log_level,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    log = logging.getLogger("svs")
    out = cfg.output_dir

    if args.command == "run":
        log.info("Target server %s:%d", cfg.carla.host, cfg.carla.port)
    try:
        if args.command == "run":
            from svs.apps import run_scenario
            run_scenario.run(cfg, scenario=args.scenario, seed=cfg.seed if args.seed is None else args.seed,
                             seconds=args.seconds, mode=args.mode,
                             detector_name=args.detector, weather=args.weather,
                             display=not args.no_display, video=args.video,
                             metrics=args.metrics, wheel=args.wheel)
        elif args.command == "evaluate":
            from svs.apps import evaluate
            evaluate.run(cfg, _recordings(args.recordings), args.out or out / "report", args.modes,
                         plots=not args.no_plots)
        elif args.command == "calibrate":
            from svs.apps import calibrate
            calibrate.run(cfg, _recordings(args.recordings), args.out or out / "calibration")
        elif args.command == "tune":
            from svs.apps import tune
            tune.run(cfg, _recordings(args.recordings), args.out or out / "tuning", quick=args.quick)
        elif args.command == "human-baseline":
            from svs.apps import human_baseline
            human_baseline.run(cfg, args.ngsim_csv, _recordings([args.recordings]), args.out or out / "human")
    except RuntimeError as err:
        if args.command != "run":
            raise
        # carla raises RuntimeError for timeouts / unreachable server.
        log.error("%s", err, exc_info=args.verbose)
        log.error("Is the simulator running and reachable at %s:%d? Check .env.", cfg.carla.host, cfg.carla.port)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

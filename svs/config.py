"""Project configuration.

Two sources, on purpose:
- `.env` holds machine-specific values (server address, ports, output folder), so each
  teammate can point at the remote simulator without touching the code.
- The dataclass defaults below hold experiment parameters (sensor mounts, rates), which
  must be identical for everyone and are versioned with the code.
"""

import dataclasses
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")


def _env(name, default, cast=str):
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return cast(value.strip())


@dataclass(frozen=True)
class CarlaConfig:
    host: str = _env("CARLA_HOST", "localhost")
    port: int = _env("CARLA_PORT", 2000, int)
    timeout: float = _env("CARLA_TIMEOUT", 20.0, float)
    town: str = _env("CARLA_TOWN", "")
    fixed_delta_seconds: float = _env("FIXED_DELTA_SECONDS", 0.05, float)


@dataclass(frozen=True)
class CameraConfig:
    # 640x360 keeps a BGRA frame under 1 MB, important when streaming from a remote server.
    width: int = 640
    height: int = 360
    # 60 deg instead of 90: cars stay detectable to ~50 m (vs ~30 m) and the monocular
    # distance error per pixel is roughly halved. See README "Camera field of view".
    fov: float = 60.0
    # Same as the world step, so in synchronous mode every tick has an image.
    sensor_tick: float = 0.05
    # Windshield mount from Lab4; the slight downward pitch keeps the lead's wheels in
    # view down to a ~1.7 m gap.
    x: float = 1.8
    z: float = 1.4
    pitch: float = -6.0


DETECTORS = ("instance", "yolo")


@dataclass(frozen=True)
class CameraPerceptionConfig:
    # "instance": CARLA instance-segmentation camera (+ synthetic noise); "yolo": optional real detector.
    detector: str = "instance"
    # Lead selection: our lane is ~3.5 m wide; a box already tracked gets a wider gate (hysteresis).
    lane_half_width_m: float = 1.8
    lane_margin_m: float = 0.5
    max_misses: int = 5
    lead_min_iou: float = 0.3          # overlap with last frame's lead that still counts as the same car
    car_length_m: float = 4.5          # the far corner of a car's flank is this far behind its rear face
    intrusion_m: float = 0.5           # a flank must be this far into our lane to count as in it
    # Distance estimation.
    car_width_m: float = 1.85
    sigma_car_width_m: float = 0.15
    sigma_model_m: float = 0.25        # camera error that does not average out over frames (measured on replays); keeps the filter on the radar
    sigma_px: float = 1.5              # TUNE: box-edge pixel noise of the detector in use
    # The lowest visible point of the lead is its rear tires, ahead of its rear bumper.
    bottom_to_rear_m: float = 0.96     # measured by calibrate on the CARLA cars
    # The widest part of a car is ~0.65 m ahead of its rear bumper, so the apparent width reads that much too far.
    width_to_rear_m: float = 0.65
    # Camera height above the road. 0 = use the height measured at the start of each run (stored in
    # the recording). TUNE: `calibrate` suggests it when the ground-plane error grows with distance
    # (wrong height), e.g. for recordings made before the settle fix (measured 1.7 m vs 1.4 m).
    mount_height_m: float = 0.0
    min_box_px: int = 12
    border_px: int = 2
    # Instance-segmentation detector: perfect boxes, so add noise to behave like a real detector.
    instance_min_pixels: int = 40
    instance_noise_px: float = 1.5
    instance_miss_rate: float = 0.05
    # YOLO detector (optional dependency, see requirements-yolo.txt).
    yolo_model: str = "yolov8n.pt"
    yolo_confidence: float = 0.4
    # "Let it in" (svs.perception.cut_in, issue #13): a car beside us whose inner box edge moves
    # towards the image centre this fast, for cut_in_frames frames in a row, while we are slow.
    cut_in_speed_pxps: float = 120.0
    cut_in_frames: int = 5
    cut_in_range_m: float = 12.0       # box bottom on the image border or closer than this
    cut_in_max_speed_mps: float = 15 / 3.6
    cut_in_hold_s: float = 3.0         # wait this long once triggered (the fused estimate needs ~1 s to switch)
    cut_in_smoothing: float = 0.3
    cut_in_min_iou: float = 0.3

    def __post_init__(self):
        if self.detector not in DETECTORS:
            raise ValueError(f"camera_perception.detector must be one of {DETECTORS}; got {self.detector!r}")


@dataclass(frozen=True)
class RadarConfig:
    horizontal_fov: float = 30.0
    vertical_fov: float = 10.0
    points_per_second: int = 6000
    range: float = 80.0
    sensor_tick: float = 0.05
    # Front bumper mount (as in Lab5).
    x: float = 2.0
    z: float = 1.0


@dataclass(frozen=True)
class RadarPerceptionConfig:
    # 1-sigma noise of RadarMeasurement, used as Kalman measurement noise.
    sigma_range_m: float = 0.10
    sigma_range_per_m: float = 0.0     # extra range sigma per meter of range
    sigma_rate_mps: float = 0.10
    # Systematic range offset (measured - true), removed from every reading.
    # TUNE: `python -m svs calibrate` reports it.
    range_bias_m: float = -0.07        # the nearest-return percentile reads short
    # Degradation applied on top of the CARLA detections (CARLA's radar has no noise model).
    # Real automotive radars: ~0.1 m / ~0.1 m/s per target, occasional ghost targets.
    # The target error is one draw per frame, shared by all the points of the target (it does not
    # average away with more points); the point error is the small jitter around it.
    # TUNE: keep these fixed across modes; they define the "realistic radar" of the study.
    target_depth_noise_m: float = 0.10
    target_velocity_noise_mps: float = 0.10
    point_depth_noise_m: float = 0.10
    point_velocity_noise_mps: float = 0.10
    frame_dropout: float = 0.03        # probability that a whole radar frame is lost
    # Ghost targets: stationary false returns in the corridor (manhole covers, bridges, debris).
    # Each lives ghost_duration_s and moves towards the ego at the ego speed, like a real
    # stationary object, so a radar-only system sees a target closing in fast.
    ghosts_per_minute: float = 3.0
    ghost_duration_s: float = 0.8
    min_points: int = 2                # fewer corridor points than this = no measurement
    # "Looks like a vehicle": enough points and returns above the radar mount (a car is ~1.5 m
    # tall, the radar at ~1 m; guardrails, manholes and the degrader's ghosts stay below it).
    # Only a vehicle-like radar target may confirm a fused track without the camera (FusionConfig.urgent_*).
    # Close in, the radar's vertical field of view cannot reach that high: the threshold drops
    # to half of what it can see (0.5 * range * tan(vertical_fov / 2)), always above the mount.
    # TUNE: on the real lead the target top is above 0.1 m beyond ~3 m.
    vehicle_min_points: int = 4
    vehicle_min_top_m: float = 0.1


@dataclass(frozen=True)
class PathConfig:
    # Predicted ego path for the sensors' lane corridors: the circle of curvature yaw rate / speed.
    # Off (use_yaw_rate=False) the corridors are straight, as before issue #3.
    use_yaw_rate: bool = True
    min_speed_mps: float = 2.0         # below this yaw rate / speed is meaningless: straight corridor
    max_curvature: float = 0.1         # 1/m (10 m radius), clamps glitches


@dataclass(frozen=True)
class FusionConfig:
    # Constant-velocity model: white-noise acceleration of the gap (stop-and-go: lead brakes/accelerates).
    # TUNE: too small = laggy estimate on braking; too large = noisy closing speed.
    sigma_accel_mps2: float = 1.5
    # The ego acceleration (from the speed sensor) is a known input of the prediction.
    use_ego_accel: bool = True
    # Gating: chi-square 99% quantiles for 1 and 2 degrees of freedom.
    gate_chi2_1d: float = 6.63
    gate_chi2_2d: float = 9.21
    # Camera measurement sigma multiplier (the pixel-error model may be optimistic in CARLA).
    # TUNE: set so the camera NIS mean is ~1 (calibrate reports it).
    camera_sigma_scale: float = 1.0
    radar_sigma_scale: float = 1.0
    # Track management ("object persistence").
    confirm_hits: int = 3              # M of N updates to confirm a track
    confirm_window: int = 5
    max_coast_s: float = 1.5           # predict-only time before the track is dropped
    max_gap_sigma_m: float = 4.0       # drop the track if the gap uncertainty grows beyond this
    reinit_after: int = 6              # consecutive gated-out frames before re-initializing (lead changed)
    init_rate_sigma_mps: float = 3.0   # closing-speed uncertainty of a track started from the camera only
    # Fused initialization: camera and radar must agree laterally to start a track from both.
    max_lateral_disagreement_m: float = 1.5
    # Fused mode: a track is confirmed only after the camera has seen it at least once, so a
    # radar-only false target (ghost) can never raise a warning. Once confirmed, the track
    # keeps running on radar alone through camera occlusions.
    fused_confirm_requires_camera: bool = True
    # ... except in an emergency: a radar-only track that is vehicle-like, close and closing in fast
    # (TTC below urgent_ttc_s) is confirmed without waiting for the camera, which may be blind
    # (lead around a bend, glare, occlusion). Flagged as radar_only in the estimate. Issue #3.
    urgent_confirm: bool = True
    urgent_ttc_s: float = 2.0
    urgent_max_gap_m: float = 25.0
    # A closer object that keeps being gated out (stopped car revealed after a bend, cut-in)
    # replaces the track after this many consistent frames, instead of reinit_after.
    reinit_closer_after: int = 3
    reinit_closer_margin_m: float = 3.0   # "closer" = at least this much nearer than the track


@dataclass(frozen=True)
class WarningConfig:
    # Forward-collision warning on TTC with hysteresis + persistence (stable, no flicker).
    # TUNE: on the tuning recordings; report results on the test recordings.
    ttc_on_s: float = 2.5
    ttc_off_s: float = 3.2
    on_frames: int = 3                 # consecutive frames below ttc_on to raise the warning
    min_on_s: float = 1.0              # once raised, keep it at least this long
    min_closing_mps: float = 0.5       # ignore TTC when barely closing in
    # Evaluation labels (fixed, NOT tuned: they define what "critical" means). A situation is
    # critical when ground-truth TTC < label_ttc_s; a warning is justified if ground-truth TTC
    # drops below label_ttc_s + label_margin_s within +-label_tolerance_s of the warning.
    label_ttc_s: float = 2.5
    label_margin_s: float = 0.5
    label_tolerance_s: float = 0.5


@dataclass(frozen=True)
class ControlConfig:
    # Stop-and-go traffic controller (see svs.control.acc): wait, creep, coast to the stop, brake ~never.
    standstill_gap_m: float = 2.0      # where it stops behind the lead
    start_gap_m: float = 2.5           # stopped: move off only once the gap exceeds standstill_gap + this
    cruise_speed_mps: float = 7 / 3.6  # creeping speed in the queue (and without a lead)
    max_speed_mps: float = 50 / 3.6    # the speed cap grows with the room up to this (see acc.speed_cap)
    k_speed: float = 0.5               # 1/s, speed tracking towards cruise_speed
    max_accel_mps2: float = 0.5        # slow, smooth move-off
    coast_time_s: float = 2.4          # pedals released, speed decays as exp(-t / this): rolls v * this metres
                                       # (CARLA coast-down 10-50 km/h, 2026-12-06: decel = v / 2.35 s)
    coast_decel_mps2: float = 1.5      # releasing at speed: ease off the throttle, never slow down harder than this
    release_margin_s: float = 0.3      # speed cap: release this much before rolling would no longer stop in time
    # Neighbouring lanes (front radar): do not drive past a car there much faster than it goes,
    # it may pull into our lane. Remembered (dead reckoning) once it leaves the radar beam.
    neighbour_margin_mps: float = 15 / 3.6   # CARLA highway_*: 5-20 km/h all avoid the cut-in contact,
                                             # 15 keeps decel <= 1.5 m/s2 (20 does not); StVO 7(2a): <= 20
    neighbour_ahead_m: float = 10.0      # be down to its speed + margin when it is this far ahead
    neighbour_behind_m: float = 6.0    # until it is this far behind us (we have passed it)
    neighbour_memory_s: float = 10.0
                                       # (measured in CARLA, slow_jam: 2.4-2.5 s from 1.4 m/s down to 0.3 m/s)
    brake_from_mps2: float = 0.5       # brake only when the deceleration needed exceeds this
    comfort_decel_mps2: float = 3.0    # "gentle slow-down"
    emergency_decel_mps2: float = 6.0  # only when TTC < emergency_ttc_s
    emergency_ttc_s: float = 1.2
    max_jerk_mps3: float = 2.5
    # Acceleration -> pedals mapping for CARLA vehicles.
    # TUNE: compare commanded vs actual acceleration in a run.
    throttle_per_mps2: float = 0.12    # from the run's pedal-mapping check on slow_jam (was 0.25: 2x too strong)
    throttle_bias: float = 0.15        # throttle needed to hold speed (rolling resistance)...
    throttle_per_mps: float = 0.025    # ...plus this per m/s (CARLA: 0.16 at 5 km/h, 0.49 at 50 km/h)
    brake_per_mps2: float = 0.12


@dataclass(frozen=True)
class AppConfig:
    carla: CarlaConfig = field(default_factory=CarlaConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    camera_perception: CameraPerceptionConfig = field(default_factory=CameraPerceptionConfig)
    radar: RadarConfig = field(default_factory=RadarConfig)
    radar_perception: RadarPerceptionConfig = field(default_factory=RadarPerceptionConfig)
    path: PathConfig = field(default_factory=PathConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    warning: WarningConfig = field(default_factory=WarningConfig)
    control: ControlConfig = field(default_factory=ControlConfig)
    seed: int = _env("SEED", 42, int)
    output_dir: Path = PROJECT_ROOT / _env("OUTPUT_DIR", "outputs")
    log_level: str = _env("LOG_LEVEL", "INFO")
    # Max wait for a sensor message after a tick before treating it as missing.
    sensor_timeout: float = 2.0


def load_config():
    return AppConfig()


_BOOLEAN_WORDS = {"1": True, "true": True, "yes": True, "on": True, "0": False, "false": False, "no": False, "off": False}
_ACCEPTED_TYPES = {bool: (bool,), int: (int,), float: (int, float), str: (str,)}


def _cast(key, value, current):
    """Value converted to the type of the field it replaces; ValueError names the key and the type."""
    kind = type(current)
    try:
        if isinstance(value, str) and kind is not str:
            return _BOOLEAN_WORDS[value.strip().lower()] if kind is bool else kind(value)
        # bool is an int in Python: True must not pass for a number
        if isinstance(value, _ACCEPTED_TYPES[kind]) and (kind is bool or not isinstance(value, bool)):
            return kind(value)
    except (KeyError, ValueError):
        pass
    raise ValueError(f"{key}: expected {kind.__name__}, got {value!r}")


def with_overrides(cfg, overrides):
    """Return cfg with "section.field" -> value overrides applied.

    Strings are parsed and other values type-checked against the field; a wrong key or value raises
    ValueError naming the key. Example: {"fusion.sigma_accel_mps2": "2.0", "warning.ttc_on_s": 2.2}
    Used by `--set` / `--config-file` on the command line and by the tuning tools.
    """
    sections = {}
    for key, value in overrides.items():
        section, _, name = key.partition(".")
        if not name or not hasattr(cfg, section) or not hasattr(getattr(cfg, section), name):
            raise ValueError(f"Unknown config key {key!r} (expected section.field, e.g. fusion.sigma_accel_mps2)")
        value = _cast(key, value, getattr(getattr(cfg, section), name))
        sections.setdefault(section, {})[name] = value
    for section, values in sections.items():
        cfg = dataclasses.replace(cfg, **{section: dataclasses.replace(getattr(cfg, section), **values)})
    return cfg


def load_overrides_file(path):
    """JSON file {"section.field": value, ...} (written by `calibrate` / `tune`)."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return {k: v for k, v in data.items() if not k.startswith("_")}

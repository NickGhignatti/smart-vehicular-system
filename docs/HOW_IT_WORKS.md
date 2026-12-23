# How it works

Short map of the system. The details, numbers and figures are in the report
([`report/`](../report/), built by CI); commands are in the [README](../README.md).

## The story

In stop-and-go traffic the car ahead keeps stopping and moving.
We want to know how far it is (**gap**) and how fast we close in (**closing speed**),
so we can compute the **time-to-collision (TTC = gap / closing speed)**
and either warn the driver or slow down gently.

- The **camera** knows what a car is, but guesses the distance.
- The **radar** measures distance and speed well, but cannot tell a car from a manhole cover.
- A **Kalman filter** (a filter that mixes a prediction with new measurements, trusting each by its error) combines them over time.

## One frame

`Pipeline.step()` in `svs/pipeline.py` runs this chain once per frame (20 Hz).
The same code runs live in CARLA (`run`) and on recordings (`evaluate`).

```mermaid
flowchart LR
    CAM[camera boxes] --> LEAD[lead selection] --> CG[camera gap ± error]
    RAD[radar points] --> COR[corridor + nearest cluster] --> RG[radar gap, rate ± error]
    CG --> KF[Kalman filter + track]
    RG --> KF
    KF --> W[stable warning + HUD]
    KF --> ACC[gap controller]
```

![HUD widget](img/example_hud.png)

## Where to read more

| Topic | Code | Report |
|---|---|---|
| Simulator, sensors | `svs/sim/` | simulation environment and sensors |
| Lead selection, camera distance | `svs/perception/lead_selector.py`, `camera_geometry.py`, `camera_tracker.py` | implementation, camera perception |
| Radar corridor, noise model | `svs/perception/radar.py`, `radar_noise.py` | implementation, radar perception |
| Kalman filter, track life cycle | `svs/fusion/kalman.py`, `tracker.py` | implementation, sensor fusion |
| Warning | `svs/decision/warning.py` | implementation, warning |
| Gap controller | `svs/control/acc.py` | implementation, gap controller |
| Car cutting in | `svs/perception/cut_in.py` | implementation, cars coming from the side |
| Scenarios and traffic | `svs/scenarios.py`, `svs/sim/traffic.py`, `svs/sim/traffic_queue.py`, `svs/sim/cut_in_scenario.py` | implementation, scenarios |
| Recordings | `svs/data/recording.py` | design, live runs and replays; implementation, recording and testing |
| Metrics | `svs/evaluation.py`, `svs/driving_metrics.py` | results, experimental setup |
| Calibration, tuning | `svs/apps/calibrate.py`, `svs/apps/tune.py` | none |

## Choices worth knowing

- **Record once, replay every mode.** The noise is added at replay from a seed,
  so camera-only, radar-only and fused see the same measurements.
  A replay keeps the recorded ego motion, so it compares estimates, not driving.
- **Ground truth only scores.** The system never reads it.
- **Fused tracks need the camera once.** A radar-only ghost cannot raise a warning.
  Exception: a close, fast, vehicle-like radar target (see `FusionConfig.urgent_*`).
- **Sensor noise is ours.** CARLA's radar has none and its segmentation camera is perfect,
  so `radar_noise.py` and `perturb_detections` add it, the same for every mode.
- **Every measurement carries its error.** The filter weights by it.

## Tuning

- `calibrate` measures sensor bias and noise from recordings and writes `calibration.json`.
- `tune` searches filter and warning parameters and writes `best.json`.
- Tune and report on different recordings.

## Limits

- Cut-in: the cutting car stops beside the ego, out of sight of the front sensors, and often hits it from the side.
- One target only: a closer car replaces the lead, there is no second track.
- Curves: the corridors follow the current yaw rate, so a lead around a bend the ego has not entered is invisible until it is in view.
- No scenario stages occlusion.
- Ego speed comes from the simulator, exact.

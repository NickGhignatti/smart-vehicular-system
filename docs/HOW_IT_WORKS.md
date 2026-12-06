# How it works — the project explained

This document explains *what* the system does, *how* each part works and *why* it was built
that way, for the presentation and the report. For commands see the README; for the simulator
session see [SIMULATOR_SESSION.md](SIMULATOR_SESSION.md); for status and tuning see
[PLAN.md](PLAN.md).

> Figures in this document come from **synthetic** data (a development stand-in for CARLA).
> They show what the real plots will look like and what to point at; the numbers for the
> report must come from CARLA recordings.

---

## 1. The problem in one paragraph

In stop-and-go traffic the car in front keeps braking and accelerating. We want to know, at every
moment, **how far it is (gap)** and **how fast we are closing in (closing speed)**, so that we can
compute the **time-to-collision (TTC = gap / closing speed)** and either **warn the driver** or
**slow down gently**. Each sensor alone is flawed: the **camera** recognizes cars but measures
distance poorly (it has no depth), the **radar** measures distance and speed precisely but cannot
tell a car from a manhole cover. A **Kalman filter** combines them, and over time, into one
smooth and reliable estimate. We then prove it with numbers: the fused estimate is **less noisy**
and produces **fewer false warnings** than camera-only and radar-only.

## 2. The big picture

```
            CARLA simulator (synchronous mode, 20 Hz)
   ┌────────────────────┬───────────────────────┬────────────────────┐
   front RGB camera     instance-segm. camera    radar                ego speed
   (what the HUD shows) (which pixels = which car)
            │                    │                    │                    │
            │          boxes of every vehicle   radar points               │
            │                    │              (depth, angles, Doppler)   │
            │          + detector noise         + noise, dropouts, ghosts  │
            │                    │                    │                    │
            │          lead selection           front corridor +           │
            │          (nearest in our lane)    nearest cluster            │
            │                    │                    │                    │
            │          monocular gap ± σ        range, range-rate ± σ      │
            │                    └─────────┬──────────┘                    │
            │                     Kalman filter + track management         │
            │                     (camera-only | radar-only | fused)       │
            │                              │ gap, closing speed ± σ        │
            │                  ┌───────────┴────────────┐                  │
            │           TTC → stable warning      gap controller (ACC) ◄───┘
            └──────────► HUD widget (video)       gentle slow-down
```

Code: one function, `Pipeline.step()` in `svs/pipeline.py`, runs this chain for one frame.
The same code runs **live in CARLA** (`python -m svs run`) and **offline on recordings**
(`python -m svs evaluate`).

## 3. How it builds on the labs

| Lab | What we reused | Where |
|---|---|---|
| Lab1–2 | client/server, `world.tick()` synchronous mode, weather presets | `svs/sim/session.py`, `run --weather` |
| Lab3 | spawning, `VehicleControl`, waypoints, cruise control, steering toward a waypoint | `svs/sim/spawn.py`, `svs/sim/traffic.py`, `svs/control/speed.py` |
| Lab4 | RGB camera spawn/conversion, camera mount (x=1.8, z=1.4, pitch −6°), "front corridor + robust statistic" | `svs/sim/sensors.py`, `svs/perception/lead_selector.py` |
| Lab5 | radar sensor, TTC, soft/hard braking, straight-lane search | `svs/perception/radar.py` (Nick), `svs/decision/warning.py`, `svs/control/acc.py` |

What is new compared to the labs: the camera as a *measurement* (not just an image), a real
Kalman filter instead of exponential smoothing (`0.78·old + 0.22·new`), a moving lead in
stop-and-go, occlusion, and a quantitative comparison.

Two lab issues we fixed on purpose (good presentation points):
- **Lab5 used `abs(velocity)`** on the radar Doppler: a lead *pulling away* then looks like a lead
  *approaching* → false warnings exactly in stop-and-go. Our radar keeps the sign.
- **Lab4/5 kept the "latest" sensor message** from a callback. Over a remote connection messages
  arrive late, so camera, radar and ground truth would be from different moments. `SensorSync`
  pairs every message with the exact simulation frame that produced it.

## 4. Simulation setup

- **Synchronous mode, 20 Hz** (`fixed_delta_seconds = 0.05`): the world only advances when we call
  `world.tick()`. Runs are reproducible and every sensor reading belongs to a known instant.
  If processing is slow, the simulation simply waits.
- **Safe on a shared server**: `CarlaSession` destroys all our actors and restores the server
  settings on exit, even after a crash or Ctrl+C (otherwise the server stays frozen in sync mode).
- **Ground truth** (`svs/sim/ground_truth.py`): from the simulator state we know the true gap
  (bumper to bumper), lateral offset, closing speed and TTC. It is used **only to score** the
  system, never by the system itself.

## 5. Camera: from pixels to a gap measurement

### 5.1 Detection — `svs/perception/detector.py`
We use CARLA's **instance-segmentation camera**, mounted exactly like the RGB camera so pixels
line up. It labels every pixel with the object it belongs to, so a box around "all pixels of car
#57" is exact, and **occlusion is handled for free** (hidden pixels belong to whatever hides them).
Because that is *too* perfect, we add realistic detector errors: ±1.5 px noise on each box edge and
5 % missed detections. Edges cut by the image border stay on the border (a truncated car stays
truncated). A real detector (YOLO) can be plugged in with `--detector yolo`.

### 5.2 Lead selection — `lead_selector.py`

(In curves the lane corridor bends along the ego's predicted path, see section 6.)
The lead is the **nearest box inside our lane**: we estimate each box's lateral position and keep
those within ±1.8 m (Lab4/5's "front corridor", applied to boxes). The box that was the lead in
the previous frame gets a slightly wider corridor (+0.5 m): **hysteresis**, so a lead near the lane
edge does not flicker in and out. A car cutting in closer simply becomes the new lead.

### 5.3 Distance from one camera — `camera_geometry.py`, `camera_tracker.py`
A single camera has no depth, so we use geometry, two ways:
- **Ground plane**: the bottom of the box is where the rear tires touch the road. Knowing the camera
  height (1.4 m) and tilt, the angle below the horizon gives the distance: `d = h / tan(angle)`.
- **Known width**: a car is ~1.85 m wide, so `d = f · 1.85 / box width in pixels` (f = focal length
  in pixels).

The two are averaged with weights `1/σ²` (the more precise one counts more). If the box bottom is
cut by the image (lead very close) only the width method is used; if a side is cut, only the
ground method.

**Uncertainty σ — the key idea**: one pixel of error costs more and more meters with distance,
roughly `σ ∝ d²`. Each camera measurement carries its own σ, and the Kalman filter uses it to
decide how much to trust the camera. We *test* that σ is honest: the reported σ matches the real
spread of the errors (`tests/test_camera_tracker.py`).

### 5.4 Why a 60° field of view (common question)
A narrower FOV makes far cars bigger in the image → they are detected farther and measured more
precisely. With 640×360 pixels and the Lab4 mount:

| FOV | max detection range | error per pixel at 20 m | closest gap with wheels in view |
|---|---|---|---|
| **60°** (used) | ~51 m | 0.52 m | 1.7 m |
| 90° | ~30 m | 0.90 m | 0.5 m |

Closer than 1.7 m the width method still works and the radar is very precise anyway.

## 6. Radar: range and range-rate — `svs/perception/radar.py` (Nick)

The radar returns a cloud of points, each with depth, two angles and a **Doppler velocity** (how
fast the point approaches along the ray). Processing:
1. convert to x (forward), y (right), z (up);
2. keep a **front corridor**: |y| < 1.5 m (our lane), above the road surface, beyond 1 m;
3. keep the **nearest cluster** (points within 3 m of the closest ones) = the lead's rear;
4. range = low percentile of x (the rear bumper), range-rate = median Doppler converted to the
   forward direction, **with its sign** (negative = closing in), lateral = median y.

The radar measures from its own mount; `svs/fusion/measurements.py` converts to the same
bumper-to-bumper gap as the camera.

### 6.0 Several objects in the corridor

`radar_clusters` returns every object in the corridor, nearest first. The nearest one is
measured, unless it does not look like a vehicle (ghost, guardrail: all returns below the radar
mount) and a farther vehicle matches the tracked lead: then the lead is measured. A nearer
*vehicle* always wins (cut-in, stopped car).

### 6.1 Curves: the corridor follows the predicted path (issue #3)

A straight ±1.5 m corridor loses the lead in a bend (it is meters to the side) and picks up the
guardrail straight ahead instead. Both sensors now bend their corridor along the circle the ego
is driving on: curvature `κ = yaw rate / speed`, path offset at distance x
`y = (1 − √(1 − (κx)²)) / κ ≈ κx²/2`. The yaw rate comes from the ego (CARLA transform, recorded
per frame). Limit: before the ego starts turning, the path is still straight, so a lead deep in
the bend stays invisible until the ego turns (or until it is inside the radar's ±15°): that
gap is what the emergency rule of section 9 covers.

## 6.2 The camera height (the +2.5 m camera bias in Town06)

Cars spawn 0.3 m above the road and drop. The camera height was measured one tick after spawning,
in the air: 1.7 m instead of 1.4 m. The ground-plane distance is proportional to the height, so the
camera read ~20% too far. Now the runner waits 1 s before measuring, and `calibrate` fits height
and overhang together (`tan(angle) = h / (d + overhang)`) and suggests
`camera_perception.mount_height_m`, which corrects old recordings offline.

## 7. Making the sensors realistic — `radar_noise.py`, detector noise

CARLA's radar has **no noise model** and the segmentation camera is perfect. Without changes,
radar-only would be a perfect sensor and the comparison would prove nothing. So, identically for
every mode, we add:
- radar: ±0.1 m / ±0.1 m/s noise per point, 3 % lost frames, and **ghost targets**: stationary
  false returns (manhole covers, bridges) ~3 per minute, each lasting 0.8 s and coming towards us
  at our own speed — exactly how a real stationary object looks to a radar;
- camera: the detector noise and misses above.

These parameters define "the realistic sensors of the study" and are fixed across modes
(`svs/config.py`, `RadarPerceptionConfig`, `CameraPerceptionConfig`). Say this explicitly in the
report: it is a modelling choice, and the reason fusion has something to fix.

## 8. The Kalman filter — `svs/fusion/kalman.py`

**State** `x = [gap, gap_rate]` (gap_rate negative = closing in). **Model: constant velocity** —
between frames the gap changes by `gap_rate · dt` and the rate stays the same, except for random
accelerations of size σ_a (the lead braking/accelerating). Every frame (20 Hz):

1. **Predict**: move the state forward with the model; the uncertainty P **grows**.
   `x ← F x + B u`, `P ← F P Fᵀ + Q`, with `F = [[1, dt], [0, 1]]` and `Q` from σ_a. The control
   input `u = −a_ego` (`B = [dt²/2, dt]`) is our own acceleration, known from the speed sensor:
   only the *lead's* acceleration is unknown. Without it a hard ego brake looks like a sudden
   lead manoeuvre and the measurements get gated out exactly when they matter (issue #3).
2. **Update** with each available measurement; the uncertainty **shrinks**.
   - radar measures **both** gap and rate: `z = [gap, rate]`, `H = I`;
   - camera measures **only** the gap: `z = [gap]`, `H = [1, 0]`.
   The *Kalman gain* blends prediction and measurement according to their uncertainties: a
   precise radar dominates, a noisy far-away camera reading moves the estimate only a little.

Intuition for the parameters:
- **R** (measurement noise) = how much we trust each sensor — from the σ of sections 5–6, checked
  by `calibrate`.
- **Q / σ_a** (process noise) = how much we trust the constant-velocity model. Too small → the
  estimate lags when the lead brakes; too large → the estimate follows the noise. Tuned with `tune`.

Why fusion helps even though the camera never measures speed: the radar fixes the rate, the camera
confirms the gap and the object; when one sensor drops out, the other (or the prediction) carries
on.

**Consistency check (NIS)**: for each update, `NIS = innovationᵀ S⁻¹ innovation` (how surprising the
measurement was, normalized by the expected uncertainty). If the noise models are right its mean is
the number of measured values (camera 1, radar 2). Tested in `tests/test_kalman.py`, reported by
`calibrate`.

## 9. Track management — "object persistence" — `svs/fusion/tracker.py`

The filter is wrapped in a small life cycle:

```
 none ──first measurement──► tentative ──3 updates out of the last 5──► confirmed
                                                         no update ──► coasting (predict only)
                                    coasting too long (1.5 s) or too uncertain ──► none
```

- **Gating**: a measurement too far from the prediction (NIS above the 99 % chi-square value) is
  **rejected** — probably another object (a ghost, a car in the next lane).
- **Re-initialization**: if measurements keep being rejected for 6 frames, the lead itself changed
  (cut-in): the track restarts on the new object. A **closer vehicle** that keeps being rejected
  (a car cutting in, a stopped car revealed after a bend) takes over after 3 consistent frames
  (at once if the current track is only tentative), unless the camera is confirming the current
  track.
- **Coasting**: during short camera occlusions or radar dropouts the track continues on the
  prediction — this is the "object persistence over time" of the assignment.
- **Fused rule**: a fused track is confirmed only after the **camera has seen it at least once**.
  A radar-only object (ghost) therefore cannot raise a warning. Once confirmed, the track keeps
  running on radar alone through camera occlusions.
- **Emergency exception** (issue #3): if the camera is blind (lead around a bend, glare) a radar
  track is confirmed alone when it is **vehicle-like** (≥ 4 returns, some above the radar mount: a
  car is 1.5 m tall, guardrails, manholes and our simulated ghosts are not), **close** (≤ 25 m) and
  **closing fast** (TTC < 2 s), and the camera does not see a different car in the lane. The HUD
  shows "(radar only)". Without it, the fused system stayed silent while the ego hit a stopped car.
- **Physical limit**: the gap never goes below 0. At contact both sensors lose the lead; a coasting
  track used to keep integrating the closing speed (gap −10.8 m in the Town06 run).

**Modes** (same filter class, so the comparison is fair): `camera` (camera updates only), `radar`
(radar only), `fused` (both). Plus two **raw baselines** without any filter: `camera_raw` (closing
speed by differencing two noisy gaps — the naive approach) and `radar_raw` (latest radar reading).

## 10. TTC and the stable warning — `svs/decision/warning.py`

`TTC = gap / closing speed` while closing in (≥ 0.5 m/s), otherwise infinite. Also the **time
headway** `gap / ego speed` (in stop-and-go the gap is often constant: TTC infinite, headway still
meaningful).

A plain threshold (Lab5) flickers with noise. Our warning is **stable**:
- **hysteresis**: on below 2.5 s, off only above 3.2 s;
- **persistence**: TTC must stay below the threshold for 3 consecutive frames;
- **minimum duration**: once on, it stays on at least 1 s;
- **confirmed tracks only**.

The **HUD widget** (`svs/hud.py`) shows the lead box, gap ± σ, closing speed, TTC, headway, a TTC
bar (green / amber / red) and a red "! BRAKE – collision risk" banner (icon + text, never color
alone):

![HUD widget](img/example_hud.png)

## 11. Gentle slow-down — `svs/control/acc.py`

A **stop-and-go traffic** controller that (almost) never brakes: comfort and consumption. With a
confirmed lead (room = gap − 2 m):
- **wait**: stopped, it holds the brake until room > 2.5 m (the lead has moved off);
- **creep**: it moves off slowly (≤ 0.5 m/s²) towards 7 km/h;
- **coast**: as soon as the distance the car rolls with both pedals released reaches the room, as if
  the lead stopped now, the throttle is released. Rolling in CARLA is a speed decay with a time
  constant of ~2.4 s (measured on `slow_jam`), so it rolls v × 2.4 s; +0.35 s for the pedal lag.
  The car then rolls to a stop about 2 m behind the lead. Once released it keeps rolling: it creeps
  again only when the lead has clearly pulled away (room > rolling distance + 1 m), so there are
  no throttle pulses;
- **brake**: only when the deceleration needed to stop in the room (closing speed² / 2 room) exceeds
  0.5 m/s², e.g. the lead stops abruptly; the brake is held again only once stopped (< 0.1 m/s).
- limited to −3 m/s², +0.5 m/s², and a **jerk limit** (no sudden changes);

It replaced an ACC gap policy (4 m + 1.5 s × speed, proportional on the gap error): in a 1-2 m
queue that one lurched on and off (`slow_jam`, seed 1: 104 move-offs for the lead's 8, peaks
of ±5-8 m/s²; now 7 move-offs, one throttle release each, no braking while moving, stops at
1.7-2.9 m, decelerations ≤ 0.9 m/s²; the first move-off of a run lurches, likely CARLA's gearbox).
A 0.2 s pedal-lag margin stops closer (≈2.0-2.2 m) but brakes twice per run; 0.5 s never brakes
but stops at 2.3-3.2 m. Pulling away when the traffic
clears up is left for later (the creeping speed caps it).
- only if TTC < 1.2 s it may brake harder (up to −6 m/s²), as an emergency fallback;
- the acceleration is turned into throttle/brake with a linear map, calibrated in CARLA by the
  pedal check of `run --control acc`.

**Warning assist** (`run --control assist`, `WarningAssist` in the same file): the (scripted) driver
drives; while the warning is on, the system cuts the throttle and ramps the deceleration at the jerk
limit up to −3 m/s² (the first frames are coasting only). The driver can always brake harder, and
gets the pedals back when the warning clears. In `highway_jam` seed 1 the distracted-driver episode
at t≈74 s ends at 1.0 m from the car ahead with `warn` and at 2.0 m with `assist`. Unlike `warn`,
the ego motion then depends on the estimator, so `assist` (like `acc`) needs one run per mode with
the same seed; warnings are still scored on `warn` recordings (record once, replay every mode).

## 12. Scenarios — `svs/scenarios.py`

- **stop_and_go**: the lead repeatedly accelerates to ~30 km/h, cruises, brakes to a stop, waits
  (random but seeded timings and decelerations up to 3.5 m/s²).
- **The ego driver** is the **Intelligent Driver Model (IDM)**, a standard human car-following
  model: normally it keeps a safe distance → any warning there is a *false* warning. At scripted
  moments it is **distracted** for 2–3.5 s and keeps its speed until TTC < 1.2 s → *genuine*
  critical situations that a warning *should* catch. This gives both kinds of events to score.
- **occlusion**: stop-and-go plus camera occlusions (full, or part of the lead hidden) and a car
  overtaking in the next lane.
- **cut_in**: a car merges between us and the lead → tests re-initialization. In CARLA the event
  waits, from its planned start, for a moving gap of at least 12 m that `cut_in_possible` accepts
  (skipped after 30 s); the car is spawned in the next lane centred in the gap at the traffic speed,
  follows the car ahead of the ego and steers into the ego lane by geometry (`LaneKeeper.follow`:
  on Town06 two neighbouring lanes can have lane ids of opposite sign). The scripted ego driver lets
  it in as soon as it is ahead (indicator on). The recording stores the real event window.
- **jam_queue / jam_neighbors / jam_cut_in / phantom_jam**: a column of 6 cars ahead of the ego, each
  following the one in front with its own IDM, so the stop-and-go waves come from the model.
- **highway_jam** (CARLA only): a stalled motorway queue: 2 cars ahead, 1 behind, and 3 cars beside
  the ego in an adjacent lane of the same direction, every car following the vehicle in front of it.
  **highway_cut_in**: the cut-in is a car of the adjacent queue changing lane into the gap in front
  of the ego (no car is spawned). Kept to 7 cars: with ~32 a run took ~4.5× real time.
  **slow_jam**: the same 7 cars bumper to bumper (1-2 m). The leader creeps 5-10 m at walking
  pace (0.4 m/s² up and down, ≤ ~7 km/h), stops, waits 2-4 s, and again; every driver keeps 1-2 m. A stopped car moves off only once the gap
  has opened ~1 m over its stop distance (`DriverParams.start_gap_m`), and the speed controller scales its
  throttle feedforward with the target below 2 m/s: without both, the cars lurched on and off at each start.
  **slow_cut_in**: a car of the adjacent queue squeezes in from alongside the ego. It stops in the front
  sensors' blind spot (seed 1: 0 camera pixels, ~46° off axis), so no front-only system can see it.
  **fast_jam / fast_cut_in**: the same queue a bit looser: 3-5 m gaps, moves of 10-20 m up to ~11 km/h.
  The fast cutter starts with its rear ≥ 3 m ahead of our bumper (`QUEUE_CUT_IN_VISIBLE_M`), so the
  camera sees it as it crosses the line, and accepts a short gap (1 m, 0.5 s) instead of braking mid-merge.
- **approach**: parked lead, ego drives from 50 m and stops at 5 m → sensor calibration.
- **curve_stop** (synthetic only, `svs/synth_curve.py`): the Town06 crash of issue #3 rebuilt
  offline. Straight road, a 25 m-radius right bend, the lead stops just after it, the ego driver
  is distracted, the camera is blind for 4 s around the stop, and the outer guardrail is straight
  ahead of the ego as radar clutter. The old pipeline stays silent; the new one warns radar-only
  at ~13 m with no false warning and never a negative gap (`tests/test_curve_stop.py`).

Ground truth in CARLA follows the **lane centre line from the map** (through curves and junctions,
where road/lane ids change) and measures the gap **along the lane**. At a junction every scripted car
and the ground truth take the **straightest branch** (`next_in_lane`), and inside the junction a car
stays on the branch chosen at its entry instead of the overlapping road `get_waypoint` returns
(Town06: the ego used to turn right while the lead went straight). Scripted vehicles steer with
**pure pursuit** and slow down before bends (lateral acceleration ≤ 2.5 m/s²); the old steering
law cut corners onto the sidewalk (`tests/test_lane_keeping.py`: 1.2 m off-centre vs 0.5 m now).

## 13. Record once, replay every mode — `svs/data/recording.py`

A CARLA run saves, per frame, the **inputs** of the pipeline (clean boxes, raw radar points, ego
speed) plus ground truth. `evaluate` replays the recording in all five modes. The noise is seeded,
so **every mode sees exactly the same measurements**: differences come only from the estimator.
It also means tuning and plots need no simulator.

## 14. How we score it — `svs/evaluation.py`

Estimate quality (frames with a lead within 50 m):
- **availability**: fraction of frames with a confirmed estimate;
- **RMSE** of gap and closing speed vs ground truth;
- **noise**: RMS frame-to-frame change of the error (jitter the driver would see; a constant bias
  is not counted) — this is "less noisy" in numbers.

Warning quality (event based):
- **critical episode**: ground-truth TTC < 2.5 s;
- a warning is **false** if ground-truth TTC never got below 3.0 s (2.5 + 0.5 margin) within ±0.5 s
  of it;
- an episode is **missed** if no warning overlaps it; **latency** = warning start − episode start.

Methodology points worth stating:
- the **definition of critical is fixed** (`label_ttc_s`) and separate from the system's tunable
  threshold, so tuning cannot "move the goalposts";
- **tuning set** (seeds 1–3) and **test set** (seeds 11–13) are different runs: results are
  reported on runs never used for tuning.

## 15. Reading the figures

Timeline of one run (from `evaluate`; here synthetic, occlusion scenario, test seed):

![example timeline](img/example_timeline_occlusion_synthetic.png)

- **Top — gap**: dots are raw measurements (green camera, orange radar), lines are the filtered
  estimates, dashed black is the truth. Camera dots spread more and more with distance (σ ∝ d²);
  the blue fused line sits on the truth.
- **~62 s and ~68 s**: short orange segments far below the truth — the **radar KF locked on a ghost**
  (stationary false target). The radar KF warning strip shows **false warnings** there; fused
  (blue) is unaffected because the camera keeps confirming the real lead.
- **Gray bands** labelled "camera occluded": the camera KF (green) drifts on prediction and is
  dropped; fused continues on radar.
- **Middle — closing speed**: camera KF is noisier and lags (it can only infer speed from gaps);
  fused follows the truth.
- **TTC**: the dotted red line is the warning threshold.
- **Bottom strips**: when each mode warns (hatched = raw baselines). The red strip is when the truth
  says it was critical. A good mode's strip matches the red one: raw camera warns almost
  constantly (its differenced speed is pure noise), radar KF adds the ghost warnings, fused matches.

Summary across runs (synthetic dry run, tuned on seeds 1–2, tested on seed 3):

![example summary](img/example_summary_synthetic.png)

| mode | gap RMSE | gap noise | closing-speed RMSE | false warnings | missed |
|---|---|---|---|---|---|
| camera raw | 0.89 m | 1.23 m | 24.1 m/s | 154 | 0 / 16 |
| radar raw | 1.12 m | 0.63 m | 0.60 m/s | 1 | 0 / 16 |
| camera KF | 0.58 m | 0.11 m | 1.01 m/s | 0 | 0 / 16 |
| radar KF | 1.29 m | 0.024 m | 0.49 m/s | 2 | 0 / 16 |
| **fused KF** | **0.19 m** | **0.009 m** | **0.11 m/s** | **0** | **0 / 16** |

Honest reading (synthetic): fused is the most accurate and least noisy; radar's errors come from
ghosts, the camera's from distance noise. Camera KF also had 0 false warnings here — its weakness
is closing-speed accuracy. The raw-camera count is inflated by a warning setting tuned for fused
(see PLAN.md, open decision: tune warnings per mode). Replace this table with the CARLA test-set
results.

## 16. Calibration and tuning tools

- **`calibrate`** (on approach runs): measures camera bias vs distance, the rear-tire overhang
  (bottom of box vs rear bumper, default guess 0.9 m), effective car width, whether the camera σ is
  honest, radar bias, a radar noise model (σ = a + b·range), range-rate noise, **the radar velocity
  sign**, and NIS. Writes `calibration.json`. On synthetic data it recovers the true values
  (overhang 0.904 vs 0.9, width 1.853 vs 1.85, σ ratio 0.95 vs 1.0, sign 100 %), which validates
  the tool itself.
- **`tune`** (on the tuning set): grid search of σ_a and the warning parameters, scored by
  `2·false/min + 4·missed fraction + late latency + 0.5·gap RMSE`. Writes `best.json`.
- Any parameter can be changed without editing code: `--set section.field=value` or
  `--config-file file.json`.

## 17. How we know the code works (testing)

153 automated tests, no simulator needed (`python -m pytest`):
- **geometry**: project a synthetic 3D car into the image and recover its distance;
- **filter**: accuracy and statistical consistency (NIS ≈ chi-square) on simulated targets;
- **tracker**: confirmation, coasting, ghost rejection, cut-in re-initialization, fused beats
  single sensors;
- **warning / controller**: no flicker, hysteresis; closed-loop stop-and-go with no collision and
  comfort limits respected;
- **metrics**: false / missed / latency definitions on hand-made timelines;
- **every simulator command** runs against a small **fake CARLA** (`tests/fake_carla.py`) so wiring
  bugs are caught before a real session;
- **synthetic world** (`svs/synth.py`): full end-to-end dry runs of record → calibrate → tune →
  evaluate.

## 18. Limitations (say them before you are asked)

- Final validation needs CARLA; open checks: radar velocity sign convention, instance-segmentation
  tags in 0.9.16, overhang calibration, pedal mapping (all covered in the session checklist).
- Sensor degradation is simulated (CARLA has none); its parameters are a modelling choice.
- One target (the lead); no multi-object tracking. A closer object replaces the lead through
  the re-initialization rules, not through a second track.
- Curves: the corridors follow the *current* yaw rate, so a lead around a bend the ego has not
  entered yet is invisible until it is within the sensor field of view; the radar-only emergency
  rule then warns. Its "vehicle-like" height test (`radar_perception.vehicle_min_top_m`) must be
  checked in CARLA (`svs sensors` prints `top`).
- Ego speed comes from the simulator (exact).
- Occlusions in CARLA runs are partly scripted (applied to the detector output), plus the real
  occlusion from the overtaking car.

## 19. Suggested presentation (10–12 slides)

1. Problem: stop-and-go, why TTC, why one sensor is not enough (camera vs radar strengths table).
2. Setup: CARLA, sensors, synchronous mode; what we reused from the labs (+ the two lab fixes).
3. Camera pipeline: detection → lead selection → distance (2 methods) → σ ∝ d²; FOV 60° table.
4. Radar pipeline: corridor, nearest cluster, signed Doppler; realistic degradation (ghosts!).
5. Kalman filter: state, predict/update picture, what Q and R mean.
6. Track management: life-cycle diagram, gating, fused confirmation rule.
7. Warning: TTC + hysteresis / persistence; HUD screenshot.
8. Controller: gap policy, comfort and jerk limits.
9. Method: scenarios (IDM + distractions), record-once/replay-all, metrics, tuning vs test split.
10. Results: summary table + bar chart (CARLA test set).
11. One timeline figure: point at a ghost and at an occlusion.
12. Demo video (fused vs radar on the same seed) + limitations and conclusion.

## 20. Likely questions

- **Why a Kalman filter and not a moving average?** It weights each measurement by its uncertainty
  (camera far away ≈ ignored, radar trusted), estimates the closing speed even from a sensor that
  does not measure it, predicts through dropouts, and tells us its own uncertainty.
- **Why constant velocity and not constant acceleration?** It is what the assignment asks, it has
  two states (easy to tune, robust); braking/accelerating is absorbed by the process noise σ_a,
  which we tuned.
- **How do you associate camera and radar?** Both are gated against the track prediction
  (chi-square on the NIS); at track start they must agree laterally (±1.5 m) and in range (3σ).
- **Why does fused have fewer false warnings?** Radar false targets (ghosts) cannot confirm a
  fused track and are gated out of an existing one; camera noise is outweighed by the radar; the
  warning only acts on confirmed tracks.
- **Isn't the comparison rigged by the noise you added?** The noise is the same for every mode and
  documented; without it CARLA's radar would be unrealistically perfect. The values are typical of
  automotive radar/detectors and can be changed with one flag to show sensitivity.
- **How did you avoid overfitting the thresholds?** Separate tuning and test runs; the label
  definition is fixed and independent from the tuned threshold.
- **What happens in a cut-in?** The camera's lead selection switches to the nearer car; the tracker
  rejects the jump for a few frames, then re-initializes on the new lead (~0.3 s).
- **What is NIS?** The squared innovation normalized by its predicted covariance; if the filter's
  noise assumptions are right it follows a chi-square distribution with mean = number of measured
  values. We use it for gating and as a consistency check.
- **Why the instance-segmentation camera instead of YOLO?** It is a CARLA sensor (in line with the
  labs), handles occlusion exactly and needs no GPU; we add detector-like noise. YOLO is supported
  as an option.

# Lead-vehicle fusion for stop-and-go traffic

In a traffic queue the car ahead keeps stopping and moving again. This project tracks that car with a
**camera** and a **radar**, and then warns the driver or slows down gently. It runs in the
[CARLA](https://carla.org) simulator and was built for the *Smart Vehicular Systems* course.

![The live window: lead vehicle, gap, time-to-collision](docs/img/example_hud.png)

- **Goal:** know the **gap** to the car ahead and how fast it shrinks, with less noise and fewer false warnings
  than one sensor alone.
- **How:** a Kalman filter, which mixes a prediction with new measurements and trusts each one by its expected error.
- **Output:** a collision warning based on **time-to-collision** (TTC = gap / closing speed), and a controller (**ACC**)
  that drives the car in the queue.

More: [report and slides](https://nickghignatti.github.io/smart-vehicular-system/) (numbers, figures, references) ·
[how it works](docs/HOW_IT_WORKS.md) (short map of the code).

## Quick start

You need **Python 3.10 – 3.12** and **CARLA 0.9.16** with the map **Town06**. Town06 is not in the standard CARLA
package: it is in `AdditionalMaps_0.9.16`, on the
[release page](https://github.com/carla-simulator/carla/releases/tag/0.9.16).

1. Install the project:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate          # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. Start CARLA: `./CarlaUE4.sh` (Windows: `CarlaUE4.exe`).

3. In another terminal, with the same environment active, run a scenario:

   ```bash
   python -m svs --town Town06 run --scenario slow_jam
   ```

A window shows the camera, the gap, the TTC and what the ACC is doing. `q` quits. The run is saved in
`outputs/recordings/carla/`, or in its `partial/` subfolder when it is stopped early.

No simulator at hand? The tests need none: `python -m pytest`.

## Drive it yourself

With a steering wheel connected to the computer that runs this project:

```bash
pip install -r requirements-wheel.txt
python -m svs --town Town06 run --scenario fast_jam --wheel
```

| Who drives | When | What the system does |
|---|---|---|
| ACC | from the start, and again after the auto button (pedals released) | drives, brakes and warns |
| You | as soon as you touch a pedal or turn the wheel | only warns: it never brakes for you |

Axes and buttons are those of a Logitech G29. For another wheel, `python -m pygame.examples.joystick` shows the
numbers of yours. Then set them, for example:

```bash
python -m svs --town Town06 --set wheel.brake_axis=1 --set wheel.auto_button=5 run --wheel
```

The run never goes faster than real time, but a slow computer can make it slower: see [Troubleshooting](#troubleshooting).

## Scenarios

All four are a stop-and-go queue on a road with several lanes.

| Scenario | Gap between stopped cars | What happens |
|---|---|---|
| `slow_jam` | 1 – 2 m | the queue creeps at walking pace |
| `slow_cut_in` | 1 – 2 m | the same, and a car from the next lane squeezes in front of us |
| `fast_jam` | 3 – 5 m | longer moves, up to about 11 km/h |
| `fast_cut_in` | 3 – 5 m | the same, and a car changes lane into our gap |

The same `--seed` gives the same traffic plan.

## Commands

`python -m svs <command>`; add `--help` for all the options.

| Command | Simulator? | What it does |
|---|---|---|
| `run` | yes | drives one scenario live and saves a recording |
| `evaluate` | no | replays recordings with every sensor mode: tables and figures in `outputs/report/` |
| `calibrate` | no | measures sensor bias and noise, writes `calibration.json` |
| `tune` | no | searches filter and warning parameters, writes `best.json` |
| `human-baseline` | no | compares our runs with real drivers (NGSIM data), csv in `outputs/human/` |

```bash
python -m svs run --scenario fast_cut_in --seed 2 --video       # also save the window as a video
python -m svs run --scenario slow_jam --mode camera             # drive with the camera only
python -m svs run --scenario slow_jam --weather HardRainNoon    # any carla.WeatherParameters preset
python -m svs run --scenario slow_jam --no-display --metrics    # no window; comfort, safety and energy of the drive
python -m svs evaluate outputs/recordings/carla                 # score all the recordings in a folder
```

## Configuration

- **This computer** (server address, map, output folder): copy `.env.example` to `.env`. Without it, the server is
  `localhost:2000`. Set `CARLA_TOWN=Town06` there to leave out `--town`.
- **The experiment** (sensors, filter, warning, controller): the defaults are in [`svs/config.py`](svs/config.py).
  Change them from the command line, **before** the command:

  ```bash
  python -m svs --set warning.ttc_on_s=3.0 run
  python -m svs --config-file outputs/calibration/calibration.json evaluate outputs/recordings/carla
  ```

Values shared by the team go in [`config/`](config/README.md).

## How it works

Every frame (20 per simulated second) goes through the same steps, live and in replay:

```mermaid
flowchart LR
    CAM[camera] --> CG[gap ± error]
    RAD[radar] --> RG[gap and speed ± error]
    CG --> KF[Kalman filter]
    RG --> KF
    KF --> W[TTC warning]
    KF --> ACC[ACC]
    ACC --> CAR[our car]
    YOU[person at the wheel] -. takes over .-> CAR
```

- **Why two sensors:** the camera knows what a car is but guesses the distance. The radar measures distance and speed
  well but can take a manhole cover for a car.
- **Why recordings:** one drive can be replayed with camera only, radar only and both. All of them get exactly the
  same measurements, so the comparison is fair.

## Results

Baseline setting, 12 runs of 90 s:

| | Radar | Camera | Fusion |
|---|---|---|---|
| Gap error (RMSE) | 0.28 m | 0.59 m | **0.24 m** |
| False warnings | 0 | 33 | 0 |

- The fusion is clearly better than the camera. Against the radar it has less noise only between 1.5 and 3 m, and the
  false warnings are equal.
- Over all the sensor settings (60 runs), the 30 runs without a cut-in had no contact. **13 of the 30 cut-in runs had
  one**: the other car touches our side, where the front sensors cannot see it.

## Limits

- It is made for queues. Higher speeds are not validated.
- There are only front sensors, so a car beside us is invisible, and a cut-in has no warning of its own.
- It follows one car at a time.
- After a contact, the ACC keeps the car stopped until the end of the run.
- `--wheel` is tested with a fake wheel and a fake simulator, not yet with real ones.

## Troubleshooting

| Problem | What to do |
|---|---|
| `Is the simulator running and reachable` | Start CARLA and wait for its window. Check `CARLA_HOST` and `CARLA_PORT` in `.env`. |
| `Client/server version mismatch` | The Python package must match the server. For a 0.9.15 server use Python 3.10 and `carla==0.9.15` in `requirements.txt`. |
| `No straight lane of ... found on this map` | Use `--town Town06`. |
| The simulation runs in slow motion | In the log, `t=` should grow by 1 every second. If it is slower: `--set camera.width=320 --set camera.height=180`. |
| `No steering wheel found` | Connect it to the computer that runs `python -m svs`, not to the CARLA server. |

## Reproduce the report and slides

<details>
<summary>Sensor study, human driver data, PDF</summary>

**Sensor study.** Every sensor setting, scenario and seed. Finished runs are skipped, so it can be restarted.

```bash
bash scripts/benchmark.sh
OUT=outputs/long SECONDS_PER_RUN=300 SEEDS=1 NAMES=baseline bash scripts/benchmark.sh   # the long runs
```

**Human drivers.** The data set is [NGSIM vehicle trajectories](https://data.transportation.gov/d/8ect-6jqj) (public,
no account). It gives 1228 windows, 192 of them slow (at most 70 m in the window). The comparison needs the 12
baseline recordings of the sensor study. The download limit is above the size of every road (at most 4.8 million
rows), so nothing is cut.

```bash
mkdir -p outputs/ngsim
for road in us-101 i-80 lankershim peachtree; do
  curl --fail -G https://data.transportation.gov/resource/8ect-6jqj.csv \
    --data-urlencode '$select=vehicle_id,global_time,local_y,v_length,v_vel,lane_id,preceding,location' \
    --data-urlencode "\$where=location='$road'" \
    --data-urlencode '$limit=5000000' \
    -o "outputs/ngsim/$road.csv"
done
python -m svs human-baseline outputs/benchmark/baseline/recordings/carla outputs/ngsim/*.csv
```

**PDF.** CI builds them from [`report/`](report/) and [`slides/`](slides/). With [Quarkdown](https://quarkdown.com) installed:

```bash
quarkdown c report/main.qd --strict --pdf -o build/pdf --out-name report
quarkdown c slides/main.qd --strict --allow global-read --pdf -o build/pdf --out-name slides   # reads report/figures
```

</details>

## Development

```bash
python -m pytest                          # no simulator needed: tests/fake_carla.py stands in for it
python -m pyflakes svs tests scripts
```

```
svs/
  apps/          one module per command
  pipeline.py    the steps of one frame, shared by live runs and replays
  perception/    camera and radar: find the car ahead and measure it
  fusion/        Kalman filter and tracking
  decision/      time-to-collision and warning
  control/       ACC
  sim/           everything that talks to CARLA, and the steering wheel
  data/          recording format (.npz)
docs/  report/  slides/  site/  scripts/  config/  tests/
```

On exit every run removes its cars and restores the server settings, so a shared simulator is not left frozen.

To do: demo video (`run --video`).

## License

[GPL-3.0](LICENSE)

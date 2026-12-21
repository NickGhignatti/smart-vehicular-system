#!/usr/bin/env bash
# Sensor study: one live run per (sensor setting, scenario, seed), then one evaluate per setting.
# Needs a running CARLA server. Finished runs are skipped, so it can be restarted:
# use another OUT for another run length.
# Long runs of the report (the straight road ends before 600 s):
#   OUT=outputs/long SECONDS_PER_RUN=300 SEEDS=1 NAMES=baseline bash scripts/benchmark.sh
set -u
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-.venv/bin/python}
OUT=${OUT:-outputs/benchmark}
SECONDS_PER_RUN=${SECONDS_PER_RUN:-90}
SEEDS=${SEEDS:-1 2 3}
NAMES=${NAMES:-baseline camera_320 camera_1280 radar_1500 radar_24000}
export CARLA_TOWN=${CARLA_TOWN:-Town06}     # a restarted server starts on its default map, with no long straight road

declare -A SETTINGS=(
  [baseline]=""
  [camera_320]="--set camera.width=320 --set camera.height=180"
  [camera_1280]="--set camera.width=1280 --set camera.height=720"
  [radar_1500]="--set radar.points_per_second=1500"
  [radar_24000]="--set radar.points_per_second=24000"
)

for name in $NAMES; do
  for scenario in slow_jam slow_cut_in fast_jam fast_cut_in; do
    for seed in $SEEDS; do
      compgen -G "$OUT/$name/recordings/carla/${scenario}_${seed}_*_driving.csv" > /dev/null && continue
      echo "== $name $scenario $seed"
      OUTPUT_DIR="$OUT/$name" $PYTHON -m svs ${SETTINGS[$name]} run \
        --scenario "$scenario" --seed "$seed" --seconds "$SECONDS_PER_RUN" --no-display --metrics || echo "FAILED $name $scenario $seed"
    done
  done
  OUTPUT_DIR="$OUT/$name" $PYTHON -m svs ${SETTINGS[$name]} evaluate "$OUT/$name/recordings/carla" \
    || echo "FAILED evaluate $name"
done

# the report's camera error table: the baseline runs replayed with other values of sigma_model_m
if [[ " $NAMES " == *" baseline "* ]]; then
  for sigma in 0.08 0.15 0.25 0.35; do
    $PYTHON -m svs --set camera_perception.sigma_model_m=$sigma evaluate "$OUT/baseline/recordings/carla" \
      --out "$OUT/camera_error/$sigma" --no-plots || echo "FAILED camera error $sigma"
  done
fi
echo "== done"

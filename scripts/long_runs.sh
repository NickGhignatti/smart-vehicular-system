#!/usr/bin/env bash
# Long runs of every scenario (default 10 simulated minutes), then one evaluate. Needs a running CARLA server.
set -u
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-.venv/bin/python}
OUT=${OUT:-outputs/long}
SECONDS_PER_RUN=${SECONDS_PER_RUN:-600}
export CARLA_TOWN=${CARLA_TOWN:-Town06}

for scenario in slow_jam slow_cut_in fast_jam fast_cut_in; do
  compgen -G "$OUT/recordings/carla/${scenario}_1_*_driving.csv" > /dev/null && continue
  echo "== $scenario"
  OUTPUT_DIR="$OUT" $PYTHON -m svs run --scenario "$scenario" --seed 1 --seconds "$SECONDS_PER_RUN" --no-display --metrics \
    || echo "FAILED $scenario"
done
OUTPUT_DIR="$OUT" $PYTHON -m svs evaluate "$OUT/recordings/carla" || echo "FAILED evaluate"
echo "== done"

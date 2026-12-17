# Tuned configuration

JSON files of config overrides (`"section.field": value`) go here, so the whole team uses the same values.
The tools write them to `OUTPUT_DIR` (git-ignored); copy the ones worth sharing into this folder:

- `calibrate` writes `calibration.json`: sensor bias and noise measured on recordings
- `tune` writes `best.json`: filter and warning parameters

Use them with `python -m svs --config-file config/calibration.json --config-file config/best.json <command>`
(later files win; `--set section.field=value` wins over both). Keys starting with `_` are notes.
Defaults live in `svs/config.py`; every value that is meant to be tuned has a `TUNE:` comment there.

# Pre-deployment check and tire-temperature comparison

Data behind the pre-deployment check (Fig. 4 and the supplement) and the matched tire-temperature comparison
(supplement). The controllers were driven in Assetto Corsa; these files are the scored results.

## Pre-deployment check (`trust/`)

`trust/data_laps/laps/` holds one file per deployed controller (351). Each controller also drove one lap in the
release's identified model, in its bootstrap members and in eight randomised cars; the file records those laps
and the controller's outcome in Assetto Corsa. `controllers_all.json` lists every deployed controller with its drive
outcome and training settings. `eval_start.json` marks the circuits where the training-time evaluation started from an
invalid state.

Recompute the check's tables (AUROCs, gates, results by training model):

    cd cwm2_checks
    python trust/lap_analysis_all.py --out lap_all_recomputed.json

The result should equal `trust/data_laps/lap_all.json`. Bootstrap interval ends can differ in the third decimal between
library versions.

## Tire-temperature comparison (`step8/data/`)

Ten GT3 controllers at Monza, five seeds trained in the release model and five in a reference model with tire
temperature, each driven in Assetto Corsa. `step8_eval.json` holds the paired results, `audit/` the lap audit of each
drive, `gate/` the pre-deployment check of each controller, and `STEP8_results.md` a readable summary.

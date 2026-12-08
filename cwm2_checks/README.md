# Pre-deployment check and tire-temperature comparison

This directory contains the scored data underlying the pre-deployment check (Fig. 4 and the supplement) and the
matched tire-temperature comparison (supplement). All controller outcomes were measured in Assetto Corsa.

## Pre-deployment check (`trust/`)

The `trust/data_laps/laps/` directory contains one file for each of the 351 deployed controllers. Every controller
was also evaluated over one lap in the release's identified model, its bootstrap members, and eight randomized vehicles. Each
file records these model laps together with the controller's Assetto Corsa outcome. `controllers_all.json` lists all
deployed controllers, their drive outcomes, and their training settings. `eval_start.json` identifies circuits where
the training-time evaluation began from an invalid state.

To recompute the check's tables (AUROCs, gates, and results by training model), run:

    cd cwm2_checks
    python trust/lap_analysis_all.py --out lap_all_recomputed.json

The output should match `trust/data_laps/lap_all.json`. Bootstrap interval endpoints may differ in the third decimal
across library versions.

## Tire-temperature comparison (`step8/data/`)

This comparison covers ten GT3 controllers at Monza: five seeds trained in the release model and five in a reference
model with tire temperature. All controllers were deployed in Assetto Corsa. `step8_eval.json` contains the paired
results, `audit/` contains the lap audit for each drive, `gate/` contains each controller's pre-deployment check, and
`STEP8_results.md` provides a readable summary.

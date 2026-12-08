# Identified chassis world models for training racing controllers

This repository contains the code, identified vehicle parameters, and scored experimental results accompanying
*Identified Chassis World Models for Training Racing Controllers: A Multi-Vehicle Assetto Corsa Study* by Dastan
Kaldybayev, Yanzhao Su, Jin Huang, and Guangyu Tian.

The paper's racing controllers are trained entirely within an identified four-wheel chassis model on a single GPU.
They are then deployed in Assetto Corsa through the AssettoCorsaGym benchmark
(https://github.com/dasGringuen/assetto_corsa_gym), without any additional training.

## Reproduction levels

| Level | What | Needs |
|---|---|---|
| 1. Tables and figures | Rebuild the data figures and recompute reported quantities from the scored results | Python 3.10, CPU, `numpy`, `scipy`, `matplotlib`, `pillow` |
| 2. Training | Train a controller in the identified model or identify a new car from recordings | CUDA-capable GPU, PyTorch, and simulator-derived torque curves, circuit geometry, and elevation |
| 3. Deployment | Drive a controller in the simulator or record identification data | Assetto Corsa, the AssettoCorsaGym client, and a Windows PC |

The scored results include lap times, completion counts, and reset counts measured in Assetto Corsa. Level 1 supports
checking and reanalyzing these measurements; repeating the drives requires the game.

Level 2 provides the identified-model training recipe. A larger development codebase was used for comparisons with
the other training models (default parameters, reduced physics, a neural model, the datasheet model, a motion-only fit,
the grip-swap variants, and tire temperature); their scored results are included under `results/`.

## Contents

| Path | Content |
|---|---|
| `cwm/` | The chassis world model: `cwm/cwm/model.py` (four-wheel model), `track.py` (circuit map with elevation), `env.py` (parallel training environment), `identify.py` (two-stage identification), `train.py` (training recipe), `drive.py` (deployment in the simulator). `cwm/cars/` holds the identified parameters of the four cars. See `cwm/README.md`. |
| `figures/` | The paper's figure scripts and their data inputs. `python figures/regenerate_figures.py` redraws the data figures into `figures/regenerated/`. |
| `results/` | Scored results of the experiments behind the paper's tables, one folder per experiment: lap audits, scores, independent recounts (`check_score_v1.json`) and the file manifests frozen before each test (`FROZEN_HASHES.json`). |
| `cwm2_checks/` | Data of the pre-deployment check (351 controllers) and of the tire-temperature comparison, with the script that recomputes the check's tables. See `cwm2_checks/README.md`. |
| `PROVENANCE.json` | SHA-256 of each file before its paths were rewritten (see "Paths in the results"). |

## Sources for the paper's tables and figures

Each experiment directory under `results/` retains its internal identifier (`wm4_<number>`).

| Paper | Source |
|---|---|
| Fig. 2 (lap completion by training model) | `figures/paper/make_figures.py` `lap_completion`, input `figures/figures_v18/result_inputs.json`, built from `results/wm4_344`, `wm4_348`, `wm4_349` |
| Fig. 3 (front-axle braking capacity) | `figures/paper/make_figures.py` `peak_braking_force`, same input |
| Fig. 4 (pre-deployment check) | `cwm2_checks/trust/data_laps/lap_all.json`, recomputed by `cwm2_checks/trust/lap_analysis_all.py` |
| Fig. 5 (Corkscrew passages) | `figures/paper/make_figures.py` `corkscrew`, input `figures/figures_v17/figure_data.json` and the Laguna Seca elevation profile (built from the simulator, see `cwm/README.md`) |
| Fig. S1 (learning curves) | `figures/paper/make_figures.py` `training`, input `figures/figures_v17/figure_data.json` (model laps of `results/wm4_323/model_lap_matrix_*`) |
| Fig. S2 (identification error) | `figures/figures_identification/` |
| Fig. S3 (tire-temperature pairs) | `cwm2_checks/step8/data/step8_eval.json` |
| Table I, Table S (model parameters) | `cwm/cars/*.json` |
| Table (first deployment on new cars and circuits) | `results/wm4_332/score_v1.json` (part B) |
| Table (direct training at matched budgets) | `results/wm4_350`, `results/wm4_350a1` |
| Table (GT3 at Monza against the benchmark) | Published benchmark values; built-in driver `results/wm4_323/ai_autopilot_gt3_monza_v1.json`; lap audits in `results/wm4_288`, `wm4_291` |
| Table S (best laps by car and circuit) | `results/wm4_323/matrix_summary_v1.json`, `results/wm4_326/score_v1.json` |
| Tables S (training-model comparison) | `results/wm4_332/score_v1.json`, `results/wm4_332m/score_v1.json` |
| Table S (GT3 development configurations) | `results/wm4_288`, `results/wm4_291` |
| Tables S (completion by car and circuit) | `results/wm4_344`, `results/wm4_348` |
| Table S (friction and load comparison) | `results/wm4_349` |
| Tables S (check AUROCs, stopping rules) | `cwm2_checks/trust/data_laps/lap_all.json` |
| Table S (tire-temperature pairs) | `cwm2_checks/step8/data/step8_eval.json` |
| Replay errors of the development matrix | `results/wm4_332/forecast_*_v1.json` |
| Datasheet cars with a working differential; motion-only identification | `results/wm4_355`; `results/wm4_357`, `wm4_358`, `wm4_360` |

Fig. 1 (the overview drawing with a simulator screenshot) is not included.

## Quick start

    python -m venv venv
    # Activate the environment (macOS/Linux): source venv/bin/activate
    # Activate the environment (Windows): venv\Scripts\activate
    python -m pip install -r requirements.txt      # training: install the CUDA build of PyTorch from pytorch.org
    python figures/regenerate_figures.py
    python cwm2_checks/trust/lap_analysis_all.py --out lap_all_recomputed.json

Before starting level 2 training, prepare the simulator-derived inputs described in `cwm/README.md`. Then run:

    cd cwm && python -m cwm.train --car gt3 --track monza --seed 501 --out runs/gt3_monza_s501

## Path normalization in the results

The result files were generated on the development machine. For publication, paths to the development tree were
replaced with `<dev>`, data-drive paths with the relative prefix `TRFC_data/...`, and temporary-directory paths with
`<tmp>`. No other changes were made. Hashes in `FROZEN_HASHES.json` describe the files as frozen before each test;
`PROVENANCE.json` records each file's hash before its paths were rewritten.

## Excluded content

- Content of Assetto Corsa and of the AssettoCorsaGym benchmark (cars, tracks, track geometry, engine torque curves,
  circuit elevation, human reference laps).
- Raw telemetry, identification recordings and drive logs (tens of GB).
- Trained controller checkpoints (about 1.6 GB).

## Licence

Code (`*.py`, `requirements.txt`, `.gitignore`, `.gitattributes`): MIT, see `LICENSE`. Data and documentation (`*.json`,
`*.md`): CC BY 4.0, see `LICENSE-DATA`.

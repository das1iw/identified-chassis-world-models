# Chassis world model for autonomous racing

Code of the chassis world model (CWM) described in Section III of the paper: a physical four-wheel model of a rear-wheel-drive car, its
identification from simulator telemetry, the circuit map, the parallel training environment, the training of a racing
controller inside the model, and the deployment of that controller in Assetto Corsa through the AssettoCorsaGym benchmark.

Six files, about 1,900 lines. The model, the map, the environment and the trainer need only PyTorch and NumPy.

| File | Paper | Content |
|---|---|---|
| `cwm/model.py` | III-A | `ChassisModel.step`: wheel loads, tire slip, tire forces, body motion, wheels and brakes, engine, differential, gearbox. `Car`: the parameter file of one car. |
| `cwm/track.py` | III-C | `Track`: racing line, road edges, curvature and elevation on a 0.5 m table. Elevation from recorded laps or from the simulator's racing-line file. |
| `cwm/env.py` | III-D | `RacingEnv`: thousands of cars on one GPU; action interface of the benchmark, actuation delay, corridor, reward, resets, observation; the whole step captured as a CUDA graph. |
| `cwm/identify.py` | III-B | Telemetry conversion, gear ratios, stage one (component fits), stage two (joint fit of 19 parameters). |
| `cwm/train.py` | III-D | Actor-critic networks, proximal policy optimization with the recipe of the paper, model evaluation lap. |
| `cwm/drive.py` | III-D | Deployment in Assetto Corsa with the launch rule; scripted driver that records identification data. |

`cars/` holds the identified parameters of the four cars of the paper (BMW Z4 GT3, Mazda Miata NA, Tatuus FA01, BMW 1M).
Two kinds of input come from the simulator and are not included: each car's engine torque curve, and each circuit's
geometry and elevation. The sections "Cars" and "Circuit geometry and elevation" explain how to add them.

## Requirements

Python 3.10, PyTorch 2 with CUDA (training), NumPy, SciPy (stage one of the identification), pandas and pyarrow
(telemetry conversion). Driving in the simulator needs Assetto Corsa, the AssettoCorsaGym client
(https://github.com/dasGringuen/assetto_corsa_gym, commit ef0fa50 in the paper) and its Python environment.

The benchmark needs its own entries for a car or circuit it does not ship. For a car: a folder
`AssettoCorsaConfigs/cars/<car>/` with `steer_map.csv` (two rows: action -1 and 1 against the steering lock in degrees)
and `brake_map.csv`. For a circuit: `<track>.csv` and `<track>-racing_line.csv` in `AssettoCorsaConfigs/tracks/` and an
entry in `tracks/config.yaml`. In the paper this was needed for the Tatuus FA01, the BMW 1M, Mugello and Spa.
`python -m cwm.track from-ai --maps <benchmark tracks folder>` writes both track files.

## Cars

Each file in `cars/` needs the car's engine torque curve before use: add `torque_rpm` (engine speeds) and `torque_nm`
(full-throttle torque at those speeds), as the simulator shows the curve in its car menu. The model stops with an error
if they are missing. The simulator's car ids are `bmw_z4_gt3`, `ks_mazda_miata`, `tatuusfa1` and `bmw_1m` (field
`ac_name`).

## Circuit geometry and elevation

Both files go into `maps/` (create the folder next to `cars/`, or point the environment variable `CWM_MAPS` at another
folder). Track names used in the paper: `monza`, `ks_silverstone-gp`, `imola`, `ks_laguna_seca`, `mugello`, `spa`.

Geometry `<track>.csv` (racing line and the two road edges): copy it from the benchmark
(`assetto_corsa_gym/AssettoCorsaConfigs/tracks/<track>.csv`), or build it from the simulator's racing-line file, which
needs no driving. This also writes the elevation file:

    python -m cwm.track from-ai --ai <game>/content/tracks/mugello/ai/fast_lane.ai --name mugello --maps maps

Elevation `height_<track>.npz`: in the paper, Mugello and Spa used the racing-line file as above; Monza, Silverstone,
Imola and Laguna Seca used recorded laps (see "Use" for recording and conversion):

    python -m cwm.track height --track ks_laguna_seca --data laps/*.npz --out maps/height_ks_laguna_seca.npz

Without an elevation file the map is flat. The paper's controllers were trained with elevation.

## Use

Train a controller in the model (about 157 million decisions, no simulator interaction):

    python -m cwm.train --car miata --track ks_silverstone-gp --seed 501 --out runs/miata_silverstone_s501

Drive it in the simulator (3 flying laps, at most 4 resets):

    python -m cwm.drive run --client <benchmark dir> --config <benchmark yml> --car miata --track ks_silverstone-gp \
        --ckpt runs/miata_silverstone_s501/final.pt --out drives/miata_silverstone_s501

Identify a new car. Start from a copy of a car file with the published mass, wheelbase, track width and torque curve and
rough first values for the rest:

    python -m cwm.drive record --client <dir> --config <yml> --car mycar.json --track monza --levels 5,6,7,8,9,10 --out rec
    python -m cwm.identify convert rec --out laps
    python -m cwm.identify gears      --car mycar.json   --data laps/*.npz --min_v 10 --out_car mycar_1.json
    python -m cwm.identify components --car mycar_1.json --data laps/*.npz --out_car mycar_2.json
    python -m cwm.identify joint      --car mycar_2.json --train laps/a*.npz --val laps/b*.npz --iters 100 --out fit --out_car mycar_3.json

Shift speeds and shift durations (`rpm_up`, `rpm_dn`, `t_up`, `t_dn`) are set by hand from the recorded gear changes.

Use the model directly:

    import torch
    from cwm.model import ChassisModel
    m = ChassisModel('gt3')                       # float64 on the CPU
    s = torch.zeros(1, 18, dtype=torch.float64)   # X, Y, psi, vx, vy, r, 4 wheel speeds, ax_f, ay_f, 4 slips, gear, shift timer
    s[:, 3], s[:, 6:8], s[:, 8:10], s[:, 16] = 50.0, 50.0 / 0.333, 50.0 / 0.353, 5.0
    u = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float64)   # steering-wheel angle [deg], throttle, brake demand
    s = m.step(s, u)                              # 40 ms: ten substeps of 4 ms

## Parameters (`cars/<name>.json`, `params`)

| Name | Meaning |
|---|---|
| `m`, `Iz` | mass [kg], yaw inertia [kg m^2] |
| `L`, `b_frac`, `T` | wheelbase [m], share of the wheelbase between center of gravity and rear axle, track width [m] |
| `Rf`, `Rr`, `Iwf`, `Iwr` | rolling radii [m] and wheel inertias [kg m^2], front and rear |
| `Fz0_*`, `kv2_*` | static wheel load [N] and aerodynamic load per v^2 [N s^2/m^2], per wheel |
| `kax_f/r`, `kay_f/r`, `tau_load` | longitudinal and lateral load transfer [N per m/s^2], load filter time constant [s] |
| `mu0_f/r`, `e_f/r` | peak friction at 3.5 kN and load exponent |
| `kpk_f/r`, `apk_f/r` | peak slip ratio and peak slip angle [deg] |
| `C_f/r`, `lamx_f/r`, `sigma` | shape factor, longitudinal force factor, relaxation length [m] |
| `fall_r` | GT3 only: factor on the loss of rear tire force beyond the peak |
| `c_d`, `crr` | drag [N per (m/s)^2], rolling resistance coefficient |
| `k_sw` | steering ratio (steering-wheel angle / road-wheel angle) |
| `scale_e`, `eta`, `eng_brake`, `rpm_limit` | engine torque scale, driveline efficiency, engine braking at 8,000 rpm [N m], rev limit |
| `Tb_f`, `Tb_r` | maximum brake torque per axle [N m] |
| `k_lsd`, `lsd_preload`, `lsd_ratio` | differential stiffness [N m s/rad], preload [N m], torque-dependent locking |
| `rpm_up`, `rpm_dn`, `rpm_dn_first`, `t_up`, `t_dn` | shift speeds [rpm] (`rpm_dn_first`: shift into first gear, Tatuus only) and torque interruption [s] |

## Comparison with the development code

The experiments of the paper were run with a larger development code base in which cars, circuits and elevation were
set by in-process patches. This release is a rewrite of the configuration used for the first-deployment experiments
(identified model, elevation map, standard randomization). It was compared with the development code on the same inputs:

| Part | Test | Result |
|---|---|---|
| model, map, environment | 6 car-circuit pairs (all 4 cars), 64 cars x 400 decisions with random actions, float64 and float32 on the CPU; state, observation, critic inputs, reward, episode ends, tire quantities with recorded gears | zero difference |
| resets | same seed: start states, map rows and delays of the first reset (CPU) and of the captured step's resets (GPU, 5 car-circuit pairs) | zero difference |
| identification | Miata recordings: gear ratios, the four component fits, three iterations of the joint fit | zero difference |
| evaluation in the model | final controllers of the paper, one per car (GT3 at Monza and Laguna Seca, Miata at Silverstone, Tatuus at Imola, BMW 1M at Spa): lap in the model on the GPU with the captured step | same lap time to the last digit in all five (115.882, 88.482, 174.033, 105.162, 169.793 s) |
| deployment functions | 3,000 recorded telemetry samples -> observation -> actor action; launch rule in 18,000 cases; scripted recording driver | zero difference |
| training | one controller trained from scratch with this code (Tatuus at Imola, full recipe) | see the end of this section |

Training from scratch with this code (Tatuus at Imola, seed 502, 600 updates, 11 minutes on an RTX 4090): final mean
episode return 826 and crash share 0.06, against 755 to 831 and 0.06 to 0.16 for the five runs of the paper; lap in the
model 106.08 s with 31 of 31 randomized cars finishing, against 105.16 s for the paper's controller of the same seed.
The random sequence differs (see below), so the runs are compared as seeds, not digit for digit. The new controller was
not driven in the simulator.

Drive in the simulator with `cwm/drive.py` (GT3 at Monza, the paper's controller of seed 501, automatic gearbox): out-lap
and three flying laps without a reset. Audited lap times 116.948 and 116.840 s; the paper's drive of the same controller
gave 117.032, 117.052 and 117.037 s on another day. The third lap ended the run at the line before the simulator's
timer had updated, so the runner's own record repeats 116.840 s for it; take lap times from the recorded telemetry.
The `record` mode and the other cars and circuits were not driven with this runner.

Deliberate differences from the development code:

- Resets draw one random number fewer (the development code drew a curb grip value that this configuration did not use),
  so a training run with the same seed follows a different random sequence.
- The lap in the model that the trainer logs starts at 0.8 of the car's profile speed, with a 400 s limit, as the
  separate model-lap tool of the development code does. The development trainer's own logged lap always started at
  55 m/s, which suits only the GT3 at Monza.
- The launch rule uses the fitted rear rolling radius of each car. For the GT3 the development runner used a fixed
  0.353 m (fitted value 0.3532 m).
- The scripted recording drives one lap of the circuit per level. The development code drove a fixed 5,755 m.
- Left out: the comparison models (unidentified, datasheet, reduced planar, neural), curb maps, button shifting, gear
  plans, braking modules and policy zones of the GT3 record lap, training with observation delay, fine-tuning from a
  checkpoint.

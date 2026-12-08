# Chassis world model for autonomous racing

This directory implements the chassis world model (CWM) described in Sections II and III of the paper: a physical
four-wheel model of a rear-wheel-drive car, vehicle identification from simulator telemetry, circuit maps, a parallel
training environment, controller training within the model, and deployment in Assetto Corsa through AssettoCorsaGym.

The six principal modules contain approximately 1,900 lines. The model, map, environment, and trainer require only
PyTorch and NumPy.

| File | Paper | Content |
|---|---|---|
| `cwm/model.py` | II-A | `ChassisModel.step`: wheel loads, tire slip, tire forces, body motion, wheels and brakes, engine, differential, and gearbox. `Car`: parameters for one vehicle. |
| `cwm/track.py` | II-C | `Track`: racing line, road edges, curvature, and elevation on a 0.5 m grid, with elevation derived from recorded laps or the simulator's racing-line file. |
| `cwm/env.py` | III | `RacingEnv`: thousands of cars on one GPU; the benchmark's action interface, actuation delay, corridor, reward, resets, and observations; the complete step captured as a CUDA graph. |
| `cwm/identify.py` | II-B | Telemetry conversion, gear-ratio estimation, stage one (component fits), and stage two (joint fitting of 19 parameters). |
| `cwm/train.py` | III | Actor-critic networks, proximal policy optimization using the paper's recipe, and model-based evaluation laps. |
| `cwm/drive.py` | III | Assetto Corsa deployment with the launch rule, plus a scripted driver for recording identification data. |

The `cars/` directory contains the identified parameters for the paper's four vehicles (BMW Z4 GT3, Mazda Miata NA,
Tatuus FA01, and BMW 1M). Two simulator-derived inputs are not bundled: each car's engine torque curve and each
circuit's geometry and elevation. See "Cars" and "Circuit geometry and elevation" below for instructions on supplying
them.

## Requirements

The code requires Python 3.10, PyTorch 2 with CUDA for training, NumPy, SciPy for stage-one identification, and pandas
and pyarrow for telemetry conversion. Simulator deployment additionally requires Assetto Corsa, the AssettoCorsaGym
client (https://github.com/dasGringuen/assetto_corsa_gym, commit ef0fa50 in the paper), and the client's Python
environment.

Vehicles and circuits not bundled with the benchmark require their own configuration entries. For a vehicle, create
`AssettoCorsaConfigs/cars/<car>/` containing `steer_map.csv` (two rows mapping actions -1 and 1 to steering lock in
degrees) and `brake_map.csv`. For a circuit, place `<track>.csv` and `<track>-racing_line.csv` in
`AssettoCorsaConfigs/tracks/` and add an entry to `tracks/config.yaml`. This was necessary for the Tatuus FA01, BMW 1M,
Mugello, and Spa. Running `python -m cwm.track from-ai --maps <benchmark tracks folder>` generates both track files.

## Cars

Before using a file in `cars/`, add the vehicle's engine torque curve as `torque_rpm` (engine speeds) and `torque_nm`
(corresponding full-throttle torque values), following the curve displayed in the simulator's car menu. The model
raises an error if either field is missing. The simulator vehicle identifiers are `bmw_z4_gt3`, `ks_mazda_miata`,
`tatuusfa1`, and `bmw_1m` (the `ac_name` field).

## Circuit geometry and elevation

Place both map files in `maps/`, created alongside `cars/`, or set the `CWM_MAPS` environment variable to another
directory. The paper uses the track names `monza`, `ks_silverstone-gp`, `imola`, `ks_laguna_seca`, `mugello`, and
`spa`.

For geometry, `<track>.csv` contains the racing line and both road edges. Copy it from the benchmark
(`assetto_corsa_gym/AssettoCorsaConfigs/tracks/<track>.csv`) or generate it without driving from the simulator's
racing-line file. The latter method also writes the elevation file:

    python -m cwm.track from-ai --ai <game>/content/tracks/mugello/ai/fast_lane.ai --name mugello --maps maps

Elevation is stored in `height_<track>.npz`. For Mugello and Spa, the paper used racing-line files as shown above;
for Monza, Silverstone, Imola, and Laguna Seca, it used recorded laps (see "Use" for recording and conversion):

    python -m cwm.track height --track ks_laguna_seca --data laps/*.npz --out maps/height_ks_laguna_seca.npz

If no elevation file is supplied, the map is flat; the paper's controllers were trained with elevation.

## Use

Train a controller within the model (approximately 157 million controller decisions, with no simulator interaction):

    python -m cwm.train --car miata --track ks_silverstone-gp --seed 501 --out runs/miata_silverstone_s501

Deploy the trained controller in the simulator (three flying laps, with at most four resets):

    python -m cwm.drive run --client <benchmark dir> --config <benchmark yml> --car miata --track ks_silverstone-gp \
        --ckpt runs/miata_silverstone_s501/final.pt --out drives/miata_silverstone_s501

To identify a new vehicle, begin with a copy of an existing car file. Supply its published mass, wheelbase, track
width, and torque curve, together with approximate initial values for the remaining parameters:

    python -m cwm.drive record --client <dir> --config <yml> --car mycar.json --track monza --levels 5,6,7,8,9,10 --out rec
    python -m cwm.identify convert rec --out laps
    python -m cwm.identify gears      --car mycar.json   --data laps/*.npz --min_v 10 --out_car mycar_1.json
    python -m cwm.identify components --car mycar_1.json --data laps/*.npz --out_car mycar_2.json
    python -m cwm.identify joint      --car mycar_2.json --train laps/a*.npz --val laps/b*.npz --iters 100 --out fit --out_car mycar_3.json

Set shift speeds and durations (`rpm_up`, `rpm_dn`, `t_up`, and `t_dn`) manually from the recorded gear changes.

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

The paper's experiments used a larger development codebase in which vehicles, circuits, and elevation were configured
through in-process patches. This release reimplements the configuration used for the first-deployment experiments:
the identified model, elevation maps, and standard randomization. The two implementations were compared using
identical inputs:

| Part | Test | Result |
|---|---|---|
| model, map, environment | 6 car-circuit pairs (all 4 cars), 64 cars x 400 decisions with random actions, float64 and float32 on the CPU; state, observation, critic inputs, reward, episode ends, tire quantities with recorded gears | zero difference |
| resets | same seed: start states, map rows and delays of the first reset (CPU) and of the captured step's resets (GPU, 5 car-circuit pairs) | zero difference |
| identification | Miata recordings: gear ratios, the four component fits, three iterations of the joint fit | zero difference |
| evaluation in the model | final controllers of the paper, one per car (GT3 at Monza and Laguna Seca, Miata at Silverstone, Tatuus at Imola, BMW 1M at Spa): lap in the model on the GPU with the captured step | same lap time to the last digit in all five (115.882, 88.482, 174.033, 105.162, 169.793 s) |
| deployment functions | 3,000 recorded telemetry samples -> observation -> actor action; launch rule in 18,000 cases; scripted recording driver | zero difference |
| training | one controller trained from scratch with this code (Tatuus at Imola, full recipe) | see the end of this section |

A controller trained from scratch with this release (Tatuus at Imola, seed 502, 600 updates, 11 minutes on an RTX
4090) achieved a final mean episode return of 826 and a crash share of 0.06, compared with ranges of 755 to 831 and
0.06 to 0.16, respectively, for the paper's five runs. Its model lap time was 106.08 s, with 31 of 31 randomized cars finishing,
compared with 105.16 s for the paper's controller using the same seed. Because the random sequences differ (see
below), these runs are compared as independent seeds rather than digit for digit. The new controller was not deployed
in the simulator.

Using `cwm/drive.py`, we deployed the paper's seed-501 GT3 controller at Monza with the automatic gearbox. It completed
an out-lap and three flying laps without a reset, with audited lap times of 116.948 and 116.840 s. The paper's drive of
the same controller on another day produced 117.032, 117.052, and 117.037 s. The third lap ended at the line before
the simulator's timer updated, so the runner's own record repeats 116.840 s for that lap; lap times should therefore
be taken from the recorded telemetry. This runner was not used to test `record` mode or the other vehicles and
circuits.

Intentional differences from the development code:

- Each reset draws one fewer random number because the development code sampled a curb-grip value unused in this
  configuration. Consequently, identical seeds produce different random sequences.
- The trainer's logged model lap starts at 0.8 times the vehicle's profile speed and has a 400 s limit, matching the
  development code's separate model-lap tool. The development trainer instead started its logged lap at 55 m/s, which
  was suitable only for the GT3 at Monza.
- The launch rule uses each vehicle's fitted rear rolling radius. The development runner used a fixed 0.353 m for the
  GT3, compared with the fitted value of 0.3532 m.
- Scripted recording covers one circuit lap per level rather than the development code's fixed distance of 5,755 m.
- This release omits the comparison models (unidentified, datasheet, reduced planar, and neural), curb maps, button
  shifting, gear plans, braking modules and policy zones used for the GT3 record lap, observation-delay training, and
  checkpoint fine-tuning.

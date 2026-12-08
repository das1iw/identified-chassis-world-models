"""Drive in Assetto Corsa through the AssettoCorsaGym benchmark: deploy a trained controller, or record identification data.

Needs the benchmark's client checkout (https://github.com/dasGringuen/assetto_corsa_gym), its Python environment and
the simulator running with the car and circuit loaded. --client is the folder that contains assetto_corsa_gym/ and
--config a benchmark configuration file (25 Hz, relative actions for `run`).

  python -m cwm.drive run    --client <dir> --config <yml> --car miata --track ks_silverstone-gp --ckpt runs/x/final.pt --laps 3 --out drives/x
  python -m cwm.drive record --client <dir> --config <yml> --car miata --track monza --levels 6,7,8,9,10,11 --out rec/miata

run. Direct deployment, no adaptation: every 40 ms the simulator's telemetry is written into a one-car copy of the
training environment, so the observation is computed by the same code as in training, and the actor's increments are
sent through the benchmark's virtual joystick. The simulator operates the gearbox. After a start or reset a launch rule
brings the car from rest to launch_v. A car with three tires off the road is reset in place and the reset is counted.

record. A scripted driver follows the racing line (pure pursuit, curvature speed profile) for one lap per level of
lateral acceleration, with a weave on straights, small random variations in steering and throttle, and brake pulses;
it also limits pedal input when the simulator reports high slip.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch  # noqa: F401  (must be imported before the benchmark loads its joystick library)

from .env import RacingEnv, EnvConfig
from .model import Car, G0
from .track import Track, speed_profile
from .train import load_policy

W = ['fl', 'fr', 'rl', 'rr']
PEDAL_STEP = 12.0 * 0.04          # the benchmark's pedal rate limit per decision, normalized units


def make_game(client, config, car, track, out, **overrides):
    """The benchmark environment for this car and circuit."""
    client = Path(client)
    sys.path[:0] = [str(client / 'assetto_corsa_gym'), str(client)]
    from omegaconf import OmegaConf
    import AssettoCorsaEnv.assettoCorsa as assettoCorsa
    cfg = OmegaConf.load(config)
    cfg.AssettoCorsa.car, cfg.AssettoCorsa.track = car.ac_name, track
    for k, v in overrides.items():
        cfg.AssettoCorsa[k] = v
    if track != 'monza':             # the benchmark ships an occupancy grid for Monza only; the runner does not use that channel
        from AssettoCorsaEnv import track as GymTrack

        class NoGrid:
            def __init__(self, track_grid_file=None, torch_device=None):
                pass

            def is_inside_grid(self, point):
                return np.array(1.0)
        GymTrack.TrackOccupancyGrid = NoGrid
    return assettoCorsa.make_ac_env(cfg=cfg, work_dir=str(out))


# ====================================================================== deployment
def fill_state(menv, st):
    """Simulator telemetry -> model state of the one-car environment, and its row on the map."""
    s = menv.state
    s[0, 0] = st['world_position_x']; s[0, 1] = st['world_position_y']; s[0, 2] = st['yaw']
    s[0, 3] = st['local_velocity_x']; s[0, 4] = st['local_velocity_y']; s[0, 5] = st['angular_velocity_y']
    for k, w in enumerate(W):
        s[0, 6 + k] = st['wheel_speed_' + w]
        s[0, 12 + k] = -math.tan(math.radians(max(-60.0, min(60.0, st['SlipAngle_' + w]))))
    s[0, 10] = st['accelY'] * G0
    s[0, 11] = st['accelX'] * G0
    s[0, 16] = max(2.0, float(st['actualGear']))
    j, along, n = menv.project(s[:, 0], s[:, 1], menv.idx)
    if float(torch.hypot(along, n).max()) > 15.0:      # lost the local row (after a reset): search the whole map
        _, _, jg = menv.track.project(np.array([[float(s[0, 0]), float(s[0, 1])]]))
        menv.idx[:] = int(jg[0])
        j, along, n = menv.project(s[:, 0], s[:, 1], menv.idx)
    menv.idx = j


def launch_limit(a, st, cur_abs, v, steer_step, r_rear, brake_off=True):
    """Launch rule for standing starts, from wheel speeds and the gear only. The wheel is held straight until the car
    rolls at 3 m/s; in neutral the throttle is floored so that the gearbox engages first gear; in gear the throttle
    drops by 0.25 per decision while the rear slip ratio exceeds 0.12 and otherwise follows the actor, rising by at
    most 0.1 per decision. Below 3 m/s the brake is released."""
    a = a.copy()
    if v < 3.0:
        a[0] = float(np.clip(-float(cur_abs[0]) / steer_step, -1.0, 1.0))
    thr_cur = 0.5 * (float(cur_abs[1]) + 1.0)
    thr_pol = min(1.0, max(0.0, thr_cur + 0.5 * a[1] * PEDAL_STEP))
    om = 0.5 * (float(st['wheel_speed_rl']) + float(st['wheel_speed_rr']))
    kappa = (om * r_rear - v) / max(v, 3.0)
    if int(st['actualGear']) <= 1:
        thr_t = 1.0
    elif kappa > 0.12:
        thr_t = max(0.0, thr_cur - 0.25)
    else:
        thr_t = min(thr_pol, thr_cur + 0.1)
    a[1] = float(np.clip(((2.0 * thr_t - 1.0) - float(cur_abs[1])) / PEDAL_STEP, -1.0, 1.0))
    if brake_off and v < 3.0:
        a[2] = -1.0
    return a


def run(a):
    car = Car(a.car)
    if a.params:
        car = car.with_params(json.loads(Path(a.params).read_text()))
    torch.set_num_threads(1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    net, ck = load_policy(a.ckpt)
    assert ck['obs_dim'] in (45, 49), 'unknown observation layout'
    track = Track(a.track, maps_dir=a.maps, height=None)       # the observation does not use elevation
    menv = RacingEnv(car, track, 1, EnvConfig(random_start=False, delay_substeps=(0, 0), obs_slip=ck['obs_dim'] == 49), device='cpu')
    steer_step, r_rear = car.steer_rate_norm * 0.04, car.params['Rr']
    env = make_game(a.client, a.config, car, a.track, out, max_episode_py_time=a.max_time + 60)
    env.reset()
    st = env.state
    menv.idx[:] = int(track.project(np.array([[st['world_position_x'], st['world_position_y']]]))[2][0])
    t0 = time.perf_counter()
    laps, resets, offs, lat_ms = [], 0, [], []
    last_lap_count, prev_a, inv_flag, tyres_out_lap = int(st['LapCount']), np.zeros(3), 0, 0
    launch, launch_steps, hold_steps, last_engaged, finish_reason = True, 0, 0, None, 'max_time'
    try:
        while time.perf_counter() - t0 < a.max_time:
            st = env.state
            tic = time.perf_counter()
            fill_state(menv, st)
            g_ac = int(st['actualGear'])
            if g_ac >= 2:
                last_engaged = g_ac
            elif last_engaged is not None and float(st['speed']) > 5.0:
                menv.state[0, 16] = float(last_engaged)        # during a shift the simulator reports neutral: show the last gear, as the model does
                hold_steps += 1
            menv.abs[0] = torch.as_tensor(env.current_actions, dtype=menv.dtype)
            menv.prev_a[0] = torch.as_tensor(prev_a, dtype=menv.dtype)
            with torch.no_grad():
                act = net.act(menv.obs(), deterministic=True)[0].clamp(-1, 1).numpy().astype(np.float64)
            if launch:
                v = float(st['speed'])
                if v > a.launch_v:
                    launch = False
                else:
                    act = launch_limit(act, st, env.current_actions, v, steer_step, r_rear)
                    launch_steps += 1
            lat_ms.append(1000 * (time.perf_counter() - tic))
            _, _, done, _ = env.step(act)
            prev_a = act
            st = env.state
            inv_flag = max(inv_flag, int(st['LapInvalidated']))
            failed = bool(done) or int(st['numberOfTyresOut']) > 2
            tyres_out_lap = max(tyres_out_lap, int(st['numberOfTyresOut']))
            lc = int(st['LapCount'])
            laps_reached = False
            if lc > last_lap_count:                 # the first crossing ends the out-lap; the next ones are flying laps
                laps.append(dict(lap=lc, time_s=st['iLastTime'] / 1000.0, invalidated_during=inv_flag, resets_so_far=resets, failed_at_crossing=int(failed), tyres_out_max=tyres_out_lap))
                print(json.dumps(laps[-1]), flush=True)
                last_lap_count, inv_flag, tyres_out_lap = lc, int(st['LapInvalidated']), int(st['numberOfTyresOut'])
                laps_reached = len(laps) >= a.laps + 1
            if failed:
                resets += 1
                offs.append(dict(s=float(track.s[int(menv.idx[0])]), t=round(time.perf_counter() - t0, 1)))
                print(json.dumps(dict(reset=resets, at=offs[-1])), flush=True)
                if resets > a.max_resets:
                    finish_reason = 'max_resets'
                    break
                if laps_reached:
                    finish_reason = 'laps_done'
                    break
                env.reset()
                prev_a, launch = np.zeros(3), True
                st = env.state
                menv.idx[:] = int(track.project(np.array([[st['world_position_x'], st['world_position_y']]]))[2][0])
                last_lap_count, tyres_out_lap = int(st['LapCount']), 0
            elif laps_reached:
                finish_reason = 'laps_done'
                break
    except BaseException:
        finish_reason = 'exception'
        raise
    finally:
        env.end()
        summary = dict(laps=laps, resets=resets, off_track=offs, wall_s=round(time.perf_counter() - t0, 1), finish_reason=finish_reason, launch_steps=launch_steps,
                       gear_hold_steps=hold_steps, policy_ms_median=float(np.median(lat_ms)) if lat_ms else None, policy_ms_p99=float(np.percentile(lat_ms, 99)) if lat_ms else None,
                       ckpt=str(a.ckpt), car=car.name, track=a.track)
        (out / 'run_summary.json').write_text(json.dumps(summary, indent=1))
        print(json.dumps(summary), flush=True)


# ====================================================================== scripted recording
class ScriptedDriver:
    def __init__(self, track, car, level, seed, a_acc=6.0, v_cap=80.0):
        self.tr, self.car = track, car
        self.rng = np.random.default_rng(seed)
        self.v_ref = speed_profile(track, a_lat=level, a_brake=0.8 * level, a_acc=a_acc, v_cap=v_cap)   # braking planned at 0.8 of the level
        self.s, self.i_int = None, 0.0
        self.weave_phase = self.rng.uniform(0, 2 * np.pi)
        self.dither = np.zeros(3)
        self.pulse_t, self.prev_straight = -100.0, False

    def act(self, st, t):
        """Absolute action (steering, throttle, brake in the benchmark's units) from the telemetry at time t."""
        tr, car = self.tr, self.car
        xy = np.array([[st['world_position_x'], st['world_position_y']]])
        s, n, _ = tr.project(xy, None if self.s is None else np.array([self.s]))
        self.s = float(s[0])
        v = max(float(st['local_velocity_x']), 0.5)
        straight = np.abs(tr.at(self.s + np.arange(0, 150, 10))['kappa']).max() < 0.0035
        n_off = 1.8 * np.sin(0.3 * t + self.weave_phase) if straight else 0.0          # slow weave on straights
        Ld = float(np.clip(0.75 * v, 9.0, 35.0))                                       # pure pursuit toward a point Ld ahead
        tgt = tr.at(self.s + Ld)
        p = tgt['xy'] + n_off * np.array([-np.sin(tgt['psi']), np.cos(tgt['psi'])])
        alpha = np.arctan2(p[1] - xy[0, 1], p[0] - xy[0, 0]) - float(st['yaw'])
        alpha = (alpha + np.pi) % (2 * np.pi) - np.pi
        delta = np.arctan2(2 * car.wheelbase * np.sin(alpha), Ld)
        delta += 0.08 * (v * float(tr.at(self.s + 0.3 * v)['kappa']) - float(st['angular_velocity_y']))   # yaw damping
        sw_deg = -np.degrees(delta) * car.params['k_sw']
        v_tgt = float(np.interp(self.s + v * 0.8, tr.s, self.v_ref, period=tr.length))                   # speed with preview
        v_tgt = min(v_tgt, float(np.interp(self.s + v * 0.2, tr.s, self.v_ref, period=tr.length)))
        e = v_tgt - v
        if e > -0.5:
            self.i_int = np.clip(self.i_int + 0.03 * e, -0.2, 0.5)
            thr, brk = float(np.clip(0.2 * e + self.i_int + 0.2, 0, 1)), 0.0
        else:
            self.i_int = 0.0
            thr, brk = 0.0, float(np.clip(-0.3 * e, 0, 1))
        if straight and not self.prev_straight and v > 35 and self.rng.random() < 0.7:               # one brake pulse on most straights
            self.pulse_t = t + self.rng.uniform(0.5, 2.0)
            self.pulse_amp = float(self.rng.uniform(0.3, 0.9))
        self.prev_straight = straight
        if 0 <= t - self.pulse_t < 0.6:
            thr, brk = 0.0, max(brk, self.pulse_amp)
        sr_r = max(float(st['tyre_slip_ratio_rl']), float(st['tyre_slip_ratio_rr']))                   # pedal limits at high reported slip
        sa_r = max(abs(float(st['SlipAngle_rl'])), abs(float(st['SlipAngle_rr'])))
        thr *= float(np.clip(1.0 - (sr_r - 0.06) / 0.06, 0.0, 1.0))
        thr *= float(np.clip(1.0 - (sa_r - 5.0) / 3.0, 0.0, 1.0))
        thr = min(thr, float(np.clip(1.25 - abs(sw_deg) / 160.0, 0.15, 1.0)))
        sr_f = min(float(st['tyre_slip_ratio_fl']), float(st['tyre_slip_ratio_fr']))
        brk *= float(np.clip(1.0 - (-sr_f - 0.10) / 0.08, 0.3, 1.0))
        self.dither = 0.9 * self.dither + 0.1 * self.rng.normal(size=3)                                # small random variations
        sw_deg += (5.0 if straight else 1.5) * self.dither[0]
        if straight and brk == 0.0:
            thr = float(np.clip(thr + 0.12 * self.dither[1], 0, 1))
        steer_norm = float(np.clip(sw_deg / car.steer_deg_per_unit, -car.steer_max_norm, car.steer_max_norm))
        brake_raw = brk ** (1.0 / 2.4) if brk > 0 else 0.0
        return np.array([steer_norm, 2 * thr - 1, 2 * brake_raw - 1]), dict(s=self.s, n=float(n[0]), v_tgt=v_tgt)


def record(a):
    car = Car(a.car)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    track = Track(a.track, maps_dir=a.maps, height=None)
    env = make_game(a.client, a.config, car, a.track, out, use_relative_actions=False, max_episode_py_time=1200.0,
                    enable_out_of_track_termination=False, enable_low_speed_termination=False)
    log = []
    try:
        for li, level in enumerate([float(x) for x in a.levels.split(',')]):
            drv = ScriptedDriver(track, car, level, a.seed + li, a.a_acc, a.v_cap)
            env.reset()
            t0 = time.perf_counter()
            progress, resets, last_s, steps = 0.0, 0, None, 0
            while progress < track.length and resets <= a.max_resets and time.perf_counter() - t0 < a.max_s:
                act, info = drv.act(env.state, time.perf_counter() - t0)
                env.step(act)
                steps += 1
                if last_s is not None:
                    progress += max((info['s'] - last_s + track.length / 2) % track.length - track.length / 2, -5.0)
                last_s = info['s']
                if env.state['numberOfTyresOut'] > 2:       # three tires off the road: reset in place
                    resets += 1
                    env.reset()
                    drv.s, drv.i_int, last_s = None, 0.0, None
            log.append(dict(level=level, progress_m=round(progress), steps=steps, resets=resets, wall_s=round(time.perf_counter() - t0, 1)))
            print(json.dumps(log[-1]), flush=True)
    finally:
        env.end()
        (out / 'record_log.json').write_text(json.dumps(log, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'record'])
    ap.add_argument('--client', required=True); ap.add_argument('--config', required=True)
    ap.add_argument('--car', required=True); ap.add_argument('--track', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--maps', default=None); ap.add_argument('--params', default='')
    ap.add_argument('--ckpt', default=''); ap.add_argument('--laps', type=int, default=3); ap.add_argument('--max_resets', type=int, default=4)
    ap.add_argument('--max_time', type=float, default=900.0); ap.add_argument('--launch_v', type=float, default=20.0)
    ap.add_argument('--levels', default='6,7,8,9,10,11'); ap.add_argument('--seed', type=int, default=3230); ap.add_argument('--max_s', type=float, default=400.0)
    ap.add_argument('--a_acc', type=float, default=6.0, help='acceleration of the speed profile, about the car\'s full-throttle level')
    ap.add_argument('--v_cap', type=float, default=80.0, help='top speed of the speed profile [m/s]')
    a = ap.parse_args(argv)
    (run if a.cmd == 'run' else record)(a)


if __name__ == '__main__':
    main()

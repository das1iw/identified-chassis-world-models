"""Build the parameter set of a car from recorded driving in the target simulator (Section II-B).

  convert     AssettoCorsaGym episode files (parquet) -> one .npz per episode in SI units and the model's sign conventions
  gears       gear ratios (median engine speed / rear wheel speed) and observed shift speeds
  components  stage one: each component against the channel that measures it
              (steering ratio, slip scales, friction law, load coefficients)
  joint       stage two: the remaining 19 parameters fitted jointly by replaying recorded commands through the model

  python -m cwm.identify convert <episode folders> --out laps/
  python -m cwm.identify gears      --car mycar.json --data laps/*.npz --min_v 10 --out_car mycar_1.json
  python -m cwm.identify components --car mycar_1.json --data laps/*.npz --out_car mycar_2.json
  python -m cwm.identify joint      --car mycar_2.json --train laps/a*.npz --val laps/b*.npz --iters 100 --out_car mycar_3.json

The tire and load channels of the simulator (wheel load, slip angle, slip ratio, normalized slip, current peak friction)
are used as fitting targets only. No controller input depends on them.

Telemetry conventions (checked with a steering probe): local_velocity_x is forward-positive and local_velocity_y is
left-positive; accelY and accelX are longitudinal and lateral acceleration in g, respectively (forward- and
left-positive); angular_velocity_y is the yaw rate, counter-clockwise positive; steerAngle > 0 turns the car to the
RIGHT; brakeStatus is the pedal after the simulator's power of 2.4.
"""
import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np
import torch

from .model import ChassisModel, Car, G0

W = ['fl', 'fr', 'rl', 'rr']

# ====================================================================== telemetry conversion
SCALAR = {
    't_ac': 'timestamp_ac', 'steps': 'steps', 'lap_time_ms': 'currentTime', 'X': 'world_position_x', 'Y': 'world_position_y', 'Z': 'world_position_z',
    'yaw_ac': 'yaw', 'pitch': 'pitch', 'roll': 'roll', 'vx': 'local_velocity_x', 'vy': 'local_velocity_y', 'vz': 'local_velocity_z',
    'r': 'angular_velocity_y', 'speed': 'speed', 'steer_sw_deg': 'steerAngle', 'throttle': 'accStatus', 'brake': 'brakeStatus', 'gear': 'actualGear',
    'rpm': 'RPM', 'tyres_out': 'numberOfTyresOut', 'lap_count': 'LapCount', 'lap_invalid': 'LapInvalidated', 'last_lap_ms': 'iLastTime',
}
PER_WHEEL = {'omega': 'wheel_speed_{w}', 'load': '{w}_wheel_load', 'slip_angle_deg': 'SlipAngle_{w}', 'slip_ratio': 'tyre_slip_ratio_{w}', 'Dy': 'Dy_{w}',
             'tyre_core_temp': '{w}_tire_temperature_core'}
PER_WHEEL_VECTOR = {'NdSlip': 'NdSlip'}


def convert(path):
    import pandas as pd
    df = pd.read_parquet(path)
    out = {name: df[col].astype(float).to_numpy() for name, col in SCALAR.items() if col in df.columns}
    out['ax'] = df['accelY'].astype(float).to_numpy() * G0   # longitudinal, forward-positive
    out['ay'] = df['accelX'].astype(float).to_numpy() * G0   # lateral, left-positive
    for name, pat in PER_WHEEL.items():
        for w in W:
            if pat.format(w=w) in df.columns:
                out[f'{name}_{w}'] = df[pat.format(w=w)].astype(float).to_numpy()
    for name, col in PER_WHEEL_VECTOR.items():
        if col in df.columns:
            arr = np.stack([np.asarray(v, dtype=float) for v in df[col].to_numpy()])
            for i, w in enumerate(W):
                out[f'{name}_{w}'] = arr[:, i]
    return out


# ====================================================================== gear ratios
def gears(files, v_min=0.0):
    """Ratio per gear index from samples with open throttle, rear slip ratio below 0.03 and speed above v_min (at launch
    the clutch slips and the ratio reads high). Also the engine speeds at which the recorded shifts happened."""
    pool, rpm_up, rpm_dn = {}, [], []
    for f in files:
        d = np.load(f)
        g, rpm, wr = d['gear'], d['rpm'], 0.5 * (d['omega_rl'] + d['omega_rr'])
        for k in np.unique(g):
            if k < 2:
                continue
            m = (g == k) & (np.abs(wr) > 5) & (d['throttle'] > 0.5) & (np.abs(d['slip_ratio_rl']) < 0.03) & (np.abs(d['slip_ratio_rr']) < 0.03) & (d['speed'] > v_min)
            pool.setdefault(int(k), []).append(rpm[m] * 2 * np.pi / 60 / np.abs(wr[m]))
        eng = g.copy()                      # a shift is a change of the engaged gear, across the neutral samples
        for i in range(1, len(eng)):
            if eng[i] < 2:
                eng[i] = eng[i - 1]
        for i in np.where(np.diff(eng) != 0)[0]:
            if eng[i] >= 2:
                (rpm_up if eng[i + 1] > eng[i] else rpm_dn).append(float(rpm[max(i - 1, 0)]))
    ratio = {k: float(np.median(np.concatenate(v))) for k, v in pool.items() if sum(len(x) for x in v) >= 20}
    return ratio, dict(rpm_up_median=float(np.median(rpm_up)) if rpm_up else None, rpm_dn_median=float(np.median(rpm_dn)) if rpm_dn else None,
                       samples={k: int(sum(len(x) for x in v)) for k, v in pool.items()})


# ====================================================================== stage one: components
def lowpass(x, tau, dt=0.04):
    if tau <= 0:
        return x.copy()
    a = dt / (tau + dt)
    y = np.empty_like(x)
    y[0] = x[0]
    for i in range(1, len(x)):
        y[i] = y[i - 1] + a * (x[i] - y[i - 1])
    return y


def load_all(files):
    """Recordings with the tire channels; samples above 10 m/s with all tires on the road."""
    out = []
    for f in files:
        d = dict(np.load(f))
        if 'Dy_fl' in d:
            d['_ok'] = (d['speed'] > 10) & (d['tyres_out'] == 0) & np.isfinite(d['vx'])
            out.append(d)
    return out


def fit_steering(data, L, b_frac, T, ay_gate=8.0):
    """Steering ratio. Road-wheel angle = direction of travel of the front axle minus the reported front slip angle,
    regressed on the steering-wheel angle through the origin, at lateral acceleration above ay_gate."""
    a = (1 - b_frac) * L
    Y, X = [], []
    for d in data:
        vx, vy, r, st = d['vx'], d['vy'], d['r'], d['steer_sw_deg']
        al, ar = d['slip_angle_deg_fl'], d['slip_angle_deg_fr']
        with np.errstate(all='ignore'):
            yl = -al - np.degrees((vy + a * r) / (vx - r * T / 2))
            yr = -ar - np.degrees((vy + a * r) / (vx + r * T / 2))
        ok = d['_ok'] & (vx > 15) & (np.abs(st) > 3) & (np.abs(st) < 150) & (np.abs(al) < 5) & (np.abs(ar) < 5) & \
            (np.abs(d['ay'] * 8.0 / ay_gate) > 8) & np.isfinite(yl) & np.isfinite(yr)
        Y.append(0.5 * (yl + yr)[ok]); X.append(st[ok])
    Y, X = np.concatenate(Y), np.concatenate(X)
    c = np.sum(X * Y) / np.sum(X * X)
    res = Y - c * X
    return float(1 / c), dict(n=int(len(Y)), R2=float(1 - res.var() / Y.var()), resid_std_deg=float(res.std()))


def fit_ndslip(data):
    """Peak slip ratio and peak slip angle per axle: the model's combined slip against the simulator's normalized slip."""
    from scipy.optimize import least_squares
    out, stats = {}, {}
    for axle, ws in (('f', ['fl', 'fr']), ('r', ['rl', 'rr'])):
        K, A, N = [], [], []
        for d in data:
            for w in ws:
                nd = d['NdSlip_' + w]
                m = d['_ok'] & np.isfinite(nd) & (nd < 3)
                K.append(d['slip_ratio_' + w][m]); A.append(d['slip_angle_deg_' + w][m]); N.append(nd[m])
        K, A, N = map(np.concatenate, (K, A, N))
        res = lambda p: np.sqrt((K / p[0]) ** 2 + (np.tan(np.radians(A)) / np.tan(np.radians(p[1]))) ** 2) - N
        sol = least_squares(res, [0.1, 6.0])
        r = res(sol.x)
        out['kpk_' + axle], out['apk_' + axle] = float(sol.x[0]), float(sol.x[1])
        stats[axle] = dict(n=int(len(N)), R2=float(1 - r.var() / N.var()))
    return out, stats


def fit_mu(data, temp_c=75.0):
    """Friction law per axle: log of the reported peak friction on log load (1.5-9 kN) and a quadratic in tire core
    temperature; mu0 is the value at 3.5 kN and temp_c, e the load exponent."""
    out, stats = {}, {}
    for axle, ws in (('f', ['fl', 'fr']), ('r', ['rl', 'rr'])):
        Fz, Dy, Tc = [], [], []
        for d in data:
            for w in ws:
                m = d['_ok'] & (d['load_' + w] > 1500) & (d['load_' + w] < 9000) & np.isfinite(d['Dy_' + w])
                Fz.append(d['load_' + w][m]); Dy.append(d['Dy_' + w][m]); Tc.append(d['tyre_core_temp_' + w][m])
        Fz, Dy, Tc = map(np.concatenate, (Fz, Dy, Tc))
        A = np.stack([np.ones(len(Fz)), np.log(Fz / 3500), Tc - 80, (Tc - 80) ** 2], 1)
        c, *_ = np.linalg.lstsq(A, np.log(Dy), rcond=None)
        res = np.log(Dy) - A @ c
        dT = temp_c - 80
        out['mu0_' + axle] = float(np.exp(c[0] + c[2] * dT + c[3] * dT * dT))
        out['e_' + axle] = float(c[1])
        stats[axle] = dict(n=int(len(Fz)), resid_std_log=float(res.std()), core_temp_p5_p50_p95=[float(x) for x in np.percentile(Tc, [5, 50, 95])])
    return out, stats


def fit_loads(data, taus=(0.0, 0.02, 0.04, 0.06, 0.08, 0.12)):
    """Load coefficients of Eq. (1) per axle: wheel loads on a constant, v^2 and the filtered accelerations (one kax and
    kay per axle); the filter time constant is the candidate with the smallest residual."""
    best = None
    for tau in taus:
        rows = {w: [] for w in W}
        for d in data:
            axf, ayf = lowpass(d['ax'], tau), lowpass(d['ay'], tau)
            v2 = d['vx'] ** 2 + d['vy'] ** 2
            m = d['_ok'] & (np.abs(d['ax']) < 25) & (np.abs(d['ay']) < 25)
            for w in W:
                rows[w].append(np.stack([v2[m], axf[m], ayf[m], d['load_' + w][m]], 1))
        params, sse, n = {}, 0.0, 0
        for axle, ws, sgn in (('f', ['fl', 'fr'], [-1, 1]), ('r', ['rl', 'rr'], [-1, 1])):
            R = [np.concatenate(rows[w]) for w in ws]
            nA, nB = len(R[0]), len(R[1])       # unknowns: Fz0 left, Fz0 right, kv2 left, kv2 right, kax, kay
            A = np.zeros((nA + nB, 6)); y = np.zeros(nA + nB)
            for k, (Rw, s) in enumerate(zip(R, sgn)):
                sl = slice(0, nA) if k == 0 else slice(nA, nA + nB)
                A[sl, k] = 1.0
                A[sl, 2 + k] = Rw[:, 0]
                A[sl, 4] = Rw[:, 1]
                A[sl, 5] = s * Rw[:, 2]
                y[sl] = Rw[:, 3]
            c, *_ = np.linalg.lstsq(A, y, rcond=None)
            res = y - A @ c
            sse += float((res ** 2).sum()); n += len(y)
            params['Fz0_' + ws[0]], params['Fz0_' + ws[1]] = float(c[0]), float(c[1])
            params['kv2_' + ws[0]], params['kv2_' + ws[1]] = float(c[2]), float(c[3])
            params['kax_' + axle], params['kay_' + axle] = float(c[4]), float(c[5])
        rms = (sse / n) ** 0.5
        if best is None or rms < best[1]:
            best = (tau, rms, params)
    tau, rms, params = best
    params['tau_load'] = max(tau, 0.005)
    return params, dict(rms_N=rms, tau=tau)


def components(files, params, temp_c=75.0, ay_gate=8.0):
    """Stage one. Returns the parameter set with the fitted components and the statistics of every fit."""
    data = load_all(files)
    p, rec = dict(params), dict(n_files=len(data), temp_c=temp_c, ay_gate=ay_gate)
    p['k_sw'], rec['steering'] = fit_steering(data, p['L'], p['b_frac'], p['T'], ay_gate)
    for fit in (fit_ndslip, lambda d: fit_mu(d, temp_c), fit_loads):
        upd, st = fit(data)
        p.update(upd); rec.setdefault('fits', []).append(st)
    return p, rec


# ====================================================================== stage two: joint fit
LEARN = 'Iz,Rf,Rr,Iwf,Iwr,C_f,C_r,lamx_f,lamx_r,sigma,crr,c_d,scale_e,eng_brake,Tb_f,Tb_r,k_lsd,lsd_ratio,lsd_preload'
BOUNDS = dict(   # generic search ranges; a car file may narrow or move them ('bounds')
    Iz=(1200, 3000), Rf=(0.31, 0.35), Rr=(0.32, 0.365), Iwf=(0.5, 3.0), Iwr=(0.5, 3.5),
    mu0_f=(1.1, 2.6), mu0_r=(1.1, 2.6), e_f=(-0.35, 0.0), e_r=(-0.35, 0.0), apk_f=(2.5, 10.0), apk_r=(2.5, 10.0),
    kpk_f=(0.04, 0.2), kpk_r=(0.05, 0.25), C_f=(1.1, 2.6), C_r=(1.1, 2.6), lamx_f=(0.7, 1.3), lamx_r=(0.7, 1.3),
    sigma=(0.05, 1.0), crr=(0.0, 0.03), c_d=(0.35, 0.8), k_sw=(14.0, 21.0), scale_e=(0.5, 1.0),
    eng_brake=(0.0, 120.0), Tb_f=(1000, 9000), Tb_r=(500, 7000), k_lsd=(5.0, 400.0), lsd_ratio=(0.0, 1.0),
    lsd_preload=(0.0, 600.0), tau_load=(0.005, 0.15),
    kv2_fl=(0.15, 0.6), kv2_fr=(0.15, 0.6), kv2_rl=(0.2, 0.7), kv2_rr=(0.2, 0.7),
    kax_f=(-160, -50), kax_r=(50, 160), kay_f=(80, 260), kay_r=(60, 220),
)


class BoundedModel(torch.nn.Module):
    """The model with the learned parameters mapped through a sigmoid onto their search ranges."""

    def __init__(self, car, names, bounds, dtype, device):
        super().__init__()
        self.names, self.base = names, dict(car.params)
        lo = torch.tensor([bounds[k][0] for k in names], dtype=dtype, device=device)
        hi = torch.tensor([bounds[k][1] for k in names], dtype=dtype, device=device)
        x0 = torch.tensor([self.base[k] for k in names], dtype=dtype, device=device)
        frac = ((x0 - lo) / (hi - lo)).clamp(0.02, 0.98)
        self.z = torch.nn.Parameter(torch.log(frac / (1 - frac)))
        self.lo, self.hi = lo, hi
        self.model = ChassisModel(car, dtype=dtype, device=device)

    def apply(self):
        vals = self.lo + (self.hi - self.lo) * torch.sigmoid(self.z)
        for k, v in zip(self.names, vals):
            self.model.p[k] = v
        return {k: float(v) for k, v in zip(self.names, vals.detach())}


def load_windows(files, H, stride, min_speed=8.0):
    """Windows of H decisions without resets, position jumps, standstill or three tires off the road."""
    data, wins = [], []
    for fi, f in enumerate(files):
        d = dict(np.load(f))
        n = len(d['vx'])
        jump = np.zeros(n, bool)
        dpos = np.hypot(np.diff(d['X']), np.diff(d['Y']))
        jump[1:] = (dpos > 0.04 * np.maximum(d['speed'][1:], 5) * 2.5 + 1.0) | (np.diff(d['t_ac']) > 0.07)
        bad = (d['speed'] < min_speed) | (d['tyres_out'] >= 3) | jump
        for w in W:
            bad |= d['load_' + w] > 20000
        g = d['gear'].copy()                 # recorded gear, neutral samples filled with the previous gear
        for i in range(1, n):
            if g[i] < 2:
                g[i] = g[i - 1] if g[i - 1] >= 2 else 3
        d['gear_ff'] = g
        d['neutral'] = (d['gear'] < 2).astype(float)
        cs = np.concatenate([[0], np.cumsum(bad)])
        for s0 in range(0, n - H - 1, stride):
            if cs[s0 + H + 1] - cs[s0] == 0:
                wins.append((fi, s0))
        data.append(d)
    return data, wins


def batch_all(data, wins, H, dtype, device):
    """Start states (B, 18), commands (H, B, 3), recorded gear and neutral flag (H, B), targets (H, B, ...)."""
    parts, by_file = [], {}
    for fi, s0 in wins:
        by_file.setdefault(fi, []).append(s0)
    for fi, starts in by_file.items():
        d = data[fi]
        s0 = np.asarray(starts)
        idx = s0[:, None] + np.arange(H)[None, :]
        j = idx + 1
        sa = lambda w, k: -np.tan(np.radians(np.clip(d['slip_angle_deg_' + w][k], -60, 60)))
        row = np.stack([d['X'][s0], d['Y'][s0], d['yaw_ac'][s0], d['vx'][s0], d['vy'][s0], d['r'][s0]] + [d['omega_' + w][s0] for w in W] +
                       [d['ax'][s0], d['ay'][s0]] + [sa(w, s0) for w in W] + [d['gear_ff'][s0], np.zeros(len(s0))], -1)
        parts.append(dict(
            s0=row, u=np.stack([d['steer_sw_deg'][idx], d['throttle'][idx], d['brake'][idx]], -1), g=d['gear_ff'][idx], cut=d['neutral'][idx],
            X=d['X'][j], Y=d['Y'][j], vx=d['vx'][j], vy=d['vy'][j], r=d['r'][j], om=np.stack([d['omega_' + w][j] for w in W], -1),
            load=np.stack([d['load_' + w][j] for w in W], -1), kappa=np.stack([d['slip_ratio_' + w][j] for w in W], -1), sy=np.stack([sa(w, j) for w in W], -1),
            nd=np.stack([np.clip(d['NdSlip_' + w][j], 0, 3) if ('NdSlip_' + w) in d else np.full(j.shape, np.nan) for w in W], -1)))
    cat = {k: np.concatenate([p[k] for p in parts], 0) for k in parts[0]}
    T = lambda a: torch.as_tensor(a, dtype=dtype, device=device)
    out = dict(s0=T(cat['s0']))
    for k, v in cat.items():
        if k != 's0':
            out[k] = T(np.moveaxis(v, 1, 0))
    return out


def take(b, sel):
    return {k: (v[sel] if k == 's0' else v[:, sel]) for k, v in b.items()}


def replay_step(M, s, b, k, n_sub, aux=False):
    """One recorded decision: the recorded command and gear; a neutral sample acts as a torque interruption."""
    s = s.clone()
    s[:, 17] = torch.where(b['cut'][k] > 0, torch.full_like(s[:, 17], 0.04), s[:, 17])
    return M.step(s, b['u'][k], n_sub=n_sub, force_gear=b['g'][k], return_aux=aux)


def rollout_loss(bm, b, H, n_sub=10, aux_w=1.0):
    """Mean squared difference between predicted and recorded quantities along the window, each divided by a fixed scale
    (vx 1 m/s, vy 0.3 m/s, yaw rate 0.05 rad/s, rim speed 1.5 m/s, position 0.5 m), plus smaller terms on the tire
    channels (load 600 N, slip ratio 0.03, lateral slip 0.01, combined slip 0.15). Every term is clamped, and a window
    whose simulation becomes non-finite is masked from that decision on."""
    M = bm.model
    s = b['s0']
    L = {k: 0.0 for k in ['vx', 'vy', 'r', 'om', 'pos', 'load', 'kappa', 'sy', 'nd']}
    R = torch.stack([M.P('Rf'), M.P('Rf'), M.P('Rr'), M.P('Rr')])
    valid = torch.ones(s.shape[0], dtype=torch.bool, device=s.device)

    def mmean(x):
        x = x if x.dim() == 1 else x.mean(-1)
        return torch.where(valid, x, torch.zeros_like(x)).sum() / valid.sum().clamp(min=1)
    for k in range(H):
        s_prev = s
        s, aux = replay_step(M, s, b, k, n_sub, aux=True)
        fin = torch.isfinite(s).all(-1)
        for v in aux.values():
            fin = fin & torch.isfinite(v.reshape(v.shape[0], -1)).all(-1)
        valid = valid & fin
        s = torch.where(valid[:, None], s, s_prev.detach().nan_to_num(0.0))
        aux = {kk: torch.where(valid.view(-1, *([1] * (vv.dim() - 1))), vv, torch.zeros_like(vv).detach()) for kk, vv in aux.items()}
        L['vx'] = L['vx'] + mmean(((s[:, 3] - b['vx'][k]) / 1.0).pow(2).clamp(max=100))
        L['vy'] = L['vy'] + mmean(((s[:, 4] - b['vy'][k]) / 0.3).pow(2).clamp(max=100))
        L['r'] = L['r'] + mmean(((s[:, 5] - b['r'][k]) / 0.05).pow(2).clamp(max=100))
        L['om'] = L['om'] + mmean((((s[:, 6:10] - b['om'][k]) * R) / 1.5).pow(2).clamp(max=100))
        L['pos'] = L['pos'] + mmean((((s[:, 0] - b['X'][k]) ** 2 + (s[:, 1] - b['Y'][k]) ** 2) / 0.5 ** 2).clamp(max=100))
        L['load'] = L['load'] + mmean(((aux['Fz'] - b['load'][k]) / 600.0).pow(2).clamp(max=25))
        L['kappa'] = L['kappa'] + mmean(((aux['kappa'] - b['kappa'][k]) / 0.03).pow(2).clamp(max=100))
        L['sy'] = L['sy'] + mmean(((aux['sy'] - b['sy'][k]) / 0.01).pow(2).clamp(max=100))
        nd_ok = torch.isfinite(b['nd'][k])
        L['nd'] = L['nd'] + mmean(torch.where(nd_ok, ((aux['nd'] - b['nd'][k].nan_to_num(0.0)) / 0.15).pow(2).clamp(max=100), torch.zeros_like(aux['nd'])))
    L = {k: v / H for k, v in L.items()}
    total = L['vx'] + L['vy'] + L['r'] + 0.5 * L['om'] + 0.2 * L['pos'] + aux_w * (0.2 * L['load'] + 0.2 * L['kappa'] + 0.2 * L['sy'] + 0.1 * L['nd'])
    return total, {k: float(v) for k, v in L.items()}


@torch.no_grad()
def evaluate(bm, b, H, n_sub=10):
    """Error at the end of the window (one second for H = 25): median, 90th percentile and RMS."""
    s = b['s0']
    for k in range(H):
        s = replay_step(bm.model, s, b, k, n_sub)
    errs = dict(vx=(s[:, 3] - b['vx'][-1]).abs(), vy=(s[:, 4] - b['vy'][-1]).abs(), r=(s[:, 5] - b['r'][-1]).abs(),
                pos=torch.sqrt((s[:, 0] - b['X'][-1]) ** 2 + (s[:, 1] - b['Y'][-1]) ** 2))
    fin = torch.isfinite(s).all(-1)
    out = {k: dict(median=float(v[fin].median()), p90=float(torch.quantile(v[fin], 0.9)), rms=float(v[fin].pow(2).mean().sqrt())) for k, v in errs.items()}
    out['nonfinite'] = int((~fin).sum())
    return out


def joint(car, train, val, out, H=25, stride=5, iters=400, batch=512, lr=0.03, device='cuda', learn=LEARN, n_sub=10, slide_weight=1.0):
    """Stage two. Windows of H decisions (one second) every `stride` decisions; Adam on batches of windows; the
    held-out recordings monitor the one-second error. Writes params.json and history.json into `out`."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(270)
    dtype, dev = torch.float32, torch.device(device)
    tr_data, tr_w = load_windows(train, H, stride)
    va_data, va_w = load_windows(val, H, stride * 2)
    print('train windows', len(tr_w), 'val windows', len(va_w), flush=True)
    names = [k for k in learn.split(',') if k]
    bounds = dict(BOUNDS); bounds.update(car.bounds)
    bm = BoundedModel(car, names, bounds, dtype, dev)
    opt = torch.optim.Adam(bm.parameters(), lr=lr)
    rng = np.random.default_rng(270)
    vb = batch_all(va_data, [va_w[i] for i in rng.choice(len(va_w), min(1024, len(va_w)), replace=False)], H, dtype, dev)
    tb = batch_all(tr_data, tr_w, H, dtype, dev)
    # windows whose rear lateral slip exceeds 4 deg can be drawn more often (slide_weight)
    slide = (tb['sy'][:, :, 2:].abs().amax(dim=(0, 2)) > 0.07).cpu().numpy()
    w_prob = np.where(slide, slide_weight, 1.0); w_prob = w_prob / w_prob.sum()
    bm.apply()
    hist = [dict(it=0, val=evaluate(bm, vb, H, n_sub))]
    print('start: held-out', json.dumps(hist[0]['val']), flush=True)
    t0, n_skipped = time.time(), 0
    args = dict(H=H, stride=stride, iters=iters, batch=batch, lr=lr, learn=learn, n_sub=n_sub, slide_weight=slide_weight, train=list(train), val=list(val))

    def save(name, pv):
        full = dict(bm.base); full.update(pv)
        (out / name).write_text(json.dumps(full, indent=1))
        (out / 'history.json').write_text(json.dumps(dict(args=args, n_train=len(tr_w), n_val=len(va_w), hist=hist), indent=1))
        return full
    for it in range(1, iters + 1):
        sel = torch.as_tensor(rng.choice(len(tr_w), min(batch, len(tr_w)), replace=False, p=w_prob), device=dev)
        bm.apply()
        loss, parts = rollout_loss(bm, take(tb, sel), H, n_sub)
        opt.zero_grad()
        if not torch.isfinite(loss):
            n_skipped += 1
            continue
        loss.backward()
        if not all(torch.isfinite(p_.grad).all() for p_ in bm.parameters() if p_.grad is not None):
            n_skipped += 1
            continue
        torch.nn.utils.clip_grad_norm_(bm.parameters(), 5.0)
        opt.step()
        if it % 25 == 0 or it == iters:
            pv = bm.apply()
            ev = evaluate(bm, vb, H, n_sub)
            hist.append(dict(it=it, loss=float(loss), parts=parts, val=ev, params=pv, wall=time.time() - t0, skipped=n_skipped))
            save('params_latest.json', pv)
            print('it %d loss %.3f; held-out median vx %.3f vy %.3f r %.4f pos %.3f m; %.0f s' % (it, float(loss), ev['vx']['median'], ev['vy']['median'], ev['r']['median'], ev['pos']['median'], time.time() - t0), flush=True)
    return save('params.json', bm.apply())


# ====================================================================== command line
def expand(items):
    return sum([sorted(glob.glob(x)) or [x] for x in items], [])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['convert', 'gears', 'components', 'joint'])
    ap.add_argument('inputs', nargs='*'); ap.add_argument('--out', default=''); ap.add_argument('--car', default=''); ap.add_argument('--out_car', default='')
    ap.add_argument('--data', nargs='*', default=[]); ap.add_argument('--train', nargs='*', default=[]); ap.add_argument('--val', nargs='*', default=[])
    ap.add_argument('--min_v', type=float, default=0.0); ap.add_argument('--temp_c', type=float, default=75.0); ap.add_argument('--ay_gate', type=float, default=8.0)
    ap.add_argument('--iters', type=int, default=400); ap.add_argument('--learn', default=LEARN); ap.add_argument('--device', default='cuda')
    a = ap.parse_args(argv)
    if a.stage == 'convert':
        Path(a.out).mkdir(parents=True, exist_ok=True)
        files = sum([sorted(Path(s).rglob('*_states.parquet')) if Path(s).is_dir() else [Path(s)] for s in a.inputs], [])
        for f in files:
            np.savez_compressed(Path(a.out) / f"{f.parent.parent.name}__{f.stem.replace('_states', '')}.npz", **convert(f))
        print(len(files), 'episodes converted')
        return
    car = Car(a.car)
    raw = dict(car.raw)
    if a.stage == 'gears':
        ratio, rec = gears(expand(a.data), a.min_v)
        known = dict(car.gear_ratio); known.update(ratio)
        if 6 in ratio and 7 not in ratio:      # a five-speed car: index 7 repeats the top gear
            known[7] = ratio[6]
        raw['gear_ratio'] = {str(k): v for k, v in sorted(known.items())}
        print(json.dumps(dict(measured=ratio, **rec), indent=1))
    elif a.stage == 'components':
        raw['params'], rec = components(expand(a.data), car.params, a.temp_c, a.ay_gate)
        print(json.dumps(rec, indent=1))
    else:
        raw['params'] = joint(car, expand(a.train), expand(a.val), a.out, iters=a.iters, learn=a.learn, device=a.device)
    if a.out_car:
        Path(a.out_car).write_text(json.dumps(raw, indent=1))


if __name__ == '__main__':
    main()

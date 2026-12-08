"""Chassis world model: s[k+1] = F_phi(s[k], u[k]) for a rear-wheel-drive car (Section III-A of the paper).

A batched, differentiable physical simulation in PyTorch. It contains no neural network.

Frames. Body x forward, y LEFT, yaw rate r counter-clockwise positive. World pose (X, Y, psi) on the ground plane,
psi counter-clockwise positive. Wheels are ordered FL, FR, RL, RR.

State (B, 18):
  0 X   1 Y   2 psi   3 vx   4 vy   5 r   6..9 wheel speeds [rad/s]   10 ax_f   11 ay_f (filtered accelerations)
  12..15 relaxed lateral slips   16 gear (simulator index: 2 = first gear, 1 = neutral)   17 time left in a shift [s]
Command (B, 3): steering-wheel angle [deg, positive turns RIGHT], throttle [0..1], brake demand [0..1]
  (the brake demand is the pedal position to the power 2.4; the environment applies that power).

One call of step() advances n_sub explicit Euler substeps (wheel speeds semi-implicit) and then evaluates the gearbox
once. The training environment calls step() with n_sub = 1 for each 4 ms substep, so the gearbox is evaluated every
substep; the identification replays recorded gears through force_gear.

Order inside a substep: wheel loads, tire slip, tire forces, body forces, drivetrain and wheel speeds, body motion,
load filter, shift timer.
"""
import json
import math
from pathlib import Path

import torch

DEG = math.pi / 180.0
NS = 18
G0 = 9.80665
F_REF = 3500.0          # load at which mu0 applies [N]
CARS_DIR = Path(__file__).resolve().parents[1] / 'cars'


class Car:
    """Constants of one car: the parameter set phi, the torque curve, the gear ratios and the steering interface.

    File format (cars/<name>.json):
      params              dict of scalar model parameters (see README, 'Parameters')
      torque_rpm, torque_nm   engine torque curve at full throttle (not in the released files; add it)
      gear_ratio          simulator gear index -> total engine/wheel ratio (index 2 = first gear)
      steer_deg_per_unit  steering-wheel degrees per unit of the benchmark's steering action
      steer_max_norm      largest steering action the benchmark accepts
      steer_rate_norm     steering rate limit of the benchmark, action units per second
      prof_alat, prof_abrake  lateral and braking acceleration of the start-speed profile used in training resets
      bounds              search ranges of the joint fit that differ from the generic ones (identification only)
    """

    def __init__(self, src):
        if not isinstance(src, dict):
            p = Path(src)
            if not p.exists():
                p = CARS_DIR / f'{src}.json'
            src = json.loads(p.read_text())
        self.name = src['name']
        self.ac_name = src.get('ac_name', '')
        self.params = {k: float(v) for k, v in src['params'].items()}
        if 'torque_rpm' not in src or 'torque_nm' not in src:
            raise KeyError(f"car file '{src['name']}' has no engine torque curve: add 'torque_rpm' and 'torque_nm' "
                           "(full-throttle torque against engine speed, as the simulator shows it in its car menu); "
                           "see README, 'Cars'")
        self.torque_rpm = [float(x) for x in src['torque_rpm']]
        self.torque_nm = [float(x) for x in src['torque_nm']]
        self.gear_ratio = {int(k): float(v) for k, v in src['gear_ratio'].items()}
        self.steer_deg_per_unit = float(src['steer_deg_per_unit'])
        self.steer_max_norm = float(src['steer_max_norm'])
        self.steer_rate_norm = float(src['steer_rate_norm'])
        self.prof_alat = float(src.get('prof_alat', 14.0))
        self.prof_abrake = float(src.get('prof_abrake', 12.0))
        self.bounds = {k: tuple(v) for k, v in src.get('bounds', {}).items()}
        self.wheelbase = self.params['L']
        self.raw = src

    def with_params(self, params):
        """The same car with another parameter set (for example the result of a fit)."""
        d = dict(self.raw)
        d['params'] = dict(params)
        return Car(d)


def stack4(items, dim=-1):
    """Stack four per-wheel values that may mix 0-d (shared) and (B,) (one per parallel car) tensors."""
    return torch.stack(torch.broadcast_tensors(*items), dim)


class ChassisModel:
    def __init__(self, car, dtype=torch.float64, device='cpu', overrides=None):
        car = car if isinstance(car, Car) else Car(car)
        self.car = car
        p = dict(car.params)
        if overrides:
            p.update(overrides)
        self.p = {k: torch.tensor(float(v), dtype=dtype, device=device) for k, v in p.items()}
        self.dtype, self.device = dtype, device
        self.override = None    # optional dict of (B,) parameter tensors: per-car randomization in training
        self.wheel_mu = None    # optional (B, 4) grip factor per wheel, set by the environment (off-road, elevation)
        self.ext_force = None   # optional (B, 3) body-frame [Fx N, Fy N, Mz N m], set by the environment (road grade)
        self.tq_rpm = torch.tensor(car.torque_rpm, dtype=dtype, device=device)
        self.tq_nm = torch.tensor(car.torque_nm, dtype=dtype, device=device)
        self.gear_tab = torch.tensor([car.gear_ratio.get(k, 0.0) for k in range(8)], dtype=dtype, device=device)

    # ------------------------------------------------------------------ parameters
    def P(self, k):
        if self.override is not None and k in self.override:
            return self.override[k]
        return self.p[k]

    def Pw(self, k):
        """Parameter broadcastable against (B, 4) per-wheel arrays."""
        v = self.P(k)
        return v[..., None] if v.dim() == 1 else v

    def has(self, k):
        return (k in self.p) or (self.override is not None and k in self.override)

    def params_dict(self):
        return {k: float(v.detach()) for k, v in self.p.items()}

    def axle(self, k):
        """(…, 4) array from the front and rear values k_f, k_r."""
        P = self.P
        return stack4([P(k + '_f'), P(k + '_f'), P(k + '_r'), P(k + '_r')], -1)

    # ------------------------------------------------------------------ components
    def geometry(self):
        """Wheel positions relative to the center of gravity, rolling radii and wheel inertias."""
        P = self.P
        L, bf, T = P('L'), P('b_frac'), P('T')
        b = bf * L          # center of gravity -> rear axle
        a = L - b           # center of gravity -> front axle
        x = torch.stack([a, a, -b, -b])
        y = torch.stack([T / 2, -T / 2, T / 2, -T / 2])
        R = torch.stack([P('Rf'), P('Rf'), P('Rr'), P('Rr')])
        Iw = torch.stack([P('Iwf'), P('Iwf'), P('Iwr'), P('Iwr')])
        return x, y, R, Iw

    def engine_torque(self, rpm):
        """Full-throttle torque curve, linear interpolation."""
        x, y = self.tq_rpm, self.tq_nm
        r = rpm.clamp(0.0, self.car.torque_rpm[-1])
        idx = torch.searchsorted(x, r.contiguous()).clamp(1, len(x) - 1)
        x0, x1, y0, y1 = x[idx - 1], x[idx], y[idx - 1], y[idx]
        return y0 + (y1 - y0) * (r - x0) / (x1 - x0)

    def gear_ratio(self, gear):
        """Total engine/wheel ratio of the gear index; zero in neutral (index 1)."""
        r = self.gear_tab[gear.round().clamp(2, 7).long()]
        return torch.where(gear < 1.5, torch.zeros_like(r), r)

    def loads(self, v2, axf, ayf):
        """Eq. (1): static load, aerodynamic load, longitudinal and lateral transfer; at least 50 N."""
        P = self.P
        Fz0 = stack4([P('Fz0_fl'), P('Fz0_fr'), P('Fz0_rl'), P('Fz0_rr')], -1)
        kv2 = stack4([P('kv2_fl'), P('kv2_fr'), P('kv2_rl'), P('kv2_rr')], -1)
        kax = stack4([P('kax_f'), P('kax_f'), P('kax_r'), P('kax_r')], -1)
        # ay_f is left-positive: a right-hand corner (ay < 0) loads the LEFT wheels, so the left wheels get -kay ay
        kay = stack4([-P('kay_f'), P('kay_f'), -P('kay_r'), P('kay_r')], -1)
        Fz = Fz0 + kv2 * v2[..., None] + kax * axf[..., None] + kay * ayf[..., None]
        return Fz.clamp(min=50.0)

    def tyre(self, kappa, sy, Fz):
        """Combined-slip tire law. Returns Fx, Fy in the wheel frame, the small-slip slope of |F| per unit slip ratio
        (for the semi-implicit wheel update) and the combined slip n."""
        mu0, e, C, lamx, kpk = self.axle('mu0'), self.axle('e'), self.axle('C'), self.axle('lamx'), self.axle('kpk')
        tapk = torch.tan(self.axle('apk') * DEG)
        one = torch.ones_like(mu0)[..., 0]
        ff = self.P('fall_f') if self.has('fall_f') else one
        fr = self.P('fall_r') if self.has('fall_r') else one
        fall = stack4([ff, ff, fr, fr], -1)
        nx = kappa / kpk
        ny = sy / tapk
        nrm = torch.sqrt(nx * nx + ny * ny + 1e-8)
        B = torch.tan(math.pi / (2 * C))                    # places the peak at n = 1
        f = torch.sin(C * torch.atan(B * nrm))
        f = torch.where((nrm > 1.0) & (fall != 1.0), 1.0 - (1.0 - f) * fall, f)   # scaled loss of force beyond the peak
        mu = mu0 * (Fz / F_REF).clamp(min=0.05) ** e
        if self.wheel_mu is not None:
            mu = mu * self.wheel_mu
        F = mu * Fz * f
        Fx = lamx * F * nx / nrm
        Fy = -F * ny / nrm
        kslope = lamx * mu * Fz * B * C / kpk
        return Fx, Fy, kslope, nrm

    def shift(self, gear, st, om, thr):
        """Automatic gearbox: up above rpm_up, down below rpm_dn (rpm_dn_first for the shift into first gear, if
        given); each shift starts a torque interruption of t_up or t_dn seconds."""
        P = self.P
        w_rear = 0.5 * (om[:, 2] + om[:, 3])
        rpm = w_rear * self.gear_ratio(gear) * 60.0 / (2 * math.pi)
        can = st <= 0
        up = can & (rpm > P('rpm_up')) & (gear < 7)
        rpm_dn = P('rpm_dn')
        if self.has('rpm_dn_first'):
            rpm_dn = torch.where(gear < 3.5, P('rpm_dn_first').expand_as(rpm), rpm_dn.expand_as(rpm))
        dn = can & ~up & (gear > 2) & (rpm < rpm_dn)
        gear = gear + up.to(gear.dtype) - dn.to(gear.dtype)
        t_up = P('t_up') if self.has('t_up') else P('t_shift')
        t_dn = P('t_dn') if self.has('t_dn') else P('t_shift')
        st = torch.where(up, t_up.expand_as(st), torch.where(dn, t_dn.expand_as(st), st))
        return gear, st

    # ------------------------------------------------------------------ one call = n_sub substeps, then the gearbox
    def step(self, s, u, dt=0.04, n_sub=10, force_gear=None, return_aux=False):
        """s: (B, 18) state, u: (B, 3) command. Returns the next state (and the last substep's tire quantities)."""
        P = self.P
        h = dt / n_sub
        x_w, y_w, R, Iw = self.geometry()
        m, Iz = P('m'), P('Iz')
        delta = -(u[:, 0] / P('k_sw')) * DEG          # road-wheel angle, left-positive
        thr = u[:, 1].clamp(0.0, 1.0)
        brk = u[:, 2].clamp(0.0, 1.0)
        X, Y, psi, vx, vy, r = (s[:, i] for i in range(6))
        om = s[:, 6:10]
        axf, ayf = s[:, 10], s[:, 11]
        sy = s[:, 12:16]
        gear = s[:, 16] if force_gear is None else force_gear
        st = s[:, 17]
        cd, sd = torch.cos(delta), torch.sin(delta)
        zeros = torch.zeros_like(delta)
        cs = torch.stack([cd, cd, torch.ones_like(cd), torch.ones_like(cd)], -1)
        sn = torch.stack([sd, sd, zeros, zeros], -1)
        Tbmax = self.axle('Tb') / 2.0
        aux = None
        for _ in range(n_sub):
            # wheel loads
            v2 = vx * vx + vy * vy
            Fz = self.loads(v2, axf, ayf)
            # tire slip: wheel-center velocity, rotated into the wheel frame
            vcx = vx[:, None] - r[:, None] * y_w
            vcy = vy[:, None] + r[:, None] * x_w
            vwx = vcx * cs + vcy * sn
            vwy = -vcx * sn + vcy * cs
            den = vwx.abs().clamp(min=3.0)
            kappa = (om * R - vwx) / den
            sy_kin = vwy / den
            sy = sy + (vwx.abs() / self.Pw('sigma')).clamp(max=0.9 / h) * h * (sy_kin - sy)   # relaxation length
            # tire forces, wheel frame -> body frame
            Fxw, Fyw, kslope, nrm = self.tyre(kappa, sy, Fz)
            Fxb = Fxw * cs - Fyw * sn
            Fyb = Fxw * sn + Fyw * cs
            # body forces: tires, drag, rolling resistance, external (road grade)
            Fdrag = P('c_d') * v2
            vabs = torch.sqrt(v2 + 1e-6)
            Fx_tot = Fxb.sum(-1) - Fdrag * vx / vabs - P('crr') * Fz.sum(-1) * torch.tanh(vx)
            Fy_tot = Fyb.sum(-1) - Fdrag * vy / vabs
            Mz = (x_w * Fyb - y_w * Fxb).sum(-1)
            if self.ext_force is not None:
                Fx_tot = Fx_tot + self.ext_force[:, 0]
                Fy_tot = Fy_tot + self.ext_force[:, 1]
                Mz = Mz + self.ext_force[:, 2]
            ax = Fx_tot / m
            ay = Fy_tot / m
            # engine, driveline and limited-slip differential
            G = self.gear_ratio(gear)
            w_rear = 0.5 * (om[:, 2] + om[:, 3])
            rpm = (w_rear * G * 60.0 / (2 * math.pi)).clamp(min=1000.0)
            cut = (st > 0).to(vx.dtype)
            lim = torch.sigmoid((P('rpm_limit') - rpm) / 40.0)
            Te = P('scale_e') * self.engine_torque(rpm) * thr * lim * (1 - cut) - P('eng_brake') * (1 - thr) * (rpm / 8000.0)
            Taxle = Te * G * P('eta')
            dw = om[:, 2] - om[:, 3]
            Tlock = (P('lsd_preload') + P('lsd_ratio') * Taxle.abs())
            Tc = torch.maximum(torch.minimum(P('k_lsd') * dw, Tlock), -Tlock)
            Tdrive = torch.stack([zeros, zeros, 0.5 * Taxle - 0.5 * Tc, 0.5 * Taxle + 0.5 * Tc], -1)
            # wheels and brakes, semi-implicit in the tire slope
            Tbr = brk[:, None] * Tbmax * torch.tanh(om / 0.5)
            Tnet = Tdrive - Tbr - Fxw * R
            k_eff = kslope * R * R / den
            om = om + h * Tnet / (Iw + h * k_eff)
            # body motion
            vx_n = vx + h * (ax + r * vy)
            vy_n = vy + h * (ay - r * vx)
            r_n = r + h * Mz / Iz
            X = X + h * (vx * torch.cos(psi) - vy * torch.sin(psi))
            Y = Y + h * (vx * torch.sin(psi) + vy * torch.cos(psi))
            psi = psi + h * r
            vx, vy, r = vx_n, vy_n, r_n
            # load filter and shift timer
            a_f = h / P('tau_load')
            axf = axf + a_f * (ax - axf)
            ayf = ayf + a_f * (ay - ayf)
            st = (st - h).clamp(min=0.0)
            if return_aux:
                aux = dict(Fz=Fz, kappa=kappa, sy=sy, nd=nrm, ax=ax, ay=ay, rpm=rpm, Fxw=Fxw, Fyw=Fyw)
        if force_gear is None:
            gear, st = self.shift(gear, st, om, thr)
        out = torch.stack([X, Y, psi, vx, vy, r, om[:, 0], om[:, 1], om[:, 2], om[:, 3], axf, ayf,
                           sy[:, 0], sy[:, 1], sy[:, 2], sy[:, 3], gear, st], -1)
        return (out, aux) if return_aux else out

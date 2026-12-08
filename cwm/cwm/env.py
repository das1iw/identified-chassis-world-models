"""Parallel training environment: the chassis model on a circuit map, thousands of cars on one GPU (Section III).

Action interface, identical to AssettoCorsaGym with relative actions at 25 Hz:
  The three components of a in [-1, 1]^3 (steer, throttle, brake) are INCREMENTS: position += a * rate * dt, with
  rate = (steering rate of the car, 12/s, 12/s) in the benchmark's normalized units; positions are clipped to the
  steering lock and to [-1, 1].
  Realized command: steering-wheel angle = position * degrees per unit, throttle = (position + 1)/2,
  brake demand = ((position + 1)/2)^2.4.
Actuation delay: the new command takes effect after d substeps (d drawn per episode).
An episode ends when three or more tires are outside the corridor (road edges moved by out_margin), when the heading
error exceeds 100 deg, when the car is slower than stuck_speed for stuck_time, or at t_max.
Reward: progress along the line per step / 3 m, times 1 - gap_coef min(|n|/12 m, 1), minus crash_penalty.

Observation (45 entries, 49 with the four slip ratios):
  9 body   vx, vy, r, ax_f, ay_f, mean front and rear relaxed slip, engine speed, gear
  3        control positions
  5 track  lateral offset, sin and cos of the heading error, distance to the left and right road edge
  13       curvature of the line 5..300 m ahead
  12       distance to the left and right road edge 10..220 m ahead
  3        previous action
  4        slip ratios of the wheels (obs_slip)
The critic also receives the randomized parameters, the delay and the episode time (priv()).

With graph=True the whole step (dynamics, progress, rules, reward, reset) is captured once as a CUDA graph and
replayed. Resets are then drawn for every car each step and blended in where an episode ended.
"""
import math
from dataclasses import dataclass, field

import numpy as np
import torch

from .model import ChassisModel, Car, G0
from .track import Track, speed_profile

PREVIEW_K = (5, 10, 20, 30, 45, 60, 80, 100, 130, 160, 200, 250, 300)   # curvature preview distances [m]
PREVIEW_W = (10, 30, 60, 100, 150, 220)                                 # road-edge preview distances [m]
MU_MIN, MU_MAX = 0.03, 1.6                                              # limits of the elevation grip factor


@dataclass
class EnvConfig:
    dt: float = 0.04
    n_sub: int = 10
    t_max: float = 60.0
    crash_penalty: float = 40.0
    out_margin: float = 0.0          # metres beyond the exported road edge before a tire counts as out (-1 = 1 m inside)
    tyres_out_limit: int = 3
    v0_scale: tuple = (0.55, 1.0)    # start speed as a fraction of the speed profile
    p_standing: float = 0.1          # share of resets that start at 0-4 m/s (the simulator resets the car at rest)
    standing_heading: float = 0.6    # heading noise of standing starts [rad]
    standing_offset: bool = True     # standing starts anywhere across the road
    stuck_speed: float = 1.0
    stuck_time: float = 4.0
    random_start: bool = True
    delay_substeps: tuple = (0, 5)   # inclusive range of the actuation delay, in substeps
    dr: dict = field(default_factory=dict)   # randomization: parameter -> (low, high) factor, drawn per episode
    lap_end: bool = False            # evaluation: end the episode after one lap
    obs_slip: bool = True
    prof_alat: float = 14.0          # accelerations of the start-speed profile
    prof_abrake: float = 12.0
    offtrack_mu: float = 1.0         # grip factor of a wheel beyond the exported road edge
    gap_coef: float = 0.0


class RacingEnv:
    def __init__(self, car, track, B, cfg=None, seed=0, device='cuda', dtype=torch.float32, overrides=None, graph=False):
        self.cfg = cfg or EnvConfig()
        self.B, self.dev, self.dtype = B, torch.device(device), dtype
        self.gen = torch.Generator(device=self.dev)
        self.gen.manual_seed(seed)
        self.car = car if isinstance(car, Car) else Car(car)
        self.model = ChassisModel(self.car, dtype=dtype, device=self.dev, overrides=overrides)
        self.base = {k: float(v) for k, v in self.model.p.items()}
        tr = track if isinstance(track, Track) else Track(track)
        self.track = tr
        T = lambda a: torch.as_tensor(np.asarray(a), dtype=dtype, device=self.dev)
        self.t_xy, self.t_psi, self.t_k = T(tr.xy), T(tr.psi), T(tr.kappa)
        self.t_nl, self.t_nr = T(tr.n_left), T(tr.n_right)
        self.t_tan, self.t_nrm = T(tr.tangent), T(tr.normal)
        self.N, self.ds, self.length = tr.n_pts, tr.ds, tr.length
        # elevation: grade force along the car and the grip factor cos(theta) + v^2 kv / g
        self.grade_force = self.h_cos = self.h_kv = None
        if tr.grade is not None:
            sin_t = tr.grade / np.sqrt(1.0 + tr.grade ** 2)
            self.h_cos, self.h_kv = T(np.sqrt(1.0 - sin_t ** 2)), T(tr.kv)
            fx = -float(self.base['m']) * G0 * sin_t
            self.grade_force = T(np.stack([fx, np.zeros_like(fx), np.zeros_like(fx)], 1))
        self.v_prof = T(speed_profile(tr, a_lat=self.cfg.prof_alat, a_brake=self.cfg.prof_abrake, a_acc=6.0, v_cap=75.0))
        self.offs = torch.arange(-24, 25, device=self.dev)        # search window for the nearest row: +-12 m
        self.k_idx = torch.as_tensor([int(round(k / self.ds)) for k in PREVIEW_K], device=self.dev)
        self.w_idx = torch.as_tensor([int(round(k / self.ds)) for k in PREVIEW_W], device=self.dev)
        x_w, y_w, R, _ = self.model.geometry()
        self.x_w, self.y_w, self.R = x_w.to(dtype), y_w.to(dtype), R.to(dtype)
        self.steer_scale = self.car.steer_deg_per_unit
        self.rate = T((self.car.steer_rate_norm, 12.0, 12.0)) * self.cfg.dt
        self.lo = T([-self.car.steer_max_norm, -1.0, -1.0])
        self.hi = T([self.car.steer_max_norm, 1.0, 1.0])
        z = lambda *s: torch.zeros(*s, dtype=dtype, device=self.dev)
        self.state = z(B, 18)
        self.abs = z(B, 3)            # control positions
        self.prev_a = z(B, 3)
        self.idx = torch.zeros(B, dtype=torch.long, device=self.dev)
        self.s_prog = z(B)
        self.t = z(B)
        self.stuck = z(B)
        self.delay = torch.zeros(B, dtype=torch.long, device=self.dev)
        self.prev_ctrl = z(B, 3)
        self.dr_vals = {}
        self.s_start = z(B)
        self.reset()
        self.graph = self.out = None
        if graph:
            torch.manual_seed(seed)
            for k in self.cfg.dr:                      # every randomized parameter needs a persistent tensor
                if k not in self.dr_vals:
                    self.dr_vals[k] = torch.full((B,), self.base[k], dtype=dtype, device=self.dev)
            self.model.override = self.dr_vals if self.dr_vals else None
            self.a_buf = z(B, 3)
            self.rest_abs = torch.tensor([0.0, -1.0, -1.0], dtype=dtype, device=self.dev).expand(B, 3).contiguous()
            self._capture()

    # ------------------------------------------------------------------ helpers
    def rand(self, *shape):
        return torch.rand(*shape, generator=self.gen, device=self.dev, dtype=self.dtype)

    def project(self, X, Y, idx):
        """Nearest table row within +-12 m of the previous one; offsets along and across the line."""
        cand = (idx[:, None] + self.offs[None, :]) % self.N
        p = self.t_xy[cand]
        d2 = (p[..., 0] - X[:, None]) ** 2 + (p[..., 1] - Y[:, None]) ** 2
        j = cand.gather(1, d2.argmin(1, keepdim=True))[:, 0]
        rx, ry = X - self.t_xy[j, 0], Y - self.t_xy[j, 1]
        along = rx * self.t_tan[j, 0] + ry * self.t_tan[j, 1]
        n = rx * self.t_nrm[j, 0] + ry * self.t_nrm[j, 1]
        return j, along, n

    def realised(self, absu):
        """Control positions -> steering-wheel angle [deg], throttle, brake demand."""
        sw = absu[:, 0] * self.steer_scale
        thr = (absu[:, 1] + 1) * 0.5
        brk = ((absu[:, 2] + 1) * 0.5).clamp(0, 1) ** 2.4
        return torch.stack([sw, thr, brk], -1)

    def wheel_offsets(self, s, j):
        """Lateral offset of each wheel center from the line at row j."""
        psi = s[:, 2]
        c, sn = torch.cos(psi), torch.sin(psi)
        wx = s[:, 0:1] + self.x_w[None, :] * c[:, None] - self.y_w[None, :] * sn[:, None]
        wy = s[:, 1:2] + self.x_w[None, :] * sn[:, None] + self.y_w[None, :] * c[:, None]
        nrx, nry = self.t_nrm[j, 0], self.t_nrm[j, 1]
        return (wx - self.t_xy[j, 0][:, None]) * nrx[:, None] + (wy - self.t_xy[j, 1][:, None]) * nry[:, None]

    def grip(self, s, j):
        """Per-wheel grip factor: offtrack_mu beyond the exported road edge, times the elevation factor (Eq. 12)."""
        mu = None
        if self.cfg.offtrack_mu < 1.0:
            n_w = self.wheel_offsets(s, j)
            mu = torch.ones_like(n_w)
            out = (n_w > self.t_nl[j][:, None]) | (n_w < self.t_nr[j][:, None])
            mu = torch.where(out, mu * self.cfg.offtrack_mu, mu)
        if self.h_cos is not None:
            v2 = s[:, 3] ** 2 + s[:, 4] ** 2
            f = (self.h_cos[j] + v2 * self.h_kv[j] / G0).clamp(MU_MIN, MU_MAX)[:, None]
            mu = f.expand(-1, 4) if mu is None else mu * f
        return mu

    def start_gear(self, v):
        """Highest gear with the engine above 5,200 rpm (or first gear)."""
        w = v / self.R[2] * 60 / (2 * math.pi)
        gear = torch.full_like(v, 2.0)
        for g in range(3, 8):
            gear = torch.where(w * self.model.gear_tab[g] > 5200.0, torch.full_like(gear, float(g)), gear)
        return gear

    # ------------------------------------------------------------------ reset (masked; used at construction and in evaluation)
    def reset(self, mask=None, s0=None, v0=None, n0=None):
        B, cfg = self.B, self.cfg
        if mask is None:
            mask = torch.ones(B, dtype=torch.bool, device=self.dev)
        m = mask
        nm = int(m.sum())
        if nm == 0:
            return
        if s0 is None:
            s = self.rand(nm) * self.length if cfg.random_start else torch.zeros(nm, dtype=self.dtype, device=self.dev)
        else:
            s = s0[m] if s0.dim() else s0.expand(nm)
        i = (s / self.ds).long() % self.N
        if v0 is None:
            lo, hi = cfg.v0_scale
            v = self.v_prof[i] * (lo + (hi - lo) * self.rand(nm))
            standing = torch.zeros(nm, dtype=torch.bool, device=self.dev)
            if cfg.random_start and cfg.p_standing > 0:
                standing = self.rand(nm) < cfg.p_standing
                v = torch.where(standing, 4.0 * self.rand(nm), v)
        else:
            v = v0[m] if v0.dim() else v0.expand(nm)
        n = (self.rand(nm) - 0.5) * 2.0 if n0 is None else (n0[m] if n0.dim() else n0.expand(nm))
        n = torch.minimum(torch.maximum(n, self.t_nr[i] + 1.2), self.t_nl[i] - 1.2)
        dpsi = (self.rand(nm) - 0.5) * 0.04 * cfg.random_start
        if v0 is None and cfg.random_start and cfg.p_standing > 0:
            if cfg.standing_offset:
                n_any = self.t_nr[i] + 0.3 + (self.t_nl[i] - self.t_nr[i] - 0.6) * self.rand(nm)
                n = torch.where(standing, n_any, n)
            dpsi = torch.where(standing, (self.rand(nm) - 0.5) * 2 * cfg.standing_heading, dpsi)
        st = torch.zeros(nm, 18, dtype=self.dtype, device=self.dev)
        st[:, 0] = self.t_xy[i, 0] + n * self.t_nrm[i, 0]
        st[:, 1] = self.t_xy[i, 1] + n * self.t_nrm[i, 1]
        st[:, 2] = self.t_psi[i] + dpsi
        st[:, 3] = v
        st[:, 6:8] = (v / self.R[0])[:, None]
        st[:, 8:10] = (v / self.R[2])[:, None]
        gear = torch.full((nm,), 2.0, dtype=self.dtype, device=self.dev)
        for g in range(3, 8):
            rpm = v / self.R[2] * self.car.gear_ratio.get(g, 0.0) * 60 / (2 * math.pi)
            gear = torch.where(rpm > 5200.0, torch.full_like(gear, float(g)), gear)
        st[:, 16] = gear
        self.state[m] = st
        self.abs[m] = torch.tensor([0.0, -1.0, -1.0], dtype=self.dtype, device=self.dev)
        self.prev_ctrl[m] = self.realised(self.abs[m])
        self.prev_a[m] = 0.0
        self.idx[m] = i
        self.s_prog[m] = 0.0
        self.s_start[m] = s
        self.t[m] = 0.0
        self.stuck[m] = 0.0
        lo, hi = cfg.delay_substeps
        self.delay[m] = torch.randint(lo, hi + 1, (nm,), generator=self.gen, device=self.dev)
        for k, (a, b) in cfg.dr.items():
            if k not in self.dr_vals:
                self.dr_vals[k] = torch.full((B,), self.base[k], dtype=self.dtype, device=self.dev)
            self.dr_vals[k][m] = self.base[k] * (a + (b - a) * self.rand(nm))
        self.model.override = self.dr_vals if self.dr_vals else None

    # ------------------------------------------------------------------ observation
    def obs(self):
        s, j = self.state, self.idx
        vx, vy, r = s[:, 3], s[:, 4], s[:, 5]
        X, Y, psi = s[:, 0], s[:, 1], s[:, 2]
        rx, ry = X - self.t_xy[j, 0], Y - self.t_xy[j, 1]
        n = rx * self.t_nrm[j, 0] + ry * self.t_nrm[j, 1]
        dpsi = psi - self.t_psi[j]
        dpsi = torch.atan2(torch.sin(dpsi), torch.cos(dpsi))
        rpm = 0.5 * (s[:, 8] + s[:, 9]) * self.model.gear_ratio(s[:, 16]) * 60 / (2 * math.pi)
        kprev = self.t_k[(j[:, None] + self.k_idx[None, :]) % self.N] / 0.03
        wl = self.t_nl[(j[:, None] + self.w_idx[None, :]) % self.N]
        wr = self.t_nr[(j[:, None] + self.w_idx[None, :]) % self.N]
        # slip entries are clipped and faded out at low speed (the simulator reports extreme slip angles near rest)
        gate = ((torch.sqrt(vx * vx + vy * vy) - 2.0) / 4.0).clamp(0.0, 1.0)
        syf = ((s[:, 12] + s[:, 13]) * 0.5).clamp(-0.3, 0.3) * gate
        syr = ((s[:, 14] + s[:, 15]) * 0.5).clamp(-0.3, 0.3) * gate
        body = torch.stack([vx / 50.0, vy / 3.0, r / 0.8, s[:, 10] / 20.0, s[:, 11] / 20.0, syf / 0.1, syr / 0.1,
                            rpm / 8500.0, (s[:, 16] - 4.5) / 2.5], -1)
        trk = torch.stack([n / 5.0, torch.sin(dpsi), torch.cos(dpsi), (self.t_nl[j] - n) / 5.0, (n - self.t_nr[j]) / 5.0], -1)
        parts = [body, self.abs, trk, kprev, (wl - n[:, None]) / 5.0, (n[:, None] - wr) / 5.0, self.prev_a]
        if self.cfg.obs_slip:
            kap = (s[:, 6:10] * self.R[None, :] - vx[:, None]) / vx.abs().clamp(min=3.0)[:, None]
            parts.append(kap.clamp(-1.0, 1.0) / 0.2)
        return torch.cat(parts, -1)

    def priv(self):
        """Extra critic inputs: randomized parameters (relative deviation x 10, sorted by name), delay, episode time."""
        cols = [(self.dr_vals[k] / self.base[k] - 1.0) * 10.0 for k in sorted(self.dr_vals)] if self.dr_vals else []
        cols.append(self.delay.to(self.dtype) / 5.0)
        cols.append(self.t / self.cfg.t_max)
        return torch.stack(cols, -1)

    # ------------------------------------------------------------------ one decision (40 ms)
    def _advance(self, a):
        """Controls, ten model substeps, progress, rules and reward. Returns everything without committing it."""
        cfg = self.cfg
        absu = torch.minimum(torch.maximum(self.abs + a * self.rate, self.lo), self.hi)
        ctrl = self.realised(absu)
        s = self.state
        self.model.wheel_mu = self.grip(s, self.idx)                    # evaluated once per decision
        self.model.ext_force = self.grade_force[self.idx] if self.grade_force is not None else None
        for k in range(cfg.n_sub):                                      # the first `delay` substeps keep the old command
            u = torch.where((self.delay > k)[:, None], self.prev_ctrl, ctrl)
            s = self.model.step(s, u, dt=cfg.dt / cfg.n_sub, n_sub=1)
        t_new = self.t + cfg.dt
        j, along, n = self.project(s[:, 0], s[:, 1], self.idx)
        dj = (j - self.idx + self.N // 2) % self.N - self.N // 2
        prog = dj.to(self.dtype) * self.ds                              # progress in whole rows
        s_prog = self.s_prog + prog
        n_w = self.wheel_offsets(s, j)
        out = (n_w > self.t_nl[j][:, None] + cfg.out_margin) | (n_w < self.t_nr[j][:, None] - cfg.out_margin)
        tyres_out = out.sum(-1)
        dpsi = s[:, 2] - self.t_psi[j]
        dpsi = torch.atan2(torch.sin(dpsi), torch.cos(dpsi))
        speed = torch.sqrt(s[:, 3] ** 2 + s[:, 4] ** 2)
        stuck = torch.where(speed < cfg.stuck_speed, self.stuck + cfg.dt, torch.zeros_like(self.stuck))
        finite = torch.isfinite(s).all(-1)
        crash = (tyres_out >= cfg.tyres_out_limit) | (dpsi.abs() > 1.75) | (stuck > cfg.stuck_time) | ~finite
        finish = (s_prog >= self.length) if cfg.lap_end else torch.zeros_like(crash)
        trunc = (t_new >= cfg.t_max) & ~crash & ~finish
        r = prog / 3.0 - cfg.crash_penalty * crash.to(self.dtype)
        if cfg.gap_coef > 0:
            r = r - (prog / 3.0) * cfg.gap_coef * (n.abs() / 12.0).clamp(max=1.0)
        return dict(state=s, abs=absu, ctrl=ctrl, idx=j, s_prog=s_prog, t=t_new, stuck=stuck, finite=finite, r=r,
                    crash=crash, finish=finish, term=crash | finish, trunc=trunc, tyres_out=tyres_out, speed=speed, n=n)

    def step(self, a, auto_reset=True):
        if self.graph is not None:
            assert auto_reset, 'the captured step always resets finished episodes'
            self.a_buf.copy_(a)
            self.graph.replay()
            o = self.out
            info = {k: o[k] for k in ('crash', 'finish', 'tyres_out', 't', 'prog', 'speed', 'final_obs', 'final_priv')}
            return o['obs'], o['priv'], o['r'], o['term'], o['trunc'], info
        a = a.clamp(-1.0, 1.0).to(self.dtype)
        d = self._advance(a)
        self.abs, self.prev_ctrl, self.state, self.prev_a = d['abs'], d['ctrl'], d['state'], a
        self.t, self.idx, self.s_prog, self.stuck = d['t'], d['idx'], d['s_prog'], d['stuck']
        info = dict(crash=d['crash'], finish=d['finish'], tyres_out=d['tyres_out'], t=self.t.clone(), prog=self.s_prog.clone(), speed=d['speed'], n=d['n'])
        if auto_reset:
            done = d['term'] | d['trunc']
            if bool(done.any()):
                info['final_obs'] = self.obs()
                info['final_priv'] = self.priv()
                self.reset(mask=done)
        return self.obs(), self.priv(), d['r'], d['term'], d['trunc'], info

    # ------------------------------------------------------------------ captured step (CUDA graph)
    def _fresh(self):
        """A new start for every car (default CUDA generator, no host synchronization)."""
        B, cfg = self.B, self.cfg
        r = lambda: torch.rand(B, device=self.dev, dtype=self.dtype)
        s = r() * self.length if cfg.random_start else torch.zeros(B, device=self.dev, dtype=self.dtype)
        i = (s / self.ds).long() % self.N
        lo, hi = cfg.v0_scale
        v = self.v_prof[i] * (lo + (hi - lo) * r())
        standing = (r() < cfg.p_standing) if (cfg.random_start and cfg.p_standing > 0) else torch.zeros(B, dtype=torch.bool, device=self.dev)
        v = torch.where(standing, 4.0 * r(), v)
        n = (r() - 0.5) * 2.0
        n = torch.minimum(torch.maximum(n, self.t_nr[i] + 1.2), self.t_nl[i] - 1.2)
        if cfg.standing_offset:
            n = torch.where(standing, self.t_nr[i] + 0.3 + (self.t_nl[i] - self.t_nr[i] - 0.6) * r(), n)
        X = self.t_xy[i, 0] + n * self.t_nrm[i, 0]
        Y = self.t_xy[i, 1] + n * self.t_nrm[i, 1]
        dpsi = (r() - 0.5) * 0.04 * float(cfg.random_start)
        dpsi = torch.where(standing, (r() - 0.5) * 2 * cfg.standing_heading, dpsi)
        st = torch.zeros(B, 18, dtype=self.dtype, device=self.dev)
        st[:, 0], st[:, 1], st[:, 2], st[:, 3] = X, Y, self.t_psi[i] + dpsi, v
        st[:, 6:8] = (v / self.R[0])[:, None]
        st[:, 8:10] = (v / self.R[2])[:, None]
        st[:, 16] = self.start_gear(v)
        lo_d, hi_d = cfg.delay_substeps
        delay = torch.randint(lo_d, hi_d + 1, (B,), device=self.dev)
        dr = {k: self.base[k] * (a + (b - a) * r()) for k, (a, b) in cfg.dr.items()}
        return dict(state=st, idx=i, s=s, delay=delay, dr=dr)

    def _core(self):
        a = self.a_buf.clamp(-1.0, 1.0)
        d = self._advance(a)
        done = d['term'] | d['trunc']
        s = torch.where(d['finite'][:, None], d['state'], self.state)     # never keep a non-finite state
        # commit the stepped state, then take the observation before any reset
        self.state.copy_(s); self.abs.copy_(d['abs']); self.prev_ctrl.copy_(d['ctrl']); self.prev_a.copy_(a)
        self.idx.copy_(d['idx']); self.s_prog.copy_(d['s_prog']); self.t.copy_(d['t']); self.stuck.copy_(d['stuck'])
        final_obs, final_priv = self.obs(), self.priv()
        # blend in fresh starts where the episode ended
        f = self._fresh()
        dm = done[:, None]
        self.state.copy_(torch.where(dm, f['state'], self.state))
        self.abs.copy_(torch.where(dm, self.rest_abs, self.abs))
        self.prev_ctrl.copy_(torch.where(dm, self.realised(self.rest_abs), self.prev_ctrl))
        self.prev_a.copy_(torch.where(dm, torch.zeros_like(self.prev_a), self.prev_a))
        self.idx.copy_(torch.where(done, f['idx'], self.idx))
        self.s_prog.copy_(torch.where(done, torch.zeros_like(self.s_prog), self.s_prog))
        self.s_start.copy_(torch.where(done, f['s'], self.s_start))
        self.t.copy_(torch.where(done, torch.zeros_like(self.t), self.t))
        self.stuck.copy_(torch.where(done, torch.zeros_like(self.stuck), self.stuck))
        self.delay.copy_(torch.where(done, f['delay'], self.delay))
        for k, v in f['dr'].items():
            self.dr_vals[k].copy_(torch.where(done, v, self.dr_vals[k]))
        return dict(obs=self.obs(), priv=self.priv(), r=d['r'], term=d['term'], trunc=d['trunc'], crash=d['crash'], finish=d['finish'],
                    tyres_out=d['tyres_out'], t=d['t'], prog=d['s_prog'], speed=d['speed'], final_obs=final_obs, final_priv=final_priv)

    _KEYS = ('state', 'abs', 'prev_ctrl', 'prev_a', 'idx', 's_prog', 's_start', 't', 'stuck', 'delay')

    def _snapshot(self):
        snap = {k: getattr(self, k).clone() for k in self._KEYS}
        snap['dr'] = {k: v.clone() for k, v in self.dr_vals.items()}
        return snap

    def _restore(self, snap):
        for k in self._KEYS:
            getattr(self, k).copy_(snap[k])
        for k, v in snap['dr'].items():
            self.dr_vals[k].copy_(v)

    def _capture(self):
        stream = torch.cuda.Stream(device=self.dev)
        stream.wait_stream(torch.cuda.current_stream(self.dev))
        snap = self._snapshot()
        with torch.cuda.stream(stream):
            for _ in range(3):                        # warm-up (allocations, library handles)
                self._core()
        torch.cuda.current_stream(self.dev).wait_stream(stream)
        self._restore(snap)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.out = self._core()
        self._restore(snap)

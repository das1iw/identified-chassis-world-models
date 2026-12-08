"""Train a racing controller inside the chassis world model with proximal policy optimization (Section III).

No simulator interaction: every state transition comes from the model. The defaults are the recipe of the paper
(8,192 parallel cars, 32 decisions per update, 600 updates, about 157 million decisions).

  python -m cwm.train --car miata --track ks_silverstone-gp --seed 501 --out runs/miata_silverstone_s501

A STOP file in the output folder ends the run after the current update. final.pt holds the final weights.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .env import RacingEnv, EnvConfig
from .model import Car
from .track import Track

# Per-episode randomization of the model: parameter -> (low, high) factor on its identified value
DR = dict(mu0_f=(0.94, 1.06), mu0_r=(0.92, 1.06), c_d=(0.93, 1.07), scale_e=(0.96, 1.04), Tb_f=(0.9, 1.1), Tb_r=(0.9, 1.1),
          k_sw=(0.92, 1.08), kv2_fl=(0.9, 1.1), kv2_fr=(0.9, 1.1), kv2_rl=(0.9, 1.1), kv2_rr=(0.9, 1.1), C_r=(0.9, 1.35),
          apk_r=(0.8, 1.1), C_f=(0.9, 1.2), lsd_ratio=(0.6, 1.05))
# Wide set of the supplement (Section S7): contains every identified value when centered on the datasheet values
DR_WIDE = dict(DR, mu0_f=(0.75, 1.25), mu0_r=(0.75, 1.25), Tb_f=(0.5, 1.5), Tb_r=(0.5, 1.5), k_sw=(0.6, 1.4), kv2_fl=(0.5, 1.8),
               kv2_fr=(0.5, 1.8), kv2_rl=(0.5, 1.8), kv2_rr=(0.5, 1.8), c_d=(0.7, 1.45), scale_e=(0.88, 1.12), apk_r=(0.8, 1.5),
               lsd_ratio=(0.6, 3.0))
DR_SETS = dict(v2=DR, wide=DR_WIDE)


class RunningNorm(nn.Module):
    """Running mean and variance of the inputs; the output is clipped to ±`clip` standard deviations (10 by default)."""

    def __init__(self, dim, clip=10.0):
        super().__init__()
        self.register_buffer('mean', torch.zeros(dim)); self.register_buffer('var', torch.ones(dim)); self.register_buffer('count', torch.tensor(1e-4))
        self.clip = clip

    @torch.no_grad()
    def update(self, x):
        x = x.reshape(-1, x.shape[-1]).float(); bm, bv, n = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        d = bm - self.mean; tot = self.count + n
        self.mean += d * n / tot; self.var = (self.var * self.count + bv * n + d * d * self.count * n / tot) / tot; self.count = tot

    def forward(self, x):
        return torch.clamp((x - self.mean) / torch.sqrt(self.var + 1e-8), -self.clip, self.clip)


def mlp(i, hidden, o):
    layers, d = [], i
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ELU()]; d = h
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """Actor: observation -> mean increments of steering, throttle and brake (Gaussian, state-independent deviation).
    Critic: observation and the randomized model parameters, delay and episode time -> value."""

    def __init__(self, obs_dim, priv_dim, act_dim=3, hidden=(512, 256, 128), log_std=-0.7):
        super().__init__()
        self.obs_norm = RunningNorm(obs_dim); self.crit_norm = RunningNorm(obs_dim + priv_dim)
        self.pi = mlp(obs_dim, hidden, act_dim); self.v = mlp(obs_dim + priv_dim, hidden, 1)
        self.log_std = nn.Parameter(torch.full((act_dim,), float(log_std)))
        with torch.no_grad():
            self.pi[-1].weight.mul_(0.01); self.pi[-1].bias.zero_()

    def dist(self, obs):
        mu = self.pi(self.obs_norm(obs))
        return torch.distributions.Normal(mu, self.log_std.exp().expand_as(mu))

    def value(self, obs, priv):
        return self.v(self.crit_norm(torch.cat([obs, priv], -1))).squeeze(-1)

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        d = self.dist(obs)
        return d.mean if deterministic else d.sample()


def load_policy(path, device='cpu'):
    ck = torch.load(path, map_location=device)
    net = ActorCritic(ck['obs_dim'], ck['priv_dim'], 3).to(device)
    net.load_state_dict(ck['net']); net.eval()
    return net, ck


@torch.no_grad()
def evaluate(car, track, net, dr=DR, out_margin=-1.0, offtrack_mu=0.6, gap_coef=1.0, delay_max=10, n_dr=31, seed=11, t_limit=400.0, graph=True, device='cuda'):
    """One flying lap in the model per car: car 0 with the identified parameters and 8 ms delay, the others randomized.
    The lap starts 300 m before the line at 0.8 of the car's profile speed there and is timed from the line."""
    cfg = EnvConfig(out_margin=out_margin, offtrack_mu=offtrack_mu, gap_coef=gap_coef, dr=dr, random_start=False, t_max=t_limit, delay_substeps=(0, delay_max),
                    prof_alat=car.prof_alat, prof_abrake=car.prof_abrake)
    B = 1 + n_dr
    env = RacingEnv(car, track, B, cfg, seed=seed, graph=graph, device=device)
    L = env.length
    v0 = float(env.v_prof[int(round((L - 300.0) / env.ds)) % env.N]) * 0.8
    env.reset(s0=torch.full((B,), L - 300.0, device=env.dev), v0=torch.full((B,), v0, device=env.dev), n0=torch.zeros(B, device=env.dev))
    for k in env.dr_vals:
        env.dr_vals[k][0] = env.base[k]
    env.delay[0] = 2
    o = env.obs()
    t_cross1 = torch.full((B,), float('nan'), device=env.dev)
    lap_t = torch.full((B,), float('nan'), device=env.dev)
    crashed = torch.zeros(B, dtype=torch.bool, device=env.dev)
    max_out = torch.zeros(B, device=env.dev)
    for _ in range(int(t_limit / cfg.dt)):
        o, p, r, term, trunc, info = env.step(net.act(o, deterministic=True))
        prog = info['prog']
        eligible = ~crashed & torch.isnan(lap_t)
        alive = eligible & ~info['crash']
        c1 = torch.isnan(t_cross1) & (prog >= 300.0) & alive
        t_cross1 = torch.where(c1, info['t'], t_cross1)
        c2 = torch.isnan(lap_t) & (prog >= 300.0 + L) & alive
        lap_t = torch.where(c2, info['t'] - t_cross1, lap_t)
        crashed |= info['crash'] & eligible
        max_out = torch.maximum(max_out, info['tyres_out'].to(max_out.dtype) * eligible)
        if bool((~torch.isnan(lap_t) | crashed).all()):
            break
    lt = lap_t.cpu().numpy()
    some = np.isfinite(lt[1:]).any()
    return dict(nominal_lap=float(lt[0]) if np.isfinite(lt[0]) else None, nominal_crash=bool(crashed[0]), dr_finished=float(np.isfinite(lt[1:]).mean()),
                dr_lap_median=float(np.nanmedian(lt[1:])) if some else None, dr_lap_p90=float(np.nanpercentile(lt[1:], 90)) if some else None,
                max_tyres_out_nominal=int(max_out[0]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--car', required=True); ap.add_argument('--track', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--maps', default=None, help='folder with <track>.csv and height_<track>.npz'); ap.add_argument('--flat', action='store_true', help='ignore elevation')
    ap.add_argument('--params', default='', help='another parameter set for the car (JSON), for example a new fit')
    ap.add_argument('--envs', type=int, default=8192); ap.add_argument('--steps', type=int, default=32)
    ap.add_argument('--iters', type=int, default=600); ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--gamma', type=float, default=0.995); ap.add_argument('--lam', type=float, default=0.95)
    ap.add_argument('--lr', type=float, default=3e-4); ap.add_argument('--lr_max', type=float, default=1e-3)
    ap.add_argument('--epochs', type=int, default=5); ap.add_argument('--minibatches', type=int, default=8)
    ap.add_argument('--clip', type=float, default=0.2); ap.add_argument('--target_kl', type=float, default=0.01)
    ap.add_argument('--ent', type=float, default=0.0); ap.add_argument('--vf', type=float, default=1.0)
    ap.add_argument('--eval_every', type=int, default=50); ap.add_argument('--ckpt_every', type=int, default=50)
    ap.add_argument('--crash_penalty', type=float, default=60.0); ap.add_argument('--t_max', type=float, default=60.0)
    ap.add_argument('--out_margin', type=float, default=-1.0, help='corridor relative to the exported road edges [m]')
    ap.add_argument('--p_standing', type=float, default=0.25); ap.add_argument('--delay_max', type=int, default=10)
    ap.add_argument('--gap_coef', type=float, default=1.0); ap.add_argument('--offtrack_mu', type=float, default=0.6)
    ap.add_argument('--dr_set', default='v2', choices=sorted(DR_SETS)); ap.add_argument('--no_dr', action='store_true')
    ap.add_argument('--no_graph', action='store_true'); ap.add_argument('--resume', default=None)
    a = ap.parse_args(argv); out = Path(a.out)
    if out.exists() and a.resume is None:
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed); dev = torch.device('cuda')
    car = Car(a.car)
    if a.params:
        car = car.with_params(json.loads(Path(a.params).read_text()))
    track = Track(a.track, maps_dir=a.maps, height=None if a.flat else 'auto')
    dr = {} if a.no_dr else DR_SETS[a.dr_set]
    cfg = EnvConfig(dr=dr, crash_penalty=a.crash_penalty, t_max=a.t_max, out_margin=a.out_margin, p_standing=a.p_standing, delay_substeps=(0, a.delay_max),
                    prof_alat=car.prof_alat, prof_abrake=car.prof_abrake, gap_coef=a.gap_coef, offtrack_mu=a.offtrack_mu)
    env = RacingEnv(car, track, a.envs, cfg, seed=a.seed, graph=not a.no_graph)
    o = env.obs(); p = env.priv()
    net = ActorCritic(o.shape[1], p.shape[1], 3).to(dev); opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    it0 = 0
    if a.resume:
        ck = torch.load(a.resume, map_location=dev); net.load_state_dict(ck['net']); opt.load_state_dict(ck['opt']); it0 = ck['iter'] + 1
    (out / ('config.json' if not a.resume else f'config_resume_{it0:05d}.json')).write_text(json.dumps(dict(
        args=vars(a), car=car.raw, track=dict(name=track.name, length=track.length, rows=track.n_pts, elevation=track.grade is not None),
        env={k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(cfg).items()}), indent=1))
    log = (out / 'log.jsonl').open('a')
    B, T = a.envs, a.steps
    ret_run = torch.zeros(B, device=dev); ret_norm = RunningNorm(1).to(dev)
    buf = {k: torch.zeros(T, B, *s, device=dev) for k, s in (('o', (o.shape[1],)), ('p', (p.shape[1],)), ('a', (3,)), ('lp', ()), ('r', ()), ('d', ()), ('v', ()))}
    ep_ret = torch.zeros(B, device=dev); ep_len = torch.zeros(B, device=dev); fin_ret, fin_len, fin_crash = [], [], []
    t_start = time.perf_counter()
    for it in range(it0, it0 + a.iters):
        t0 = time.perf_counter()
        with torch.no_grad():
            # ---- collect T decisions from every car
            for t in range(T):
                d = net.dist(o); act = d.sample(); lp = d.log_prob(act).sum(-1); v = net.value(o, p)
                buf['o'][t] = o; buf['p'][t] = p; buf['a'][t] = act; buf['lp'][t] = lp; buf['v'][t] = v
                o2, p2, r, term, trunc, info = env.step(act)
                rr = r.clone()
                if bool(trunc.any()) and 'final_obs' in info:      # time limit: bootstrap from the value of the last state
                    vb = net.value(info['final_obs'], info['final_priv'])
                    rr = torch.where(trunc, rr + a.gamma * vb * torch.sqrt(ret_norm.var[0] + 1e-8), rr)
                done = term | trunc
                ret_run = ret_run * a.gamma + r; ret_norm.update(ret_run[:, None]); ret_run = torch.where(done, torch.zeros_like(ret_run), ret_run)
                buf['r'][t] = rr / torch.sqrt(ret_norm.var[0] + 1e-8); buf['d'][t] = done.float()      # rewards scaled by the return deviation
                ep_ret += r; ep_len += 1
                if bool(done.any()):
                    idx = done.nonzero()[:, 0]
                    fin_ret.append(ep_ret[idx].mean().item()); fin_len.append(ep_len[idx].mean().item()); fin_crash.append(info['crash'][idx].float().mean().item())
                    ep_ret[idx] = 0; ep_len[idx] = 0
                o, p = o2, p2
            # ---- generalized advantage estimation
            v_last = net.value(o, p)
            adv = torch.zeros(T, B, device=dev); gae = torch.zeros(B, device=dev)
            for t in reversed(range(T)):
                nv = v_last if t == T - 1 else buf['v'][t + 1]
                nd = 1.0 - buf['d'][t]
                delta = buf['r'][t] + a.gamma * nv * nd - buf['v'][t]
                gae = delta + a.gamma * a.lam * nd * gae; adv[t] = gae
            ret = adv + buf['v']
            net.obs_norm.update(buf['o']); net.crit_norm.update(torch.cat([buf['o'], buf['p']], -1))
        t_roll = time.perf_counter() - t0
        # ---- clipped policy and value update; stops early and lowers the learning rate when the policy moves too far
        N = T * B; flat = {k: v.reshape(N, *v.shape[2:]) for k, v in buf.items()}; fadv = adv.reshape(N); fret = ret.reshape(N)
        fadv = (fadv - fadv.mean()) / (fadv.std() + 1e-8)
        mb = N // a.minibatches; kls = []; stop = False
        for ep in range(a.epochs):
            perm = torch.randperm(N, device=dev)
            for i in range(a.minibatches):
                j = perm[i * mb:(i + 1) * mb]
                d = net.dist(flat['o'][j]); lp = d.log_prob(flat['a'][j]).sum(-1); ratio = torch.exp(lp - flat['lp'][j])
                s1 = ratio * fadv[j]; s2 = torch.clamp(ratio, 1 - a.clip, 1 + a.clip) * fadv[j]
                v = net.value(flat['o'][j], flat['p'][j]); vold = flat['v'][j]
                vcl = vold + torch.clamp(v - vold, -a.clip, a.clip)
                vloss = torch.max((v - fret[j]) ** 2, (vcl - fret[j]) ** 2).mean()
                loss = -torch.min(s1, s2).mean() + a.vf * vloss - a.ent * d.entropy().sum(-1).mean()
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
                with torch.no_grad():
                    kl = (flat['lp'][j] - lp).mean().item(); kls.append(kl)
                if kl > 2.0 * a.target_kl:
                    stop = True; break
            if stop:
                break
        kl = float(np.mean(kls))
        for g in opt.param_groups:
            g['lr'] = float(np.clip(g['lr'] * (1 / 1.5 if kl > 2 * a.target_kl else (1.5 if kl < a.target_kl / 2 else 1.0)), 1e-5, a.lr_max))
        rec = dict(iter=it, steps=(it + 1) * N, t_roll=t_roll, t_iter=time.perf_counter() - t0, kl=kl, lr=opt.param_groups[0]['lr'], std=net.log_std.exp().mean().item(),
                   ret=float(np.mean(fin_ret[-200:])) if fin_ret else None, len=float(np.mean(fin_len[-200:])) if fin_len else None,
                   crash=float(np.mean(fin_crash[-200:])) if fin_crash else None, vloss=float(vloss.detach()), wall=time.perf_counter() - t_start)
        ckpt = dict(net=net.state_dict(), opt=opt.state_dict(), iter=it, obs_dim=o.shape[1], priv_dim=p.shape[1])
        if it % a.eval_every == 0 or it == it0 + a.iters - 1:
            rec['eval'] = evaluate(car, track, net, dr=dr, out_margin=a.out_margin, offtrack_mu=a.offtrack_mu, gap_coef=a.gap_coef, delay_max=a.delay_max)
            torch.save(dict(ckpt, eval=rec['eval']), out / f'ckpt_{it:05d}.pt')
        elif it % a.ckpt_every == 0:
            torch.save(ckpt, out / 'latest.pt')
        log.write(json.dumps(rec) + '\n'); log.flush()
        if (out / 'STOP').exists():
            print('STOP file found; stopping after update %d' % it, flush=True)
            break
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
    torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), iter=it, obs_dim=o.shape[1], priv_dim=p.shape[1]), out / 'final.pt')


if __name__ == '__main__':
    main()

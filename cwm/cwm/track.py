"""Circuit map (Section III-C): reference line, road edges, curvature and elevation on a 0.5 m table.

The geometry file is the benchmark's track CSV (AssettoCorsaGym, AssettoCorsaConfigs/tracks/<name>.csv: racing line
pos_x, pos_y and the left and right border points). The same file can be built without the benchmark from the
simulator's racing-line file (from_ai_file). n is LEFT-positive.

Elevation is a separate small file (s, z, grade, kv on the same table), built from recorded laps (height_from_laps) or
from the racing-line file (from_ai_file).

  python -m cwm.track info   --track monza
  python -m cwm.track height --track ks_laguna_seca --data laps/*.npz --out maps/height_ks_laguna_seca.npz
  python -m cwm.track from-ai --ai <game>/content/tracks/mugello/ai/fast_lane.ai --name mugello
"""
import argparse
import csv
import glob
import os
import struct
from pathlib import Path

import numpy as np

MAPS_DIR = Path(os.environ.get('CWM_MAPS', Path(__file__).resolve().parents[1] / 'maps'))
SMOOTH_M = 5.0     # Gaussian smoothing of the elevation along the line


def _smooth_periodic(x, half_width):
    if half_width <= 0:
        return x
    k = np.ones(2 * half_width + 1) / (2 * half_width + 1)
    xp = np.concatenate([x[-half_width:], x, x[:half_width]])
    return np.convolve(xp, k, mode='valid')


class Track:
    def __init__(self, name='monza', ds=0.5, curv_smooth_m=10.0, maps_dir=None, height='auto'):
        d = Path(maps_dir) if maps_dir else MAPS_DIR
        path = Path(name) if str(name).endswith('.csv') else d / f'{name}.csv'
        self.name = path.stem
        rows = list(csv.DictReader(open(path)))
        P = np.array([[float(r['pos_x']), float(r['pos_y'])] for r in rows])
        L = np.array([[float(r['left_border_x']), float(r['left_border_y'])] for r in rows])
        R = np.array([[float(r['right_border_x']), float(r['right_border_y'])] for r in rows])
        if np.linalg.norm(P[0] - P[-1]) < 1e-6:      # drop a duplicated closing point
            P, L, R = P[:-1], L[:-1], R[:-1]
        seg = np.linalg.norm(np.diff(np.vstack([P, P[:1]]), axis=0), axis=1)
        s_raw = np.concatenate([[0.0], np.cumsum(seg)[:-1]])
        self.length = float(seg.sum())
        n_pts = int(round(self.length / ds))          # uniform resampling of the closed line
        self.ds = self.length / n_pts
        s = np.arange(n_pts) * self.ds
        s_ext = np.concatenate([s_raw, [self.length]])

        def interp(A):
            A_ext = np.vstack([A, A[:1]])
            return np.stack([np.interp(s, s_ext, A_ext[:, k]) for k in range(2)], axis=1)
        self.s = s
        self.xy = interp(P)
        Lr, Rr = interp(L), interp(R)
        d_xy = np.gradient(np.vstack([self.xy[-2:], self.xy, self.xy[:2]]), axis=0)[2:-2]
        hw = max(1, int(round(curv_smooth_m / self.ds / 2)))
        dx, dy = _smooth_periodic(d_xy[:, 0], 2), _smooth_periodic(d_xy[:, 1], 2)
        self.psi = np.unwrap(np.arctan2(dy, dx))
        self.tangent = np.stack([np.cos(self.psi), np.sin(self.psi)], axis=1)
        self.normal = np.stack([-self.tangent[:, 1], self.tangent[:, 0]], axis=1)   # left of travel
        self.kappa = _smooth_periodic(np.gradient(self.psi) / self.ds, hw)
        self.n_left = np.einsum('ij,ij->i', Lr - self.xy, self.normal)
        self.n_right = np.einsum('ij,ij->i', Rr - self.xy, self.normal)
        self.width = self.n_left - self.n_right
        self.n_pts = n_pts
        # elevation: grade dz/ds and vertical curvature d2z/ds2 per table row (None = flat map)
        self.grade = self.kv = self.z = None
        if height == 'auto':
            height = d / f'height_{self.name}.npz'
            height = height if Path(height).exists() else None
        if height:
            h = np.load(height)
            assert len(h['grade']) == n_pts, 'elevation profile built on another track table'
            self.z, self.grade, self.kv = h['z'], h['grade'], h['kv']

    # ------------------------------------------------------------------ locating points on the map
    def project(self, xy, s_guess=None, window_m=40.0):
        """Nearest table row. xy (N, 2). Returns distance along the line s, lateral offset n and the row index."""
        xy = np.atleast_2d(xy)
        if s_guess is None:
            d2 = ((xy[:, None, :] - self.xy[None, ::4, :]) ** 2).sum(-1)
            i0 = d2.argmin(1) * 4
        else:
            i0 = (np.asarray(s_guess) / self.ds).astype(int) % self.n_pts
        w = int(window_m / self.ds)
        idx = (i0[:, None] + np.arange(-w, w + 1)[None, :]) % self.n_pts
        d2 = ((xy[:, None, :] - self.xy[idx]) ** 2).sum(-1)
        j = idx[np.arange(len(xy)), d2.argmin(1)]
        rel = xy - self.xy[j]
        s = (self.s[j] + np.einsum('ij,ij->i', rel, self.tangent[j])) % self.length
        n = np.einsum('ij,ij->i', rel, self.normal[j])
        return s, n, j

    def project_sequence(self, xy, window_m=40.0):
        """Project a time-ordered trajectory, each point searched near the previous one."""
        xy = np.asarray(xy)
        s_out = np.empty(len(xy)); n_out = np.empty(len(xy)); j_out = np.empty(len(xy), int)
        s_prev = None
        for i in range(len(xy)):
            s_i, n_i, j_i = self.project(xy[i:i + 1], None if s_prev is None else np.array([s_prev]), window_m)
            if s_prev is not None and abs(((s_i[0] - s_prev) + self.length / 2) % self.length - self.length / 2) > 3 * window_m:
                s_i, n_i, j_i = self.project(xy[i:i + 1])     # re-acquire after a reset
            s_out[i], n_out[i], j_out[i] = s_i[0], n_i[0], j_i[0]
            s_prev = s_i[0]
        return s_out, n_out, j_out

    def at(self, s):
        i = (np.asarray(s) / self.ds).astype(int) % self.n_pts
        return dict(xy=self.xy[i], psi=self.psi[i] % (2 * np.pi), kappa=self.kappa[i], n_left=self.n_left[i], n_right=self.n_right[i])


def speed_profile(track, a_lat, a_brake, a_acc, v_cap):
    """Curvature-limited speed along the line with constant braking and acceleration limits (periodic, two passes)."""
    k = np.abs(track.kappa)
    v = np.minimum(v_cap, np.sqrt(a_lat / np.maximum(k, 1e-6)))
    ds, n = track.ds, len(v)
    for _ in range(2):
        for i in range(2 * n - 1, -1, -1):
            j, jn = i % n, (i + 1) % n
            v[j] = min(v[j], np.sqrt(v[jn] ** 2 + 2 * a_brake * ds))
        for i in range(2 * n):
            j, jp = i % n, (i - 1) % n
            v[j] = min(v[j], np.sqrt(v[jp] ** 2 + 2 * a_acc * ds))
    return v


# ---------------------------------------------------------------------- elevation
def height_arrays(z, ds, smooth_m=SMOOTH_M):
    """Smoothed elevation on the table, grade and vertical curvature (central differences, periodic)."""
    n = len(z)
    f = np.fft.rfftfreq(n)
    zs = np.fft.irfft(np.fft.rfft(z) * np.exp(-2 * (np.pi * f * (smooth_m / ds)) ** 2), n)
    grade = (np.roll(zs, -1) - np.roll(zs, 1)) / (2 * ds)
    kv = (np.roll(zs, -1) - 2 * zs + np.roll(zs, 1)) / ds ** 2
    return zs, grade, kv


def height_from_laps(track, files, out, smooth_m=SMOOTH_M):
    """Elevation from recorded laps (converted telemetry, cwm.identify.convert): samples above 8 m/s with all tires on
    the road, median per 2 m bin along the line, interpolated to the table and smoothed."""
    S, Z = [], []
    for f in files:
        d = np.load(f)
        ok = (d['speed'] > 8) & (d['tyres_out'] == 0)
        s, n, _ = track.project_sequence(np.stack([d['X'], d['Y']], 1))
        ok &= np.abs(n) < 8
        S.append(s[ok]); Z.append(d['Z'][ok])
    S, Z = np.concatenate(S) % track.length, np.concatenate(Z)
    edges = np.arange(0.0, track.length + 2.0, 2.0)
    b = np.digitize(S, edges) - 1
    centres, med = [], []
    for k in range(len(edges) - 1):
        m = b == k
        if m.any():
            centres.append(edges[k] + 1.0)
            med.append(np.median(Z[m]))
    z = np.interp(track.s, np.array(centres), np.array(med), period=track.length)
    zs, grade, kv = height_arrays(z, track.ds, smooth_m)
    np.savez(out, s=track.s, z=zs, grade=grade, kv=kv, raw_z=z)
    return zs, grade, kv


# ---------------------------------------------------------------------- map without driving
def parse_ai_file(path):
    """The simulator's racing-line file: 20 bytes per point (x, y up, z, distance, id), then 18 floats per point
    (speed, gas, brake, lateral g, radius, side left, side right, ...)."""
    b = Path(path).read_bytes()
    _, n, _, _ = struct.unpack('<4i', b[:16])
    pts = np.frombuffer(b, dtype=[('x', 'f4'), ('y', 'f4'), ('z', 'f4'), ('d', 'f4'), ('id', 'i4')], count=n, offset=16)
    off = 16 + 20 * n
    assert struct.unpack('<i', b[off:off + 4])[0] == n
    ex = np.frombuffer(b, dtype='<f4', count=18 * n, offset=off + 4).reshape(n, 18)
    return pts, ex


def from_ai_file(ai_path, name, maps_dir=None):
    """Write <name>.csv (line and edges), <name>-racing_line.csv and height_<name>.npz from the racing-line file. Benchmark frame: pos_x = z,
    pos_y = x; the edges lie at side left / side right along the normal of the local tangent."""
    d = Path(maps_dir) if maps_dir else MAPS_DIR
    pts, ex = parse_ai_file(ai_path)
    P = np.c_[pts['z'], pts['x']].astype(np.float64)
    t = (np.roll(P, -1, 0) - np.roll(P, 1, 0))
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    nrm = np.c_[-t[:, 1], t[:, 0]]
    L, R = P + nrm * ex[:, 5:6], P - nrm * ex[:, 6:7]
    d.joinpath(f'{name}.csv').write_text('left_border_x,left_border_y,right_border_x,right_border_y,pos_x,pos_y\n' + ''.join(
        '%r,%r,%r,%r,%r,%r\n' % (float(L[i, 0]), float(L[i, 1]), float(R[i, 0]), float(R[i, 1]), float(P[i, 0]), float(P[i, 1])) for i in range(len(P))))
    d.joinpath(f'{name}-racing_line.csv').write_text('pos_x,pos_y\n' + ''.join('%r,%r\n' % (float(P[i, 0]), float(P[i, 1])) for i in range(len(P))))   # the benchmark's reference-lap file
    tr = Track(name, maps_dir=d, height=None)
    seg = np.linalg.norm(np.diff(np.vstack([P, P[:1]]), axis=0), axis=1)
    s_line, length = np.r_[0.0, np.cumsum(seg)[:-1]], float(seg.sum())
    z = np.interp(tr.s, s_line, pts['y'].astype(np.float64), period=length)
    zs, grade, kv = height_arrays(z, tr.ds)
    np.savez(d / f'height_{name}.npz', s=tr.s, z=zs, grade=grade, kv=kv, raw_z=z)
    return tr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['info', 'height', 'from-ai'])
    ap.add_argument('--track', default='monza'); ap.add_argument('--maps', default=None)
    ap.add_argument('--data', nargs='*', default=[]); ap.add_argument('--out', default='')
    ap.add_argument('--ai', default=''); ap.add_argument('--name', default='')
    a = ap.parse_args()
    if a.cmd == 'from-ai':
        tr = from_ai_file(a.ai, a.name, a.maps)
    else:
        tr = Track(a.track, maps_dir=a.maps, height=None if a.cmd == 'height' else 'auto')
    if a.cmd == 'height':
        files = sum([sorted(glob.glob(x)) or [x] for x in a.data], [])
        zs, grade, kv = height_from_laps(tr, files, a.out or MAPS_DIR / f'height_{tr.name}.npz')
        print('elevation range %.1f m, steepest grade %.3f, grip factor at 25 m/s from %.2f to %.2f' % (zs.max() - zs.min(), np.abs(grade).max(), 1 + 625 * kv.min() / 9.80665, 1 + 625 * kv.max() / 9.80665))
    print('%s: length %.1f m, %d rows, spacing %.4f m, width %.1f to %.1f m, tightest radius %.1f m, elevation %s' % (
        tr.name, tr.length, tr.n_pts, tr.ds, tr.width.min(), tr.width.max(), 1 / np.abs(tr.kappa).max(), 'yes' if tr.grade is not None else 'no'))


if __name__ == '__main__':
    main()

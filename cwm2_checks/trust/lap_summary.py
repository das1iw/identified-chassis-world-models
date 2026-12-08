"""Statistics of the pre-deployment lap checks against the Assetto Corsa outcomes.

Outcomes per controller: any reset in its AC drive; five resets (the drive stopped, 'max_resets').
Pre-deployment predictors, each oriented so that a higher value means 'expect trouble':
  release_fail        the release model's car does not complete the lap (0/1)
  member_fail_share   1 - share of release + members that complete it
  dr_fail_share       1 - share of the eight randomised release cars that complete it
  all_fail_share      1 - share over all of them (release, members, randomised)
  novelty_p95         distance of the release car's states to the identification data (95th percentile over the lap)
  train_crash         the controller's own training evaluation: the nominal car crashed (0/1)
  train_dr_fail       its own training evaluation: 1 - share of its randomised cars that finished
Per predictor: AUROC with a 95 % bootstrap interval (2,000 resamples of controllers); for the 0/1 predictors the share
of failures they flag and of clean controllers they flag. Also the gate 'deploy only if the release car and every member
complete the lap', per car and for controllers trained on the release's parameters or on other parameter sets; AUROCs
within those groups; the training-time evaluation over all deployed controllers (--all); how often the training-time
evaluation and the release model's lap agree on the nominal car. The default controllers_sample.json is not bundled;
pass --only '' to analyze every controller in --laps, as in this example:

    python trust/lap_summary.py --laps trust/data_laps/laps --all trust/data_laps/controllers_all.json --only '' --out lap_summary_recomputed.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

REL_PARAMS = ('cwm286/C2LFm286_params.json', 'cwm323/tatuus_joint_v3/params.json', 'cwm323/joint_v2/params.json', 'cwm332/bmw1m_joint/params.json')


def auroc(score, y):
    y = np.asarray(y, bool)
    s = np.asarray(score, float)
    if y.all() or (~y).all():
        return None
    r = np.argsort(np.argsort(s, kind='mergesort'), kind='mergesort').astype(float) + 1
    for v in np.unique(s):                      # average ranks for ties
        m = s == v
        r[m] = r[m].mean()
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def boot_ci(score, y, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        a = auroc(score[i], y[i])
        if a is not None:
            out.append(a)
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def predictors(r):
    n_all = 1 + r['n_members'] + r['n_dr']
    fin = [x is not None for x in r['laps']]
    te = r['train_eval'] or {}
    return dict(release_fail=float(not r['release_finish']), member_fail_share=1.0 - r['member_share'],
                dr_fail_share=1.0 - r['dr_share'], all_fail_share=1.0 - sum(fin) / n_all, novelty_p95=r['novelty_p95'],
                train_crash=float(bool(te.get('nominal_crash'))), train_dr_fail=1.0 - float(te.get('dr_finished') or 0.0))


def main(laps, out, all_path=None, only=None):
    """only: optional controllers file (JSON list with 'run'); restricts the summary to those controllers."""
    R = [json.loads(p.read_text()) for p in sorted(Path(laps).glob('*.json'))]
    if only:
        keep = {u['run'] for u in json.loads(Path(only).read_text())}
        R = [r for r in R if r['run'] in keep]
    norm = lambda p: (p or '').replace('\\', '/').split('TRFC_data/ac270/')[-1]
    for r in R:
        r['pred'] = predictors(r)
        r['identified'] = norm(r['params']) in REL_PARAMS
        r['gate_pass'] = r['release_finish'] and r['member_share'] == 1.0
    y_any = np.array([r['resets'] > 0 for r in R])
    y_sev = np.array([r['finish'] == 'max_resets' for r in R])
    names = list(R[0]['pred'])
    res = dict(n=len(R), n_any_reset=int(y_any.sum()), n_max_resets=int(y_sev.sum()), predictors={})
    for k in names:
        s = np.array([r['pred'][k] for r in R])
        row = {}
        for lab, y in (('any_reset', y_any), ('max_resets', y_sev)):
            row[lab] = dict(auroc=auroc(s, y), ci95=boot_ci(s, y))
            if set(np.unique(s)) <= {0.0, 1.0}:
                row[lab].update(flags_failures=float(s[y].mean()), flags_clean=float(s[~y].mean()))
        res['predictors'][k] = row
    def gate(sel):
        G = [r for r, m in zip(R, sel) if m]
        if not G:
            return None
        f = np.array([r['resets'] > 0 for r in G])
        p = np.array([r['gate_pass'] for r in G])
        return dict(n=len(G), failures=int(f.sum()), pass_n=int(p.sum()), fail_n=int((~p).sum()),
                    failures_among_pass=int((f & p).sum()), failures_among_rejected=int((f & ~p).sum()),
                    clean_rejected=int((~f & ~p).sum()), clean_passed=int((~f & p).sum()))
    allm = np.ones(len(R), bool)
    res['gate'] = dict(all=gate(allm))
    for c in sorted({r['car'] for r in R}):
        res['gate'][c] = gate(np.array([r['car'] == c for r in R]))
    res['gate']['identified_params'] = gate(np.array([r['identified'] for r in R]))
    res['gate']['other_params'] = gate(np.array([not r['identified'] for r in R]))
    res['controllers'] = [dict(run=r['run'], car=r['car'], track=r['track'], identified=r['identified'], resets=r['resets'], finish=r['finish'],
                               gate_pass=r['gate_pass'], **{k: r['pred'][k] for k in names},
                               release_lap=r['release_lap'], ac_flying=(float(np.median(r['ac_lap_times'][1:])) if len(r['ac_lap_times']) > 1 else None))
                          for r in R]
    # lap time: model lap of the release car against the AC flying laps, controllers that ran clean in AC
    ok = [r for r in R if r['release_lap'] and r['resets'] == 0 and len(r['ac_lap_times']) > 1]
    if ok:
        d = np.array([np.median(r['ac_lap_times'][1:]) - r['release_lap'] for r in ok])
        res['lap_time_gap'] = dict(n=len(ok), median_s=float(np.median(d)), p10_s=float(np.percentile(d, 10)), p90_s=float(np.percentile(d, 90)),
                                   median_rel=float(np.median([(np.median(r['ac_lap_times'][1:]) - r['release_lap']) / r['release_lap'] for r in ok])))
    # AUROC within groups: does the check rank controllers among those of one car, or trained on one kind of parameters?
    sel = dict(identified_params=[r['identified'] for r in R], other_params=[not r['identified'] for r in R])
    sel.update({c: [r['car'] == c for r in R] for c in sorted({r['car'] for r in R})})
    res['by_group'] = {}
    for g, m in sel.items():
        m = np.array(m)
        row = dict(n=int(m.sum()), failures=int(y_any[m].sum()))
        for k in ('release_fail', 'member_fail_share', 'all_fail_share', 'novelty_p95', 'train_dr_fail'):
            row[k] = auroc(np.array([r['pred'][k] for r in R])[m], y_any[m])
        res['by_group'][g] = row
    # the training-time evaluation (development code) against the release model's lap (release code), nominal car
    te = lambda r: r['train_eval'] or {}

    def agreement(G):
        lap_both = [abs(r['release_lap'] - te(r)['nominal_lap']) for r in G if r['release_lap'] is not None and te(r).get('nominal_lap') is not None]
        return dict(
            n=len(G), both_finish=sum(bool(not te(r).get('nominal_crash')) and r['release_finish'] for r in G),
            both_fail=sum(bool(te(r).get('nominal_crash')) and not r['release_finish'] for r in G),
            train_crash_release_finishes=sum(bool(te(r).get('nominal_crash')) and r['release_finish'] for r in G),
            train_finish_release_fails=sum(bool(not te(r).get('nominal_crash')) and not r['release_finish'] for r in G),
            lap_abs_diff_median=float(np.median(lap_both)) if lap_both else None, lap_abs_diff_p90=float(np.percentile(lap_both, 90)) if lap_both else None,
            n_lap=len(lap_both))
    res['train_vs_release'] = agreement(R)
    res['train_vs_release_identified'] = agreement([r for r in R if r['identified']])     # same parameters: only the code differs
    # the training-time evaluation over every deployed controller, not only the sample
    if all_path:
        A = json.loads(Path(all_path).read_text())
        ya = np.array([a['resets'] > 0 for a in A])
        ev = lambda a: a.get('model_eval') or {}
        tc = np.array([float(bool(ev(a).get('nominal_crash'))) for a in A])
        td = np.array([1.0 - float(ev(a).get('dr_finished') or 0.0) for a in A])
        res['train_eval_all'] = dict(n=len(A), failures=int(ya.sum()), train_crash=dict(auroc=auroc(tc, ya), ci95=boot_ci(tc, ya)),
                                     train_dr_fail=dict(auroc=auroc(td, ya), ci95=boot_ci(td, ya)))
    Path(out).write_text(json.dumps(res, indent=1))
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--laps', default=str(Path(__file__).resolve().parent / 'data_laps' / 'laps'))
    ap.add_argument('--all', default=str(Path(__file__).resolve().parent / 'data_laps' / 'controllers_all.json'))
    ap.add_argument('--only', default=str(Path(__file__).resolve().parent / 'data_laps' / 'controllers_sample.json'),
                    help="controllers to include (default: the 96 of the sample); '' for every result in --laps")
    ap.add_argument('--out', default=str(Path(__file__).resolve().parent / 'data_laps' / 'lap_summary.json'))
    a = ap.parse_args()
    main(a.laps, a.out, a.all, a.only or None)

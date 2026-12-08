"""Pre-deployment check: lap-level analysis over all 351 deployed controllers.

Each controller was driven, before deployment, once in the release's identified model, in its bootstrap members and in
eight randomised cars (one file per controller in data_laps/laps). This script relates those laps to the controller's
outcome in Assetto Corsa:

  1. predictor AUROCs with 95 % bootstrap intervals, the gate and the groups (via lap_summary.py);
  2. the training-time evaluation, split by whether its start was valid (data_laps/eval_start.json: on Laguna Seca,
     Silverstone and Spa that evaluation started the car at 55 m/s ahead of a slow corner);
  3. results per training-model family (the parameter file's name, e.g. D_ = datasheet, U_ = default, S_ = reduced
     physics, M2_ = motion-only fit, I = the release's identified parameters);
  4. leave-one-out gates whose thresholds are selected without using the controller being judged: a threshold on the
     share of all model cars that fail, compared with the fixed gate 'release car and every member finish'.

    python trust/lap_analysis_all.py --out lap_all_recomputed.json
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

import lap_summary as LS


def family(params):
    p = (params or '').replace('\\', '/').split('TRFC_data/ac270/')[-1]
    if p in LS.REL_PARAMS:
        return 'identified (release)'
    stem = Path(p).parent.name if Path(p).stem.startswith('params') else Path(p).stem
    if 'tatuus_joint_v1' in p:
        return 'identified, older Tatuus fit'
    m = re.match(r'([A-Za-z0-9]+?)_(gt3|miata|tatuus2|tatuus|bmw1m)', stem)
    return m.group(1) if m else stem


def balanced_acc(score, y, thr):
    rej = score >= thr
    sens = rej[y].mean() if y.any() else np.nan
    spec = (~rej[~y]).mean() if (~y).any() else np.nan
    return 0.5 * (sens + spec)


def loo_gate(score, y):
    cand = np.unique(np.concatenate([score, [np.inf]]))
    pred = np.zeros(len(y), bool)
    thr_used = []
    for i in range(len(y)):
        m = np.ones(len(y), bool); m[i] = False
        best = max(cand, key=lambda t: (balanced_acc(score[m], y[m], t), -t))
        thr_used.append(float(best))
        pred[i] = score[i] >= best
    return pred, thr_used


def rates(pred_reject, y):
    return dict(n=int(len(y)), rejected=int(pred_reject.sum()), failures=int(y.sum()), caught=int((pred_reject & y).sum()),
                clean_rejected=int((pred_reject & ~y).sum()), sensitivity=float((pred_reject & y).sum() / max(y.sum(), 1)),
                specificity=float((~pred_reject & ~y).sum() / max((~y).sum(), 1)),
                balanced_accuracy=float(0.5 * ((pred_reject & y).sum() / max(y.sum(), 1) + (~pred_reject & ~y).sum() / max((~y).sum(), 1))))


def main(laps, all_path, start, out):
    S = LS.main(laps, Path(out).with_name('lap_summary_all.json'), all_path, None)
    R = [json.loads(p.read_text()) for p in sorted(Path(laps).glob('*.json'))]
    st = json.loads(Path(start).read_text())['valid_start']
    y = np.array([r['resets'] > 0 for r in R])
    P = {k: np.array([LS.predictors(r)[k] for r in R]) for k in LS.predictors(R[0])}
    res = dict(n=len(R), failures=int(y.sum()), summary_file='lap_summary_all.json')
    # the paper's own outcome: no eligible flying lap at all (a reset alone still allows one)
    nolap = np.array([len(r['ac_lap_times']) <= 1 for r in R])
    res['no_flying_lap'] = dict(n=int(nolap.sum()))
    for k in ('release_fail', 'member_fail_share', 'dr_fail_share', 'all_fail_share', 'train_crash'):
        a = LS.auroc(P_ := np.array([LS.predictors(r)[k] for r in R]), nolap)
        res['no_flying_lap'][k] = dict(auroc=a, ci95=LS.boot_ci(P_, nolap))
    # 2. training-time evaluation, split by start validity
    v = np.array([st[r['track']] for r in R])
    res['valid_start'] = {}
    for lab, m in (('valid', v), ('invalid', ~v)):
        row = dict(n=int(m.sum()), failures=int(y[m].sum()), circuits=sorted({r['track'] for r, k in zip(R, m) if k}),
                   train_crash_share=float(P['train_crash'][m].mean()))
        for k in ('train_crash', 'train_dr_fail', 'release_fail', 'member_fail_share', 'all_fail_share'):
            a = LS.auroc(P[k][m], y[m])
            row[k] = dict(auroc=a, ci95=LS.boot_ci(P[k][m], y[m]) if a is not None else None)
        res['valid_start'][lab] = row
    # 3. families
    fam = [family(r['params']) for r in R]
    gate = np.array([not (r['release_finish'] and r['member_share'] == 1.0) for r in R])
    res['families'] = {}
    for f in sorted(set(fam)):
        m = np.array([x == f for x in fam])
        res['families'][f] = dict(n=int(m.sum()), ac_failures=int(y[m].sum()), release_car_fails=int(P['release_fail'][m].sum()),
                                  gate_rejects=int(gate[m].sum()), all_fail_share_mean=float(P['all_fail_share'][m].mean()))
    # 4. gates
    res['gates'] = dict(fixed_all_finish=rates(gate, y))
    pred, thr = loo_gate(P['all_fail_share'], y)
    res['gates']['loo_threshold_all_fail_share'] = dict(rates(pred, y), thresholds=sorted(set(thr)))
    pred_c = np.zeros(len(y), bool); thr_c = {}
    for c in sorted({r['car'] for r in R}):
        m = np.array([r['car'] == c for r in R])
        pc, tc = loo_gate(P['all_fail_share'][m], y[m])
        pred_c[m] = pc; thr_c[c] = sorted(set(tc))
    res['gates']['loo_threshold_per_car'] = dict(rates(pred_c, y), thresholds=thr_c)
    res['gates']['by_car'] = {}
    for c in sorted({r['car'] for r in R}):
        m = np.array([r['car'] == c for r in R])
        res['gates']['by_car'][c] = dict(fixed=rates(gate[m], y[m]), loo_global=rates(pred[m], y[m]), loo_per_car=rates(pred_c[m], y[m]))
    # where the fixed gate wrongly rejects (clean in AC): by training model and by car and circuit
    wr = gate & ~y
    res['wrong_rejections'] = dict(n=int(wr.sum()),
                                   by_family={f: int(sum(1 for x, k in zip(fam, wr) if k and x == f)) for f in sorted(set(fam))},
                                   by_cell={c: int(sum(1 for r, k in zip(R, wr) if k and f"{r['car']}|{r['track']}" == c))
                                            for c in sorted({f"{r['car']}|{r['track']}" for r in R})})
    Path(out).write_text(json.dumps(res, indent=1))
    return res, S


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    h = Path(__file__).resolve().parent / 'data_laps'
    ap.add_argument('--laps', default=str(h / 'laps'))
    ap.add_argument('--all', default=str(h / 'controllers_all.json'))
    ap.add_argument('--start', default=str(h / 'eval_start.json'))
    ap.add_argument('--out', default=str(h / 'lap_all.json'))
    a = ap.parse_args()
    main(a.laps, a.all, a.start, a.out)

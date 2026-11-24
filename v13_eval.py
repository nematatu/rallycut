#!/usr/bin/env python3
"""v13 評価ハーネス: セグメントフィルタ案を v12 パイプラインに差し込み、
3動画 combined P/R と pool2 separation (ガード) を測る。"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v9
pipeline_v9.CFG['gltc'] = dict(det='runs/v11/gltc_det_*.npz', min_h=25, y2_min=120,
                               y2_max=360, gt='gt/ground_truth_v11.json')
import pipeline_v12 as P12
from segment_v9 import evaluate_points

BASE = dict(P12.BASE if hasattr(P12, 'BASE') else {}, min_len=15)
from pipeline_v10 import BASE as B10
BASE = dict(B10, min_len=15)


def seg_quality(name):
    """セグメントごとの (hops, trans, spd_p90) を返す。rallies の順序と一致。"""
    d = np.load(ROOT / f'runs/v13/{name}_l1.npz')
    times, tracks, rallies = d['times'], d['tracks'], d['rallies']
    sfeats = json.loads((ROOT / f'runs/v13/{name}_segfeats.json').read_text())
    assert len(sfeats) == len(rallies)
    out = []
    for (a, b), sf in zip(rallies, sfeats):
        a, b = float(a), float(b)
        m = (times >= a) & (times <= b)
        trans = 0; hops = 0
        for k in range(2):
            pres = tracks[k, m, 3] > 0
            trans += int(((~pres[:-1]) & pres[1:]).sum())
            idx = np.where(pres)[0]
            cx, cy, h = tracks[k, m, 0], tracks[k, m, 1], tracks[k, m, 2]
            for x, y in zip(idx[:-1], idx[1:]):
                if y - x <= 2:
                    dd = np.hypot(cx[y] - cx[x], cy[y] - cy[x]) / ((h[x] + h[y]) / 2)
                    if dd > 0.45:
                        hops += 1
        out.append({'hops': hops, 'trans': trans, 'spd_p90': sf['spd_p90'],
                    'dur': b - a})
    return out


FILTERS = {
    'none': lambda q: True,
    'hops>=5': lambda q: q['hops'] < 5,
    'hops>=4': lambda q: q['hops'] < 4,
    'hops>=3': lambda q: q['hops'] < 3,
    'p90>=3.0': lambda q: q['spd_p90'] < 3.0,
    'p90>=2.5': lambda q: q['spd_p90'] < 2.5,
    'hops5|p90': lambda q: q['hops'] < 5 and q['spd_p90'] < 3.0,
    'hops4|p90': lambda q: q['hops'] < 4 and q['spd_p90'] < 3.0,
    'trans>=8': lambda q: q['trans'] < 8,
    'hops5|trans8': lambda q: q['hops'] < 5 and q['trans'] < 8,
}


def pool2_sep(rallies):
    gt = json.loads((ROOT / 'gt/points_pool2.json').read_text())
    ends = [p['t'] for p in gt['point_ends']]
    ev = evaluate_points(rallies, ends, (9.0, 1442.0), censored_windows=[(276, 312)])
    return ev['separation_rate'], ev['contamination_rate']


def main():
    names = ('pool2', 'hillerod', 'gltc')
    data = {}
    for n in names:
        d = np.load(ROOT / f'runs/v13/{n}_l1.npz')
        data[n] = (d['times'], d['tracks'], [tuple(map(float, r)) for r in d['rallies']],
                   seg_quality(n))
    results = {}
    for fname, f in FILTERS.items():
        tot_tp = tot_fp = 0
        per = {}
        for n in names:
            times, tracks, rallies, qual = data[n]
            fr = [r for r, q in zip(rallies, qual) if f(q)]
            out = P12.run(n, BASE, P12.P12, rallies=fr, times=times, tracks=tracks,
                          verbose=False)
            per[n] = (out['precision'], out['recall'], out['tp'], out['fp'],
                      len(rallies) - len(fr))
            tot_tp += out['tp']; tot_fp += out['fp']
        sep, cont = pool2_sep([r for r, q in zip(data['pool2'][2], data['pool2'][3]) if f(q)])
        prec = tot_tp / (tot_tp + tot_fp) if tot_tp + tot_fp else 0.0
        print(f"{fname:14s} combined P {prec:.2f} R {tot_tp/9:.2f} (TP{tot_tp}/FP{tot_fp}) "
              f"pool2sep {sep:.3f} contam {cont:.3f} | " +
              " ".join(f"{n} P{per[n][0]:.2f}/R{per[n][1]:.2f} -{per[n][4]}seg" for n in names))
        results[fname] = {'P': prec, 'R': tot_tp / 9, 'tp': tot_tp, 'fp': tot_fp,
                          'pool2_sep': sep, 'pool2_contam': cont,
                          'per': {n: per[n] for n in names}}
    (ROOT / 'runs/v13/filter_results.json').write_text(
        json.dumps(results, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()

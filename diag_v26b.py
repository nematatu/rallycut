#!/usr/bin/env python3
"""v26 診断 (b): ウォームアップ・ラリー vs 通常ラリーの特徴比較。

既知の試合区間 (GT の start_serve / game end) で union ラリーを
ラベル付けし、区間ローカル・クラスタ (v24) からラリーごとの
特徴 (時間・速度・位置の広がり・ネット近接) を出して分布を比べる。
対象は試合交代のある irish / court1 / court3 / court4d2。
"""
import json, pickle, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import v24_features as V24
from v23_features import union_rallies

# (video, gt json, [(match_start, match_end), ...])
MATCHES = {
    'court4d2': ('gt/ground_truth_v25.json',
                 [(380, 2300), (2651, 5246)]),
    'irish': ('gt/ground_truth_v17.json',
              [(95, 1538), (1880, 3310), (3670, 4830)]),
    'court1': ('gt/ground_truth_v21.json',
               [(80, 1418), (1705, 3952), (4295, 5754)]),
    'court3': ('gt/ground_truth_v22.json',
               [(150, 1468), (1855, 2828), (3225, 4454)]),
}
GAME_ENDS = {
    'court4d2': [881, 1658, 2300, 3326, 4343, 5246],
    'irish': [815, 1538, 2628, 3310, 4240, 4830],
    'court1': [722, 1418, 2462, 3242, 3952, 4894, 5754],
    'court3': [690, 1468, 2262, 2828, 3757, 4454],
}


def rally_features(name):
    l16 = np.load(ROOT / f'runs/v16/{name}_l1.npz')
    l18 = np.load(ROOT / f'runs/v18/{name}_l1.npz')
    union = union_rallies([tuple(map(float, r)) for r in l16['rallies_f']],
                          [tuple(map(float, r)) for r in l18['rallies_f']])
    with open(ROOT / 'runs/v15' / f'{name}_tracklets.pkl', 'rb') as f:
        data = pickle.load(f)
    times, tracklets = data['times'], data['tracklets']
    dt = float(np.median(np.diff(times)))
    split = V24.net_split_local(tracklets, times, union)
    segs = V24.build_segments(union, 60.0)
    seg_clusters = []
    for a, b, rs in segs:
        strk = V24.seg_tracklets(tracklets, times, rs)
        sel, _ = V24.cluster_segment(strk, times, dt, rs)
        seg_clusters.append(sel)
    spans = [(a, b) for a, b, rs in segs]
    feats = []
    for ri, (a, b) in enumerate(union):
        si = V24.seg_index_of((a + b) / 2, spans, seg_clusters)
        clusters = seg_clusters[si] if si >= 0 else []
        lo = int(np.searchsorted(times, a))
        hi = int(np.searchsorted(times, b, side='right'))
        xs, ys, spds, npres = [], [], [], 0
        for cl in clusters:
            fr = cl['frames']
            j0 = int(np.searchsorted(fr, lo))
            j1 = int(np.searchsorted(fr, hi))
            pres = fr[j0:j1]
            if len(pres) < 2 or len(pres) / max(hi - lo, 1) < 0.3:
                continue
            npres += 1
            cxs = np.array([cl['cy_by_frame'][int(f)] for f in pres])
            # cy_by_frame しか保持していないので x は frames 経由不可。
            ys.extend(float(v) for v in cxs)
            steps = np.abs(np.diff(cxs)) / dt
            spds.extend(float(v) for v in steps)
        gap_before = a - union[ri - 1][1] if ri > 0 else 0.0
        gap_after = union[ri + 1][0] - b if ri + 1 < len(union) else 0.0
        feats.append(dict(
            t0=a, t1=b, dur=b - a, npres=npres,
            y_std=float(np.std(ys)) if len(ys) >= 4 else None,
            y_span=(float(np.percentile(ys, 95) - np.percentile(ys, 5))
                    if len(ys) >= 4 else None),
            net_frac=(float(np.mean(np.abs(np.array(ys) - split) < 25))
                      if len(ys) >= 4 else None),
            spd_med=(float(np.median(spds)) if spds else None),
            spd_p90=(float(np.percentile(spds, 90)) if spds else None),
            gap_before=float(gap_before), gap_after=float(gap_after)))
    return feats, split


def label(f, name):
    t = (f['t0'] + f['t1']) / 2
    ends = GAME_ENDS[name]
    for s, e in MATCHES[name][1]:
        if s - 5 <= t <= e:
            # ゲーム終了直後 90 秒は休憩帯 (練習打ち混入) として除外
            if any(0 <= t - g <= 90 for g in ends if g < e):
                return 'break'
            return 'game'
    # 試合外: 前試合終了後 or 初試合開始前 = ウォームアップ候補
    if any(t > e + 20 for s, e in MATCHES[name][1] if e < t) or \
            t < MATCHES[name][1][0][0] - 5:
        return 'warmup'
    return 'other'


def summ(rows, key):
    v = np.array([r[key] for r in rows if r.get(key) is not None], float)
    if len(v) == 0:
        return 'n=0'
    return (f"n={len(v)} p25 {np.percentile(v, 25):.2f} "
            f"med {np.percentile(v, 50):.2f} p75 {np.percentile(v, 75):.2f}")


def main():
    keys = ['dur', 'npres', 'y_std', 'y_span', 'net_frac', 'spd_med',
            'spd_p90', 'gap_before', 'gap_after']
    allw, allg = [], []
    for name in MATCHES:
        feats, split = rally_features(name)
        for f in feats:
            f['label'] = label(f, name)
        w = [f for f in feats if f['label'] == 'warmup']
        g = [f for f in feats if f['label'] == 'game']
        allw += w; allg += g
        print(f"\n== {name} (split {split:.0f}) warmup {len(w)} game {len(g)}")
        for k in keys:
            print(f"  {k:10s} W: {summ(w, k)}")
            print(f"  {'':10s} G: {summ(g, k)}")
    print(f"\n== 全動画合計 warmup {len(allw)} game {len(allg)}")
    for k in keys:
        print(f"  {k:10s} W: {summ(allw, k)}")
        print(f"  {'':10s} G: {summ(allg, k)}")


if __name__ == '__main__':
    main()

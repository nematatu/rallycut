#!/usr/bin/env python3
"""v33 診断: (1) dutch1 の区間別ラリー数と GT3487/4300 の尺度実測、
(2) 開発14動画での候補特徴の分離度 (GT 近傍候補 vs それ以外)。

尺度: 従来 gap_len (F ラリー) / base gap (fb32 方式) /
密度ブレーク (W, theta のグリッド) / 幾何 gap (幾何検証済みラリー列)。
"""
import json
from pathlib import Path
import numpy as np

import v33_common as V33
import v16_features as F16

ROOT = Path(__file__).parent
VIDEOS = V33.VIDEOS
DENS_GRID = [(60, 0.20), (60, 0.30), (120, 0.20), (120, 0.30)]
GEO_KS = [2, 3]


def load_cands(name):
    return json.loads((ROOT / 'runs/v27' / f'{name}_cands.json').read_text())


def seg_counts(rallies, bounds, dur):
    edges = [0.0] + [float(b) for b in bounds] + [dur]
    return [sum(1 for a, b in rallies if edges[i] <= a < edges[i + 1])
            for i in range(len(edges) - 1)]


def dutch1_deep():
    name = 'dutch1'
    cj = load_cands(name)
    gt, dur = cj['gt'], float(cj['dur'])
    base = V33.base_rallies(name, 16)
    print(f"=== dutch1 深掘り (GT {gt}) ===")
    print('区間別ラリー数 base16:', seg_counts(base, gt, dur))
    for K in GEO_KS:
        gr = V33.geo_rallies(name, 16, K)
        print(f'区間別ラリー数 geo K={K}:', seg_counts(gr, gt, dur),
              f'(全 {len(gr)} 本 / base {len(base)} 本)')
    gs = V33.geo_setup(name)
    print(f"幾何: x_band [{gs['x_lo']:.0f}, {gs['x_hi']:.0f}] "
          f"net_y {gs['net_y']:.0f} side_cents "
          f"{[round(c) for c in gs['side_cents']]} n_in_f {gs['n_in_f']}")
    runs_cache = {wt: V33.low_runs(name, wt[0], wt[1]) for wt in DENS_GRID}
    geo_cache = {K: V33.geo_rallies(name, 16, K) for K in GEO_KS}
    cands = cj['candidates']
    for target, tag in [(3487, 'GT3487'), (4300, 'GT4300'),
                        (3100, 'FP3100'), (8944, 'FP8944')]:
        near = sorted(cands, key=lambda c: abs(c['pred'] - target))[:3]
        print(f'--- {tag} 付近の候補 ---')
        for c in near:
            gs_, ge_ = float(c['gap'][0]), float(c['gap'][1])
            bg = F16.next_subst_start(base, float(c['pred']), dur) \
                - float(c['pred'])
            line = (f"pred {c['pred']:7.1f} kind {c['kind']} "
                    f"gapF {c['gap_len']:6.1f} basegap {bg:6.1f}")
            for wt in DENS_GRID:
                s, e, l = V33.density_break(name, gs_, ge_, wt[0], wt[1],
                                            runs_cache[wt])
                line += f" dens{wt[0]}/{wt[1]} {l:6.1f}"
            for K in GEO_KS:
                gg = F16.next_subst_start(geo_cache[K], float(c['pred']),
                                          dur) - float(c['pred'])
                line += f" geo{K} {gg:6.1f}"
            print(line)


def separation():
    print('\n=== 分離度 (14動画の候補) ===')
    print('A = pred が GT の ±30 秒内 / B = 全 GT から 60 秒超かつ gapF>=25')
    rows = {}
    for name in VIDEOS:
        cj = load_cands(name)
        gt = [float(g) for g in cj['gt']]
        dur = float(cj['dur'])
        base = V33.base_rallies(name, 16)
        runs_cache = {wt: V33.low_runs(name, wt[0], wt[1])
                      for wt in DENS_GRID}
        geo_cache = {K: V33.geo_rallies(name, 16, K) for K in GEO_KS}
        A, B = [], []
        for c in cj['candidates']:
            d = min(abs(float(c['pred']) - g) for g in gt)
            rec = {'gapF': float(c['gap_len'])}
            gs_, ge_ = float(c['gap'][0]), float(c['gap'][1])
            for wt in DENS_GRID:
                rec[f'd{wt[0]}_{wt[1]}'] = V33.density_break(
                    name, gs_, ge_, wt[0], wt[1], runs_cache[wt])[2]
            for K in GEO_KS:
                rec[f'geo{K}'] = F16.next_subst_start(
                    geo_cache[K], float(c['pred']), dur) - float(c['pred'])
            if d <= 30:
                A.append(rec)
            elif d > 60 and rec['gapF'] >= 25:
                B.append(rec)
        rows[name] = (A, B)
        print(f'{name}: A {len(A)} / B {len(B)}')
    keys = ['gapF'] + [f'd{w}_{t}' for w, t in DENS_GRID] \
        + [f'geo{K}' for K in GEO_KS]
    print(f"\n{'尺度':12s} {'A中央値':>8s} {'B中央値':>8s} "
          f"{'A>=60率':>8s} {'B>=60率':>8s} {'A>=40率':>8s} {'B>=40率':>8s}")
    allA = [r for A, B in rows.values() for r in A]
    allB = [r for A, B in rows.values() for r in B]
    for k in keys:
        va = np.array([r[k] for r in allA])
        vb = np.array([r[k] for r in allB])
        print(f'{k:12s} {np.median(va):8.1f} {np.median(vb):8.1f} '
              f'{(va >= 60).mean():8.2f} {(vb >= 60).mean():8.2f} '
              f'{(va >= 40).mean():8.2f} {(vb >= 40).mean():8.2f}')
    out = {n: {'A': A, 'B': B} for n, (A, B) in rows.items()}
    (ROOT / 'runs/v33/diag_sep_v33.json').write_text(
        json.dumps(out, ensure_ascii=False))
    print('saved runs/v33/diag_sep_v33.json')


if __name__ == '__main__':
    dutch1_deep()
    separation()

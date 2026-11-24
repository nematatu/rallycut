#!/usr/bin/env python3
"""v25 診断: 全8動画で post アンカーが空の native クラスタと、
gap が窓端に届くクラスタを列挙し、GT との対応を見る。
tail 経路 (窓端・post 欠落) の FP リスク集団の実測用。"""
import sys, json, copy
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v20 as P20M
import pipeline_v21 as P21M
import pipeline_v22 as P22M
import pipeline_v23 as P23M
import pipeline_v24 as P24M

VIDEOS = P24M.VIDEOS + ('court4',)
p = dict(P24M.P24F)


def clusters_of(name):
    cj = json.loads((P24M.CANDS_DIR / f'{name}_cands.json').read_text())
    bounds, LS, dur = cj['gt'], cj['LS'], cj['dur']
    health = P24M.identity_health(cj['candidates'])
    cands = P20M.filter_cands(cj['candidates'], 'VJ')
    cands = copy.deepcopy(cands)
    for c in cands:
        c['gap_end_r'] = float(c['gap'][1])
    cands = P23M._restore_orig(cands)
    clusters = P21M.build_clusters21(cands, p)
    if p['j_regroup']:
        clusters = P23M._merge_j23(clusters, p)
    elif p['j_merge']:
        clusters = P22M._merge_j(clusters, p)
    P24M._li_agg(clusters, p)
    return clusters, bounds, dur, health


for name in VIDEOS:
    clusters, bounds, dur, health = clusters_of(name)
    print(f"=== {name}: dur {dur:.0f} H {health:.3f} GT {bounds}")
    for cl in clusters:
        if cl['j_only']:
            continue
        mg = cl['maxgap']
        post_empty = len(mg['post']) == 0
        reaches_end = mg['gap'][1] >= dur - 15
        if not (post_empty or reaches_end):
            continue
        pred = cl['pred']
        hit = [g for g in bounds if abs(pred - g) <= 30]
        print(f"  pred {pred:7.1f} gap [{mg['gap'][0]:.0f},{mg['gap'][1]:.0f}] "
              f"len {mg['gap_len']:6.1f} turn {mg['turnover']} "
              f"nm {mg['n_matched']} pre {len(mg['pre'])} post {len(mg['post'])} "
              f"fbpre {mg.get('fb_n_pre')} fbpost {mg.get('fb_n_post')} "
              f"swapCmax {cl['swapC_max']} qual {'Y' if cl['qual'] else '-'} "
              f"dur-pred {dur - pred:6.0f} {'GT' + str(hit) if hit else ''}")

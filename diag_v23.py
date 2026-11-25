#!/usr/bin/env python3
"""v23 診断: court3 の見逃し GT 近傍クラスタについて、各経路が
どの条件で落ちるかを出す。pipeline_v22.select の内部を再現する。"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v20 as P20M
import pipeline_v21 as P21M
import pipeline_v22 as P22M

name = sys.argv[1] if len(sys.argv) > 1 else 'court3'
targets = [float(x) for x in sys.argv[2].split(',')] if len(sys.argv) > 2 \
    else [1468, 3757, 4454]
p = dict(P22M.P22F)
cj = json.loads((P20M.OUT / f'{name}_cands.json').read_text())
bounds, LS, dur = cj['gt'], cj['LS'], cj['dur']
l1 = np.load(ROOT / f'runs/v16/{name}_l1.npz')
rallies = [tuple(map(float, r)) for r in l1['rallies_f']]
starts = np.array([r[0] for r in rallies])
l18 = np.load(ROOT / f'runs/v18/{name}_l1.npz')
rallies18 = [tuple(map(float, r)) for r in l18['rallies_f']]
starts18 = np.array([r[0] for r in rallies18])
clusters = P21M.build_clusters21(P20M.filter_cands(cj['candidates'], 'VJ'), p)
if p['j_merge']:
    clusters = P22M._merge_j(clusters, p)
for cl in clusters:
    ge = cl['maxgap']['gap'][1]
    nxt = [o['pred'] for o in clusters
           if o['pred'] > ge + 60 and o['maxgap']['gap_len'] >= 40]
    end = min(nxt) if nxt else dur
    cl['rest'] = sum(1 for a, b in rallies if ge <= a < end)

for t in targets:
    print(f'--- GT {t} 近傍クラスタ ---')
    for cl in clusters:
        if abs(cl['pred'] - t) > 130:
            continue
        mg = cl['maxgap']
        print(f"pred {cl['pred']:7.1f} rep {cl['rep']['kind']}@{cl['rep']['pred']:.0f} "
              f"members {[c['kind'] + '@' + str(round(c['pred'])) for c in cl['members']]}")
        print(f"  mg: kind {mg['kind']} pred {mg['pred']:.0f} gap [{mg['gap'][0]:.0f},{mg['gap'][1]:.0f}] "
              f"gap_len {mg['gap_len']:.0f} turn {mg['turnover']} swapC {mg['swap_cluster']} "
              f"nmatch {mg['n_matched']} sig {mg['swap_sig']} pre {len(mg['pre'])} post {len(mg['post'])} "
              f"lull {mg.get('lull_len')} rest {cl['rest']} j_only {cl['j_only']} "
              f"qual {cl['qual']} swapCmax {cl['swapC_max']} lull_max {cl.get('lull_max')}")
    # ラリー実態: GT 後 900s の F ラリー
    seg = [(a, b) for a, b in rallies if t - 30 <= a <= t + 900]
    seg18 = [(a, b) for a, b in rallies18 if t - 30 <= a <= t + 900]
    print(f"  F rallies after GT (v16): {[(round(a), round(b - a)) for a, b in seg[:14]]}")
    print(f"  F rallies after GT (v18): {[(round(a), round(b - a)) for a, b in seg18[:14]]}")

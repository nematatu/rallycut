#!/usr/bin/env python3
"""v32 診断2: dist30 候補 + fb32 でも dutch1 の GT3487/4300 が受理され
ない理由をクラスタレベルで追う。pipeline_v32.select の前段を再現し、
GT 近傍クラスタの集約特徴と、想定 last_pred での cnt/seg を出す。
"""
import copy, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v30 as P30
import pipeline_v32 as P32
import pipeline_v20 as P20M
import pipeline_v21 as P21M
import pipeline_v23 as P23M


def main():
    name = 'dutch1'
    p = dict(P32.P32F, fb32_on=True, fb32_h_thr=1.0, fb32_gap=True)
    cdir = ROOT / 'runs/v32/dist30/v27'
    cj = json.loads((cdir / f'{name}_cands.json').read_text())
    bounds, LS, dur = cj['gt'], cj['LS'], cj['dur']
    cands = P20M.filter_cands(cj['candidates'], 'VJ')
    cands = copy.deepcopy(cands)
    for c in cands:
        c['gap_end_r'] = float(c['gap'][1])
    cands = P23M._restore_orig(cands)
    l1 = np.load(ROOT / f'runs/v16/{name}_l1.npz')
    base = [tuple(map(float, r)) for r in l1['rallies_base']]
    starts_b = np.array([r[0] for r in base])
    import v16_features as F16
    for c in cands:
        ge = F16.next_subst_start(base, float(c['pred']), dur)
        c['gap'] = [float(c['pred']), float(ge)]
        c['gap_len'] = float(ge) - float(c['pred'])
    clusters = P21M.build_clusters21(cands, p)
    P30._li_agg25(clusters, p)
    print(f'clusters {len(clusters)}')
    for gt in bounds:
        print(f'--- GT {gt}')
        for cl in clusters:
            if any(abs(c['pred'] - gt) <= 90 for c in cl['members']):
                mg = cl['maxgap']
                prev = max([0.0] + [g for g in bounds if g < gt - 30])
                cnt_b = int(((starts_b >= prev)
                             & (starts_b < cl['pred'])).sum())
                print(f"  cl pred {cl['pred']:.0f} rep {cl['rep']['kind']}"
                      f"@{cl['rep']['pred']:.0f} members "
                      f"{[round(c['pred']) for c in cl['members']]}")
                print(f"     maxgap gap {mg['gap_len']:.0f} turn "
                      f"{mg['turnover']} swapC {mg['swap_cluster']} "
                      f"nm {mg['n_matched']} sig {mg['swap_sig']} "
                      f"li_swapC {mg.get('li_swap_cluster')} "
                      f"li_turn {mg.get('li_turnover')} "
                      f"li_nm {mg.get('li_n_matched')}")
                print(f"     cl swapC_max {cl['swapC_max']} "
                      f"li_swapC_max {cl['li_swapC_max']} "
                      f"li_qual {cl['li_qual']} qual {cl['qual']} "
                      f"j_only {cl['j_only']} cnt(base,last=GT前) {cnt_b} "
                      f"seg {cl['pred'] - prev:.0f}")


if __name__ == '__main__':
    main()

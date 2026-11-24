#!/usr/bin/env python3
"""v21 診断2: v20 最終構成 (VJ, mg) の cascade を再現し、全クラスタの
経路ごとの合否理由を出す。閾値近傍の FP 候補を見るため。"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v16 as P16M
from pipeline_v16 import kind_guard_swap, kind_guard_match
import pipeline_v20 as P20M

OUT = ROOT / 'runs' / 'v20'
p = P20M.P20


def run(name):
    cj = json.loads((OUT / f'{name}_cands.json').read_text())
    bounds, LS, dur = cj['gt'], cj['LS'], cj['dur']
    l1 = np.load(ROOT / f'runs/v16/{name}_l1.npz')
    rallies = [tuple(map(float, r)) for r in l1['rallies_f']]
    starts = np.array([r[0] for r in rallies])
    clusters = P20M.build_clusters20(
        P20M.filter_cands(cj['candidates'], 'VJ'), p, 'loose')
    for cl in clusters:
        ge = cl['maxgap']['gap'][1]
        nxt = [o['pred'] for o in clusters
               if o['pred'] > ge + 60 and o['maxgap']['gap_len'] >= 40]
        end = min(nxt) if nxt else dur
        cl['rest'] = sum(1 for a, b in rallies if ge <= a < end)
    print(f"===== {name} GT={bounds} =====")
    last_pred, last_acc, last_route = 0.0, -1e9, None
    preds = []
    for cl in clusters:
        pred = cl['pred']
        if preds and pred - last_acc < p['refractory']:
            continue
        cnt = int(((starts >= last_pred) & (starts < pred)).sum())
        seg = pred - last_pred
        mg = cl['maxgap']
        near_gt = [g for g in bounds if abs(pred - g) <= 120]
        tag = f"GT{near_gt}" if near_gt else ''
        reasons = []
        acc = None
        if cl['j_only']:
            lull_ok = mg.get('lull_len', 0.0) >= p['j_lull_min']
            if not lull_ok:
                reasons.append(f"lull_mg{mg.get('lull_len', 0):.1f}<8"
                               f"(max{cl['lull_max']:.1f})")
            if mg['turnover'] is None or mg['turnover'] < p['turn_match']:
                reasons.append(f"turn{mg['turnover']}<0.65")
            if cnt < p['cnt_match']:
                reasons.append(f"cnt{cnt}<20")
            if cl['veto_swap'] is not None and cl['veto_swap'] > p['swap_veto']:
                reasons.append(f"veto{cl['veto_swap']:.2f}>0.25")
            if cl['rest'] > p['rest_match']:
                reasons.append(f"rest{cl['rest']}>10")
            if seg < p['min_seg']:
                reasons.append(f"seg{seg:.0f}<240")
            if not reasons:
                acc = 'joint'
        else:
            if cl['qual'] is not None:
                if cnt < p['cnt_swap']:
                    reasons.append(f"A:cnt{cnt}<20")
                elif mg['turnover'] is None or mg['turnover'] < p['turn_swap_min']:
                    reasons.append(f"A:turn{mg['turnover']}<0.3")
                elif not kind_guard_swap(cl, LS, p):
                    reasons.append('A:guard')
                elif seg < p['min_seg']:
                    reasons.append(f"A:seg{seg:.0f}")
                else:
                    acc = 'swapA'
            if acc is None and cl['swapC_max'] is not None \
                    and cl['swapC_max'] >= p['swap_thr']:
                if mg['gap_len'] < p['gap_long']:
                    reasons.append(f"B:gap{mg['gap_len']:.0f}<60")
                elif cnt < p['cnt_long']:
                    reasons.append(f"B:cnt{cnt}<30")
                elif mg['turnover'] is None or mg['turnover'] < p['turn_long_min']:
                    reasons.append(f"B:turn{mg['turnover']}<0.4")
                elif seg < p['min_seg']:
                    reasons.append(f"B:seg{seg:.0f}")
                else:
                    acc = 'swapB'
            if acc is None:
                thr = p['turn_match_after'] if last_route == 'match' \
                    else p['turn_match']
                mr = []
                if mg['turnover'] is None or mg['turnover'] < thr:
                    mr.append(f"turn{mg['turnover']}<{thr}")
                if cnt < p['cnt_match']:
                    mr.append(f"cnt{cnt}<20")
                if mg['gap_len'] < p['gap_match']:
                    mr.append(f"gap{mg['gap_len']:.0f}<25")
                if mg['swap_cluster'] is not None \
                        and mg['swap_cluster'] > p['swap_veto']:
                    mr.append(f"veto_mg{mg['swap_cluster']:.2f}"
                              f"(nm{mg['n_matched']})>0.25")
                if cl['rest'] > p['rest_match']:
                    mr.append(f"rest{cl['rest']}>10")
                if seg < p['min_seg']:
                    mr.append(f"seg{seg:.0f}<240")
                if not kind_guard_match(cl, p):
                    mr.append('guard')
                if mr:
                    reasons.append('M:' + ','.join(mr))
                else:
                    acc = 'match'
        status = f"ACCEPT {acc}" if acc else 'reject'
        print(f" pred={pred:7.1f} {'J' if cl['j_only'] else 'N'} "
              f"cnt{cnt:3d} seg{seg:5.0f} rest{cl['rest']:2d} "
              f"turn={mg['turnover']} swapCmax={cl['swapC_max']} "
              f"qual={'Y' if cl['qual'] is not None else '-'} "
              f"-> {status} {'; '.join(reasons)} {tag}")
        if acc:
            preds.append(pred)
            last_pred = pred
            last_acc = pred
            last_route = acc


for n in P20M.VIDEOS:
    run(n)

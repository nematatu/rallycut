#!/usr/bin/env python3
"""held-out (court1) の敗因切り分け: 凍結 v21 の cascade を再現し、
見逃し GT ±120s の全クラスタについて経路ごとの合否理由を出す。"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))
import pipeline_v16 as P16M
from pipeline_v16 import kind_guard_swap, kind_guard_match
import pipeline_v20 as P20M
import pipeline_v21 as V21

p = dict(V21.P21)
name = 'court1'
cj = json.loads((P20M.OUT / f'{name}_cands.json').read_text())
bounds, LS, dur = cj['gt'], cj['LS'], cj['dur']
l1 = np.load(ROOT / f'runs/v16/{name}_l1.npz')
rallies = [tuple(map(float, r)) for r in l1['rallies_f']]
starts = np.array([r[0] for r in rallies])
l18 = np.load(ROOT / f'runs/v18/{name}_l1.npz')
starts18 = np.array([float(r[0]) for r in l18['rallies_f']])
clusters = V21.build_clusters21(P20M.filter_cands(cj['candidates'], 'VJ'), p)
for cl in clusters:
    ge = cl['maxgap']['gap'][1]
    nxt = [o['pred'] for o in clusters
           if o['pred'] > ge + 60 and o['maxgap']['gap_len'] >= 40]
    end = min(nxt) if nxt else dur
    cl['rest'] = sum(1 for a, b in rallies if ge <= a < end)

last_pred, last_acc, last_route = 0.0, -1e9, None
for cl in clusters:
    pred = cl['pred']
    if any(abs(pred - g) <= 130 for g in bounds) or \
            any(abs(pred - g) <= 130 for g in [1365]):
        cnt = int(((starts >= last_pred) & (starts < pred)).sum())
        cnt16 = cnt
        if not cl['j_only']:
            cnt18 = int(((starts18 >= last_pred) & (starts18 < pred)).sum())
            if cnt < p['cnt_match'] and cnt18 >= p['cnt_rescue_ratio'] * max(cnt, 1):
                cnt = cnt18
        seg = pred - last_pred
        mg = cl['maxgap']
        veto = V21.veto_value(cl, p)
        near = [g for g in bounds if abs(pred - g) <= 130]
        print(f"pred={pred:7.1f} {'J' if cl['j_only'] else 'N'} cnt={cnt}"
              f"(16:{cnt16}) seg={seg:5.0f} rest={cl['rest']} "
              f"turn={mg['turnover']} swapCmax={cl['swapC_max']} "
              f"qual={'Y' if cl['qual'] is not None else '-'} "
              f"veto={veto} lull_max={cl.get('lull_max')} "
              f"mg_gap={mg['gap_len']:.0f} mg_lull={mg.get('lull_len')} "
              f"last_route={last_route} nearGT={near}")
    # cascade 状態の更新は select と同一条件で (全クラスタ走査)
    pred = cl['pred']
    if pred - last_acc < p['refractory'] and last_acc > 0:
        continue
    cnt = int(((starts >= last_pred) & (starts < pred)).sum())
    if not cl['j_only']:
        cnt18 = int(((starts18 >= last_pred) & (starts18 < pred)).sum())
        if cnt < p['cnt_match'] and cnt18 >= p['cnt_rescue_ratio'] * max(cnt, 1):
            cnt = cnt18
    seg = pred - last_pred
    mg = cl['maxgap']
    veto = V21.veto_value(cl, p)
    veto_ok = veto is None or veto <= p['swap_veto']
    ok, branch = False, ''
    if cl['j_only']:
        lull_mg = mg.get('lull_len', 0.0)
        common = mg['turnover'] is not None and cnt >= p['cnt_match'] \
            and veto_ok and len(mg['pre']) > 0 and len(mg['post']) > 0 \
            and cl['rest'] <= p['rest_match'] and seg >= p['min_seg']
        if common and lull_mg >= p['j_lull_min'] and mg['turnover'] >= p['turn_match']:
            ok, branch = True, 'joint'
        elif common and cl['lull_max'] >= p['lull_strong'] and mg['turnover'] >= p['turn_strong']:
            ok, branch = True, 'jointA'
        elif common and p['gap_b_lo'] <= mg['gap_len'] <= p['gap_b_hi'] \
                and lull_mg >= p['lull_b_min'] and mg['turnover'] >= p['turn_b']:
            ok, branch = True, 'jointB'
    elif cl['qual'] is not None and cnt >= p['cnt_swap'] \
            and seg >= p['min_seg'] and mg['turnover'] is not None \
            and kind_guard_swap(cl, LS, p):
        tf = p['turn_conclusive'] if cl['qual']['swap_cluster'] is not None \
            and cl['qual']['swap_cluster'] >= p['swap_conclusive'] \
            else p['turn_swap_min']
        if mg['turnover'] >= tf:
            ok, branch = True, 'swapA'
    elif cl['swapC_max'] is not None and cl['swapC_max'] >= p['swap_thr'] \
            and mg['gap_len'] >= p['gap_long'] and cnt >= p['cnt_long'] \
            and seg >= p['min_seg'] and mg['turnover'] is not None \
            and mg['turnover'] >= p['turn_long_min']:
        ok, branch = True, 'swapB'
    elif mg['turnover'] is not None:
        thr = p['turn_match_after'] if last_route == 'match' else p['turn_match']
        if mg['turnover'] >= thr and cnt >= p['cnt_match'] \
                and mg['gap_len'] >= p['gap_match'] and veto_ok \
                and len(mg['pre']) > 0 and len(mg['post']) > 0 \
                and cl['rest'] <= p['rest_match'] and seg >= p['min_seg'] \
                and kind_guard_match(cl, p):
            ok, branch = True, 'match'
    if ok:
        last_pred = pred
        last_acc = pred
        last_route = branch

#!/usr/bin/env python3
"""v27 診断4: court3d2 の GT2977 / GT3715 クラスタをループ状態付きで
手動評価し、どのゲートで落ちるか出す。"""
import sys, json, copy
from pathlib import Path
import numpy as np
sys.path.insert(0, '.')
import pipeline_v26 as P26M
import pipeline_v20 as P20M
import pipeline_v21 as P21M
import pipeline_v23 as P23M
from v23_features import union_rallies

name = 'court3d2'
p = dict(P26M.P26F)
cj = json.loads(Path('runs/v27/court3d2_cands.json').read_text())
bounds, LS, dur = cj['gt'], cj['LS'], cj['dur']
health = P26M.P24M.identity_health(cj['candidates'])
level = P26M.li_level_of(health, p)
cands = P20M.filter_cands(cj['candidates'], 'VJ')
cands = copy.deepcopy(cands)
for c in cands:
    c['gap_end_r'] = float(c['gap'][1])
if p['gap_mode'] == 'orig':
    cands = P23M._restore_orig(cands)
l1 = np.load('runs/v16/court3d2_l1.npz')
rallies = [tuple(map(float, r)) for r in l1['rallies_f']]
starts = np.array([r[0] for r in rallies])
l18 = np.load('runs/v18/court3d2_l1.npz')
starts18 = np.array([float(r[0]) for r in l18['rallies_f']])
starts_u = np.array([a for a, b in union_rallies(
    rallies, [tuple(map(float, r)) for r in l18['rallies_f']])])
clusters = P21M.build_clusters21(cands, p)
if p['j_regroup']:
    clusters = P23M._merge_j23(clusters, p)
P26M._li_agg25(clusters, p)
for cl in clusters:
    for c in cl['members']:
        c['x_nb'] = P26M._next_break(rallies, P26M._eff_gap_end(c), dur,
                                     p['nb_gap'])
    hl = P26M._h_loc(cl)
    cl['h_loc'] = hl
    loc = P26M._loc_level(hl, p) if p['loc_gate'] else 0
    if p['loc_gate'] and level == 0 and loc > 0:
        cl['li_level26'] = min(loc, p['loc_cap'])
        cl['promoted26'] = True
    else:
        cl['li_level26'] = level
        cl['promoted26'] = False
    cl['sb_block26'] = False
if p['loc_gate'] and p['sb_on']:
    for i, cl in enumerate(clusters):
        if not cl['promoted26']:
            continue
        ge = cl['maxgap']['gap'][1]
        for o in clusters:
            if o['pred'] > cl['pred'] \
                    and abs(o['maxgap']['gap'][1] - ge) <= p['sb_tol'] \
                    and (o['li_qual'] is not None
                         or o.get('li_qual_ns') is not None):
                cl['sb_block26'] = True
                break
for cl in clusters:
    ge = cl['maxgap']['gap'][1]
    nxt = [o['pred'] for o in clusters
           if o['pred'] > ge + 60 and o['maxgap']['gap_len'] >= 40]
    end = min(nxt) if nxt else dur
    cl['rest'] = sum(1 for a, b in rallies if ge <= a < end)

def cnt_of(cl, last_pred):
    pred = cl['pred']
    cnt = int(((starts >= last_pred) & (starts < pred)).sum())
    cnt18 = int(((starts18 >= last_pred) & (starts18 < pred)).sum())
    return max(cnt, cnt18)

# 状態: GT2977 評価時点 (last 1705 'match')、GT3715 評価時点 (last 2720 'joint')
for lo, hi, last_pred, last_route in [(2900, 3100, 1705.0, 'match'),
                                      (3450, 3800, 2720.0, 'joint')]:
    for cl in clusters:
        if not (lo <= cl['pred'] <= hi) or cl['j_only']:
            continue
        pred = cl['pred']
        cnt = cnt_of(cl, last_pred)
        cnt_u = int(((starts_u >= last_pred) & (starts_u < pred)).sum())
        seg = pred - last_pred
        ok, branch, ov = P26M._eval26(
            cl, cnt, seg, last_route, p, LS, dur, 1.0, 1.0,
            cnt_fb=cnt, li_level=cl['li_level26'], cnt_u=cnt_u,
            last_pred=last_pred, promoted=cl['promoted26'],
            sb_block=cl['sb_block26'])
        print(f"cluster pred {pred:.0f} rep {cl['rep']['kind']}@{cl['rep']['pred']:.0f} "
              f"mg {cl['maxgap']['kind']}@{cl['maxgap']['pred']:.0f}")
        print(f"  cnt {cnt} cnt_u {cnt_u} seg {seg:.0f} rest {cl['rest']} "
              f"promoted {cl['promoted26']} lvl {cl['li_level26']} "
              f"sb_block {cl['sb_block26']} h_loc {cl['h_loc']:.2f}")
        print(f"  li_qual {None if cl['li_qual'] is None else round(cl['li_qual']['pred'])} "
              f"li_qual_ns {None if cl.get('li_qual_ns') is None else round(cl['li_qual_ns']['pred'])} "
              f"li_swapC_max {cl['li_swapC_max']} li_mturn {cl['li_mturn']}")
        print(f"  -> ok {ok} branch {branch} ov {ov}")

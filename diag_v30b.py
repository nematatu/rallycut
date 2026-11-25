#!/usr/bin/env python3
"""v30 診断2: ptcourt4 の全クラスタについて select の評価過程を
トレースし、見逃し近傍クラスタの棄却理由を特定する。併せて
GT1881 周辺のラリー証拠 (位置誤差の内訳) を出す。"""
import sys, json, copy
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v29 as P29
import pipeline_v20 as P20M
import pipeline_v21 as P21M
import pipeline_v22 as P22M
import pipeline_v23 as P23M
from v23_features import union_rallies

p = dict(P29.P29F)
name = 'ptcourt4'
cj = json.loads((P29.CANDS_DIR / f'{name}_cands.json').read_text())
bounds, LS, dur = cj['gt'], cj['LS'], cj['dur']
health = P29.P24M.identity_health(cj['candidates'])
level = P29.li_level_of(health, p)
print(f"H {health:.3f} video li_level {level}")
cands = P20M.filter_cands(cj['candidates'], 'VJ')
cands = copy.deepcopy(cands)
for c in cands:
    c['gap_end_r'] = float(c['gap'][1])
if p['gap_mode'] == 'orig':
    cands = P23M._restore_orig(cands)
l1 = np.load(ROOT / f'runs/v16/{name}_l1.npz')
rallies = [tuple(map(float, r)) for r in l1['rallies_f']]
starts = np.array([r[0] for r in rallies])
l18 = np.load(ROOT / f'runs/v18/{name}_l1.npz')
rallies18 = [tuple(map(float, r)) for r in l18['rallies_f']]
starts18 = np.array([float(r[0]) for r in rallies18])
starts_u = np.array([a for a, b in union_rallies(rallies, rallies18)])
clusters = P21M.build_clusters21(cands, p)
if p['j_merge']:
    clusters = P22M._merge_j(clusters, p)
P29._li_agg25(clusters, p)
for cl in clusters:
    for c in cl['members']:
        c['n_after'] = int(((starts > c['pred']) & (starts <= dur)).sum())
for cl in clusters:
    for c in cl['members']:
        c['x_nb'] = P29._next_break(rallies, P29._eff_gap_end(c), dur,
                                    p['nb_gap'])
    hl = P29._h_loc(cl)
    cl['h_loc'] = hl
    loc = P29._loc_level(hl, p) if p['loc_gate'] else 0
    if p['loc_gate'] and level == 0 and loc > 0:
        cl['li_level26'] = min(loc, p['loc_cap'])
        cl['promoted26'] = True
    else:
        cl['li_level26'] = level
        cl['promoted26'] = False
    cl['sb_block26'] = False
if p['loc_gate'] and p['sb_on']:
    for cl in clusters:
        if not cl['promoted26']:
            continue
        ge = cl['maxgap']['gap'][1]
        for o in clusters:
            if o['pred'] > cl['pred'] \
                    and (p['sb_jblock'] or not o['j_only']) \
                    and abs(o['maxgap']['gap'][1] - ge) <= p['sb_tol'] \
                    and (o['li_qual'] is not None
                         or (p['sb_mode'] == 'v26'
                             and o.get('li_qual_ns') is not None)):
                cl['sb_block26'] = True
                break
for cl in clusters:
    ge = cl['maxgap']['gap'][1]
    cl['sb2_block'] = any(
        cl['pred'] < o['pred'] <= cl['pred'] + p['swapA_sb2_win']
        and o['li_qual'] is not None
        and abs(o['maxgap']['gap'][1] - ge) > 30
        for o in clusters)
ts = p['turn_thr_scale']
for cl in clusters:
    cl['ctx_pre1200'] = int(((starts >= cl['pred'] - 1200)
                             & (starts < cl['pred'])).sum())
P29._attach_ctx_on(clusters, name, rallies, p)
for cl in clusters:
    ge = cl['maxgap']['gap'][1]
    nxt = [o['pred'] for o in clusters
           if o['pred'] > ge + 60 and o['maxgap']['gap_len'] >= 40]
    end = min(nxt) if nxt else dur
    cl['rest'] = sum(1 for a, b in rallies if ge <= a < end)
rel, rel_q = P29.identity_reliability(clusters, p)
p = dict(p, _distrust=1.0 - rel, _rel_q=rel_q)
print(f"rel {rel:.2f} q {rel_q:.2f} distrust {1 - rel:.2f}")


def cnt_of(cl, last_pred):
    pred = cl['pred']
    cnt = int(((starts >= last_pred) & (starts < pred)).sum())
    if not cl['j_only'] and p['cnt_mode'] in ('max18', 'max18n', 'rescue'):
        cnt18 = int(((starts18 >= last_pred) & (starts18 < pred)).sum())
        if p['cnt_mode'] in ('max18', 'max18n'):
            cnt = max(cnt, cnt18)
        elif cnt < p['cnt_match'] \
                and cnt18 >= p['cnt_rescue_ratio'] * max(cnt, 1):
            cnt = cnt18
    return cnt


def cnt_fb_of(cl, last_pred, cnt16):
    pred = cl['pred']
    cnt18 = int(((starts18 >= last_pred) & (starts18 < pred)).sum())
    if p['cnt_fb_mode'] == '18':
        return cnt18
    if p['cnt_fb_mode'] == 'rescue':
        if cnt16 < p['cnt_match'] \
                and cnt18 >= p['cnt_rescue_ratio'] * max(cnt16, 1):
            return cnt18
    return cnt16


preds = []
history = []
last_pred = 0.0
last_acc = -1e9
last_route = None
for cl in clusters:
    pred = cl['pred']
    near = any(abs(pred - g) <= 260 for g in bounds)
    if preds and pred - last_acc < p['refractory']:
        if near:
            print(f"pred {pred:7.1f} SKIPPED refractory")
        continue
    cnt = cnt_of(cl, last_pred)
    seg = pred - last_pred
    cnt_fb = cnt_fb_of(cl, last_pred, cnt)
    pred_u = pred
    if p['cnt_u_mode'] == 'member_max':
        pred_u = max(float(c['pred']) for c in cl['members'])
    cnt_u = int(((starts_u >= last_pred) & (starts_u < pred_u)).sum())
    n_acc = len(history)
    ok, branch, ov = P29._eval27(
        cl, cnt, seg, last_route, p, LS, dur, ts, 1.0,
        cnt_fb=cnt_fb, li_level=cl['li_level26'], cnt_u=cnt_u,
        last_pred=last_pred, promoted=cl['promoted26'],
        sb_block=cl['sb_block26'], n_acc=n_acc)
    if near:
        mg = cl['maxgap']
        print(f"pred {pred:7.1f} jonly {int(cl['j_only'])} "
              f"cnt {cnt} cnt_u {cnt_u} seg {seg:.0f} rest {cl['rest']} "
              f"h_loc {cl['h_loc']:.2f} li26 {cl['li_level26']} "
              f"promo {int(cl['promoted26'])} sb {int(cl['sb_block26'])} "
              f"gap_len {mg['gap_len']:.0f} turn {mg.get('turnover')} "
              f"-> ok {ok} {branch} ov {ov}")
    if ok:
        epred = ov if ov is not None else pred
        preds.append(epred)
        history.append((epred, cl['maxgap']['gap'][1],
                        branch.split('+')[0]))
        last_pred = epred
        last_acc = epred
        last_route = branch.split('+')[0]
print("preds:", [round(x) for x in preds], "gt:", bounds)

# ---- GT1881 周辺のラリー証拠 ----
print("\n=== rally evidence around GT1881 (1700-2000) ===")
for nm, rr in (('v16', rallies), ('v18', rallies18),
               ('union', union_rallies(rallies, rallies18))):
    near = [(a, b) for a, b in rr if 1650 <= a <= 2050]
    print(nm, [(round(a), round(b)) for a, b in near])
print("\n=== rally evidence around GT1191 (1000-1300) ===")
for nm, rr in (('v16', rallies), ('union',
                                 union_rallies(rallies, rallies18))):
    near = [(a, b) for a, b in rr if 1000 <= a <= 1320]
    print(nm, [(round(a), round(b)) for a, b in near])
print("\n=== rally evidence around GT3471 (3300-3600) ===")
for nm, rr in (('v16', rallies), ('union',
                                 union_rallies(rallies, rallies18))):
    near = [(a, b) for a, b in rr if 3300 <= a <= 3600]
    print(nm, [(round(a), round(b)) for a, b in near])

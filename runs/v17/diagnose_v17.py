#!/usr/bin/env python3
"""v17 診断 (解析専用・パイプライン本体は無変更):
1. 各 GT について、±30s 内の候補を含むクラスタを pipeline_v16 の
   build_clusters で再現し、select のカスケード状態 (last_pred は
   実際の受理 818/1556 を再現) の下で3経路の条件を1つずつ評価して
   落ちた条件を列挙する。
2. idtracks から試合ウィンドウ別の選手クラスタ在席率を出す。
3. 開発3動画の hop 統計と irish を並べる。
"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))
import pipeline_v16 as P

cj = json.loads((ROOT / 'runs/v16/irish_cands.json').read_text())
bounds, LS, dur = cj['gt'], cj['LS'], cj['dur']
l1 = np.load(ROOT / 'runs/v16/irish_l1.npz')
rallies = [tuple(map(float, r)) for r in l1['rallies_f']]
starts = np.array([r[0] for r in rallies])
p = P.P16
clusters = P.build_clusters(cj['candidates'], p)
for cl in clusters:
    ge = cl['maxgap']['gap'][1]
    nxt = [o['pred'] for o in clusters
           if o['pred'] > ge + 60 and o['maxgap']['gap_len'] >= 40]
    end = min(nxt) if nxt else dur
    cl['rest'] = sum(1 for a, b in rallies if ge <= a < end)

# 実際の select のカスケードを再現 (受理は 818 swapB, 1556 match)
ACCEPTED = [(818.0, 'swapB'), (1556.0, 'match')]


def cascade_state(pred):
    last_pred, last_route = 0.0, None
    for t, r in ACCEPTED:
        if t < pred:
            last_pred, last_route = t, r
    cnt = int(((starts >= last_pred) & (starts < pred)).sum())
    return last_pred, last_route, cnt, pred - last_pred


def check_routes(cl):
    pred = cl['pred']
    last_pred, last_route, cnt, seg = cascade_state(pred)
    mg = cl['maxgap']
    out = {}
    # swapA
    fails = []
    if cl['qual'] is None:
        fails.append('qual=None (swapC>=0.5 & n>=2 & sig=1 & play>=0.5 のメンバーなし)')
    if cnt < p['cnt_swap']:
        fails.append(f"cnt {cnt} < {p['cnt_swap']}")
    if seg < p['min_seg']:
        fails.append(f"seg {seg:.0f} < {p['min_seg']}")
    if mg['turnover'] is None or mg['turnover'] < p['turn_swap_min']:
        fails.append(f"turn_maxgap {mg['turnover']} < {p['turn_swap_min']}")
    if not P.kind_guard_swap(cl, LS, p):
        fails.append('kind_guard_swap 不成立')
    out['swapA'] = fails
    # swapB
    fails = []
    if cl['swapC_max'] is None or cl['swapC_max'] < p['swap_thr']:
        fails.append(f"swapC_max {cl['swapC_max']} < {p['swap_thr']} (n>=2 のみ)")
    if mg['gap_len'] < p['gap_long']:
        fails.append(f"gap {mg['gap_len']:.0f} < {p['gap_long']}")
    if cnt < p['cnt_long']:
        fails.append(f"cnt {cnt} < {p['cnt_long']}")
    if seg < p['min_seg']:
        fails.append(f"seg {seg:.0f} < {p['min_seg']}")
    if mg['turnover'] is None or mg['turnover'] < p['turn_long_min']:
        fails.append(f"turn_maxgap {mg['turnover']} < {p['turn_long_min']}")
    out['swapB'] = fails
    # match
    fails = []
    thr = p['turn_match_after'] if last_route == 'match' else p['turn_match']
    if mg['turnover'] is None or mg['turnover'] < thr:
        fails.append(f"turn_maxgap {mg['turnover']} < {thr} (直前受理={last_route})")
    if cnt < p['cnt_match']:
        fails.append(f"cnt {cnt} < {p['cnt_match']}")
    if mg['gap_len'] < p['gap_match']:
        fails.append(f"gap {mg['gap_len']:.0f} < {p['gap_match']}")
    if mg['swap_cluster'] is not None and mg['swap_cluster'] > p['swap_veto']:
        fails.append(f"swapC_maxgap {mg['swap_cluster']} > veto {p['swap_veto']}")
    if not (len(mg['pre']) > 0 and len(mg['post']) > 0):
        fails.append('pre/post アンカー空')
    if cl['rest'] > p['rest_match']:
        fails.append(f"rest {cl['rest']} > {p['rest_match']}")
    if seg < p['min_seg']:
        fails.append(f"seg {seg:.0f} < {p['min_seg']}")
    if not P.kind_guard_match(cl, p):
        fails.append('kind_guard_match 不成立')
    out['match'] = fails
    return out, cnt, seg


print('=== GT ごとの診断 ===')
for g in bounds:
    near = [cl for cl in clusters
            if any(abs(c['pred'] - g) <= 30 for c in cl['members'])]
    if not near:
        print(f'GT {g}: ±30s 内に候補なし → 候補生成 (L1-F ラリー) の段階で喪失')
        continue
    for cl in near:
        res, cnt, seg = check_routes(cl)
        mem = ', '.join(f"{c['kind']}@{c['pred']:.0f}(swapC={c['swap_cluster']},"
                        f"n={c['n_matched']},sig={c['swap_sig']},"
                        f"turn={c['turnover']},gap={c['gap_len']:.0f})"
                        for c in cl['members'])
        print(f"GT {g}: クラスタ pred {cl['pred']:.0f} (Δ{cl['pred'] - g:+.0f}) "
              f"cnt {cnt} seg {seg:.0f} rest {cl['rest']}")
        print(f"   members: {mem}")
        for route, fails in res.items():
            print(f"   {route}: {'受理可' if not fails else '落ち: ' + '; '.join(fails)}")

print()
print('=== 試合ウィンドウ別の idtrack 在席 (sel クラスタ) ===')
idz = np.load(ROOT / 'runs/v15/irish_idtracks.npz')
itimes, itracks = idz['times'], idz['tracks']
sel = [int(x) for x in idz['sel_ids']]
wins = {'M1 (95-1538)': (95, 1538), 'M2 (1880-3310)': (1880, 3310),
        'M3 (3670-4830)': (3670, 4830), 'M4d (5280-5670)': (5280, 5670)}
for nm, (a, b) in wins.items():
    m = (itimes >= a) & (itimes < b)
    pres = {}
    for r, s in enumerate(sel):
        lab = itracks[r][m][:, 2]
        pres[s] = float(np.nanmean(lab == s))
    print(f'  {nm}: ' + ' '.join(f'c{s}:{v:.2f}' for s, v in pres.items()))

print()
print('=== hop 統計の比較 (v15_assign 出力) ===')
for v in ('pool2', 'hillerod', 'gltc', 'irish'):
    d = json.loads((ROOT / f'runs/v15/{v}_v15.json').read_text())
    h = d['hop']
    print(f"  {v}: nonplayer_rate {h['nonplayer_rate']:.2f}, "
          f"band_nonplayer_rate {h['band_nonplayer_rate']:.2f}, "
          f"base_rallies_nonmain {d['base_rallies_nonmain_supported']}/"
          f"{d['n_base_rallies']}, id_rallies {d['n_id_rallies']}")

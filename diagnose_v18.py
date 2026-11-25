#!/usr/bin/env python3
"""v18 診断 (解析専用): 指定構成でカスケードを再現し、各 GT クラスタと
各 FP クラスタについて経路条件の落ちを列挙する。"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v18 as S
import v18_common as C18

P = dict(S.P18)
CFG = dict(mode='full', rep_mode='qual', group_gap_end=True)


def diagnose(name):
    cj = json.loads((S.OUT / f'{name}_cands.json').read_text())
    bounds, LS, dur = cj['gt'], cj['LS'], cj['dur']
    l1 = np.load(S.OUT / f'{name}_l1.npz')
    rallies = [tuple(map(float, r)) for r in l1['rallies_f']]
    starts = np.array([r[0] for r in rallies])
    clusters = S.build_clusters(cj['candidates'], P, CFG['rep_mode'], CFG['group_gap_end'])
    for cl in clusters:
        ge = cl['maxgap']['gap'][1]
        nxt = [o['pred'] for o in clusters
               if o['pred'] > ge + 60 and o['maxgap']['gap_len'] >= 40]
        end = min(nxt) if nxt else dur
        cl['rest'] = sum(1 for a, b in rallies if ge <= a < end)
    # カスケード再現 (pipeline_v18.select と同一条件)
    p = P
    accepted = []
    last_pred, last_acc, last_route = 0.0, -1e9, None
    verdict = {}
    for ci, cl in enumerate(clusters):
        pred = cl['pred']
        if accepted and pred - last_acc < p['refractory']:
            verdict[ci] = 'refractory'
            continue
        cnt = int(((starts >= last_pred) & (starts < pred)).sum())
        seg = pred - last_pred
        mg = cl['maxgap']
        fails = {}
        f = []
        if cl['qual'] is None: f.append('qual=None')
        if cnt < p['cnt_swap']: f.append(f"cnt {cnt}<{p['cnt_swap']}")
        if seg < p['min_seg']: f.append(f"seg {seg:.0f}<{p['min_seg']}")
        if mg['turnover'] is None or mg['turnover'] < p['turn_swap_min']:
            f.append(f"turn {mg['turnover']}<{p['turn_swap_min']}")
        if not S.kind_guard_swap(cl, LS, p): f.append('guard_swap')
        fails['swapA'] = f
        f = []
        if cl['qual'] is None: f.append('qual=None')
        elif cl['qual']['swap_cluster'] < p['swap_strong']:
            f.append(f"qualSwapC {cl['qual']['swap_cluster']:.2f}<{p['swap_strong']}")
        if cnt < p['cnt_swap']: f.append(f"cnt {cnt}<{p['cnt_swap']}")
        if seg < p['min_seg']: f.append(f"seg {seg:.0f}<{p['min_seg']}")
        if mg['turnover'] is None or mg['turnover'] < p['turn_strong_min']:
            f.append(f"turn {mg['turnover']}<{p['turn_strong_min']}")
        if not S.kind_guard_swap(cl, LS, p): f.append('guard_swap')
        fails['swapS'] = f
        f = []
        if cl['swapC_max'] is None or cl['swapC_max'] < p['swap_thr']:
            f.append(f"swapCmax {cl['swapC_max']}<{p['swap_thr']}")
        if mg['gap_len'] < p['gap_long']: f.append(f"gap {mg['gap_len']:.0f}<{p['gap_long']}")
        if cnt < p['cnt_long']: f.append(f"cnt {cnt}<{p['cnt_long']}")
        if seg < p['min_seg']: f.append(f"seg {seg:.0f}<{p['min_seg']}")
        if mg['turnover'] is None or mg['turnover'] < p['turn_long_min']:
            f.append(f"turn {mg['turnover']}<{p['turn_long_min']}")
        fails['swapB'] = f
        f = []
        thr = p['turn_match_after'] if last_route == 'match' else p['turn_match']
        if mg['turnover'] is None or mg['turnover'] < thr:
            f.append(f"turn {mg['turnover']}<{thr}(after={last_route})")
        if cnt < p['cnt_match']: f.append(f"cnt {cnt}<{p['cnt_match']}")
        if mg['gap_len'] < p['gap_match']: f.append(f"gap {mg['gap_len']:.0f}<{p['gap_match']}")
        if cl['veto_swap'] is not None and cl['veto_swap'] > p['swap_veto']:
            f.append(f"vetoSwap {cl['veto_swap']:.2f}>{p['swap_veto']}")
        if not (len(mg['pre']) > 0 and len(mg['post']) > 0): f.append('anchors empty')
        if cl['rest'] > p['rest_match']: f.append(f"rest {cl['rest']}>{p['rest_match']}")
        if seg < p['min_seg']: f.append(f"seg {seg:.0f}<{p['min_seg']}")
        if not S.kind_guard_match(cl, p): f.append('guard_match')
        fails['match'] = f
        route = next((r for r in ('swapA', 'swapS', 'swapB', 'match') if not fails[r]), None)
        if route:
            accepted.append((pred, route))
            verdict[ci] = f'ACCEPT {route} cnt{cnt}'
            last_pred, last_acc, last_route = pred, pred, route
        else:
            verdict[ci] = 'reject: ' + ' | '.join(
                f"{r}: {', '.join(fl)}" for r, fl in fails.items() if fl)
    print(f"===== {name} (accepted: {[(round(t), r) for t, r in accepted]})")
    for ci, cl in enumerate(clusters):
        near_gt = [g for g in bounds if abs(cl['pred'] - g) <= 40]
        is_acc = verdict[ci].startswith('ACCEPT')
        if not near_gt and not is_acc:
            continue
        ms = ', '.join(f"{m['kind']}@{m['pred']:.0f}/g{m['gap_len']:.0f}/ge{m['gap'][1]:.0f}"
                       f"/s{m['swap_cluster'] if m['swap_cluster'] is None else round(m['swap_cluster'], 2)}"
                       f"/n{m['n_matched']}/t{m['turnover'] if m['turnover'] is None else round(m['turnover'], 2)}"
                       for m in cl['members'])
        print(f"  cl@{cl['pred']:.0f} GT{near_gt} -> {verdict[ci]}")
        print(f"      members: {ms}")


if __name__ == '__main__':
    C18.inject()
    for n in C18.VIDEOS_ALL:
        diagnose(n)

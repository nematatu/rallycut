#!/usr/bin/env python3
"""v25 診断2:
 (a) 全8動画: gap が窓端に届き post が空の「メンバー」を列挙し、
     その後の F ラリー本数 (n_after) を測る。tail 経路の分離軸の実測。
 (b) court4 GT593 クラスタと court3 GT1468 付近の li 証拠の詳細。"""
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


def load(name):
    cj = json.loads((P24M.CANDS_DIR / f'{name}_cands.json').read_text())
    bounds, LS, dur = cj['gt'], cj['LS'], cj['dur']
    cands = P20M.filter_cands(cj['candidates'], 'VJ')
    cands = copy.deepcopy(cands)
    for c in cands:
        c['gap_end_r'] = float(c['gap'][1])
    cands = P23M._restore_orig(cands)
    clusters = P21M.build_clusters21(cands, p)
    if p['j_merge']:
        clusters = P22M._merge_j(clusters, p)
    P24M._li_agg(clusters, p)
    l1 = np.load(ROOT / f'runs/v16/{name}_l1.npz')
    starts = np.array([r[0] for r in l1['rallies_f']])
    return clusters, bounds, dur, starts


print('--- (a) 窓端メンバー (gap_end >= dur-15, post 空) ---')
for name in VIDEOS:
    clusters, bounds, dur, starts = load(name)
    for cl in clusters:
        if cl['j_only']:
            continue
        for c in cl['members']:
            if c['gap'][1] >= dur - 15 and len(c['post']) == 0:
                n_after = int(((starts > c['pred']) & (starts <= dur)).sum())
                hit = [g for g in bounds if abs(c['pred'] - g) <= 30]
                print(f"  {name:9s} mem {c['pred']:7.1f} gap_len {c['gap_len']:6.1f} "
                      f"turn {c['turnover']} nm {c['n_matched']} pre {len(c['pre'])} "
                      f"fbpost {c.get('fb_n_post')} n_after {n_after} "
                      f"cl_pred {cl['pred']:7.1f} {'GT' + str(hit) if hit else ''}")

print('--- (b1) court4 GT593 クラスタ ---')
clusters, bounds, dur, starts = load('court4')
for cl in clusters:
    if abs(cl['pred'] - 593) <= 200 and not cl['j_only']:
        q = cl['li_qual']
        print(f"  cl pred {cl['pred']} li_qual "
              f"{(q['pred'], q['li_swap_cluster'], q['li_turnover']) if q else None} "
              f"li_swapC_max {cl['li_swapC_max']} li_mturn {cl['li_mturn']}")
        for c in cl['members']:
            print(f"    mem {c['pred']:7.1f} kind {c['kind']} li_swap "
                  f"{c.get('li_swap_cluster')} nm {c.get('li_n_matched')} "
                  f"turn {c.get('li_turnover')} sig {c.get('li_swap_sig')} "
                  f"play {c.get('li_swap_play')} nplay {c.get('li_n_play_matched')}")

print('--- (b2) court3 GT1468 付近の候補 (±150s) ---')
cj = json.loads((P24M.CANDS_DIR / 'court3_cands.json').read_text())
for c in cj['candidates']:
    if abs(c['pred'] - 1468) <= 150:
        print(f"  pred {c['pred']:7.1f} kind {c['kind']} gap {c['gap_len']:6.1f} "
              f"turn {c['turnover']} swap {c.get('swap_cluster')} nm {c['n_matched']} "
              f"sig {c.get('swap_sig')} li_swap {c.get('li_swap_cluster')} "
              f"li_nm {c.get('li_n_matched')} li_turn {c.get('li_turnover')} "
              f"li_sig {c.get('li_swap_sig')} fb_turn {c.get('fb_turn')} "
              f"fb_frac {c.get('fb_swap_frac')}")

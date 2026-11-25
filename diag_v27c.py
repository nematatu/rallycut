#!/usr/bin/env python3
"""v27 診断3: court3d2 GT3715 周辺クラスタの昇格・ガード状態を出す。"""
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
clusters = P21M.build_clusters21(cands, p)
if p['j_regroup']:
    clusters = P23M._merge_j23(clusters, p)
P26M._li_agg25(clusters, p)
for cl in clusters:
    if not (3500 <= cl['pred'] <= 3900):
        continue
    hl = P26M._h_loc(cl)
    loc = P26M._loc_level(hl, p) if p['loc_gate'] else 0
    print(f"cluster pred {cl['pred']:.0f} j_only {cl['j_only']} rep {cl['rep']['kind']}@{cl['rep']['pred']:.0f}")
    print(f"  maxgap {cl['maxgap']['kind']}@{cl['maxgap']['pred']:.0f} gap {cl['maxgap']['gap']} gap_len {cl['maxgap']['gap_len']:.0f}")
    print(f"  h_loc {hl:.2f} loc {loc} video_level {level} li_qual "
          f"{None if cl['li_qual'] is None else (cl['li_qual']['kind'], round(cl['li_qual']['pred']), round(cl['li_qual']['li_swap_cluster'],2), cl['li_qual'].get('li_swap_play'))}")
    print(f"  li_swapC_max {cl['li_swapC_max']} li_mturn {cl['li_mturn']}")
    for c in cl['members']:
        print(f"    {c['kind']}@{c['pred']:.0f} gap_end {c['gap'][1]:.0f} li_swap "
              f"{None if c.get('li_swap_cluster') is None else round(c['li_swap_cluster'],2)} "
              f"nm {c.get('li_n_matched')} sig {c.get('li_swap_sig')} "
              f"margin {round(c.get('li_sig_margin',0),2)} turn "
              f"{None if c.get('li_turnover') is None else round(c['li_turnover'],2)} "
              f"play {None if c.get('li_swap_play') is None else round(c['li_swap_play'],2)} "
              f"src {c.get('li_src')}")

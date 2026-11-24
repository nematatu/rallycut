#!/usr/bin/env python3
"""v21 診断: irish 見逃し3件 (2628/4240/4830) 付近のクラスタ実測と、
全動画の swap 測定信頼度 (n_matched) の分布を見る。"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v16 as P16M
from pipeline_v16 import P16
import pipeline_v20 as P20M

OUT20 = ROOT / 'runs' / 'v20'


def fmt_c(c):
    return (f"{c['kind']}@{c['pred']:.0f} gap{c['gap_len']:.0f} "
            f"turn={c['turnover']} swap={c['swap_cluster']} "
            f"nmatch={c['n_matched']} sig={c['swap_sig']} "
            f"lull={c.get('lull_len')} src={c.get('src')}")


for name in P20M.VIDEOS:
    cj = json.loads((OUT20 / f'{name}_cands.json').read_text())
    cands = P20M.filter_cands(cj['candidates'], 'VJ')
    clusters = P20M.build_clusters20(cands, P20M.P20)
    print(f"===== {name} (GT {cj['gt']}) =====")
    # n_matched 分布: swap が測れたメンバーの n_matched
    nm = [c['n_matched'] for c in cands if c['swap_cluster'] is not None]
    if nm:
        import collections
        print('  n_matched 分布 (swap 測定あり):',
              dict(sorted(collections.Counter(nm).items())))
    nmj = [c['n_matched'] for c in cands
           if c['kind'] == 'J' and c['swap_cluster'] is not None]
    if nmj:
        import collections
        print('  J の n_matched 分布:',
              dict(sorted(collections.Counter(nmj).items())))
    if name != 'irish':
        continue
    for gt in (2628, 4240, 4830):
        print(f"--- GT {gt} ±120s のクラスタ ---")
        for cl in clusters:
            if abs(cl['pred'] - gt) <= 120:
                mg = cl['maxgap']
                print(f" cluster pred={cl['pred']:.0f} j_only={cl['j_only']} "
                      f"qual={cl['qual'] is not None} "
                      f"swapC_max={cl['swapC_max']} "
                      f"veto_swap={cl.get('veto_swap')} "
                      f"lull_max={cl.get('lull_max')} "
                      f"mg_turn={mg['turnover']} mg_swap={mg['swap_cluster']} "
                      f"mg_nmatch={mg['n_matched']} mg_gap={mg['gap_len']:.0f}")
                for c in cl['members']:
                    print('    ', fmt_c(c))

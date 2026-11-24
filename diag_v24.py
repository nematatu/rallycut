#!/usr/bin/env python3
"""v24 診断: クラスタ単位で全域/li 証拠を並べて表示する。"""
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


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else 'court2sf'
    gap = sys.argv[2] if len(sys.argv) > 2 else '60'
    cdir = ROOT / 'runs' / f'v24_sg{gap}'
    p = dict(P24M.P24F)
    cj = json.loads((cdir / f'{name}_cands.json').read_text())
    bounds = cj['gt']
    print(f'{name}: health {P24M.identity_health(cj["candidates"]):.3f} '
          f'GT {bounds}')
    cands = P20M.filter_cands(cj['candidates'], 'VJ')
    cands = copy.deepcopy(cands)
    if p['gap_mode'] == 'orig':
        cands = P23M._restore_orig(cands)
    clusters = P21M.build_clusters21(cands, p)
    if p['j_merge']:
        clusters = P22M._merge_j(clusters, p)
    P24M._li_agg(clusters, p)
    for cl in clusters:
        mg = cl['maxgap']
        near = [g for g in bounds if abs(cl['pred'] - g) <= 45]
        if not near and not cl['j_only']:
            continue
        q = cl['li_qual']
        print(f"cl pred {cl['pred']:7.1f} {'GT' + str(near) if near else ''} "
              f"j={cl['j_only']} members {len(cl['members'])} "
              f"mg {mg['kind']}@{mg['pred']:.0f} gap {mg['gap_len']:.0f}")
        print(f"   global: qual {'Y' if cl['qual'] else '-'} "
              f"swapCmax {cl['swapC_max']} mg turn {mg['turnover']} "
              f"swapC {mg['swap_cluster']} nm {mg['n_matched']} "
              f"sig {mg['swap_sig']}")
        print(f"   li: qual {'Y' if q else '-'}"
              f"{'' if not q else ' @' + format(q['pred'], '.0f') + ' swapC ' + format(q['li_swap_cluster'], '.2f') + ' turn ' + str(q['li_turnover']) + ' play ' + str(q['li_swap_play'])}"
              f" swapCmax {cl['li_swapC_max']} mg turn "
              f"{mg.get('li_turnover')} swapC {mg.get('li_swap_cluster')} "
              f"nm {mg.get('li_n_matched')} sig {mg.get('li_swap_sig')} "
              f"npre/post {mg.get('li_n_pre')}/{mg.get('li_n_post')} "
              f"seg {mg.get('li_seg_pre')}->{mg.get('li_seg_post')}")


if __name__ == '__main__':
    main()

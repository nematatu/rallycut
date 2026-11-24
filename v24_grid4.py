#!/usr/bin/env python3
"""v24 グリッド第4ラウンド: limatch の nm 下限 2 (コード側で固定)
+ turnover のメンバー集約 (li_turn_src='member') の効果を見る。"""
import sys, json
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v24 as P24M
from v24_grid import eval_cfg

OUT = ROOT / 'runs' / 'v24'
BASE = dict(li_swap=True, li_match=True, li_turn_swap_min=0.2,
            li_match_sameseg=True, li_qual_play_strict=True,
            li_gate='video', li_health_thr=0.035)


def main():
    grids = []
    for src in ('mg', 'member'):
        for vm in ('mg', 'sig'):
            for gap in (60, 45, 120):
                grids.append((f'r4_src{src}_veto{vm}_sg{gap}', gap,
                              dict(BASE, li_turn_src=src,
                                   li_veto_mode=vm)))
    grids.append(('r4_matchonly_member_sig_sg60', 60,
                  dict(li_match=True, li_match_sameseg=True,
                       li_turn_src='member', li_veto_mode='sig',
                       li_gate='video', li_health_thr=0.035)))
    results = {}
    for tag, gap, over in grids:
        tp, fp, prec, rec, per, _ = eval_cfg(gap, over)
        results[tag] = dict(tp=tp, fp=fp, precision=prec, recall=rec,
                            per=per)
        print(f'{tag:32s} P {prec:.2f} / R {rec:.2f} (TP{tp}/FP{fp}) '
              f'c2sf {per["court2sf"]}')
    (OUT / 'grid_v24_r4.json').write_text(
        json.dumps(results, ensure_ascii=False, indent=1))
    print('saved runs/v24/grid_v24_r4.json')


if __name__ == '__main__':
    main()

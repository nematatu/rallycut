#!/usr/bin/env python3
"""v24 グリッド第6ラウンド: 最良構成 (r5 member/sig) に
li_cnt_swap (li swap 経路の本数下限) を重ねる。"""
import sys, json
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v24 as P24M
from v24_grid import eval_cfg

OUT = ROOT / 'runs' / 'v24'
BASE = dict(li_swap=True, li_match=True, li_turn_swap_min=0.2,
            li_match_sameseg=True, li_qual_play_strict=True,
            li_gate='video', li_health_thr=0.035,
            li_turn_src='member', li_veto_mode='sig')


def main():
    grids = []
    for cs in (None, 26, 30, 34):
        for gap in (60, 45):
            grids.append((f'r6_cntswap{cs}_sg{gap}', gap,
                          dict(BASE, li_cnt_swap=cs)))
    results = {}
    for tag, gap, over in grids:
        tp, fp, prec, rec, per, _ = eval_cfg(gap, over)
        results[tag] = dict(tp=tp, fp=fp, precision=prec, recall=rec,
                            per=per)
        print(f'{tag:26s} P {prec:.2f} / R {rec:.2f} (TP{tp}/FP{fp}) '
              f'c2sf {per["court2sf"]}')
    (OUT / 'grid_v24_r6.json').write_text(
        json.dumps(results, ensure_ascii=False, indent=1))
    print('saved runs/v24/grid_v24_r6.json')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""v24 グリッド第2ラウンド: ラウンド1の診断に基づく保護機構
(li_turn_swap_min 緩和 / limatch の同一区間条件 / qual の play 厳格化)
の組み合わせを評価する。"""
import sys, json
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v24 as P24M
from v24_grid import eval_cfg

OUT = ROOT / 'runs' / 'v24'


def main():
    base = dict(li_swap=True, li_match=True, li_veto_mode='mg')
    grids = [
        ('r2_base', 60, dict(base)),
        ('r2_turn02', 60, dict(base, li_turn_swap_min=0.2)),
        ('r2_sameseg', 60, dict(base, li_match_sameseg=True)),
        ('r2_playstrict', 60, dict(base, li_qual_play_strict=True)),
        ('r2_turn02_sameseg', 60, dict(base, li_turn_swap_min=0.2,
                                       li_match_sameseg=True)),
        ('r2_turn02_playstrict', 60, dict(base, li_turn_swap_min=0.2,
                                          li_qual_play_strict=True)),
        ('r2_sameseg_playstrict', 60, dict(base, li_match_sameseg=True,
                                           li_qual_play_strict=True)),
        ('r2_all', 60, dict(base, li_turn_swap_min=0.2,
                            li_match_sameseg=True,
                            li_qual_play_strict=True)),
        ('r2_all_sg45', 45, dict(base, li_turn_swap_min=0.2,
                                 li_match_sameseg=True,
                                 li_qual_play_strict=True)),
        ('r2_all_sg120', 120, dict(base, li_turn_swap_min=0.2,
                                   li_match_sameseg=True,
                                   li_qual_play_strict=True)),
        ('r2_swaponly_all', 60, dict(li_swap=True, li_turn_swap_min=0.2,
                                     li_qual_play_strict=True)),
        ('r2_matchonly_sameseg', 60, dict(li_match=True,
                                          li_veto_mode='mg',
                                          li_match_sameseg=True)),
    ]
    results = {}
    for tag, gap, over in grids:
        tp, fp, prec, rec, per, _ = eval_cfg(gap, over)
        results[tag] = dict(tp=tp, fp=fp, precision=prec, recall=rec,
                            per=per)
        print(f'{tag:26s} P {prec:.2f} / R {rec:.2f} (TP{tp}/FP{fp}) '
              f'c2sf {per["court2sf"]}')
    (OUT / 'grid_v24_r2.json').write_text(
        json.dumps(results, ensure_ascii=False, indent=1))
    print('saved runs/v24/grid_v24_r2.json')


if __name__ == '__main__':
    main()

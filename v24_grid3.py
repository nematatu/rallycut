#!/usr/bin/env python3
"""v24 グリッド第3ラウンド: 集合マッチングの普遍化 + 同一性
健全度ゲート (li_gate='video') の検証。ゲートが効けば開発6動画は
P23F と完全一致し、court2sf でのみ li 経路が動くはず。"""
import sys, json
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v24 as P24M
from v24_grid import eval_cfg

OUT = ROOT / 'runs' / 'v24'

ALL = dict(li_swap=True, li_match=True, li_veto_mode='mg',
           li_turn_swap_min=0.2, li_match_sameseg=True,
           li_qual_play_strict=True)


def main():
    grids = [
        ('r3_gate035_all_sg60', 60, dict(ALL, li_gate='video',
                                         li_health_thr=0.035)),
        ('r3_gate035_all_sg120', 120, dict(ALL, li_gate='video',
                                           li_health_thr=0.035)),
        ('r3_gate035_all_sg45', 45, dict(ALL, li_gate='video',
                                         li_health_thr=0.035)),
        ('r3_gate035_matchonly_sg60', 60,
         dict(li_match=True, li_veto_mode='mg', li_match_sameseg=True,
              li_gate='video', li_health_thr=0.035)),
        ('r3_gate035_swaponly_sg60', 60,
         dict(li_swap=True, li_turn_swap_min=0.2,
              li_qual_play_strict=True,
              li_gate='video', li_health_thr=0.035)),
        ('r3_gateoff_all_sg60', 60, dict(ALL)),
        ('r3_gate030_all_sg60', 60, dict(ALL, li_gate='video',
                                         li_health_thr=0.030)),
        ('r3_gate045_all_sg60', 60, dict(ALL, li_gate='video',
                                         li_health_thr=0.045)),
    ]
    results = {}
    for tag, gap, over in grids:
        tp, fp, prec, rec, per, res = eval_cfg(gap, over)
        results[tag] = dict(tp=tp, fp=fp, precision=prec, recall=rec,
                            per=per,
                            health={r['video']: round(
                                r['identity_health'], 3) for r in res},
                            li_on={r['video']: r['li_on'] for r in res})
        print(f'{tag:30s} P {prec:.2f} / R {rec:.2f} (TP{tp}/FP{fp}) '
              f'c2sf {per["court2sf"]}')
    (OUT / 'grid_v24_r3.json').write_text(
        json.dumps(results, ensure_ascii=False, indent=1))
    print('saved runs/v24/grid_v24_r3.json')


if __name__ == '__main__':
    main()

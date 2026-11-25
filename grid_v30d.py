#!/usr/bin/env python3
"""v30 グリッド stage4: 凍結候補のプラトー確認。"""
import sys, json
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v30 as P30
from grid_v30 import ev, show, diff

OUT = ROOT / 'runs' / 'v30'
FROZEN = dict(sb_gap_src='robust', sb_patho_min=600.0,
              solo_on=True, contra_thr=0.12, under_thr=0.99,
              soloL_cnt_mode='u', soloL_cnt_u_min=16,
              soloT_li_turn_min=0.5,
              pos_corr=True, pos_corr_gap_min=300.0,
              pos_corr_win=45.0, pos_corr_max_shift=40.0,
              pos_corr_types=('contra',))


def main():
    results = {}
    ctrl = ev({})
    base_per = ctrl['per']
    r = ev(FROZEN)
    results['FROZEN'] = r
    show('FROZEN candidate', r)
    diff('FROZEN', r, base_per)
    print('per-video:', r['per'])
    for tag, over in {
        'sb pmin500': dict(FROZEN, sb_patho_min=500.0),
        'sb pmin700': dict(FROZEN, sb_patho_min=700.0),
        'contra_thr0.11': dict(FROZEN, contra_thr=0.11),
        'contra_thr0.13': dict(FROZEN, contra_thr=0.13),
        'Lu14': dict(FROZEN, soloL_cnt_u_min=14),
        'Lu20': dict(FROZEN, soloL_cnt_u_min=20),
        'pos win30': dict(FROZEN, pos_corr_win=30.0),
        'pos gmin600': dict(FROZEN, pos_corr_gap_min=600.0),
        'soloT turn0.55': dict(FROZEN, soloT_turn_min=0.55),
        'soloL turn0.35': dict(FROZEN, soloL_turn_min=0.35),
    }.items():
        r = ev(over)
        results[tag] = r
        show(tag, r)
        diff(tag, r, base_per)
    (OUT / 'grid_v30_stage4.json').write_text(json.dumps(
        results, ensure_ascii=False, indent=1))
    print('saved runs/v30/grid_v30_stage4.json')


if __name__ == '__main__':
    main()

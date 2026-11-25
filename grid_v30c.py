#!/usr/bin/env python3
"""v30 グリッド stage3: 機構の組み合わせ。"""
import sys, json
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v30 as P30
from grid_v30 import ev, show, diff

OUT = ROOT / 'runs' / 'v30'
SB = dict(sb_gap_src='robust', sb_patho_min=600.0)
SOLO = dict(solo_on=True, contra_thr=0.12, under_thr=0.99,
            soloL_cnt_mode='u', soloL_cnt_u_min=16,
            soloT_li_turn_min=0.5)
POS40 = dict(pos_corr=True, pos_corr_gap_min=300.0,
             pos_corr_win=45.0, pos_corr_max_shift=40.0,
             pos_corr_types=('contra',))
POS30 = dict(POS40, pos_corr_max_shift=30.0)


def main():
    results = {}
    ctrl = ev({})
    base_per = ctrl['per']
    show('ctrl (P29F)', ctrl)
    combos = {
        'sb600+pos40': dict(SB, **POS40),
        'sb600+solo': dict(SB, **SOLO),
        'solo+pos40': dict(SOLO, **POS40),
        'sb600+solo+pos40': dict(SB, **SOLO, **POS40),
        'sb600+solo+pos30': dict(SB, **SOLO, **POS30),
    }
    for tag, over in combos.items():
        r = ev(over)
        results[tag] = r
        show(tag, r)
        diff(tag, r, base_per)
    (OUT / 'grid_v30_stage3.json').write_text(json.dumps(
        results, ensure_ascii=False, indent=1))
    print('saved runs/v30/grid_v30_stage3.json')


if __name__ == '__main__':
    main()

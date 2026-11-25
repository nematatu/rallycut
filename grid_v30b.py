#!/usr/bin/env python3
"""v30 グリッド stage2: stage1 の知見を受けた改良版の探索。
- sb: 病理 gap の下限を引き上げる (irish の load-bearing な
  sb を壊さないため)。
- pos: max_shift を絞る / contra 型のみに限定する。
- soloL: 本数条件を union 本数のみに。soloT: li turn 裏付け。
"""
import sys, json
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v30 as P30
from grid_v30 import ev, show, diff

OUT = ROOT / 'runs' / 'v30'
BASE_PER = None


def main():
    results = {}
    ctrl = ev({})
    base_per = ctrl['per']
    show('ctrl (P29F)', ctrl)

    for pmin in (600.0, 1000.0):
        over = dict(sb_gap_src='robust', sb_patho_min=pmin)
        r = ev(over)
        tag = f"sb robust pmin{pmin}"
        results[tag] = r
        show(tag, r)
        diff(tag, r, base_per)

    for gmin, win, shift, types in (
            (300.0, 45.0, 30.0, None), (300.0, 45.0, 40.0, None),
            (300.0, 30.0, 40.0, None), (600.0, 45.0, 40.0, None),
            (300.0, 45.0, 40.0, ('contra',)),
            (300.0, 45.0, 30.0, ('contra',))):
        over = dict(pos_corr=True, pos_corr_gap_min=gmin,
                    pos_corr_win=win, pos_corr_max_shift=shift,
                    pos_corr_types=types)
        r = ev(over)
        tag = f"pos gmin{gmin} win{win} shift{shift} types{types}"
        results[tag] = r
        show(tag, r)
        diff(tag, r, base_per)

    for lu, lt_guard in ((14, 0.5), (16, 0.5), (18, 0.5), (20, 0.5),
                         (16, 0.0), (18, 0.0)):
        over = dict(solo_on=True, contra_thr=0.12, under_thr=0.99,
                    soloL_cnt_mode='u', soloL_cnt_u_min=lu,
                    soloT_li_turn_min=lt_guard)
        r = ev(over)
        tag = f"solo2 Lu{lu} Tguard{lt_guard}"
        results[tag] = r
        show(tag, r)
        diff(tag, r, base_per)

    (OUT / 'grid_v30_stage2.json').write_text(json.dumps(
        results, ensure_ascii=False, indent=1))
    print('saved runs/v30/grid_v30_stage2.json')


if __name__ == '__main__':
    main()

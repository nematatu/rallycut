#!/usr/bin/env python3
"""v30 グリッド: 3 機構 (sb 頑健照合 / 位置補正 / 単独受理) を
13 動画 (GT76) で個別 → 組み合わせの順に探索する。土台は P29F。"""
import sys, json, itertools
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v30 as P30

OUT = ROOT / 'runs' / 'v30'
OUT.mkdir(parents=True, exist_ok=True)
BASE = dict(P30.P29F)


def ev(over):
    p = dict(BASE, **over)
    res = [P30.select(n, p, verbose=False) for n in P30.VIDEOS]
    tp, fp, prec, rec = P30.combined(res)
    per = {r['video']: (r['tp'], r['fp']) for r in res}
    return dict(tp=tp, fp=fp, P=round(prec, 3), R=round(rec, 3),
                per=per)


CTRL = dict(tp=53, fp=18)


def show(tag, r):
    d = []
    for n, (t, f) in r['per'].items():
        pass
    print(f"{tag:56s} P {r['P']:.2f} / R {r['R']:.2f} "
          f"(TP{r['tp']}/FP{r['fp']})")


def diff(tag, r, base_per):
    ch = {n: (r['per'][n][0] - base_per[n][0],
              r['per'][n][1] - base_per[n][1])
          for n in r['per']
          if r['per'][n] != base_per[n]}
    if ch:
        print(f"    diff vs ctrl: {ch}")


def main():
    results = {}
    ctrl = ev({})
    results['ctrl'] = ctrl
    show('ctrl (P29F)', ctrl)
    base_per = ctrl['per']

    # ---- stage 1: sb 頑健照合 ----
    for src, pmin in (('robust', 300.0), ('robust', 200.0),
                      ('robust', 120.0)):
        over = dict(sb_gap_src=src, sb_patho_min=pmin)
        r = ev(over)
        tag = f"sb {src} pmin{pmin}"
        results[tag] = r
        show(tag, r)
        diff(tag, r, base_per)

    # ---- stage 2: 位置補正 ----
    for gmin, win, shift in ((300.0, 45.0, 90.0), (200.0, 45.0, 90.0),
                             (120.0, 45.0, 90.0), (300.0, 30.0, 90.0),
                             (300.0, 60.0, 120.0), (240.0, 45.0, 60.0)):
        over = dict(pos_corr=True, pos_corr_gap_min=gmin,
                    pos_corr_win=win, pos_corr_max_shift=shift)
        r = ev(over)
        tag = f"pos gmin{gmin} win{win} shift{shift}"
        results[tag] = r
        show(tag, r)
        diff(tag, r, base_per)

    # ---- stage 3: 単独受理 (型ゲート既定) ----
    for lt, lu, tt, tu in ((0.5, 26, 0.6, 14), (0.35, 26, 0.6, 14),
                           (0.5, 20, 0.6, 14), (0.5, 26, 0.55, 12),
                           (0.6, 26, 0.65, 16), (0.5, 26, 0.6, 10)):
        over = dict(solo_on=True, soloL_turn_min=lt,
                    soloL_cnt_u_min=lu, soloT_turn_min=tt,
                    soloT_cnt_u_min=tu)
        r = ev(over)
        tag = f"solo L{lt}/{lu} T{tt}/{tu}"
        results[tag] = r
        show(tag, r)
        diff(tag, r, base_per)

    # ---- stage 4: 型ゲートの閾値を振る (solo 既定値) ----
    for ct, ut in ((0.10, 0.30), (0.15, 0.40), (0.20, 0.50),
                   (0.12, 0.99), (0.99, 0.35), (0.99, 0.99)):
        over = dict(solo_on=True, contra_thr=ct, under_thr=ut)
        r = ev(over)
        tag = f"solo typegate contra{ct} under{ut}"
        results[tag] = r
        show(tag, r)
        diff(tag, r, base_per)

    (OUT / 'grid_v30_stage1.json').write_text(json.dumps(
        results, ensure_ascii=False, indent=1))
    print('saved runs/v30/grid_v30_stage1.json')


if __name__ == '__main__':
    main()

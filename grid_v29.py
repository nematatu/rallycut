#!/usr/bin/env python3
"""v29 グリッド: distrust 機構 (dw) と構造経路 (struct) を
12 動画 (GT72) で段階的に探索する。土台は P28F。"""
import sys, json, itertools
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v29 as P29

OUT = ROOT / 'runs' / 'v29'
OUT.mkdir(parents=True, exist_ok=True)
BASE = dict(P29.P28F)


def ev(over):
    p = dict(BASE, **over)
    res = [P29.select(n, p, verbose=False) for n in P29.VIDEOS]
    tp, fp, prec, rec = P29.combined(res)
    per = {r['video']: (r['tp'], r['fp']) for r in res}
    return dict(tp=tp, fp=fp, P=round(prec, 3), R=round(rec, 3),
                per=per)


def show(tag, r):
    print(f"{tag:58s} P {r['P']:.2f} / R {r['R']:.2f} "
          f"(TP{r['tp']}/FP{r['fp']})")


def main():
    results = {}
    # ---- stage 1: dw 機構 (struct OFF) ----
    best = None
    for dwa, dwb, dwm, dwj in itertools.product(
            (0.0, 45.0, 60.0, 90.0), (0.0, 0.2, 0.35),
            (0.0, 0.15, 0.3), (0.0, 0.2)):
        over = dict(dwA_gap=dwa, dwB_turn=dwb, dwM_turn=dwm,
                    dwJ_turn=dwj)
        tag = f"dw A{dwa} B{dwb} M{dwm} J{dwj}"
        r = ev(over)
        results[tag] = r
        score = (r['tp'] - r['fp'], r['tp'])
        if best is None or score > best[0]:
            best = (score, over, r)
        show(tag, r)
    print('--- stage1 best:', best[1], best[2]['P'], best[2]['R'])
    # ---- stage 1b: rel マッピングを振る ----
    for stat, lo, hi in (('q25', 0.10, 0.28), ('q25', 0.15, 0.32),
                         ('q25', 0.18, 0.40), ('q60', 0.14, 0.43),
                         ('q60', 0.18, 0.40), ('qall', 0.13, 0.33)):
        over = dict(best[1], rel_stat=stat, rel_lo=lo, rel_hi=hi)
        tag = f"rel {stat} {lo}-{hi} + bestdw"
        r = ev(over)
        results[tag] = r
        show(tag, r)
        score = (r['tp'] - r['fp'], r['tp'])
        if score > best[0]:
            best = (score, over, r)
    print('--- stage1b best:', best[1], best[2]['P'], best[2]['R'])
    # ---- stage 2: struct 経路 ----
    sbest = best
    for cnt, gap, rest, dmin, contra in itertools.product(
            (14, 16, 18, 20), (40.0, 60.0, 90.0), (10, 12),
            (0.5, 0.8, 1.0), (True, False)):
        over = dict(best[1], struct_on=True, struct_cnt_min=cnt,
                    struct_gap_min=gap, struct_rest_max=rest,
                    struct_d_min=dmin, struct_contra=contra)
        tag = (f"struct cnt{cnt} gap{gap} rest{rest} dmin{dmin} "
               f"contra{int(contra)}")
        r = ev(over)
        results[tag] = r
        score = (r['tp'] - r['fp'], r['tp'])
        if score > sbest[0]:
            sbest = (score, over, r)
        show(tag, r)
    print('--- stage2 best:', sbest[1], sbest[2]['P'], sbest[2]['R'])
    (OUT / 'grid_v29.json').write_text(json.dumps(
        dict(results=results, best_dw=best[1], best_all=sbest[1]),
        ensure_ascii=False, indent=1))
    print('saved runs/v29/grid_v29.json')


if __name__ == '__main__':
    main()

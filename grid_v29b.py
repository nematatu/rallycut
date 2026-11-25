#!/usr/bin/env python3
"""v29 グリッド第2段: dw 最良構成の上に、struct の先読み /
弱同一性下限を組み合わせる。"""
import sys, json, itertools
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v29 as P29

OUT = ROOT / 'runs' / 'v29'
BASE = dict(P29.P28F, dwA_gap=45.0, dwJ_turn=0.2)


def ev(over):
    p = dict(BASE, **over)
    res = [P29.select(n, p, verbose=False) for n in P29.VIDEOS]
    tp, fp, prec, rec = P29.combined(res)
    return dict(tp=tp, fp=fp, P=round(prec, 3), R=round(rec, 3),
                per={r['video']: (r['tp'], r['fp']) for r in res})


def main():
    results = {}
    best = None
    for cnt, gap, rest, dmin, la, wt in itertools.product(
            (16, 20), (60.0, 90.0), (6, 10), (0.8, 1.0),
            (False, True), (0.0, 0.15)):
        over = dict(struct_on=True, struct_cnt_min=cnt,
                    struct_gap_min=gap, struct_rest_max=rest,
                    struct_d_min=dmin, struct_lookahead=la,
                    struct_weak_turn=wt, struct_contra=True)
        tag = (f"s2 cnt{cnt} gap{gap} rest{rest} dmin{dmin} "
               f"la{int(la)} wt{wt}")
        r = ev(over)
        results[tag] = r
        print(f"{tag:44s} P {r['P']:.2f} / R {r['R']:.2f} "
              f"(TP{r['tp']}/FP{r['fp']}) c5d2 {r['per']['court5d2']} "
              f"pool2 {r['per']['pool2']}", flush=True)
        score = (r['tp'] - r['fp'], r['tp'])
        if best is None or score > best[0]:
            best = (score, over, r)
    print('--- grid2 best:', best[1], best[2]['P'], best[2]['R'])
    (OUT / 'grid_v29b.json').write_text(json.dumps(
        dict(results=results, best=best[1]), ensure_ascii=False,
        indent=1))
    print('saved runs/v29/grid_v29b.json')


if __name__ == '__main__':
    main()

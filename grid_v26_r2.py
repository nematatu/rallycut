#!/usr/bin/env python3
"""v26 グリッド r2: r1 最良 (cap1/sb/cnt) の周辺と x 併用、nb の
小さい閾値での保険効果を測る。"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v26 as P

BASE = dict(P.P25F)


def trial(tag, over):
    p = dict(BASE, **over)
    res, (tp, fp, prec, rec) = P.run(tag, p=p, verbose=False, save=False)
    per = {r['video']: (r['tp'], r['fp']) for r in res}
    print(f"{tag}: TP{tp} FP{fp} P {prec:.3f} R {rec:.3f}  " +
          ' '.join(f"{v}:{a}/{b}" for v, (a, b) in per.items()))
    return dict(tag=tag, over={k: str(v) for k, v in over.items()},
                tp=tp, fp=fp, prec=prec, rec=rec, per=per)


def main():
    out = []
    best = dict(loc_gate=True, loc_cap=1, nb_on=False, promo_cnt_min=26)
    out.append(trial('best_x', dict(best, x_on=True)))
    for pc in (None, 24, 28, 30, 34):
        out.append(trial(f'best_pc{pc}', dict(best, promo_cnt_min=pc,
                                              x_on=True)))
    for lm in (0.3, 0.6):
        out.append(trial(f'best_lm{lm}', dict(best, loc_mid=lm,
                                              x_on=True)))
    for nb in (30.0, 45.0, 60.0):
        out.append(trial(f'best_nb{int(nb)}',
                         dict(best, nb_on=True, nb_min=nb, x_on=True)))
    (ROOT / 'runs/v26/grid_v26_r2.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=1))
    print('saved runs/v26/grid_v26_r2.json')


if __name__ == '__main__':
    main()

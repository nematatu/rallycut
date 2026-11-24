#!/usr/bin/env python3
"""v26 グリッド: 局所ゲート (loc_mid/loc_cap/nb_min/promo_cnt) と
xmatch の効果を9動画 (GT44) で測る。土台は P25F。"""
import itertools, json, sys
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
    # 1) xmatch 単独
    out.append(trial('x_only', dict(x_on=True)))
    # 2) 局所ゲート単独グリッド
    for cap, nb, pc in itertools.product(
            (1, 2), (90.0, 120.0, 180.0), (None, 26)):
        out.append(trial(f'loc_cap{cap}_nb{int(nb)}_pc{pc}',
                         dict(loc_gate=True, loc_cap=cap, nb_min=nb,
                              promo_cnt_min=pc, x_on=False)))
    # 3) nb OFF / sb OFF の切り分け (cap=1)
    out.append(trial('loc_cap1_nboff_pc26',
                     dict(loc_gate=True, loc_cap=1, nb_on=False,
                          promo_cnt_min=26, x_on=False)))
    out.append(trial('loc_cap1_nb120_pc26_sboff',
                     dict(loc_gate=True, loc_cap=1, nb_min=120.0,
                          promo_cnt_min=26, sb_on=False, x_on=False)))
    out.append(trial('loc_cap1_nb120_pcNone',
                     dict(loc_gate=True, loc_cap=1, nb_min=120.0,
                          promo_cnt_min=None, x_on=False)))
    # 4) loc_mid 変動
    for lm in (0.3, 0.6):
        out.append(trial(f'loc_cap1_nb120_pc26_lm{lm}',
                         dict(loc_gate=True, loc_cap=1, nb_min=120.0,
                              promo_cnt_min=26, loc_mid=lm, x_on=False)))
    (ROOT / 'runs/v26/grid_v26_r1.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=1))
    print('saved runs/v26/grid_v26_r1.json')


if __name__ == '__main__':
    main()

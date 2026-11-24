#!/usr/bin/env python3
"""v22 グリッド第3ラウンド: J 限定正規化 + veto 免除の検証。"""
import sys, json
sys.path.insert(0, '.')
import pipeline_v22 as P22M

BASE = dict(j_merge=True, endwin=True, endwin_gap_min=200.0,
            swapB_gap_hi=240.0)
CONFIGS = {
    'R1_mech': dict(BASE),
    'R2_waive': dict(BASE, j_veto_waive_nm=4),
    'R3_jnorm_all': dict(BASE, j_norm='div', j_norm_scope='all'),
    'R4_waive_jnorm_all': dict(BASE, j_veto_waive_nm=4,
                               j_norm='div', j_norm_scope='all'),
    'R5_waive_jnorm_jonly': dict(BASE, j_veto_waive_nm=4,
                                 j_norm='div', j_norm_scope='jonly'),
    'R6_waive_jnorm_q60': dict(BASE, j_veto_waive_nm=4,
                               j_norm='div', j_norm_scope='all',
                               j_norm_q=60.0),
    'R7_waive_jnorm_q90': dict(BASE, j_veto_waive_nm=4,
                               j_norm='div', j_norm_scope='all',
                               j_norm_q=90.0),
    'R8_final_noGapHi': dict(j_merge=True, endwin=True,
                             endwin_gap_min=200.0, j_veto_waive_nm=4,
                             j_norm='div', j_norm_scope='all'),
}

def main():
    out = {}
    for tag, over in CONFIGS.items():
        p = dict(P22M.P22, **over)
        res = [P22M.select(n, p, verbose=False) for n in P22M.VIDEOS]
        tp, fp, prec, rec = P22M.combined(res)
        per = {r['video']: (r['tp'], r['fp']) for r in res}
        out[tag] = dict(tp=tp, fp=fp, precision=prec, recall=rec, per=per,
                        j_scales={r['video']: round(r['j_scale'], 3)
                                  for r in res})
        print(f"{tag:22s} P {prec:.2f} / R {rec:.2f} (TP{tp}/FP{fp}) | "
              + ' '.join(f"{v}:{t}/{f}" for v, (t, f) in per.items()))
    (P22M.OUT / 'grid_v22_r3.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=1))
    print('saved runs/v22/grid_v22_r3.json')

if __name__ == '__main__':
    main()

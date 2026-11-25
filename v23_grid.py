#!/usr/bin/env python3
"""v23 グリッド第2ラウンド: 外科的救済 (fb_waive / j_regroup) の切り分け。
全面再計算 (robust/hybrid) は較正破壊のため棄却済み (grid_v23.json)。"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import pipeline_v23 as P

CONFIGS = [
    ('ctrl', dict()),
    ('waive', dict(fb_waive=True)),
    ('waive_n10', dict(fb_waive=True, fb_n_min=10)),
    ('waive_n40', dict(fb_waive=True, fb_n_min=40)),
    ('regroup', dict(j_regroup=True)),
    ('waive_regroup', dict(fb_waive=True, j_regroup=True)),
    ('waive_regroup_p240', dict(fb_waive=True, j_regroup=True,
                                patho_thr=240.0)),
    ('waive_regroup_p400', dict(fb_waive=True, j_regroup=True,
                                patho_thr=400.0)),
    ('waive_fbmatch', dict(fb_waive=True, fb_match=True)),
    ('waive_fbswap', dict(fb_waive=True, fb_swap=True)),
    ('waive_both', dict(fb_waive=True, fb_swap=True, fb_match=True)),
    ('waive_regroup_both', dict(fb_waive=True, j_regroup=True,
                                fb_swap=True, fb_match=True)),
]

if __name__ == '__main__':
    out = {}
    for tag, over in CONFIGS:
        res, (tp, fp, prec, rec) = P.run(tag, p=over, verbose=False,
                                         save=False)
        per = {r['video']: (r['tp'], r['fp']) for r in res}
        out[tag] = dict(tp=tp, fp=fp, precision=prec, recall=rec, per=per)
        print(f"{tag:24s} P {prec:.2f} / R {rec:.2f} (TP{tp}/FP{fp}) "
              + " ".join(f"{v} {t}/{f}" for v, (t, f) in per.items()),
              flush=True)
    (P.OUT / 'grid_v23_r2.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=1))
    print('saved runs/v23/grid_v23_r2.json')

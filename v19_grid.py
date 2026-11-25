import sys, json
from pathlib import Path
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v18 as S
import v18_common as C18
S.OUT = ROOT / 'runs' / 'v19'
C18.inject()
rows = []
for grp in (False, True):
    for rep in ('v16', 'latestR', 'latestR_min', 'qual'):
        for mode in ('v16rules', 'full'):
            cfg = dict(group_gap_end=grp, rep_mode=rep, mode=mode)
            res = [S.select(n, S.P18, verbose=False, **cfg) for n in C18.VIDEOS_ALL]
            tp, fp, prec, rec = S.combined(res)
            per = {r['video']: (round(r['precision'],2), round(r['recall'],2)) for r in res}
            rows.append(dict(cfg=cfg, tp=tp, fp=fp, precision=prec, recall=rec, per_video=per))
            print(f"grp{int(grp)} rep {rep:11s} mode {mode:8s}: P {prec:.2f} R {rec:.2f} (TP{tp}/FP{fp}) | " +
                  " ".join(f"{k} {v[0]:.2f}/{v[1]:.2f}" for k, v in per.items()))
(ROOT / 'runs/v19/grid_v19.json').write_text(json.dumps(rows, ensure_ascii=False, indent=1))
print('saved runs/v19/grid_v19.json')

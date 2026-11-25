#!/usr/bin/env python3
"""v18 設計グリッド: グループ化 / rep 規則 / 経路構成 / turn_match を
4動画 (GT 計15件) で測る。開発データ上の設計選択であり、結果は
EVALUATION.md v18 節に全て記録する。"""
import sys, json
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v18 as S
import v18_common as C18

rows = []
configs = []
for grp in (False, True):
    for rep in ('v16', 'latestR', 'latestR_min', 'qual'):
        for mode in ('v16rules', 'full'):
            configs.append(dict(group_gap_end=grp, rep_mode=rep, mode=mode))
for cfg in configs:
    res = [S.select(n, S.P18, verbose=False, **cfg) for n in C18.VIDEOS_ALL]
    tp, fp, prec, rec = S.combined(res)
    per = {r['video']: (round(r['precision'], 2), round(r['recall'], 2)) for r in res}
    rows.append(dict(cfg=cfg, tp=tp, fp=fp, precision=prec, recall=rec, per_video=per))
    print(f"grp{int(cfg['group_gap_end'])} rep {cfg['rep_mode']:11s} mode {cfg['mode']:8s}: "
          f"P {prec:.2f} R {rec:.2f} (TP{tp}/FP{fp}) | " +
          " ".join(f"{k} {v[0]:.2f}/{v[1]:.2f}" for k, v in per.items()))

best = max(rows, key=lambda r: (r['recall'], r['precision']))
print('\nbest so far:', best['cfg'], f"P {best['precision']:.2f} R {best['recall']:.2f}")
for tm in (0.55, 0.60, 0.65):
    p = dict(S.P18, turn_match=tm)
    res = [S.select(n, p, verbose=False, **best['cfg']) for n in C18.VIDEOS_ALL]
    tp, fp, prec, rec = S.combined(res)
    per = {r['video']: (round(r['precision'], 2), round(r['recall'], 2)) for r in res}
    rows.append(dict(cfg=dict(best['cfg'], turn_match=tm), tp=tp, fp=fp,
                     precision=prec, recall=rec, per_video=per))
    print(f"turn_match {tm}: P {prec:.2f} R {rec:.2f} (TP{tp}/FP{fp}) | " +
          " ".join(f"{k} {v[0]:.2f}/{v[1]:.2f}" for k, v in per.items()))

(ROOT / 'runs/v18/grid_v18.json').write_text(
    json.dumps(rows, ensure_ascii=False, indent=1))
print('saved runs/v18/grid_v18.json')

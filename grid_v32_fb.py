#!/usr/bin/env python3
"""v32 グリッド (task2): fb32 の H 閾値 x gap再構築有無を開発14動画で測る。
候補はベースライン runs/v27。対照は P30F (TP58/FP20, P0.74/R0.69)。
"""
import json
from pathlib import Path

import pipeline_v32 as P32

ROOT = Path(__file__).parent
VIDEOS = ['pool2', 'hillerod', 'gltc', 'irish', 'court1', 'court3',
          'court2sf', 'court4', 'court4d2', 'court3d2', 'court5',
          'court5d2', 'ptcourt4', 'dutch1']
BASE = {  # P30F の動画別 TP/FP (EVALUATION.md v31 節)
    'pool2': (2, 0), 'hillerod': (4, 0), 'gltc': (3, 1), 'irish': (6, 0),
    'court1': (5, 1), 'court3': (6, 0), 'court2sf': (4, 3),
    'court4': (4, 0), 'court4d2': (6, 0), 'court3d2': (3, 4),
    'court5': (7, 2), 'court5d2': (4, 7), 'ptcourt4': (4, 0),
    'dutch1': (0, 2)}


def run_cfg(tag, over):
    res = [P32.select(n, dict(P32.P32F, **over), verbose=False)
           for n in VIDEOS]
    tp = sum(r['tp'] for r in res)
    fp = sum(r['fp'] for r in res)
    ngt = sum(len(r['gt']) for r in res)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / ngt
    fired = [r['video'] for r in res if r.get('fb32')]
    diffs = []
    for r in res:
        b = BASE[r['video']]
        if (r['tp'], r['fp']) != b:
            diffs.append(f"{r['video']}: TP{b[0]}->{r['tp']} "
                         f"FP{b[1]}->{r['fp']}")
    print(f"[{tag}] P {prec:.2f} / R {rec:.2f} (TP{tp}/FP{fp}) "
          f"発火 {len(fired)}動画")
    for d in diffs:
        print(f"    {d}")
    out = dict(tag=tag, over={k: v for k, v in over.items()},
               tp=tp, fp=fp, prec=prec, rec=rec, fired=fired,
               per_video={r['video']: dict(
                   tp=r['tp'], fp=r['fp'], fb32=r.get('fb32'),
                   preds=[x['t'] for x in r['preds']]) for r in res})
    return out


def main():
    results = []
    for thr in (1.0, 0.15, 0.12, 0.10, 0.06):
        for gap in (True, False):
            tag = f"fb_thr{thr}_gap{int(gap)}"
            results.append(run_cfg(tag, dict(
                fb32_on=True, fb32_h_thr=thr, fb32_gap=gap)))
    (ROOT / 'runs' / 'v32').mkdir(parents=True, exist_ok=True)
    (ROOT / 'runs' / 'v32' / 'grid_fb_v32.json').write_text(
        json.dumps(results, ensure_ascii=False, indent=1))
    print('saved runs/v32/grid_fb_v32.json')


if __name__ == '__main__':
    main()

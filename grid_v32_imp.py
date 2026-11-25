#!/usr/bin/env python3
"""v32 グリッド (task1): 輸入規則変種の候補 dir に対して P30F を無変更で
実行し、開発14動画の end-to-end を測る。対照 P30F は TP58/FP20。

使い方: python grid_v32_imp.py <cands_dir> <tag> [fb32_overrides_json]
fb32 を併用する場合は pipeline_v32 (P32F + overrides) で実行する。
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v30 as P30
import pipeline_v32 as P32

VIDEOS = ['pool2', 'hillerod', 'gltc', 'irish', 'court1', 'court3',
          'court2sf', 'court4', 'court4d2', 'court3d2', 'court5',
          'court5d2', 'ptcourt4', 'dutch1']
BASE = {'pool2': (2, 0), 'hillerod': (4, 0), 'gltc': (3, 1),
        'irish': (6, 0), 'court1': (5, 1), 'court3': (6, 0),
        'court2sf': (4, 3), 'court4': (4, 0), 'court4d2': (6, 0),
        'court3d2': (3, 4), 'court5': (7, 2), 'court5d2': (4, 7),
        'ptcourt4': (4, 0), 'dutch1': (0, 2)}


def main():
    cdir = Path(sys.argv[1])
    tag = sys.argv[2]
    over = json.loads(sys.argv[3]) if len(sys.argv) > 3 else None
    if over is None:
        res = [P30.select(n, dict(P30.P30F), verbose=False, cands_dir=cdir)
               for n in VIDEOS]
    else:
        res = [P32.select(n, dict(P32.P32F, **over), verbose=False,
                          cands_dir=cdir) for n in VIDEOS]
    tp = sum(r['tp'] for r in res)
    fp = sum(r['fp'] for r in res)
    ngt = sum(len(r['gt']) for r in res)
    prec = tp / (tp + fp) if tp + fp else 0.0
    print(f"[{tag}] P {prec:.2f} / R {tp / ngt:.2f} (TP{tp}/FP{fp}, GT{ngt})")
    for r in res:
        b = BASE[r['video']]
        mark = '' if (r['tp'], r['fp']) == b else \
            f"  <- 変化 TP{b[0]}->{r['tp']} FP{b[1]}->{r['fp']}"
        print(f"    {r['video']:10s} TP{r['tp']}/FP{r['fp']}{mark}")
        if r['video'] == 'dutch1':
            for row in r['rows']:
                print(f"      {row}")
    out = dict(tag=tag, cands_dir=str(cdir), over=over, tp=tp, fp=fp,
               prec=prec, rec=tp / ngt,
               per_video={r['video']: dict(
                   tp=r['tp'], fp=r['fp'],
                   preds=[dict(t=x['t'], reason=x['reason'])
                          for x in r['preds']]) for r in res})
    (ROOT / 'runs' / 'v32' / f'grid_imp_{tag}.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=1))
    print(f'saved runs/v32/grid_imp_{tag}.json')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""v34 グリッド: mot34 (モーション事前フィルタ) を開発14動画で測る。
対照は P30F (TP58/FP20, P 0.74/R 0.69)。
採用条件: 開発14動画で既存 TP を失わず FP を増やさず、dutch1 で前進。

構成: mode {max=全選択 tracklet の速度最大で再構築,
f=変種F の同一性ラベルをモーション選択に置換} × rule {A, B} ×
gap 再構築 {有, 無} × gate {all, health} から代表 8 構成。
"""
import json, sys, time
from pathlib import Path

import pipeline_v34 as P34

ROOT = Path(__file__).parent
VIDEOS = ['pool2', 'hillerod', 'gltc', 'irish', 'court1', 'court3',
          'court2sf', 'court4', 'court4d2', 'court3d2', 'court5',
          'court5d2', 'ptcourt4', 'dutch1']
BASE = {
    'pool2': (2, 0), 'hillerod': (4, 0), 'gltc': (3, 1), 'irish': (6, 0),
    'court1': (5, 1), 'court3': (6, 0), 'court2sf': (4, 3),
    'court4': (4, 0), 'court4d2': (6, 0), 'court3d2': (3, 4),
    'court5': (7, 2), 'court5d2': (4, 7), 'ptcourt4': (4, 0),
    'dutch1': (0, 2)}


def run_cfg(tag, over):
    res = [P34.select(n, dict(P34.P34F, **over), verbose=False)
           for n in VIDEOS]
    tp = sum(r['tp'] for r in res)
    fp = sum(r['fp'] for r in res)
    ngt = sum(len(r['gt']) for r in res)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / ngt
    diffs = []
    for r in res:
        b = BASE[r['video']]
        if (r['tp'], r['fp']) != b:
            diffs.append(f"{r['video']}: TP{b[0]}->{r['tp']} "
                         f"FP{b[1]}->{r['fp']}")
    print(f"[{tag}] P {prec:.2f} / R {rec:.2f} (TP{tp}/FP{fp})",
          flush=True)
    for d in diffs:
        print(f"    {d}", flush=True)
    return dict(tag=tag, over={k: v for k, v in over.items()},
                tp=tp, fp=fp, prec=prec, rec=rec,
                per_video={r['video']: dict(
                    tp=r['tp'], fp=r['fp'],
                    preds=[x['t'] for x in r['preds']]) for r in res})


def check_identity():
    """P34F (全 OFF) が P30F の保存結果と pred レベルで一致するか。"""
    bad = 0
    for n in VIDEOS:
        ref = json.loads((ROOT / 'runs/v30' /
                          f'{n}_v30_v31final.json').read_text())
        ref_preds = sorted(round(x['t'], 3) for x in ref['preds'])
        r = P34.select(n, dict(P34.P34F), verbose=False)
        my = sorted(round(x['t'], 3) for x in r['preds'])
        if my != ref_preds or (r['tp'], r['fp']) != BASE[n]:
            bad += 1
            print(f'IDENTITY NG {n}: mine {my} vs ref {ref_preds}')
    print(f'identity check: {"OK (14動画ビット同一)" if bad == 0 else "NG"}')
    return bad == 0


CONFIGS = [
    ('motA_max_gap', dict(mot34_on=True, mot34_mode='max',
                          mot34_rule='A', mot34_gap=True,
                          mot34_gate='all')),
    ('motA_max_nogap', dict(mot34_on=True, mot34_mode='max',
                            mot34_rule='A', mot34_gap=False,
                            mot34_gate='all')),
    ('motA_max_gap_health', dict(mot34_on=True, mot34_mode='max',
                                 mot34_rule='A', mot34_gap=True,
                                 mot34_gate='health')),
    ('motfA_gap', dict(mot34_on=True, mot34_mode='f',
                       mot34_rule='A', mot34_gap=True,
                       mot34_gate='all')),
    ('motfA_nogap', dict(mot34_on=True, mot34_mode='f',
                         mot34_rule='A', mot34_gap=False,
                         mot34_gate='all')),
    ('motfA_gap_health', dict(mot34_on=True, mot34_mode='f',
                              mot34_rule='A', mot34_gap=True,
                              mot34_gate='health')),
    ('motfA_nogap_health', dict(mot34_on=True, mot34_mode='f',
                                mot34_rule='A', mot34_gap=False,
                                mot34_gate='health')),
    ('motfB_gap', dict(mot34_on=True, mot34_mode='f',
                       mot34_rule='B', mot34_gap=True,
                       mot34_gate='all')),
]


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else 'all'
    results = []
    if which in ('all', 'identity'):
        t0 = time.time()
        ok = check_identity()
        print(f'identity elapsed {time.time() - t0:.0f}s')
        if not ok:
            print('ビット同一でないため中止')
            return
        if which == 'identity':
            return
    if which == 'all':
        for tag, over in CONFIGS:
            results.append(run_cfg(tag, over))
    out = ROOT / 'runs' / 'v34' / 'grid_v34.json'
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1))
    print(f'saved {out}')


if __name__ == '__main__':
    main()

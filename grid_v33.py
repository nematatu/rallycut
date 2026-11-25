#!/usr/bin/env python3
"""v33 グリッド: dens33 (密度ブレーク) と geo33 (幾何検証ラリー) を
開発14動画で測る。対照は P30F (TP58/FP20, P 0.74/R 0.69)。
採用条件: 開発14動画で既存 TP を失わず FP を増やさず、dutch1 で前進。
"""
import json, sys, time
from pathlib import Path

import pipeline_v33 as P33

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
    res = [P33.select(n, dict(P33.P33F, **over), verbose=False)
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
    """P33F (全 OFF) が P30F の保存結果と pred レベルで一致するか。"""
    bad = 0
    for n in VIDEOS:
        ref = json.loads((ROOT / 'runs/v30' /
                          f'{n}_v30_v31final.json').read_text())
        ref_preds = sorted(round(x['t'], 3) for x in ref['preds'])
        r = P33.select(n, dict(P33.P33F), verbose=False)
        my = sorted(round(x['t'], 3) for x in r['preds'])
        if my != ref_preds or (r['tp'], r['fp']) != BASE[n]:
            bad += 1
            print(f'IDENTITY NG {n}: mine {my} vs ref {ref_preds}')
    print(f'identity check: {"OK (14動画ビット同一)" if bad == 0 else "NG"}')
    return bad == 0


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
    if which in ('all', 'dens'):
        for W, th in [(60, 0.3), (120, 0.3), (60, 0.2)]:
            for gate in ('all', 'health'):
                tag = f'dens_W{W}_th{th}_{gate}'
                results.append(run_cfg(tag, dict(
                    dens33_on=True, dens33_W=W, dens33_theta=th,
                    dens33_gate=gate)))
    if which in ('all', 'geo'):
        for K in (2, 3):
            for gap in (True, False):
                for gate in ('all', 'health'):
                    tag = f'geo_K{K}_gap{int(gap)}_{gate}'
                    results.append(run_cfg(tag, dict(
                        geo33_on=True, geo33_K=K, geo33_gap=gap,
                        geo33_gate=gate)))
    out = ROOT / 'runs' / 'v33' / f'grid_{which}_v33.json'
    prev = []
    if out.exists() and which != 'all':
        prev = json.loads(out.read_text())
    out.write_text(json.dumps(prev + results, ensure_ascii=False, indent=1))
    print(f'saved {out}')


if __name__ == '__main__':
    main()

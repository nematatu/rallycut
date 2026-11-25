#!/usr/bin/env python3
"""v27 診断5: v24特徴+P26F vs v27特徴+P26F の境界ごと差分。"""
import sys, json
from pathlib import Path
sys.path.insert(0, '.')
import pipeline_v26 as P26M

VIDEOS = P26M.VIDEOS + ('court3d2',)
for name in VIDEOS:
    a = P26M.select(name, dict(P26M.P26F), verbose=False,
                    cands_dir=Path('runs/v24_sg60'))
    b = P26M.select(name, dict(P26M.P26F), verbose=False,
                    cands_dir=Path('runs/v27'))
    if (a['tp'], a['fp']) == (b['tp'], b['fp']):
        print(f"{name}: 同一 TP{a['tp']} FP{a['fp']}")
        continue
    print(f"== {name}: v24 TP{a['tp']} FP{a['fp']} -> v27 TP{b['tp']} FP{b['fp']}")
    ra = {r['gt']: r for r in a['rows'] if r['gt'] is not None}
    rb = {r['gt']: r for r in b['rows'] if r['gt'] is not None}
    for g in a['gt']:
        x, y = ra[g], rb[g]
        if x['ok'] != y['ok'] or (x['ok'] and abs(x['pred'] - y['pred']) > 1):
            print(f"   GT{g}: v24 {'✓' if x['ok'] else '✗'} "
                  f"{None if not x['ok'] else round(x['pred'])} [{x['reason']}]")
            print(f"        v27 {'✓' if y['ok'] else '✗'} "
                  f"{None if not y['ok'] else round(y['pred'])} [{y['reason']}]")
    fa = [r for r in a['rows'] if r['gt'] is None]
    fb = [r for r in b['rows'] if r['gt'] is None]
    pa = {round(r['pred']) for r in fa}
    pb = {round(r['pred']) for r in fb}
    for r in fb:
        if round(r['pred']) not in pa:
            print(f"   新規FP {r['pred']:.0f} [{r['reason']}]")
    for r in fa:
        if round(r['pred']) not in pb:
            print(f"   消えたFP {r['pred']:.0f} [{r['reason']}]")

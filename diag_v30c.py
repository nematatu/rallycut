#!/usr/bin/env python3
"""v30 診断3: sb robust の irish 退化と ptcourt4 回復の内訳、
pos_corr の irish 退化 (どの pred がどう動いたか) を特定する。"""
import sys, json
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v30 as P30

BASE = dict(P30.P29F)


def rows(name, over):
    p = dict(BASE, **over)
    r = P30.select(name, p, verbose=False)
    return r


def show(name, tag, r):
    print(f"-- {name} [{tag}] TP{r['tp']} FP{r['fp']}")
    for row in r['rows']:
        if row['gt'] is not None:
            print(f"   GT {row['gt']:6.0f} "
                  f"{'✓ ' + str(round(row['pred'])) + ' err ' + format(row['err'], '+.0f') if row['ok'] else '✗ miss'}"
                  f" {row['reason'] or ''}")
        else:
            print(f"   FP pred {row['pred']:7.1f} {row['reason']}")


for name in ('ptcourt4', 'irish'):
    show(name, 'ctrl', rows(name, {}))
    show(name, 'sb robust300', rows(name, dict(sb_gap_src='robust',
                                               sb_patho_min=300.0)))
show('irish', 'pos gmin300', rows('irish', dict(
    pos_corr=True, pos_corr_gap_min=300.0, pos_corr_win=45.0,
    pos_corr_max_shift=90.0)))
show('ptcourt4', 'solo contra-gate', rows('ptcourt4', dict(
    solo_on=True, contra_thr=0.12, under_thr=0.99)))
show('pool2', 'solo contra-gate', rows('pool2', dict(
    solo_on=True, contra_thr=0.12, under_thr=0.99)))

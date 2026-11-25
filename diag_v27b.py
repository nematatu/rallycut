#!/usr/bin/env python3
"""v27 診断2: P26F の全クラスタ評価を記録し、受理された経路ごとに
同一性証拠 (global / li / fb) の有無と TP/FP を対応付ける。"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v26 as P26M

LOG = []

def evid(cl):
    ms = cl['members']
    return dict(
        j_only=bool(cl['j_only']),
        g_nm=max([c.get('n_matched', 0) for c in ms] + [0]),
        g_swap=cl.get('swapC_max'),
        g_qual=cl.get('qual') is not None,
        g_sig_any=any(c.get('swap_sig') is not None for c in ms),
        li_nm=max([c.get('li_n_matched', 0) for c in ms] + [0]),
        li_swap=cl.get('li_swapC_max'),
        li_qual=cl.get('li_qual') is not None,
        li_sig_any=any(c.get('li_swap_sig') is not None for c in ms),
        fb_nm=max([c.get('fb_n_match', 0) for c in ms] + [0]),
        fb_any=any(c.get('fb_swap_frac') is not None for c in ms),
    )

def has_id(e):
    return (e['g_nm'] >= 1 and e['g_swap'] is not None) or e['g_sig_any'] \
        or (e['li_nm'] >= 1 and e['li_swap'] is not None) or e['li_sig_any'] \
        or e['fb_nm'] >= 1

orig_eval26 = P26M._eval26
def wrapped(cl, cnt, seg, last_route, p, LS, dur, ts, j_scale=1.0, **kw):
    ok, branch, ov = orig_eval26(cl, cnt, seg, last_route, p, LS, dur,
                                 ts, j_scale, **kw)
    if ok:
        LOG.append(dict(pred=float(cl['pred']),
                        epred=float(ov) if ov is not None else float(cl['pred']),
                        branch=branch, evid=evid(cl)))
    return ok, branch, ov
P26M._eval26 = wrapped

VIDEOS = P26M.VIDEOS + ('court3d2',)
for name in VIDEOS:
    LOG.clear()
    r = P26M.select(name, dict(P26M.P26F), verbose=False,
                    cands_dir=ROOT / 'runs/v24_sg60')
    gt = r['gt']
    print(f"== {name}: P {r['precision']:.2f} R {r['recall']:.2f} "
          f"TP{r['tp']} FP{r['fp']}")
    for e in LOG:
        tp = any(abs(e['epred'] - g) <= 30 for g in gt)
        ev = e['evid']
        print(f"   {'TP' if tp else 'FP'} {e['branch']:14s} pred {e['epred']:.0f} "
              f"jonly {ev['j_only']} has_id {has_id(ev)} "
              f"g[nm{ev['g_nm']} swap{ev['g_swap']} qual{ev['g_qual']} sig{ev['g_sig_any']}] "
              f"li[nm{ev['li_nm']} swap{ev['li_swap']} qual{ev['li_qual']} sig{ev['li_sig_any']}] "
              f"fb[nm{ev['fb_nm']} any{ev['fb_any']}]")

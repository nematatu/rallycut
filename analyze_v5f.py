#!/usr/bin/env python3
"""v5ルール: 2fps spread episode(>=6s, <0.26) のうち
 (i) ±45sで ndet<=3 割合>=0.20  OR  (ii) min_spread<0.20  を受理。全episode走査."""
import json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).parent
H = json.loads((ROOT/"runs/raw2/v5_hifps/hifps.json").read_text())

def fmt(t):
    t=int(round(t)); return f"{t//3600:02d}:{(t//60)%60:02d}:{t%60:02d}"

for name, d in H.items():
    a0, fps = d["start"], d["fps"]
    sp = np.array([np.nan if v is None else v for v in d["spread"]], float)
    idx = np.arange(len(sp)); good = ~np.isnan(sp)
    sp = np.interp(idx, idx[good], sp[good])
    sm = np.convolve(sp, np.ones(9)/9, mode="same")
    ndet = np.array(d["ndet"], float)
    eps = []; s = None
    for i, v in enumerate(sm):
        if v < 0.26 and s is None: s = i
        elif v >= 0.26 and s is not None:
            if (i-s)/fps >= 6: eps.append((s, i))
            s = None
    print(f"\n== {name}: episodes {len(eps)} ==")
    for s, e in eps:
        mid = (s+e)/2/fps + a0
        w = slice(max(0, int((mid-a0-45)*fps)), int((mid-a0+45)*fps))
        frac3 = float((ndet[w] <= 3).mean())
        mn = float(sm[s:e].min())
        accept = (frac3 >= 0.20) or (mn < 0.20)
        print(f" {fmt(a0+s/fps)}-{fmt(a0+e/fps)} min={mn:.3f} ndet<=3:{frac3:.2f} -> {'ACCEPT' if accept else 'reject'}")

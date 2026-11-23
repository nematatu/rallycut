#!/usr/bin/env python3
"""cy方向の広がり (ネット集合なら cy range が縮む) を候補ごとに測る (0.5fps検出)."""
import json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).parent
RUN = ROOT / "runs/raw2"
meta = json.loads((RUN/"meta.json").read_text()); fps = meta["fps"]; nf = meta["n_frames"]
dets = json.loads((RUN/"detections.json").read_text())
per = {}
for d in dets: per.setdefault(d["frame"], []).append(d)
cyr = np.full(nf, np.nan); cym = np.full(nf, np.nan)
for fi, ds in per.items():
    if len(ds) >= 3:
        ys = np.array([d["cy"] for d in ds]); cyr[fi] = ys.max()-ys.min(); cym[fi] = ys.mean()
idx = np.arange(nf)
for arr in (cyr, cym):
    good = ~np.isnan(arr); arr[:] = np.interp(idx, idx[good], arr[good])
cyr_s = np.convolve(cyr, np.ones(5)/5, mode="same")

def fmt(t):
    t=int(round(t)); return f"{t//3600:02d}:{(t//60)%60:02d}:{t%60:02d}"

def feats(t):
    fi = int(t*fps); w = slice(max(0,fi-22), fi+23)
    s = cyr_s[w]
    best = cur = 0
    for v in s:
        cur = cur+1 if v < 0.30 else 0
        best = max(best, cur)
    return float(s.min()), best/fps, float((s<0.30).mean()), float(cym[w].mean())

groups = {"目視OK新規": [3734, 4650],
          "目視NG": [4098, 4366, 4798, 5144, 2694, 2794, 2938, 472, 826, 1788, 1863, 5590],
          "v4既知境界": [1223, 1607, 1992, 2464, 3339, 3642, 5307, 5993],
          "対照プレー中": [600, 2900, 4500]}
for label, ts in groups.items():
    print(f"\n== {label} ==")
    for t in ts:
        mn, run, frac, cym_ = feats(t)
        print(f" {fmt(t)}  cyr_min={mn:.3f} run<0.30:{run:.0f}s frac={frac:.2f} cy_mean={cym_:.3f}")
print("\ncy全体の分布: median", float(np.median(cyr_s)), "p10", float(np.percentile(cyr_s,10)))

#!/usr/bin/env python3
"""候補の特徴量: spread episodeの持続・深さ、人数ディップ、±45s内の低spread持続率."""
import json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).parent
RUN = ROOT / "runs/raw2"
meta = json.loads((RUN/"meta.json").read_text()); fps = meta["fps"]
d = json.load(open(RUN/"v5_spread.json")); sm = np.array(d["spread_sm"]); ndet = np.array(d["ndet"])
rms = np.load(RUN/"v5_rms.npy")

def fmt(t):
    t=int(round(t)); return f"{t//3600:02d}:{(t//60)%60:02d}:{t%60:02d}"

def feats(t):
    fi = int(t*fps)
    w = slice(max(0,fi-22), fi+23)  # ±44s
    s = sm[w]
    # longest run below 0.27 within window
    best = cur = 0
    for v in s:
        cur = cur+1 if v < 0.27 else 0
        best = max(best, cur)
    return {
        "min_spread": float(s.min()),
        "frac_below27": float((s < 0.27).mean()),
        "longest_run27_s": best/fps,
        "ndet_min": float(ndet[w].min()),
        "ndet_frac_le3": float((ndet[w] <= 3).mean()),
        "rms_ratio": float(rms[max(0,t-15):t+15].mean() / (np.median(rms)+1e-9)),
    }

groups = {
 "目視✓新規": [3734, 4650],
 "目視✗": [4098, 4366, 4798, 5144, 2694, 2794, 2938, 472, 826, 1788, 1863, 5590],
 "v4既知境界": [1223, 1607, 1992, 2464, 3339, 3642, 5307, 5993],
}
for label, ts in groups.items():
    print(f"\n== {label} ==")
    for t in ts:
        f = feats(t)
        print(f" {fmt(t)}  min={f['min_spread']:.3f} run27={f['longest_run27_s']:.0f}s frac27={f['frac_below27']:.2f} "
              f"ndet<=3:{f['ndet_frac_le3']:.2f} rms_ratio={f['rms_ratio']:.2f}")

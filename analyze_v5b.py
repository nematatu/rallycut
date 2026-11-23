#!/usr/bin/env python3
"""v5 step2: 候補ごとに 前後120秒の検出色ヒストグラム距離 + 人数 + spread を測る."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
RUN = ROOT / "runs/raw2"
meta = json.loads((RUN/"meta.json").read_text())
dets = json.loads((RUN/"detections.json").read_text())
fps = meta["fps"]
sm = np.array(json.load(open(RUN/"v5_spread.json"))["spread_sm"])
ndet = np.array(json.load(open(RUN/"v5_spread.json"))["ndet"])

def fmt(t):
    t = int(round(t)); return f"{t//3600:02d}:{(t//60)%60:02d}:{t%60:02d}"

def hist_dist(t, pre=150, post=150, skip=15):
    h1, h2, cx1, cx2 = [], [], [], []
    for d in dets:
        tt = d["frame"]/fps
        if t-pre <= tt < t-skip: h1.append(d["hist"]); cx1.append(d["cx"])
        elif t+skip <= tt < t+post: h2.append(d["hist"]); cx2.append(d["cx"])
    if len(h1) < 20 or len(h2) < 20: return None
    a = np.mean(h1, axis=0); b = np.mean(h2, axis=0)
    cos = float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-9))
    return 1-cos, len(h1), len(h2), abs(np.mean(cx1)-np.mean(cx2))

cands = {
 "v4境界(対照)": [1223, 1992, 2464, 3339, 3642, 5307],
 "seg1内": [472, 826],
 "seg3内": [1788, 1863, 1962],
 "seg5内": [2694, 2794, 2938, 3246],
 "seg7内": [3734, 3850, 4098, 4366, 4650, 4798, 5144],
 "seg8内": [5590, 5710, 5892],
 "対照(プレー中のはず)": [600, 2900, 4500, 5600],
}
for label, ts in cands.items():
    print(f"\n== {label} ==")
    for t in ts:
        r = hist_dist(t)
        fi = int(t*fps)
        print(f" {fmt(t)}  spread_min±30s={sm[max(0,fi-15):fi+15].min():.3f}  ndet_mean={ndet[max(0,fi-15):fi+15].mean():.1f}  " +
              (f"hist_dist={r[0]:.3f} (n={r[1]}/{r[2]}) cx_shift={r[3]:.3f}" if r else "hist=n/a"))

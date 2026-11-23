#!/usr/bin/env python3
"""2fps spread で候補の特徴を測る: episode持続(秒) at thr 0.26/0.28, min, ndet."""
import json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).parent
H = json.loads((ROOT/"runs/raw2/v5_hifps/hifps.json").read_text())

def fmt(t):
    t=int(round(t)); return f"{t//3600:02d}:{(t//60)%60:02d}:{t%60:02d}"

def series(name):
    d = H[name]; sp = np.array([np.nan if v is None else v for v in d["spread"]], float)
    idx = np.arange(len(sp)); good = ~np.isnan(sp)
    sp = np.interp(idx, idx[good], sp[good])
    sm = np.convolve(sp, np.ones(9)/9, mode="same")  # 4.5s smoothing at 2fps
    return d["start"], sm, np.array(d["ndet"], float)

def ep_feats(sm, ndet, fps, t_local):
    fi = int(t_local*fps)
    w = slice(max(0,fi-90), fi+90)  # ±45s
    s = sm[w]
    out = {}
    for thr in (0.26, 0.28):
        best = cur = 0
        for v in s:
            cur = cur+1 if v < thr else 0
            best = max(best, cur)
        out[f"run{int(thr*100)}"] = best/fps
        out[f"frac{int(thr*100)}"] = float((s < thr).mean())
    out["min"] = float(s.min())
    out["ndet_le3"] = float((ndet[w] <= 3).mean())
    return out

verdicts = {
 "seg7": {3734:"OK", 4650:"OK", 4098:"NG", 4366:"NG", 4798:"NG", 5144:"NG"},
 "seg5": {2694:"NG", 2794:"NG", 2938:"NG"},
 "seg1": {472:"NG", 826:"NG"},
}
for name, cand in verdicts.items():
    a0, sm, ndet = series(name)
    print(f"\n== {name} (2fps) ==")
    for t, v in cand.items():
        f = ep_feats(sm, ndet, 2.0, t-a0)
        print(f" {v} {fmt(t)}  min={f['min']:.3f} run26={f['run26']:.0f}s frac26={f['frac26']:.2f} "
              f"run28={f['run28']:.0f}s frac28={f['frac28']:.2f} ndet<=3:{f['ndet_le3']:.2f}")
    # all episodes sm<0.26 >=8s in this segment
    eps = []; s = None
    for i, val in enumerate(sm):
        if val < 0.26 and s is None: s = i
        elif val >= 0.26 and s is not None:
            if (i-s)/2.0 >= 8: eps.append((a0+s/2, a0+i/2, float(sm[s:i].min())))
            s = None
    print(" episodes<0.26 (>=8s): " + ", ".join(f"{fmt(x)}-{fmt(y)}(min {m:.3f})" for x,y,m in eps))

#!/usr/bin/env python3
"""v5 step1: 長区間内部の境界候補を spread(弱い閾値) + 音声(打球ピーク密度/音量) で走査."""
import json, math, subprocess
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
RUN = ROOT / "runs/raw2"
VIDEO = ROOT / "testdata/raw_match.webm"

def fmt(t):
    t = int(round(t)); return f"{t//3600:02d}:{(t//60)%60:02d}:{t%60:02d}"

meta = json.loads((RUN/"meta.json").read_text())
dets = json.loads((RUN/"detections.json").read_text())
fps, dur, nf = meta["fps"], meta["duration"], meta["n_frames"]

per = {}
for d in dets: per.setdefault(d["frame"], []).append(d)
spread = np.full(nf, np.nan); ndet = np.zeros(nf)
for fi, ds in per.items():
    ndet[fi] = len(ds)
    if len(ds) >= 2:
        pts = np.array([[d["cx"], d["cy"]] for d in ds])
        spread[fi] = np.mean([np.linalg.norm(pts[i]-pts[j]) for i in range(len(pts)) for j in range(i+1, len(pts))])
idx = np.arange(nf); good = ~np.isnan(spread)
spread_i = np.interp(idx, idx[good], spread[good])
sm = np.convolve(spread_i, np.ones(5)/5, mode="same")

# --- audio: per-second RMS + hit-peak density via STFT onset envelope ---
sr = 16000
raw = subprocess.run(["ffmpeg","-v","error","-i",str(VIDEO),"-vn","-ac","1","-ar",str(sr),"-f","f32le","-"],
                     capture_output=True).stdout
a = np.frombuffer(raw, dtype=np.float32)
nsec = int(dur)
rms = np.zeros(nsec)
for s in range(nsec):
    seg = a[s*sr:(s+1)*sr]
    if len(seg): rms[s] = float(np.sqrt(np.mean(seg**2)))
# onset envelope: frame 25ms, hop 10ms, spectral flux on magnitude STFT (numpy)
win = int(0.025*sr); hop = int(0.010*sr)
nfr = (len(a)-win)//hop
flux = np.zeros(nfr)
prev = None
window = np.hanning(win).astype(np.float32)
for i in range(nfr):
    seg = a[i*hop:i*hop+win]*window
    mag = np.abs(np.fft.rfft(seg, n=1024))
    if prev is not None:
        flux[i] = float(np.sum(np.maximum(mag-prev, 0)))
    prev = mag
# hit peaks: flux > median + 6*MAD, local max, min gap 0.25s
med = np.median(flux); mad = np.median(np.abs(flux-med)) + 1e-9
thr = med + 6*mad
peaks = []
last = -100
for i in range(1, nfr-1):
    if flux[i] > thr and flux[i] >= flux[i-1] and flux[i] >= flux[i+1] and i-last >= 25:
        peaks.append(i*hop/sr); last = i
peaks = np.array(peaks)
print(f"audio: rms median={np.median(rms):.4f}  hit-peaks={len(peaks)} thr={thr:.1f}")
np.save(ROOT/"runs/raw2/v5_rms.npy", rms)
np.save(ROOT/"runs/raw2/v5_peaks.npy", peaks)
json.dump({"spread_sm": sm.tolist(), "ndet": ndet.tolist()}, open(ROOT/"runs/raw2/v5_spread.json","w"))

# hit density per second and longest no-hit gaps inside a range
def scan(a0, b0, label):
    print(f"\n== {label} {fmt(a0)}-{fmt(b0)} ==")
    # spread local minima below 0.27 (weak episodes): contiguous sm<0.27 for >=4 samples (8s)
    f0, f1 = int(a0*fps), int(b0*fps)
    for thr2 in (0.27, 0.26):
        s = None; eps = []
        for i in range(f0, f1):
            if sm[i] < thr2 and s is None: s = i
            elif sm[i] >= thr2 and s is not None:
                if i-s >= 3: eps.append((s/fps, i/fps, float(np.min(sm[s:i]))))
                s = None
        print(f" spread<{thr2} episodes(>=6s): " + ", ".join(f"{fmt(x)}-{fmt(y)}(min {m:.3f})" for x,y,m in eps))
    # no-hit gaps >= 20s
    pk = peaks[(peaks >= a0) & (peaks <= b0)]
    bounds = np.concatenate([[a0], pk, [b0]])
    gaps = np.diff(bounds)
    big = [(bounds[i], bounds[i+1], gaps[i]) for i in range(len(gaps)) if gaps[i] >= 20]
    print(" no-hit gaps>=20s: " + ", ".join(f"{fmt(x)}->{fmt(y)} ({g:.0f}s)" for x,y,g in big))
    # rms valleys: 30s windows with mean rms < 0.5*median
    low = []
    for s0 in range(int(a0), int(b0)-30, 10):
        if rms[s0:s0+30].mean() < 0.55*np.median(rms):
            low.append(s0)
    if low:
        groups = [[low[0]]]
        for x in low[1:]:
            if x - groups[-1][-1] <= 10: groups[-1].append(x)
            else: groups.append([x])
        print(" low-rms windows: " + ", ".join(f"{fmt(g[0])}-{fmt(g[-1]+30)}" for g in groups))
    # spread raw local minima (bottom 8, spaced >60s)
    seg_sm = sm[f0:f1]
    order = np.argsort(seg_sm)
    chosen = []
    for oi in order:
        t = (f0+oi)/fps
        if all(abs(t-c) > 60 for c in chosen): chosen.append(t)
        if len(chosen) >= 8: break
    print(" spread minima: " + ", ".join(f"{fmt(t)}({sm[int(t*fps)]:.3f})" for t in sorted(chosen)))

segs = [(0,1223,"seg1"),(1607,1992,"seg3"),(2464,3339,"seg5"),(3642,5307,"seg7"),(5307,5993,"seg8")]
for a0,b0,lab in segs: scan(a0,b0,lab)

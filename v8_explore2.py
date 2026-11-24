#!/usr/bin/env python3
"""信号の質を目で見る: GT 境界・インターバル・ラリー中のモーションと検出ベース変位."""
import json
from pathlib import Path
import numpy as np

def med_smooth(x, k=5):
    pad = k // 2
    xp = np.pad(x, pad, mode="edge")
    return np.array([np.median(xp[i:i + k]) for i in range(len(x))])

def det_activity(detections, fps=0.5, dur=0):
    """2秒サンプルごとに、手前コート (cy>=0.45) の大ボックス (面積>=1500) の
    中心集合の前サンプルからの平均最近傍変位と個数を返す."""
    by = {}
    for d in detections:
        area = (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1])
        if d["cy"] >= 0.45 and area >= 1500:
            by.setdefault(d["frame"], []).append((d["cx"], d["cy"]))
    times = sorted(by)
    out = {}
    prev = None
    for f in times:
        cur = by[f]
        if prev:
            ds = []
            for (x, y) in cur:
                ds.append(min(np.hypot(x - px, y - py) for (px, py) in prev))
            out[f / fps] = (float(np.mean(ds)), len(cur))
        prev = cur
    return out

def show(name, run_dir, centers, win=50):
    sig = np.load(f"runs/v8/{name}_signals.npz")
    m = sig["motion_low"]
    mm = med_smooth(m, 5)
    det = json.loads(Path(run_dir, "detections.json").read_text())
    act = det_activity(det)
    print(f"=== {name}")
    for c, label in centers:
        print(f"-- {label} (t={c}) motion_low[raw/med5] per 5s, det_disp per 10s:")
        row_m, row_a = [], []
        for t in range(c - win, c + win, 5):
            row_m.append(f"{t}:{m[t]:.1f}/{mm[t]:.1f}")
        for t in range(c - win, c + win, 10):
            v = act.get(float(t)) or act.get(t)
            row_a.append(f"{t}:{'%.3f' % v[0] if v else '-'}")
        print("   M " + " ".join(row_m))
        print("   A " + " ".join(row_a))

if __name__ == "__main__":
    show("pool2", "runs/pool2", [
        (300, "G1 ラリー中のはず (インターバル185と境界453の間)"),
        (185, "G1 11点インターバル"),
        (453, "GT G1終了"),
        (705, "G2 11点インターバル"),
        (1011, "GT G2終了"),
        (1200, "G3 11点インターバル (難例)"),
    ])
    show("hillerod", "runs/v7", [
        (1500, "試合1 G1 ラリー中のはず"),
        (1684, "G1内 短い停止 (非境界, 検証済)"),
        (1765, "GT 試合1 G1終了"),
        (2152, "GT 試合1終了"),
        (2973, "試合2 G1内 短い停止 (非境界)"),
        (3305, "GT 試合2 G1終了"),
        (3862, "GT 試合2終了"),
    ])

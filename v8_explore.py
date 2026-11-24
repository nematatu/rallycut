#!/usr/bin/env python3
"""v8 探索: ラリー分割の閾値較正とギャップ特徴量を GT と並べて見る (パラメータ決定用)."""
import json
from pathlib import Path
import numpy as np

def otsu_threshold(values, bins=256):
    hist, edges = np.histogram(values, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    w = hist.astype(float)
    total = w.sum()
    if total == 0:
        return centers[0]
    omega = np.cumsum(w) / total
    mu = np.cumsum(w * centers) / total
    mu_t = mu[-1]
    denom = omega * (1 - omega)
    sigma_b2 = np.where(denom > 0, (mu_t * omega - mu) ** 2 / np.maximum(denom, 1e-12), 0)
    return float(centers[int(np.argmax(sigma_b2))])

def smooth(x, k=3):
    if k <= 1:
        return x.copy()
    pad = k // 2
    xp = np.pad(x, pad, mode="edge")
    return np.convolve(xp, np.ones(k) / k, mode="valid")

def rally_segment(motion, thr, merge_gap=2, min_len=2):
    """active 区間 -> ラリー候補 [(start,end)] (秒, end は排他)."""
    active = motion > thr
    runs, s = [], None
    for i, a in enumerate(active):
        if a and s is None:
            s = i
        elif not a and s is not None:
            runs.append([s, i]); s = None
    if s is not None:
        runs.append([s, len(active)])
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] <= merge_gap:
            merged[-1][1] = r[1]
        else:
            merged.append(list(r))
    return [(a, b) for a, b in merged if b - a >= min_len]

def court_persons(detections, fps=0.5):
    """サンプル時刻ごとに「手前コート (cy>=0.45) の人数」を返す dict[t]=count."""
    by = {}
    for d in detections:
        t = d["frame"] / fps
        if d["cy"] >= 0.45:
            by[t] = by.get(t, 0) + 1
    return by

def gap_features(gaps, comp_times, comp_vecs, persons):
    """各ギャップに特徴量を付ける."""
    out = []
    for (gs, ge) in gaps:
        dur = ge - gs
        # 組成変化: ギャップ前 25-5s 平均 vs 後 5-25s 平均
        def cmean(t0, t1):
            idx = [i for i, t in enumerate(comp_times) if t0 <= t <= t1]
            return comp_vecs[idx].mean(axis=0) if len(idx) >= 2 else None
        vb, va = cmean(gs - 25, gs - 5), cmean(ge + 5, ge + 25)
        comp = float(np.linalg.norm(va - vb)) if vb is not None and va is not None else None
        # コート空率: ギャップ中のサンプルで手前コート人数 0 の割合
        ts = [t for t in persons if gs <= t <= ge]
        empty = (float(np.mean([persons[t] == 0 for t in ts])) if ts else None)
        out.append({"start": gs, "end": ge, "dur": dur, "comp": comp, "empty": empty})
    return out

def report(name, run_dir, gt_path):
    sig = np.load(f"runs/v8/{name}_signals.npz")
    motion = sig["motion_low"]
    dur = float(sig["duration"])
    det = json.loads(Path(run_dir, "detections.json").read_text())
    persons = court_persons(det)
    gt = json.loads(Path(gt_path).read_text())
    bounds = gt["boundaries_game_end"]

    logm = np.log(motion + 0.05)
    thr_log = otsu_threshold(logm)
    thr = float(np.exp(thr_log) - 0.05)
    print(f"=== {name} dur={dur:.0f} motion_low: mean={motion.mean():.2f} "
          f"p40={np.percentile(motion,40):.2f} p50={np.percentile(motion,50):.2f} "
          f"p60={np.percentile(motion,60):.2f} otsu_thr={thr:.2f}")
    rallies = rally_segment(smooth(motion, 3), thr)
    print(f"ラリー候補 {len(rallies)}件, 合計時間 {sum(b-a for a,b in rallies)}s "
          f"(占有率 {sum(b-a for a,b in rallies)/dur:.2f})")
    gaps = [(rallies[i][1], rallies[i + 1][0]) for i in range(len(rallies) - 1)]
    gaps = [(a, b) for a, b in gaps if b - a >= 3]
    feats = gap_features(gaps, sig["comp_times"], sig["comp_vecs"], persons)
    print(f"ギャップ(>=3s) {len(feats)}件. 長い順 top25 と GT 近傍:")
    def tag(f):
        near = [g for g in bounds if abs(f["start"] - g) <= 45 or abs(f["end"] - g) <= 45]
        return f"  <-- GT {near}" if near else ""
    shown = sorted(feats, key=lambda f: -f["dur"])[:25]
    shown += [f for f in feats if tag(f) and f not in shown]
    for f in sorted(shown, key=lambda f: f["start"]):
        c = f"{f['comp']:.3f}" if f["comp"] is not None else "  -  "
        e = f"{f['empty']:.2f}" if f["empty"] is not None else " - "
        print(f"  gap {f['start']:5d}-{f['end']:5d} dur={f['dur']:4d}s comp={c} empty={e}{tag(f)}")
    # GT ごとに最も近いギャップ
    print("GT ごとの最近傍ギャップ:")
    for g in bounds:
        if feats:
            f = min(feats, key=lambda f: min(abs(f["start"] - g), abs(f["end"] - g)))
            print(f"  GT {g}: gap {f['start']}-{f['end']} dur={f['dur']} "
                  f"start差={f['start']-g:+d} end差={f['end']-g:+d}")

if __name__ == "__main__":
    report("hillerod", "runs/v7", "gt/ground_truth_v7.json")
    report("pool2", "runs/pool2", "gt/ground_truth.json")

#!/usr/bin/env python3
"""v8 用信号抽出: 1秒ごとのモーション (全画面 / 下半分) と 5秒ごとの組成ベクトル.

出力: runs/v8/<name>_signals.npz (motion_full, motion_low, comp_times, comp_vecs)
"""
import subprocess, sys, math
from pathlib import Path
import numpy as np

def run(cmd):
    return subprocess.run(cmd, check=True, capture_output=True)

def duration_of(p):
    out = subprocess.run(["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
                          "-of", "csv=p=0", str(p)], check=True, capture_output=True, text=True).stdout
    return float(out.strip())

def motion_series(p, dur, crop=None):
    """2fps, 160x90 gray. crop=(x,y,w,h) は入力スケール前の crop (ffmpeg crop 表記)."""
    vf = "fps=2,"
    if crop:
        vf += f"crop={crop},"
    vf += "scale=160:90,format=gray"
    raw = run(["ffmpeg", "-v", "error", "-i", str(p), "-vf", vf,
               "-f", "rawvideo", "-pix_fmt", "gray", "-"]).stdout
    fb = 160 * 90
    n = len(raw) // fb
    frames = np.frombuffer(raw, dtype=np.uint8, count=n * fb).reshape(n, fb).astype(np.float32)
    diffs = np.abs(np.diff(frames, axis=0)).mean(axis=1)  # per 0.5s step
    motion = np.zeros(int(math.ceil(dur)))
    # per second = max of the two 0.5s diffs
    for i, d in enumerate(diffs):
        s = (i + 1) // 2
        if s < len(motion):
            motion[s] = max(motion[s], float(d))
    return motion

def comp_vectors(p, dur):
    """5秒ごとに 64x36 カラーフレーム -> 3x4 グリッド平均色 (36次元, 全チャンネル)."""
    W, H, STEP = 64, 36, 5
    raw = run(["ffmpeg", "-v", "error", "-i", str(p), "-vf", f"fps=1/{STEP},scale={W}:{H}",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]).stdout
    fb = W * H * 3
    n = len(raw) // fb
    frames = np.frombuffer(raw, dtype=np.uint8, count=n * fb).reshape(n, H, W, 3).astype(np.float32)
    vecs = np.zeros((n, 36))
    for gy in range(3):
        for gx in range(4):
            cell = frames[:, gy * H // 3:(gy + 1) * H // 3, gx * W // 4:(gx + 1) * W // 4, :]
            base = (gy * 4 + gx) * 3
            vecs[:, base:base + 3] = cell.mean(axis=(1, 2)) / 255.0
    times = np.arange(n) * STEP
    return times, vecs

def main():
    outdir = Path("runs/v8"); outdir.mkdir(parents=True, exist_ok=True)
    jobs = [("hillerod", "testdata/hillerod_v7.mp4", "iw:ih/2:0:ih/2"),
            ("pool2", "testdata/pool_match2.mp4", "iw:ih/2:0:ih/2")]
    for name, path, crop in jobs:
        dur = duration_of(path)
        print(f"{name}: dur={dur:.0f}s extracting...", flush=True)
        mf = motion_series(path, dur)
        ml = motion_series(path, dur, crop=crop)
        ct, cv = comp_vectors(path, dur)
        np.savez(outdir / f"{name}_signals.npz", motion_full=mf, motion_low=ml,
                 comp_times=ct, comp_vecs=cv, duration=dur)
        print(f"  saved. motion_full mean={mf.mean():.2f} motion_low mean={ml.mean():.2f}", flush=True)

if __name__ == "__main__":
    main()

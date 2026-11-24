#!/usr/bin/env python3
"""v10: 検出フレームごとにトラック slot のシャツ色 (bbox 上半分の平均 RGB/HSV)
を抽出して runs/v10/<name>_colors.npz に保存する。
detect_v9 と同じサンプリング (チャンクごとに t0 seek + step 読み) を再現し、
det 時刻とフレームを対応付ける。"""
import sys
from pathlib import Path
import numpy as np
import cv2

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from segment_v9 import track_players
from eval_v9 import load_chunks
from pipeline_v9 import CFG

JOBS = {
    'pool2': ('testdata/pool_match2.mp4', 4.0, [(0, 300), (300, 600), (600, 900), (900, 1200), (1200, 1450)]),
    'hillerod': ('testdata/hillerod_v7.mp4', 2.0, [(1100, 1900), (1900, 2700), (2700, 3500), (3500, 4140)]),
}

def shirt_color(frame, cx, cy, h):
    x0 = int(max(0, cx - 0.20 * h)); x1 = int(min(frame.shape[1], cx + 0.20 * h))
    y0 = int(max(0, cy - 0.42 * h)); y1 = int(min(frame.shape[0], cy - 0.05 * h))
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    crop = frame[y0:y1, x0:x1]
    rgb = crop.reshape(-1, 3).mean(axis=0)  # BGR in cv2
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3).mean(axis=0)
    return rgb[::-1], hsv  # RGB, HSV

def run(name):
    cfg = CFG[name]
    video, det_fps, chunks = JOBS[name]
    det = load_chunks(cfg['det'])
    times_all, tracks = track_players(det, cfg['min_h'], cfg['y2_min'], cfg['y2_max'])
    T = len(times_all)
    rgb = np.full((T, 2, 3), np.nan); hsv = np.full((T, 2, 3), np.nan)
    cap = cv2.VideoCapture(str(ROOT / video))
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    step = max(1, int(round(src_fps / det_fps)))
    ptr = 0  # times_all のインデックス
    for t0, t1 in chunks:
        cap.set(cv2.CAP_PROP_POS_MSEC, t0 * 1000)
        f0 = int(round(t0 * src_fps)); f1 = int(round(t1 * src_fps))
        fi = f0
        while fi < f1:
            ok, fr = cap.read()
            if not ok:
                break
            if (fi - f0) % step == 0:
                t_frame = fi / src_fps
                # det 時刻と対応付け (最も近い未処理インデックス)
                while ptr < T and times_all[ptr] < t_frame - 0.06:
                    ptr += 1
                if ptr < T and abs(times_all[ptr] - t_frame) <= 0.06:
                    for k in range(2):
                        cx, cy, h, pres = tracks[k, ptr]
                        if pres > 0:
                            c = shirt_color(fr, cx, cy, h)
                            if c is not None:
                                rgb[ptr, k] = c[0]; hsv[ptr, k] = c[1]
                    ptr += 1
            fi += 1
        print(f'  chunk {t0}-{t1} done, ptr={ptr}/{T}', flush=True)
    cap.release()
    cov = float((~np.isnan(rgb[:, 0, 0])).mean())
    print(f'{name}: color coverage slot0 {cov:.2f}')
    np.savez(ROOT / f'runs/v10/{name}_colors.npz', times=times_all, rgb=rgb, hsv=hsv)
    print(f'saved runs/v10/{name}_colors.npz')

if __name__ == '__main__':
    run(sys.argv[1])

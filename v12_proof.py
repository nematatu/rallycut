#!/usr/bin/env python3
"""v12 証拠: (1) gltc の全予測/見逃しの前後フレームシート (v11 と同形式)、
(2) 3動画のコート領域マスク可視化 (ヒートマップ + マスク重畳)。"""
import sys, json
from pathlib import Path
import numpy as np
import cv2

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'proof_v12'
OUT.mkdir(exist_ok=True)

def sheet(t, tag):
    cap = cv2.VideoCapture(str(ROOT / 'testdata/gltc_v11.mp4'))
    frames = []
    for dt in (-30, -10, 0, 10, 30):
        tt = max(0.0, t + dt)
        cap.set(cv2.CAP_PROP_POS_MSEC, tt * 1000)
        ok, fr = cap.read()
        if not ok:
            fr = np.zeros((180, 320, 3), np.uint8)
        fr = cv2.resize(fr, (320, 180))
        cv2.putText(fr, f"{dt:+d}s ({tt:.0f})", (6, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 255, 255), 2)
        frames.append(fr)
    cap.release()
    img = np.hstack(frames)
    path = OUT / f"gltc_{tag}.jpg"
    cv2.imwrite(str(path), img)
    print('saved', path)

out = json.loads((ROOT / 'runs/v12/gltc_v12.json').read_text())
for r in out['rows']:
    if r['gt'] is not None and r['ok']:
        sheet(r['pred'], f"GT{r['gt']}_hit_{int(r['pred'])}")
    elif r['gt'] is not None:
        sheet(r['gt'], f"GT{r['gt']}_miss")
    else:
        sheet(r['pred'], f"FP_{int(r['pred'])}")

# --- マスク可視化 ---
import pipeline_v9
pipeline_v9.CFG['gltc'] = dict(det='runs/v11/gltc_det_*.npz', min_h=25, y2_min=120,
                               y2_max=360, gt='gt/ground_truth_v11.json')
from pipeline_v9 import CFG
from pipeline_v12 import estimate_mask, GW, GH
from segment_v9 import track_players
from eval_v9 import load_chunks

VIDEOS = {'pool2': 'testdata/pool_match2.mp4', 'hillerod': 'testdata/hillerod_v7.mp4',
          'gltc': 'testdata/gltc_v11.mp4'}
for name, vpath in VIDEOS.items():
    cfg = CFG[name]
    det = load_chunks(cfg['det'])
    times, tracks = track_players(det, cfg['min_h'], cfg['y2_min'], cfg['y2_max'])
    mask, pooled = estimate_mask(tracks, 0.85)
    cap = cv2.VideoCapture(str(ROOT / vpath))
    cap.set(cv2.CAP_PROP_POS_MSEC, 60 * 1000)
    ok, fr = cap.read()
    cap.release()
    fr = cv2.resize(fr, (640, 360))
    cell_w, cell_h = 640 // GW, 360 // GH
    overlay = fr.copy()
    for gy in range(GH):
        for gx in range(GW):
            if mask[gy, gx]:
                cv2.rectangle(overlay, (gx * cell_w, gy * cell_h),
                              ((gx + 1) * cell_w, (gy + 1) * cell_h), (0, 0, 255), -1)
    img = cv2.addWeighted(fr, 0.65, overlay, 0.35, 0)
    cv2.putText(img, f"{name} court mask (red, cover=0.85, cells {int(mask.sum())})",
                (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    path = OUT / f"{name}_mask.jpg"
    cv2.imwrite(str(path), img)
    print('saved', path)
print('done')

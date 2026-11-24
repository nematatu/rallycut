#!/usr/bin/env python3
"""v14 証拠: 最良構成 (ハイブリッド DP) の全予測/見逃しの前後フレームシートと、
swap 特徴の診断図 (FP1677 vs GT1765 の休憩前後アンカー位置)。"""
import sys, json
from pathlib import Path
import numpy as np
import cv2

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'proof_v14'
OUT.mkdir(exist_ok=True)
VIDEOS = {'pool2': 'testdata/pool_match2.mp4',
          'hillerod': 'testdata/hillerod_v7.mp4',
          'gltc': 'testdata/gltc_v11.mp4'}


def sheet(name, t, tag):
    cap = cv2.VideoCapture(str(ROOT / VIDEOS[name]))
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
    path = OUT / f"{name}_{tag}.jpg"
    cv2.imwrite(str(path), np.hstack(frames))
    print('saved', path)


best = json.loads((ROOT / 'runs/v14/best_v14.json').read_text())
for name, per in best['per'].items():
    for r in per['rows']:
        if r['gt'] is not None and r['ok']:
            sheet(name, r['pred'], f"GT{r['gt']}_hit_{int(r['pred'])}")
        elif r['gt'] is not None:
            sheet(name, r['gt'], f"GT{r['gt']}_miss")
        else:
            sheet(name, r['pred'], f"FP_{int(r['pred'])}")

# --- swap 診断: hillerod FP1677 / GT1765 の前後アンカー (半面) を図示 ---
d = np.load(ROOT / 'runs/v13/hillerod_l1.npz')
times, tracks = d['times'], d['tracks']
cd = json.loads((ROOT / 'runs/v14/hillerod_cands.json').read_text())
split = cd['net_split']
img = np.zeros((360, 640, 3), np.uint8)
for t, col, lab in [(1677, (0, 0, 255), 'FP1677 swap0.0'), (1735, (0, 255, 0), 'GT1765 swap1.0')]:
    c = [x for x in cd['candidates'] if abs(x['pred'] - t) < 3][0]
    for tt, cc in [(c['gap'][0] - 15, col), (c['gap'][1] + 15, tuple(int(v * 0.6) for v in col))]:
        i = int(np.argmin(np.abs(times - tt)))
        for k in range(2):
            if tracks[k, i, 3] > 0:
                cx, cy, h = tracks[k, i, 0], tracks[k, i, 1], tracks[k, i, 2]
                cv2.circle(img, (int(cx), int(cy)), 8, cc, -1)
    cv2.putText(img, lab, (10, 340 if t == 1677 else 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, col, 2)
cv2.line(img, (0, int(split)), (640, int(split)), (255, 255, 0), 1)
cv2.imwrite(str(OUT / 'hillerod_swap_diag.jpg'), img)
print('saved', OUT / 'hillerod_swap_diag.jpg')

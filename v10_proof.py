#!/usr/bin/env python3
"""v10-F の証拠シート: 各予測境界と見逃し GT について前後フレームを並べる。"""
import json
from pathlib import Path
import numpy as np
import cv2

ROOT = Path(__file__).parent
VIDEOS = {'pool2': 'testdata/pool_match2.mp4', 'hillerod': 'testdata/hillerod_v7.mp4'}
OUT = ROOT / 'proof_v10'
OUT.mkdir(exist_ok=True)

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
    img = np.hstack(frames)
    path = OUT / f"{name}_{tag}.jpg"
    cv2.imwrite(str(path), img)
    print('saved', path)

for name in ('pool2', 'hillerod'):
    out = json.loads((ROOT / f'runs/v10/{name}_v10f.json').read_text())
    for r in out['rows']:
        if r['gt'] is not None and r['ok']:
            sheet(name, r['pred'], f"GT{r['gt']}_hit_{int(r['pred'])}")
        elif r['gt'] is not None:
            sheet(name, r['gt'], f"GT{r['gt']}_miss")
        else:
            sheet(name, r['pred'], f"FP_{int(r['pred'])}")
print('done')

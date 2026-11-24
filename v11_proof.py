#!/usr/bin/env python3
"""v11 証拠シート: v10_proof.py と同形式 (予測/GT の -30/-10/0/+10/+30s フレーム)。"""
import json
from pathlib import Path
import numpy as np
import cv2

ROOT = Path(__file__).parent
OUT = ROOT / 'proof_v11'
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

out = json.loads((ROOT / 'runs/v11/gltc_v10f.json').read_text())
for r in out['rows']:
    if r['gt'] is not None and r['ok']:
        sheet(r['pred'], f"GT{r['gt']}_hit_{int(r['pred'])}")
    elif r['gt'] is not None:
        sheet(r['gt'], f"GT{r['gt']}_miss")
    else:
        sheet(r['pred'], f"FP_{int(r['pred'])}")
print('done')

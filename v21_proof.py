#!/usr/bin/env python3
"""v21 証拠: 最終構成 (runs/v21/<name>_v21_final.json) の各予測と、
見逃した GT について、t-15s / t+2s / t+20s / t+45s のフレームを
並べたシートを proof_v21/ に出す (v19_proof と同じ形式)。"""
import sys, json
from pathlib import Path
import numpy as np
import cv2

ROOT = Path(__file__).parent
VIDEOS = {'pool2': 'testdata/pool_match2.mp4',
          'hillerod': 'testdata/hillerod_v7.mp4',
          'gltc': 'testdata/gltc_v11.mp4',
          'irish': 'testdata/irish_v17.mp4'}
OUT = ROOT / 'proof_v21'
OUT.mkdir(exist_ok=True)

for name, vp in VIDEOS.items():
    res = json.loads((ROOT / f'runs/v21/{name}_v21_final.json').read_text())
    cap = cv2.VideoCapture(str(ROOT / vp))
    fps = cap.get(cv2.CAP_PROP_FPS)
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    jobs = []
    for row in res['rows']:
        if row['pred'] is not None:
            tag = f"GT{row['gt']}" if row['gt'] is not None else 'FP'
            jobs.append((row['pred'], tag))
        else:
            jobs.append((float(row['gt']), f"GT{row['gt']}_MISS"))
    for t, tag in jobs:
        tiles = []
        for off in (-15, 2, 20, 45):
            tt = min(max(t + off, 0), dur - 1)
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(tt * fps))
            ok, fr = cap.read()
            if not ok:
                continue
            cv2.putText(fr, f'{name} {tag} t={tt:.0f}s ({off:+d}s)',
                        (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 255, 255), 2)
            tiles.append(fr)
        if tiles:
            sheet = np.concatenate(tiles, axis=1)
            sheet = cv2.resize(sheet, (sheet.shape[1] * 3 // 4,
                                       sheet.shape[0] * 3 // 4))
            p = OUT / f'{name}_{tag}_{int(t)}.jpg'
            cv2.imwrite(str(p), sheet)
            print('saved', p)
    cap.release()

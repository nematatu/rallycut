#!/usr/bin/env python3
"""v16 証拠: 最終予測 (runs/v16/<name>_v16.json) の各境界について、
pred-15s / pred+2s / pred+20s / pred+45s のフレームを並べたシートを
proof_v16/ に出す。ゲーム終了→休憩→次ゲーム開始の遷移を目視できる。"""
import sys, json
from pathlib import Path
import numpy as np
import cv2

ROOT = Path(__file__).parent
VIDEOS = {'pool2': 'testdata/pool_match2.mp4',
          'hillerod': 'testdata/hillerod_v7.mp4',
          'gltc': 'testdata/gltc_v11.mp4'}
OUT = ROOT / 'proof_v16'
OUT.mkdir(exist_ok=True)

for name, vp in VIDEOS.items():
    res = json.loads((ROOT / f'runs/v16/{name}_v16.json').read_text())
    cap = cv2.VideoCapture(str(ROOT / vp))
    fps = cap.get(cv2.CAP_PROP_FPS)
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    for row in res['rows']:
        t = row['pred']
        if t is None:
            continue
        tag = f"GT{row['gt']}" if row['gt'] is not None else 'FP'
        tiles = []
        for off in (-15, 2, 20, 45):
            tt = min(max(t + off, 0), dur - 1)
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(tt * fps))
            ok, fr = cap.read()
            if not ok:
                continue
            cv2.putText(fr, f'{name} pred {t:.0f} ({tag}) t={tt:.0f}s ({off:+d}s)',
                        (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
            tiles.append(fr)
        if tiles:
            sheet = np.concatenate(tiles, axis=1)
            sheet = cv2.resize(sheet, (sheet.shape[1] * 3 // 4, sheet.shape[0] * 3 // 4))
            p = OUT / f'{name}_{tag}_{int(t)}.jpg'
            cv2.imwrite(str(p), sheet)
            print('saved', p)
    cap.release()

#!/usr/bin/env python3
"""v15: 検出 npz の各検出について胴体 HSV ヒストグラムを抽出する。

入力: 動画ファイル + 検出チャンクパターン (eval_v9.load_chunks 形式)
出力: runs/v15/<name>_feats.npz
  feats: (T, MAXB, 72) float32  胴体領域 (x中央56%, y 28-62%) の HSV ヒスト
         (H 12bin x S 6bin, L1正規化)。検出が無いスロットは 0。
  元の boxes / counts / times もそのまま含める。
"""
import sys, json
from pathlib import Path
import numpy as np
import cv2

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from eval_v9 import load_chunks

HB, SB = 12, 6

def torso_hist(frame, x1, y1, x2, y2):
    w, h = x2 - x1, y2 - y1
    if w < 8 or h < 16:
        return None
    cx1 = int(x1 + 0.22 * w); cx2 = int(x2 - 0.22 * w)
    cy1 = int(y1 + 0.28 * h); cy2 = int(y1 + 0.62 * h)
    if cx2 - cx1 < 3 or cy2 - cy1 < 3:
        return None
    crop = frame[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [HB, SB],
                        [0, 180, 0, 256]).astype(np.float32).ravel()
    s = hist.sum()
    if s <= 0:
        return None
    return hist / s

def main():
    name, video, pattern = sys.argv[1], sys.argv[2], sys.argv[3]
    det = load_chunks(pattern)
    boxes, counts, times = det['boxes'], det['counts'], det['times']
    T, MAXB = boxes.shape[0], boxes.shape[1]
    feats = np.zeros((T, MAXB, HB * SB), np.float32)
    cap = cv2.VideoCapture(str(ROOT / video))
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    print(f'{name}: src_fps={src_fps:.2f} det frames={T} span {times[0]:.0f}-{times[-1]:.0f}', flush=True)
    fi = -1
    for i in range(T):
        target = int(round(float(times[i]) * src_fps))
        while fi < target:
            ok = cap.grab()
            if not ok:
                break
            fi += 1
        ok, fr = cap.retrieve()
        if not ok:
            print(f'  frame {target} retrieve failed at det idx {i}', flush=True)
            continue
        for j in range(int(counts[i])):
            x1, y1, x2, y2, cf = boxes[i, j]
            hh = torso_hist(fr, int(x1), int(y1), int(x2), int(y2))
            if hh is not None:
                feats[i, j] = hh
        if i % 1000 == 0:
            print(f'  {i}/{T} ({times[i]:.0f}s)', flush=True)
    cap.release()
    out = ROOT / 'runs/v15' / f'{name}_feats.npz'
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, boxes=boxes, counts=counts, times=times, feats=feats)
    print('saved', out, flush=True)

if __name__ == '__main__':
    main()

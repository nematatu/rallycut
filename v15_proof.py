#!/usr/bin/env python3
"""v15 証拠: gltc GT979 の休憩帯 (979-1047) で、ベースライン2トラック (赤) と
同一性トラック (緑) が誰を追っているかを同一フレームに描く。"""
import sys
from pathlib import Path
import numpy as np
import cv2

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v9
pipeline_v9.CFG['gltc'] = dict(det='runs/v11/gltc_det_*.npz', min_h=25, y2_min=120,
                               y2_max=360, gt='gt/ground_truth_v11.json')
from pipeline_v9 import CFG
from segment_v9 import track_players
import eval_v9

def draw(fr, cx, cy, h, color, label):
    if not np.isfinite(cx):
        return
    w = 0.55 * h
    x1, y1, x2, y2 = int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2)
    cv2.rectangle(fr, (x1, y1), (x2, y2), color, 2)
    cv2.putText(fr, label, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

def main():
    det = eval_v9.load_chunks(CFG['gltc']['det'])
    times, btracks = track_players(det, CFG['gltc']['min_h'], CFG['gltc']['y2_min'],
                                   CFG['gltc']['y2_max'])
    idz = np.load(ROOT / 'runs/v15/gltc_idtracks.npz')
    itimes, itracks, sel_ids = idz['times'], idz['tracks'], idz['sel_ids']
    cap = cv2.VideoCapture(str(ROOT / 'testdata/gltc_v11.mp4'))
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    tiles = []
    for t in (990, 1005, 1020, 1035):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * src_fps))
        ok, fr = cap.read()
        if not ok:
            continue
        bi = int(np.argmin(np.abs(times - t)))
        for k in range(2):
            if btracks[k, bi, 3] > 0:
                draw(fr, btracks[k, bi, 0], btracks[k, bi, 1], btracks[k, bi, 2],
                     (0, 0, 255), f'base{k}')
        ii = int(np.argmin(np.abs(itimes - t)))
        for k in range(itracks.shape[0]):
            if itracks[k, ii, 3] > 0:
                draw(fr, itracks[k, ii, 0], itracks[k, ii, 1], itracks[k, ii, 2],
                     (0, 200, 0), f'id{sel_ids[k]}')
        cv2.putText(fr, f't={t}s (GT979 break)', (8, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 0), 2)
        tiles.append(fr)
    cap.release()
    sheet = np.concatenate(tiles, axis=1)
    sheet = cv2.resize(sheet, (sheet.shape[1] * 3 // 4, sheet.shape[0] * 3 // 4))
    p = ROOT / 'proof_v15/gltc_break979_compare.jpg'
    cv2.imwrite(str(p), sheet)
    print('saved', p)

if __name__ == '__main__':
    main()

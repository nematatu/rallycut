#!/usr/bin/env python3
"""v9 Layer 1 用: YOLOv8n 人物検出を指定 fps で実行し npz に保存する。
boxes: (T, MAXB, 5) float32 [x1,y1,x2,y2,conf], counts: (T,), times: (T,) 秒。
座標は元フレームピクセル。
"""
import argparse, sys
from pathlib import Path
import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).parent))
from auto_split import YoloOnnx

MAXB = 14

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('video')
    ap.add_argument('--fps', type=float, default=3.0)
    ap.add_argument('--out', required=True)
    ap.add_argument('--conf', type=float, default=0.30)
    ap.add_argument('--t0', type=float, default=0.0)
    ap.add_argument('--t1', type=float, default=None)
    args = ap.parse_args()

    yolo = YoloOnnx(Path(__file__).parent / 'models' / 'yolov8n.onnx')
    cap = cv2.VideoCapture(args.video)
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if args.t0 > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, args.t0 * 1000)
    step = max(1, int(round(src_fps / args.fps)))
    f0 = int(round(args.t0 * src_fps))
    f1 = total if args.t1 is None else min(total, int(round(args.t1 * src_fps)))
    boxes = np.zeros(((f1 - f0) // step + 2, MAXB, 5), np.float32)
    counts = np.zeros(len(boxes), np.int32)
    times = np.zeros(len(boxes), np.float32)
    i = 0; fi = f0
    while fi < f1:
        ok, fr = cap.read()
        if not ok: break
        if (fi - f0) % step == 0:
            dets = yolo.detect_persons(fr, conf_thr=args.conf)
            dets = sorted(dets, key=lambda d: -d[4])[:MAXB]
            for j, d in enumerate(dets):
                boxes[i, j] = d
            counts[i] = len(dets)
            times[i] = fi / src_fps
            i += 1
            if i % 500 == 0:
                print(f'{i} frames ({times[i-1]:.0f}s)', flush=True)
        fi += 1
    cap.release()
    np.savez_compressed(args.out, boxes=boxes[:i], counts=counts[:i], times=times[:i])
    print('saved', args.out, i, 'frames')

if __name__ == '__main__':
    main()

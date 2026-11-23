#!/usr/bin/env python3
"""v5 step3: 長区間だけ 2fps で再検出して spread/ndet を保存."""
import json, subprocess, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from auto_split import YoloOnnx

ROOT = Path(__file__).parent
VIDEO = ROOT / "testdata/raw_match.webm"
OUT = ROOT / "runs/raw2/v5_hifps"; OUT.mkdir(parents=True, exist_ok=True)
SEGS = {"seg1": (0, 1223), "seg5": (2464, 3339), "seg7": (3642, 5307)}
FPS = 2.0

yolo = YoloOnnx(str(ROOT / "models/yolov8n.onnx"))
import cv2
result = {}
for name, (a, b) in SEGS.items():
    fdir = OUT / name; fdir.mkdir(exist_ok=True)
    subprocess.run(["ffmpeg","-y","-v","error","-ss",str(a),"-to",str(b),"-i",str(VIDEO),
                    "-vf",f"fps={FPS},scale=640:-1","-q:v","4",str(fdir/"f-%05d.jpg")], check=True)
    frames = sorted(fdir.glob("f-*.jpg"))
    spreads, ndets, cents = [], [], []
    for i, fp in enumerate(frames):
        img = cv2.imread(str(fp))
        dets = yolo.detect_persons(img) if img is not None else []
        H, W = img.shape[:2]
        pts = [(((x1+x2)/2)/W, ((y1+y2)/2)/H) for x1,y1,x2,y2,_ in dets]
        ndets.append(len(pts))
        if len(pts) >= 2:
            spreads.append(float(np.mean([np.hypot(pts[i][0]-pts[j][0], pts[i][1]-pts[j][1])
                                          for i in range(len(pts)) for j in range(i+1, len(pts))])))
            cents.append([float(np.mean([p[0] for p in pts])), float(np.mean([p[1] for p in pts]))])
        else:
            spreads.append(None); cents.append(None)
        if (i+1) % 500 == 0: print(f"{name} {i+1}/{len(frames)}", flush=True)
    result[name] = {"start": a, "end": b, "fps": FPS, "spread": spreads, "ndet": ndets, "cent": cents}
    print(f"{name} done: {len(frames)} frames", flush=True)
(OUT/"hifps.json").write_text(json.dumps(result), encoding="utf-8")
print("saved", OUT/"hifps.json")

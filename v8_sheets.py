#!/usr/bin/env python3
"""v8 証拠シート: 指定時刻のフレームを時刻ラベル付きでタイル状に並べる."""
import subprocess
from pathlib import Path

OUT = Path("proof_v8"); OUT.mkdir(exist_ok=True)

SHEETS = [
    # (ファイル名, 動画, [時刻...], 説明用接頭辞)
    ("hillerod_L1_longrally", "testdata/hillerod_v7.mp4", [1450, 1500, 1560, 1620]),
    ("hillerod_L1_fakestop", "testdata/hillerod_v7.mp4", [3545, 3580, 3615]),
    ("hillerod_GT_1765", "testdata/hillerod_v7.mp4", [1740, 1755, 1770, 1800, 1830]),
    ("hillerod_GT_3305", "testdata/hillerod_v7.mp4", [3280, 3300, 3310, 3330, 3360]),
    ("hillerod_GT_3862", "testdata/hillerod_v7.mp4", [3840, 3855, 3870, 3900, 3930]),
    ("pool2_GT_453_pred_400", "testdata/pool_match2.mp4", [390, 420, 445, 455, 470]),
    ("pool2_L1_longrally", "testdata/pool_match2.mp4", [900, 950, 1000]),
    ("pool2_GT_1011", "testdata/pool_match2.mp4", [990, 1005, 1015, 1030]),
]

def fmt(t):
    return f"{t // 60:02d}-{t % 60:02d}"

for name, video, times in SHEETS:
    imgs = []
    for i, t in enumerate(times):
        p = OUT / f"_{name}_{i}.jpg"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", str(t), "-i", video,
                        "-frames:v", "1",
                        "-vf", f"scale=480:-1,drawtext=text='{fmt(t)}':x=6:y=6:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.6",
                        str(p)], check=True)
        imgs.append(p)
    tmp = OUT / f"_{name}.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-framerate", "1", "-start_number", "0",
                    "-i", str(OUT / f"_{name}_%d.jpg"), "-frames:v", str(len(imgs)),
                    "-c:v", "libx264", str(tmp)], check=True)
    sheet = OUT / f"{name}.jpg"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(tmp),
                    "-vf", f"tile={len(imgs)}x1:margin=3:padding=3", "-frames:v", "1", str(sheet)], check=True)
    tmp.unlink(missing_ok=True)
    for p in imgs:
        p.unlink(missing_ok=True)
    print("made", sheet)

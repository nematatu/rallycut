#!/usr/bin/env python3
"""候補時刻の前後フレームを1枚のシートに並べる (目視判定用)."""
import subprocess, sys
from pathlib import Path

ROOT = Path(__file__).parent
VIDEO = ROOT / "testdata/raw_match.webm"
OUT = ROOT / "runs/raw2/v5_sheets"; OUT.mkdir(parents=True, exist_ok=True)
OFFSETS = [-60, -30, -10, 0, 10, 30, 60]

def fmt(t):
    t = int(round(t)); return f"{t//3600:02d}{(t//60)%60:02d}{t%60:02d}"

cands = [int(x) for x in sys.argv[1:]]
for t in cands:
    imgs = []
    for i, off in enumerate(OFFSETS):
        tt = max(0, t + off)
        p = OUT / f"c{t}_{i}.jpg"
        subprocess.run(["ffmpeg","-y","-v","error","-ss",str(tt),"-i",str(VIDEO),
                        "-frames:v","1","-vf","scale=360:-1",str(p)], check=True)
        imgs.append(p)
    sheet = OUT / f"sheet_{fmt(t)}.jpg"
    tmp = OUT / f"_tmp{t}.mp4"
    subprocess.run(["ffmpeg","-y","-v","error","-framerate","1","-start_number","0",
                    "-i",str(OUT/f"c{t}_%d.jpg"),"-frames:v",str(len(imgs)),"-c:v","libx264",str(tmp)], check=True)
    subprocess.run(["ffmpeg","-y","-v","error","-i",str(tmp),
                    "-vf","tile=7x1:margin=3:padding=3,scale=1800:-1","-frames:v","1",str(sheet)], check=True)
    tmp.unlink(missing_ok=True)
    for p in imgs: p.unlink(missing_ok=True)
    print(sheet.name, "offsets", OFFSETS)

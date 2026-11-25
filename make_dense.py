#!/usr/bin/env python3
import subprocess, sys
from pathlib import Path
ROOT = Path(__file__).parent
VIDEO = ROOT / "testdata/raw_match.webm"
OUT = ROOT / "runs/raw2/v5_sheets"; OUT.mkdir(parents=True, exist_ok=True)
for t in [int(x) for x in sys.argv[1:]]:
    offs = list(range(-30, 31, 5))
    for i, off in enumerate(offs):
        subprocess.run(["ffmpeg","-y","-v","error","-ss",str(max(0,t+off)),"-i",str(VIDEO),
                        "-frames:v","1","-vf","scale=360:-1",str(OUT/f"d{t}_{i:02d}.jpg")], check=True)
    tmp = OUT/f"_dtmp{t}.mp4"
    subprocess.run(["ffmpeg","-y","-v","error","-framerate","1","-start_number","0",
                    "-i",str(OUT/f"d{t}_%02d.jpg"),"-frames:v",str(len(offs)),"-c:v","libx264",str(tmp)], check=True)
    sheet = OUT/f"dense_{t}.jpg"
    subprocess.run(["ffmpeg","-y","-v","error","-i",str(tmp),
                    "-vf","tile=7x2:margin=3:padding=3,scale=1800:-1","-frames:v","1",str(sheet)], check=True)
    tmp.unlink(missing_ok=True)
    for i in range(len(offs)): (OUT/f"d{t}_{i:02d}.jpg").unlink(missing_ok=True)
    print(sheet.name, "offsets -30..+30 step5")

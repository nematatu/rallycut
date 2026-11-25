#!/usr/bin/env python3
"""v29 証拠クリップ: 実クリップ中心 (ユーザーの証拠基準)。
court5d2: v29 が抑止した v28 の FP (8324 / 8916)、残存 FP
(3378)、的中 (2710)、見逃し (5545) の前後 ±90 秒。
ptcourt4 (held-out): 結果 JSON があれば的中/FP/見逃しも同様に。
"""
import subprocess, json, sys
from pathlib import Path

ROOT = Path(__file__).parent
OUT = ROOT / 'proof_v29'
OUT.mkdir(exist_ok=True)


def clip(video, center, tag, half=90):
    src = ROOT / 'testdata' / video
    dur = float(subprocess.run(
        ['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
         '-of', 'csv=p=0', str(src)], capture_output=True,
        text=True).stdout)
    s = max(0.0, center - half)
    e = min(dur, center + half)
    out = OUT / f'{tag}.mp4'
    subprocess.run(['ffmpeg', '-y', '-v', 'error', '-ss', str(s),
                    '-i', str(src), '-t', str(e - s),
                    '-c:v', 'libx264', '-crf', '24', '-preset',
                    'veryfast', '-c:a', 'aac', '-b:a', '64k',
                    str(out)], check=True)
    print(out.name, f'{e - s:.0f}s')


def main():
    v = 'court5d2_v28.mp4'
    clip(v, 8324, 'court5d2_suppressed_fp_8324')
    clip(v, 8916, 'court5d2_suppressed_fp_8916')
    clip(v, 3378, 'court5d2_remaining_fp_3378')
    clip(v, 2710, 'court5d2_hit_gt2695')
    clip(v, 5545, 'court5d2_miss_gt5545')
    hj = ROOT / 'runs' / 'v29' / 'ptcourt4_v29_heldout.json'
    if hj.exists():
        r = json.loads(hj.read_text())
        hits = [row for row in r['rows'] if row['gt'] is not None
                and row['ok']]
        fps = [row for row in r['rows'] if row['gt'] is None]
        miss = [row for row in r['rows'] if row['gt'] is not None
                and not row['ok']]
        for row in hits[:2]:
            clip('ptcourt4_v29.mp4', row['pred'],
                 f"ptcourt4_hit_gt{row['gt']}")
        for row in fps[:2]:
            clip('ptcourt4_v29.mp4', row['pred'],
                 f"ptcourt4_fp_{int(row['pred'])}")
        for row in miss:
            clip('ptcourt4_v29.mp4', row['gt'],
                 f"ptcourt4_miss_gt{row['gt']}")


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""v30 証拠クリップ: 実クリップ中心 (ユーザーの証拠基準)。
ptcourt4: v30 が回収した境界 (1191 / 1881 / 3471)。
court5d2: 新規回収 (1635 / 10865)。
dutch1 (held-out): 結果 JSON があれば的中/FP/見逃しも同様に。
"""
import subprocess, json
from pathlib import Path

ROOT = Path(__file__).parent
OUT = ROOT / 'proof_v30'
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
    clip('ptcourt4_v29.mp4', 1198, 'ptcourt4_hit_gt1191')
    clip('ptcourt4_v29.mp4', 1863, 'ptcourt4_hit_gt1881')
    clip('ptcourt4_v29.mp4', 3486, 'ptcourt4_hit_gt3471')
    clip('court5d2_v28.mp4', 1650, 'court5d2_hit_gt1635')
    clip('court5d2_v28.mp4', 10887, 'court5d2_hit_gt10865')
    hj = ROOT / 'runs' / 'v30' / 'dutch1_v30_heldout.json'
    if hj.exists():
        r = json.loads(hj.read_text())
        hits = [row for row in r['rows'] if row['gt'] is not None
                and row['ok']]
        fps = [row for row in r['rows'] if row['gt'] is None]
        miss = [row for row in r['rows'] if row['gt'] is not None
                and not row['ok']]
        for row in hits:
            clip('dutch1_v30.mp4', row['pred'],
                 f"dutch1_hit_gt{row['gt']}")
        for row in fps:
            clip('dutch1_v30.mp4', row['pred'],
                 f"dutch1_fp_{int(row['pred'])}")
        for row in miss:
            clip('dutch1_v30.mp4', row['gt'],
                 f"dutch1_miss_gt{row['gt']}")


if __name__ == '__main__':
    main()

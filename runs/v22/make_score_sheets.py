#!/usr/bin/env python3
"""GT 作成用: スコア表示 (左上) のクロップを一定間隔で抽出し、
縦積みシートにする。各行の左端に時刻ラベル代わりの連番を付けず、
呼び出し側で開始時刻と間隔から時刻を復元する。

使い方: python make_score_sheets.py <video> <t0> <t1> <step> <out_prefix>
シートは10サンプル/枚で out_prefix_NN.jpg に出力される。
"""
import subprocess, sys
from pathlib import Path

video, t0, t1, step, prefix = sys.argv[1], float(sys.argv[2]), \
    float(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
outdir = Path('/tmp/gt23')
outdir.mkdir(exist_ok=True)
times = []
t = t0
while t <= t1:
    times.append(t)
    t += step
frames = []
for i, t in enumerate(times):
    f = outdir / f'sb_{int(t):06d}.png'
    subprocess.run(['ffmpeg', '-y', '-v', 'error', '-ss', str(t),
                    '-i', video, '-frames:v', '1',
                    '-vf', 'crop=230:64:0:0,scale=690:192', str(f)],
                   check=True)
    frames.append(f)
per = 10
for s in range(0, len(frames), per):
    batch = frames[s:s + per]
    sheet = f'{prefix}_{s // per:02d}.jpg'
    subprocess.run(['ffmpeg', '-y', '-v', 'error'] +
                   sum([['-i', str(f)] for f in batch], []) +
                   ['-filter_complex',
                    f'vstack=inputs={len(batch)}', '-q:v', '3', sheet],
                   check=True)
    print(f'{sheet}: t={times[s]:.0f}..{times[min(s + per - 1, len(times) - 1)]:.0f}')
print('done')

#!/usr/bin/env python3
"""増分検出ランナー: 300秒ブロックごとに detect_v9.py を呼び、
ブロック完了ごとに npz を保存する。途中で死んでも完了ブロックは残る。

使い方: python detect_inc.py <first_block> <last_block_exclusive>
ブロック i は [i*300, min((i+1)*300, 5940)) 秒を担当し、
runs/v21/court1_det_{i:03d}.npz を書く (既存はスキップ)。"""
import subprocess, sys
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
PY = str(ROOT / '.venv' / 'bin' / 'python')
BLOCK = 300.0
DUR = 5940.0

a, b = int(sys.argv[1]), int(sys.argv[2])
for i in range(a, b):
    out = ROOT / 'runs' / 'v21' / f'court1_det_{i:03d}.npz'
    if out.exists():
        print(f'block {i}: exists, skip', flush=True)
        continue
    t0 = i * BLOCK
    t1 = min((i + 1) * BLOCK, DUR)
    r = subprocess.run([PY, str(ROOT / 'detect_v9.py'),
                        str(ROOT / 'testdata/court1_v21.mp4'),
                        '--fps', '3', '--t0', str(t0), '--t1', str(t1),
                        '--out', str(out)],
                       capture_output=True, text=True)
    print(f'block {i} [{t0}-{t1}]: rc={r.returncode} '
          f'{r.stdout.strip().splitlines()[-1] if r.stdout else r.stderr[-200:]}',
          flush=True)
print('done', a, b, flush=True)

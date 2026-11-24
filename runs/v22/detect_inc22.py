#!/usr/bin/env python3
"""court3 (v22 held-out) 増分検出ランナー: 300秒ブロックごとに
detect_v9.py を呼び、ブロック完了ごとに npz を保存する
(runs/v21/detect_inc.py の方式をそのまま踏襲)。

使い方: python detect_inc22.py <first_block> <last_block_exclusive>
ブロック i は [i*300, min((i+1)*300, 4680)) 秒を担当し、
runs/v22/court3_det_{i:03d}.npz を書く (既存はスキップ)。"""
import subprocess, sys
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
PY = str(ROOT / '.venv' / 'bin' / 'python')
BLOCK = 300.0
DUR = 4680.0

a, b = int(sys.argv[1]), int(sys.argv[2])
for i in range(a, b):
    out = ROOT / 'runs' / 'v22' / f'court3_det_{i:03d}.npz'
    if out.exists():
        print(f'block {i}: exists, skip', flush=True)
        continue
    t0 = i * BLOCK
    t1 = min((i + 1) * BLOCK, DUR)
    r = subprocess.run([PY, str(ROOT / 'detect_v9.py'),
                        str(ROOT / 'testdata/court3_v22.mp4'),
                        '--fps', '3', '--t0', str(t0), '--t1', str(t1),
                        '--out', str(out)],
                       capture_output=True, text=True)
    print(f'block {i} [{t0}-{t1}]: rc={r.returncode} '
          f'{r.stdout.strip().splitlines()[-1] if r.stdout else r.stderr[-200:]}',
          flush=True)
print('done', a, b, flush=True)

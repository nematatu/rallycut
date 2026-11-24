#!/usr/bin/env python3
"""v26 held-out (court3d2) 増分検出ランナー (detect_inc25 と同方式)。"""
import subprocess, sys
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
PY = str(ROOT / '.venv' / 'bin' / 'python')
BLOCK = 300.0
NAME = 'court3d2'
VIDEO = 'testdata/court3d2_v26.mp4'

a, b, dur = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
for i in range(a, b):
    out = ROOT / 'runs' / 'v26' / f'{NAME}_det_{i:03d}.npz'
    if out.exists():
        print(f'block {i}: exists, skip', flush=True)
        continue
    t0 = i * BLOCK
    t1 = min((i + 1) * BLOCK, dur)
    r = subprocess.run([PY, str(ROOT / 'detect_v9.py'),
                        str(ROOT / VIDEO),
                        '--fps', '3', '--t0', str(t0), '--t1', str(t1),
                        '--out', str(out)],
                       capture_output=True, text=True)
    print(f'block {i} [{t0}-{t1}]: rc={r.returncode} '
          f'{r.stdout.strip().splitlines()[-1] if r.stdout else r.stderr[-200:]}',
          flush=True)
print('done', a, b, flush=True)

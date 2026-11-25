#!/usr/bin/env python3
"""v15 段階A: 候補検出 -> トラックレット化し pickle にキャッシュする。
段階B (クラスタリング) を高速に反復できるようにするための分離。"""
import sys, pickle, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from v15_identity import load_candidates, build_tracklets

def main():
    name = sys.argv[1]
    t0 = time.time()
    times, cands = load_candidates(name)
    print(f'{name}: candidates loaded {time.time()-t0:.0f}s', flush=True)
    t0 = time.time()
    tracklets = build_tracklets(times, cands)
    print(f'{name}: tracklets {len(tracklets)} built {time.time()-t0:.0f}s', flush=True)
    slim = []
    for tr in tracklets:
        F = np.stack([c['feat'] for c in tr['cands']]).astype(np.float32)
        med = np.median(F, axis=0)
        if med.sum() > 0:
            med = med / med.sum()
        slim.append(dict(
            frames=np.array(tr['frames'], np.int32),
            cx=np.array([c['cx'] for c in tr['cands']], np.float32),
            cy=np.array([c['cy'] for c in tr['cands']], np.float32),
            h=np.array([c['h'] for c in tr['cands']], np.float32),
            slot=np.array([c['slot'] for c in tr['cands']], np.int32),
            feat=F,
            hist=med.astype(np.float32), t0=tr['t0'], t1=tr['t1'], n=tr['n']))
    out = ROOT / 'runs/v15' / f'{name}_tracklets.pkl'
    with open(out, 'wb') as f:
        pickle.dump(dict(times=times, tracklets=slim), f)
    print('saved', out, flush=True)

if __name__ == '__main__':
    main()

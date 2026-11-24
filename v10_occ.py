#!/usr/bin/env python3
"""v10 探索 v3: メインコート領域 (ラリー中トラック位置の PCA 矩形) の
占有人数を全検出 bbox から数え、GT境界/インターバル/zone/ウォームアップ
での振る舞いを見る。"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from segment_v9 import track_players, speed_series, rallies_burst
from eval_v9 import load_chunks
from pipeline_v9 import CFG, L1

REGIONS = {
    'pool2': [(380, 560, 'GT453'), (940, 1100, 'GT1011'), (1130, 1260, 'G3インターバル')],
    'hillerod': [(1650, 1900, 'GT1765'), (2050, 2320, 'GT2152'), (2320, 2700, '次試合WU'),
                 (3200, 3550, 'GT3305'), (3500, 3700, 'ZONE'), (3780, 4020, 'GT3862')],
}

def run(name):
    cfg = CFG[name]
    det = load_chunks(cfg['det'])
    times, tracks = track_players(det, cfg['min_h'], cfg['y2_min'], cfg['y2_max'])
    spd = speed_series(times, tracks)
    rallies = rallies_burst(times, spd, L1['act_v'], L1['gap'], L1['min_rally'], L1['smooth_k'])
    cx = tracks[:, :, 0].T; cy = tracks[:, :, 1].T; pres = tracks[:, :, 3].T > 0
    pos = np.stack([cx, cy], axis=-1)
    rally_mask = np.zeros(len(times), bool)
    for a, b in rallies:
        rally_mask |= (times >= a) & (times <= b)
    pts = pos[rally_mask][pres[rally_mask]]
    pts = pts[~np.isnan(pts).any(axis=1)]
    mu = pts.mean(axis=0)
    cov = np.cov((pts - mu).T)
    evals, evecs = np.linalg.eigh(cov)
    axis = evecs[:, -1]; perp = evecs[:, 0]
    proj = (pts - mu) @ np.stack([axis, perp], axis=1)
    lo = np.percentile(proj, 1, axis=0); hi = np.percentile(proj, 99, axis=0)
    print(f"=== {name}: axis={axis.round(2)} region s[{lo[0]:.0f},{hi[0]:.0f}] d[{lo[1]:.0f},{hi[1]:.0f}]")
    # 全検出の占有数 (フレームごと)
    boxes, counts = det['boxes'], det['counts']
    occ = np.zeros(len(times), int)
    for i in range(len(times)):
        n = 0
        for j in range(int(counts[i])):
            x1, y1, x2, y2, cf = boxes[i, j]
            h = y2 - y1
            if h < 25 or h > 420:
                continue
            c = np.array([(x1 + x2) / 2, (y1 + y2) / 2]) - mu
            pr = np.array([c @ axis, c @ perp])
            if lo[0] - 15 <= pr[0] <= hi[0] + 15 and lo[1] - 15 <= pr[1] <= hi[1] + 15:
                n += 1
        occ[i] = n
    np.savez(ROOT / f'runs/v10/{name}_occ.npz', times=times, occ=occ)
    # 5秒ビン平均で表示
    for a, b, lab in REGIONS[name]:
        print(f"-- {lab} {a}-{b}")
        t0 = a
        line = []
        while t0 < b:
            m = (times >= t0) & (times < t0 + 10)
            line.append(f"{t0}:{occ[m].mean():.1f}" if m.sum() else f"{t0}:--")
            t0 += 10
        print("   " + " ".join(line))

if __name__ == '__main__':
    run(sys.argv[1])

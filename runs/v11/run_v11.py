#!/usr/bin/env python3
"""v11 held-out 検証ラッパー: pipeline_v10f.py は一切変更せず、
pipeline_v9.CFG に新動画 'gltc' の幾何パラメータだけを注入して実行する。
判定パラメータ (P10F / BASE / L1) は v10-F と同一。
CFG の min_h / y2_min / y2_max は対象コート選手の bbox 幾何 (実測) に基づく
動画固有パラメータで、pool2 / hillerod でも動画ごとに設定されていたもの。
"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))
import pipeline_v9
import pipeline_v10f
from pipeline_v10 import BASE
from segment_v9 import track_players, speed_series, rallies_burst
from eval_v9 import load_chunks

CFG_G = dict(det='runs/v11/gltc_det_*.npz', min_h=25, y2_min=120, y2_max=360,
             gt='gt/ground_truth_v11.json')
pipeline_v9.CFG['gltc'] = CFG_G

out = pipeline_v10f.run('gltc', dict(BASE, min_len=15), pipeline_v10f.P10F)
(ROOT / 'runs/v11/gltc_v10f.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
print('saved runs/v11/gltc_v10f.json')

# --- Layer 1 健全性チェック (v9 の pipeline_v9.run と同じ集計) ---
det = load_chunks(CFG_G['det'])
times, tracks = track_players(det, CFG_G['min_h'], CFG_G['y2_min'], CFG_G['y2_max'])
spd = speed_series(times, tracks)
rallies = rallies_burst(times, spd, pipeline_v9.L1['act_v'], pipeline_v9.L1['gap'],
                        pipeline_v9.L1['min_rally'], pipeline_v9.L1['smooth_k'])
print(f"track present ratio: {float(np.nanmean(tracks[:, :, 3])):.3f}")
print(f"rallies: {len(rallies)} (pipeline 側 n_rallies={out['n_rallies']})")
bounds = out['gt']
edges = [0] + list(bounds) + [int(times[-1])]
print('GT ゲーム区間ごとの検出ラリー本数:')
counts = []
for a, b in zip(edges[:-1], edges[1:]):
    c = sum(1 for (s, e) in rallies if a <= s < b)
    counts.append(c)
    print(f'  区間 {a:5d}-{b:5d}: ラリー {c}本')
durs = np.array([e - s for s, e in rallies])
print(f'ラリー長: median {np.median(durs):.1f}s, p97.5 {np.percentile(durs, 97.5):.1f}s, max {durs.max():.1f}s')
json.dump({'track_present': float(np.nanmean(tracks[:, :, 3])),
           'n_rallies': len(rallies), 'gt_interval_rally_counts': counts,
           'rallies': rallies},
          open(ROOT / 'runs/v11/gltc_l1.json', 'w'), indent=1)
print('saved runs/v11/gltc_l1.json')

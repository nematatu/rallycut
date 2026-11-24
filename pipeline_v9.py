#!/usr/bin/env python3
"""v9 フルパイプライン: Layer1 (YOLO速度バースト) + v8 の Layer2/3 をそのまま接続。
Layer 1 パラメータは全動画共通 (pool2 で Layer 1 基準を満たした方式B):
  act_v=0.4, gap=1.2, min_rally=1.8, smooth_k=3
Layer 2/3 は segment_v8.PARAMS を無変更で使う。
"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from segment_v9 import track_players, speed_series, rallies_burst
from segment_v8 import build_gaps, assemble_games, evaluate, PARAMS
from eval_v9 import load_chunks

L1 = dict(act_v=0.4, gap=1.2, min_rally=1.8, smooth_k=3)
CFG = {
    'pool2': dict(det='runs/v9/pool2_det_*.npz', min_h=55, y2_min=110, y2_max=360,
                  sig='runs/v8/pool2_signals.npz', gt='gt/ground_truth.json'),
    'hillerod': dict(det='runs/v9/h2_det_*.npz', min_h=38, y2_min=170, y2_max=365,
                     sig='runs/v8/hillerod_signals.npz', gt='gt/ground_truth_v7.json'),
}

def run(name):
    cfg = CFG[name]
    det = load_chunks(cfg['det'])
    times, tracks = track_players(det, cfg['min_h'], cfg['y2_min'], cfg['y2_max'])
    spd = speed_series(times, tracks)
    rallies = rallies_burst(times, spd, L1['act_v'], L1['gap'], L1['min_rally'], L1['smooth_k'])
    sig = np.load(ROOT / cfg['sig'])
    gaps = build_gaps(rallies, sig['comp_times'], sig['comp_vecs'], PARAMS)
    preds = assemble_games(rallies, gaps, PARAMS)
    gt = json.loads((ROOT / cfg['gt']).read_text())
    bounds = gt['boundaries_game_end']
    tp, fps, hit, prec, rec = evaluate(preds, bounds)
    dur = float(times[-1])
    print(f"=== v9 {name} (dur {dur:.0f}s)")
    print(f"Layer1: ラリー {len(rallies)}件, トラック占有率 {float(np.nanmean(tracks[:,:,3])):.2f}")
    print(f"Layer3: 予測 {len(preds)}件 -> TP {tp} FP {len(fps)} precision {prec:.2f} recall {rec:.2f}")
    rows = []
    for b in bounds:
        if b in hit:
            t, reason = hit[b]
            print(f"  GT {b:5d} ✓ 予測 {t:7.1f} (誤差 {t-b:+.0f}s) [{reason}]")
            rows.append({'gt': b, 'pred': t, 'err': t - b, 'ok': True, 'reason': reason})
        else:
            print(f"  GT {b:5d} ✗ 見逃し")
            rows.append({'gt': b, 'pred': None, 'err': None, 'ok': False, 'reason': None})
    for t, reason in fps:
        print(f"  予測 {t:7.1f} ✗ 誤検出 [{reason}]")
        rows.append({'gt': None, 'pred': t, 'err': None, 'ok': False, 'reason': reason})
    edges = [0] + list(bounds) + [int(dur)]
    counts = []
    print('GT ゲーム区間ごとの検出ラリー本数:')
    for a, b in zip(edges[:-1], edges[1:]):
        c = sum(1 for (s, e) in rallies if a <= s < b)
        counts.append(c)
        print(f'  区間 {a:5d}-{b:5d}: ラリー {c}本')
    out = {'video': name, 'L1': L1, 'L23_params': PARAMS, 'n_rallies': len(rallies),
           'rallies': rallies, 'preds': [{'t': t, 'reason': r} for t, g, r in preds],
           'gt': list(bounds), 'tp': tp, 'fp': len(fps), 'precision': prec, 'recall': rec,
           'rows': rows, 'gt_interval_rally_counts': counts}
    (ROOT / f'runs/v9/{name}_v9.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f'saved runs/v9/{name}_v9.json')
    return out

if __name__ == '__main__':
    run(sys.argv[1])

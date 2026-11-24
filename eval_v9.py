#!/usr/bin/env python3
"""v9 Layer 1 評価ドライバ。
使い方:
  eval_v9.py pool2   : チャンク検出を結合し、トラッキング→速度→方式A/B を
                       パラメータスイープし、ポイントGTで separation/contamination を出す
  eval_v9.py hillerod: 継続プレー区間 (3542-3629) の偽停止チェックと
                       トラック占有率を出す
"""
import sys, json, itertools
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from segment_v9 import track_players, speed_series, rallies_stillness, rallies_burst, evaluate_points

def load_chunks(pattern):
    import re
    files = sorted(ROOT.glob(pattern),
                   key=lambda f: int(re.search(r'_(\d+)\.npz$', f.name).group(1)))
    assert files, pattern
    B, C, T = [], [], []
    for f in files:
        d = np.load(f)
        B.append(d['boxes']); C.append(d['counts']); T.append(d['times'])
    return {'boxes': np.concatenate(B), 'counts': np.concatenate(C), 'times': np.concatenate(T)}

def pool2_eval():
    det = load_chunks('runs/v9/pool2_det_*.npz')
    print('frames', len(det['times']), 'span', det['times'][0], det['times'][-1])
    gt = json.load(open(ROOT / 'gt' / 'points_pool2.json'))
    ends_all = [p['t'] for p in gt['point_ends']]
    # censored の2ポイントは 276-312 の中にある。評価ではその区間を跨ぐ
    # ポイント区間を1単位に潰す: 292 (=276と312の中間付近の変化2回) を
    # 1つの仮想境界として扱わず、区間 [261(直前ポイント終了), 315(次)] を1区間にする。
    # point_ends は censored を含まないので、261 の次は 315 になり自動的に1区間になる。
    times, tracks = track_players(det, min_h=55, y2_min=110, y2_max=360)
    spd = speed_series(times, tracks)
    present = float(tracks[:, :, 3].mean())
    print(f'track present ratio: {present:.3f}')
    np.savez(ROOT / 'runs/v9/pool2_tracks.npz', times=times, tracks=tracks, spd=spd)
    play_span = (9.0, 1442.0)
    cens = [(276, 312)]
    results = []
    for still_v, still_dur, burst_v in itertools.product([0.15, 0.22, 0.3, 0.4], [0.7, 0.9, 1.2], [0.7, 0.9, 1.2]):
        segs = rallies_stillness(times, spd, still_v, still_dur, burst_v=burst_v)
        ev = evaluate_points(segs, ends_all, play_span, censored_windows=cens)
        results.append(('A', dict(still_v=still_v, still_dur=still_dur, burst_v=burst_v), ev))
    for act_v, gap in itertools.product([0.25, 0.3, 0.35, 0.4, 0.45, 0.55, 0.7], [1.2, 1.6, 2.0, 2.2, 3.0]):
        segs = rallies_burst(times, spd, act_v, gap)
        ev = evaluate_points(segs, ends_all, play_span, censored_windows=cens)
        results.append(('B', dict(act_v=act_v, gap=gap), ev))
    results.sort(key=lambda r: -(r[2]['separation_rate'] - r[2]['contamination_rate']))
    for m, p, ev in results:
        print(f"{m} {p} -> sep {ev['separated']}/{ev['n_points']} = {ev['separation_rate']:.3f}  "
              f"contam {ev['contaminated']}/{ev['n_segments_in_play']} = {ev['contamination_rate']:.3f}")
    json.dump([{'method': m, 'params': p, 'eval': ev} for m, p, ev in results],
              open(ROOT / 'runs/v9/pool2_L1_sweep.json', 'w'), indent=1)
    return results

def hillerod_check(params_list):
    det = load_chunks('runs/v9/hillerod_det_*.npz')
    print('frames', len(det['times']), 'span', det['times'][0], det['times'][-1])
    times, tracks = track_players(det, min_h=38, y2_min=170, y2_max=365)
    spd = speed_series(times, tracks)
    present = float(tracks[:, :, 3].mean())
    print(f'track present ratio: {present:.3f}')
    np.savez(ROOT / 'runs/v9/hillerod_tracks.npz', times=times, tracks=tracks, spd=spd)
    zone = (3542.0, 3629.0)
    for m, p in params_list:
        if m == 'A':
            segs = rallies_stillness(times, spd, p['still_v'], p['still_dur'], burst_v=p['burst_v'])
        else:
            segs = rallies_burst(times, spd, p['act_v'], p['gap'])
        # zone 内のカバー率と最長ギャップ
        zs = [(max(a, zone[0]), min(b, zone[1])) for a, b in segs if b > zone[0] and a < zone[1]]
        cover = sum(b - a for a, b in zs)
        gaps = []
        cur = zone[0]
        for a, b in sorted(zs):
            gaps.append(a - cur); cur = max(cur, b)
        gaps.append(zone[1] - cur)
        print(f"{m} {p}: zone cover {cover:.0f}/{zone[1]-zone[0]:.0f}s, max gap in zone {max(gaps):.1f}s, total segs {len(segs)}")

if __name__ == '__main__':
    if sys.argv[1] == 'pool2':
        pool2_eval()
    elif sys.argv[1] == 'hillerod':
        sweep = json.load(open(ROOT / 'runs/v9/pool2_L1_sweep.json'))
        top = [(r['method'], r['params']) for r in sweep[:3]]
        hillerod_check(top)

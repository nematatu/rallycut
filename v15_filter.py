#!/usr/bin/env python3
"""v15 変種F: 同一性を「置換」ではなく「フィルタ」として使う。

ベースライン (v12 の L1) の2トラックは維持し、各 present サンプルの検出が
選手クラスタ以外にラベルされたサンプルの速度を 0 に落としてから
rallies_burst を掛ける。v13 の敗因 (休憩中のホップによる見かけの高速運動)
だけを外科的に除き、プレー中のラリー統計 (v12 ゲートの前提) は壊さない
狙い。ラベル付けは v15_assign と同一手順。
"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v9
pipeline_v9.CFG['gltc'] = dict(det='runs/v11/gltc_det_*.npz', min_h=25, y2_min=120,
                               y2_max=360, gt='gt/ground_truth_v11.json')
from pipeline_v9 import L1
import pipeline_v12
from pipeline_v12 import P12
from pipeline_v10 import BASE
from segment_v9 import speed_series, rallies_burst, evaluate_points
from v15_identity import load_candidates, hist_corr
from v15_assign import SEL, BANDS, in_bands

def main():
    name = sys.argv[1]
    cj = json.loads((ROOT / 'runs/v15' / f'{name}_clusters.json').read_text())
    cents = {int(k): np.array(v, np.float32) for k, v in cj['cents'].items()}
    sel = [s for s in cj['clusters']
           if s['court_sec'] >= SEL['court_min'] and s['mean_speed'] >= SEL['spd_min']
           and s['spread'] >= SEL['spread_min']]
    sel = sorted(sel, key=lambda s: -s['court_sec'])[:SEL['kmax']]
    player_set = set(s['id'] for s in sel)
    times, cands = load_candidates(name)
    b_times, b_tracks, b_rallies = pipeline_v12.get_rallies(name, P12)
    spd = speed_series(b_times, b_tracks)
    # サンプルラベル (v15_assign と同一)
    all_ids = sorted(cents.keys())
    T = len(times)
    spd_f = spd.copy()
    n_zero = n_tot = 0
    for k in range(2):
        for i in range(T):
            if not (b_tracks[k, i, 3] > 0):
                continue
            cx, cy = b_tracks[k, i, 0], b_tracks[k, i, 1]
            bl, bd = -1, 1e9
            for ci, c in enumerate(cands[i]):
                d = (c['cx'] - cx) ** 2 + (c['cy'] - cy) ** 2
                if d < bd:
                    bd = d
                    best, bc = -1, 0.5
                    for cid in all_ids:
                        r = hist_corr(cents[cid], c['feat'])
                        if r > bc:
                            bc, best = r, cid
                    bl = best
            n_tot += 1
            if bd <= 25 ** 2 and bl >= 0 and bl not in player_set:
                # そのサンプル区間の速度を落とす (spd は区間 [i, i+1) に入る)
                spd_f[k, i] = 0.0
                n_zero += 1
    print(f'{name}: filtered samples {n_zero}/{n_tot} ({n_zero / max(n_tot, 1):.2f})')
    rallies_f = rallies_burst(times, spd_f, L1['act_v'], L1['gap'],
                              L1['min_rally'], L1['smooth_k'])
    print(f'{name}: filtered rallies {len(rallies_f)} (base {len(b_rallies)})')
    res = dict(video=name, variant='F_filter', n_filtered=n_zero, n_samples=n_tot,
               n_rallies=len(rallies_f), n_base_rallies=len(b_rallies))
    if name == 'pool2':
        gt = json.loads((ROOT / 'gt/points_pool2.json').read_text())
        ends = [p['t'] for p in gt['point_ends']]
        ev = evaluate_points(rallies_f, ends, (9.0, 1442.0), censored_windows=[(276, 312)])
        res['points_f'] = ev
        print(f'  points F: sep {ev["separation_rate"]:.3f} contam {ev["contamination_rate"]:.3f}')
    bands = BANDS[name]
    full, mid = in_bands(rallies_f, bands)
    bfull, bmid = in_bands(b_rallies, bands)
    res['band_f'] = dict(full=full, mid=mid)
    res['band_base'] = dict(full=bfull, mid=bmid)
    print(f'  break-band rallies F: full {full} mid {mid} (base full {bfull} mid {bmid})')
    base = dict(BASE, min_len=15)
    out = pipeline_v12.run(name, base, P12, rallies=rallies_f, times=b_times,
                           tracks=b_tracks, verbose=True)
    res['v12_with_f'] = {k: out[k] for k in ('tp', 'fp', 'precision', 'recall', 'rows', 'LS')}
    (ROOT / 'runs/v15' / f'{name}_v15F.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1))
    print('saved', f'runs/v15/{name}_v15F.json')

if __name__ == '__main__':
    main()

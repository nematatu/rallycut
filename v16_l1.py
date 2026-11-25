#!/usr/bin/env python3
"""v16 手順1: 同一性 L1 (v15 変種F) の再現と統計測定。

変種F = ベースライン (v9 トラッカー) の2トラックを維持し、各 present
サンプルの検出が選手クラスタ (SEL) 以外にラベルされたサンプルの速度を
0 化してから rallies_burst を掛ける。v15 では pool2 separation 0.900 を
維持し、休憩帯偽ラリーを hillerod 61->46 / gltc 25->27 にした構成。

出力: runs/v16/<name>_l1.npz (times, tracks(base), rallies_f, rallies_base)
     + コンソールに F 統計 (LS, 本数, GT 区間本数, 休憩帯本数)。
ラベル付け手順は v15_filter.py と同一 (最寄り候補検出 -> 全クラスタで
最良相関 >= 0.5 のクラスタ、25px 以内)。
"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v9
pipeline_v9.CFG['gltc'] = dict(det='runs/v11/gltc_det_*.npz', min_h=25, y2_min=120,
                               y2_max=360, gt='gt/ground_truth_v11.json')
from pipeline_v9 import CFG, L1
import pipeline_v12
from pipeline_v12 import P12
from segment_v9 import speed_series, rallies_burst, evaluate_points
from v15_identity import load_candidates, hist_corr
from v15_assign import SEL, BANDS, in_bands

OUT = ROOT / 'runs' / 'v16'
OUT.mkdir(parents=True, exist_ok=True)


def player_set_of(name):
    cj = json.loads((ROOT / 'runs/v15' / f'{name}_clusters.json').read_text())
    cents = {int(k): np.array(v, np.float32) for k, v in cj['cents'].items()}
    sel = [s for s in cj['clusters']
           if s['court_sec'] >= SEL['court_min'] and s['mean_speed'] >= SEL['spd_min']
           and s['spread'] >= SEL['spread_min']]
    sel = sorted(sel, key=lambda s: -s['court_sec'])[:SEL['kmax']]
    return cents, set(s['id'] for s in sel), [s['id'] for s in sel]


def filtered_rallies(name):
    """変種F のラリー列を返す (times, base_tracks, rallies_f, rallies_base, n_zero, n_tot)。"""
    cents, player_set, sel_ids = player_set_of(name)
    all_ids = sorted(cents.keys())
    times, cands = load_candidates(name)
    b_times, b_tracks, b_rallies = pipeline_v12.get_rallies(name, P12)
    assert len(b_times) == len(times)
    spd = speed_series(b_times, b_tracks)
    spd_f = spd.copy()
    T = len(times)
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
                spd_f[k, i] = 0.0
                n_zero += 1
    rallies_f = rallies_burst(times, spd_f, L1['act_v'], L1['gap'],
                              L1['min_rally'], L1['smooth_k'])
    return times, b_tracks, rallies_f, b_rallies, n_zero, n_tot, sel_ids


def stats_of(name, rallies):
    cfg = CFG[name]
    gt = json.loads((ROOT / cfg['gt']).read_text())
    bounds = list(gt['boundaries_game_end'])
    dur = float(json.loads((ROOT / f'runs/v15/{name}_clusters.json').read_text()) and 0) or None
    durs = np.array([b - a for a, b in rallies])
    LS = max(16.0, float(np.percentile(durs, 97.5)))
    edges = [0.0] + [float(b) for b in bounds]
    seg_counts = []
    for a, b in zip(edges[:-1], edges[1:]):
        seg_counts.append(sum(1 for s, e in rallies if a <= s < b))
    # 最終区間 (最後の GT 境界以降) はゲーム途中/試合後を含むため参考値
    return dict(LS=LS, n_rallies=len(rallies), seg_counts=seg_counts,
                dur_p50=float(np.percentile(durs, 50)), dur_p90=float(np.percentile(durs, 90)))


def main():
    for name in ('pool2', 'hillerod', 'gltc'):
        times, tracks, rallies_f, rallies_b, nz, nt, sel_ids = filtered_rallies(name)
        np.savez_compressed(OUT / f'{name}_l1.npz', times=times, tracks=tracks,
                            rallies_f=np.array(rallies_f), rallies_base=np.array(rallies_b))
        sf = stats_of(name, rallies_f)
        sb = stats_of(name, rallies_b)
        bands = BANDS[name]
        ff, fm = in_bands(rallies_f, bands)
        bf, bm = in_bands(rallies_b, bands)
        extra = {}
        if name == 'pool2':
            gt = json.loads((ROOT / 'gt/points_pool2.json').read_text())
            ends = [p['t'] for p in gt['point_ends']]
            ev = evaluate_points(rallies_f, ends, (9.0, 1442.0),
                                 censored_windows=[(276, 312)])
            extra = dict(sep=ev['separation_rate'], contam=ev['contamination_rate'])
        print(f"== {name}: F rallies {len(rallies_f)} (base {len(rallies_b)}), "
              f"filtered {nz}/{nt} ({nz / max(nt, 1):.2f}), sel {sel_ids}")
        print(f"   LS_F {sf['LS']:.1f} (base {sb['LS']:.1f}), "
              f"GT区間本数 F {sf['seg_counts']} (base {sb['seg_counts']}), "
              f"dur p50 {sf['dur_p50']:.1f} p90 {sf['dur_p90']:.1f}")
        print(f"   休憩帯ラリー F full {ff} mid {fm} (base full {bf} mid {bm}) {extra}")
        (OUT / f'{name}_l1stats.json').write_text(json.dumps(
            dict(video=name, F=sf, base=sb, band_f=[ff, fm], band_base=[bf, bm],
                 n_filtered=nz, n_samples=nt, sel_ids=sel_ids, **extra),
            ensure_ascii=False, indent=1))
    print('saved runs/v16/*_l1.npz / *_l1stats.json')


if __name__ == '__main__':
    main()

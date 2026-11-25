#!/usr/bin/env python3
"""v18 手順2: 同一性 L1 (変種F) を v18 の選手セット (ブロック別選出)
で再構築する。方式は v16_l1.filtered_rallies と同一 (ベースライン
2トラックの present サンプルのうち、選手クラスタ以外にラベルされた
サンプルの速度を 0 化して rallies_burst)。

併せて v17 と比較可能な hop 統計 (ラベル付きサンプル中の非選手率)
を出す。出力: runs/v18/<name>_l1.npz / <name>_l1stats.json。
"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import v18_common as C18

OUT = ROOT / 'runs' / 'v18'


def filtered_rallies_v18(name):
    """(times, base_tracks, rallies_f, rallies_base, hop_stats, sel_ids)"""
    import pipeline_v12
    from pipeline_v12 import P12
    from pipeline_v9 import L1
    from segment_v9 import speed_series, rallies_burst
    from v15_identity import hist_corr
    cents, player_set = None, None
    cj, cents, stats = C18.load_clusters(name)
    sel = json.loads((OUT / f'{name}_selection.json').read_text())['sel_ids']
    player_set = set(sel)
    all_ids = sorted(cents.keys())
    from v15_identity import load_candidates
    times, cands = load_candidates(name)
    b_times, b_tracks, b_rallies = pipeline_v12.get_rallies(name, P12)
    assert len(b_times) == len(times)
    spd = speed_series(b_times, b_tracks)
    spd_f = spd.copy()
    T = len(times)
    n_zero = n_tot = n_lab = n_nonp = 0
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
            if bd <= 25 ** 2 and bl >= 0:
                n_lab += 1
                if bl not in player_set:
                    n_nonp += 1
                    spd_f[k, i] = 0.0
                    n_zero += 1
    rallies_f = rallies_burst(times, spd_f, L1['act_v'], L1['gap'],
                              L1['min_rally'], L1['smooth_k'])
    hop = dict(labeled=n_lab, nonplayer=n_nonp,
               nonplayer_rate=n_nonp / max(n_lab, 1),
               n_samples=n_tot, n_zeroed=n_zero)
    return times, b_tracks, rallies_f, b_rallies, hop, sel


def main():
    C18.inject()
    import v16_l1
    from v15_assign import BANDS, in_bands
    from segment_v9 import evaluate_points
    for name in C18.VIDEOS_ALL:
        times, tracks, rallies_f, rallies_b, hop, sel = filtered_rallies_v18(name)
        np.savez_compressed(OUT / f'{name}_l1.npz', times=times, tracks=tracks,
                            rallies_f=np.array(rallies_f),
                            rallies_base=np.array(rallies_b))
        sf = v16_l1.stats_of(name, rallies_f)
        sb = v16_l1.stats_of(name, rallies_b)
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
        print(f"== {name}: F rallies {len(rallies_f)} (base {len(rallies_b)}), sel {sel}")
        print(f"   nonplayer_rate {hop['nonplayer_rate']:.2f} "
              f"({hop['nonplayer']}/{hop['labeled']}), zeroed {hop['n_zeroed']}")
        print(f"   LS_F {sf['LS']:.1f} (base {sb['LS']:.1f}), "
              f"GT区間本数 F {sf['seg_counts']} (base {sb['seg_counts']})")
        print(f"   休憩帯ラリー F full {ff} mid {fm} (base full {bf} mid {bm}) {extra}")
        (OUT / f'{name}_l1stats.json').write_text(json.dumps(
            dict(video=name, F=sf, base=sb, band_f=[ff, fm], band_base=[bf, bm],
                 hop=hop, sel_ids=sel, **extra), ensure_ascii=False, indent=1))
    print('saved runs/v18/*_l1.npz / *_l1stats.json')


if __name__ == '__main__':
    main()

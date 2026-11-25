#!/usr/bin/env python3
"""v15 段階C: 選手クラスタの恒常トラック化と評価。

選手クラスタ選択 (全動画共通): court_sec>=150 かつ mean_speed>=0.15 (h/s)
かつ spread>=60px、court_sec 上位6件まで。審判 (spd 0.06-0.07) や
静止した観客は速度で落ち、遠方コートの選手は spread/滞在で落ちる想定。

割り当ては v15_identity.assign_tracks (外見相関 + 10秒の位置連続性、
クラスタ間の相互排他)。速度は一般化版: 不在区間は補間せず 0
(コートにいない選手は動きを生まない、という意味論)。

評価:
 - pool2: ポイントGTで separation / contamination (ベースライン比較)
 - 全動画: GT休憩帯 [境界, 次ゲーム開始] 内の偽ラリー本数 (同比較)
 - ベースライン2トラックの同一性ホップ数 (検出ラベル付けで測定)
 - pipeline_v12 の選択ロジックをそのまま適用した境界 P/R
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
from pipeline_v10 import BASE
from segment_v9 import rallies_burst, evaluate_points
from v15_identity import load_candidates, assign_tracks, hist_corr

SEL = dict(court_min=150.0, spd_min=0.15, spread_min=60.0, kmax=6)
# 休憩帯: [GT境界, 次のゲーム/試合の初サーブ] (GT の evidence から転記)
BANDS = {
    'pool2': [(453, 480), (1011, 1035)],
    'hillerod': [(1765, 1840), (2152, 2640), (3305, 3420), (3862, 4140)],
    'gltc': [(979, 1047), (1722, 1860), (3037, 3280)],
}

def speed_series_k(times, tracks):
    K, T = tracks.shape[0], len(times)
    dt = float(np.median(np.diff(times)))
    spd = np.zeros((K, T))
    for k in range(K):
        cx, cy, h, pres = tracks[k, :, 0], tracks[k, :, 1], tracks[k, :, 2], tracks[k, :, 3]
        idx = np.where(pres > 0)[0]
        vals = np.full(T, np.nan)
        for a, b in zip(idx[:-1], idx[1:]):
            if b - a <= 6:
                v = np.hypot(cx[b] - cx[a], cy[b] - cy[a]) / ((b - a) * dt) / ((h[a] + h[b]) / 2)
                vals[a:b] = v
        spd[k] = np.where(np.isnan(vals), 0.0, vals)
    return spd

def rallies_of(times, tracks):
    spd = speed_series_k(times, tracks)
    return rallies_burst(times, spd, L1['act_v'], L1['gap'], L1['min_rally'], L1['smooth_k'])

def in_bands(rallies, bands):
    full = sum(1 for a, b in rallies if any(a >= x - 1 and b <= y + 1 for x, y in bands))
    mid = sum(1 for a, b in rallies if any(x <= (a + b) / 2 <= y for x, y in bands))
    return full, mid

def main():
    name = sys.argv[1]
    cj = json.loads((ROOT / 'runs/v15' / f'{name}_clusters.json').read_text())
    cents = {int(k): np.array(v, np.float32) for k, v in cj['cents'].items()}
    stats = {s['id']: s for s in cj['clusters']}
    sel = [s for s in cj['clusters']
           if s['court_sec'] >= SEL['court_min'] and s['mean_speed'] >= SEL['spd_min']
           and s['spread'] >= SEL['spread_min']]
    sel = sorted(sel, key=lambda s: -s['court_sec'])[:SEL['kmax']]
    sel_ids = [s['id'] for s in sel]
    print(f'{name}: player clusters = {sel_ids} '
          f'(court {[round(s["court_sec"]) for s in sel]}, spd {[round(s["mean_speed"], 2) for s in sel]})')
    main_stats = [dict(stats[i], hist=cents[i].tolist()) for i in sel_ids]

    times, cands = load_candidates(name)
    id_tracks, det_label, n_cand = assign_tracks(times, cands, main_stats)
    id_rallies = rallies_of(times, id_tracks)
    pres = id_tracks[:, :, 3]
    print(f'{name}: id tracks {id_tracks.shape[0]}, present '
          f'{[round(float((pres[k] > 0).mean()), 2) for k in range(id_tracks.shape[0])]}, '
          f'id rallies {len(id_rallies)}')

    # ベースライン (v12 の L1 そのまま)
    b_times, b_tracks, b_rallies = pipeline_v12.get_rallies(name, P12)
    assert len(b_times) == len(times)
    print(f'{name}: baseline rallies {len(b_rallies)}')

    res = dict(video=name, sel=SEL, player_cluster_ids=sel_ids,
               n_id_rallies=len(id_rallies), n_base_rallies=len(b_rallies))

    # --- pool2 ポイント評価 ---
    if name == 'pool2':
        gt = json.loads((ROOT / 'gt/points_pool2.json').read_text())
        ends = [p['t'] for p in gt['point_ends']]
        for tag, rl in (('base', b_rallies), ('id', id_rallies)):
            ev = evaluate_points(rl, ends, (9.0, 1442.0), censored_windows=[(276, 312)])
            res[f'points_{tag}'] = ev
            print(f'  points {tag}: sep {ev["separation_rate"]:.3f} '
                  f'({ev["separated"]}/{ev["n_pairs"]}) contam {ev["contamination_rate"]:.3f} '
                  f'({ev["contaminated"]}/{ev["n_segments_in_play"]})')

    # --- 休憩帯の偽ラリー ---
    bands = BANDS[name]
    for tag, rl in (('base', b_rallies), ('id', id_rallies)):
        full, mid = in_bands(rl, bands)
        res[f'band_{tag}'] = dict(full=full, mid=mid)
        print(f'  break-band rallies {tag}: fully-inside {full}, midpoint-inside {mid}')

    # --- ベースラインの同一性ホップ測定 ---
    # 全候補検出に最良クラスタのラベルを付ける (corr>=0.5)
    all_ids = sorted(cents.keys())
    lab = np.full((len(times), 64), -1, np.int32)
    for i, lst in enumerate(cands):
        for ci, c in enumerate(lst):
            best, bc = -1, 0.5
            for cid in all_ids:
                r = hist_corr(cents[cid], c['feat'])
                if r > bc:
                    bc, best = r, cid
            lab[i, ci] = best
    player_set = set(sel_ids)
    switches = 0; labeled = 0; nonplayer = 0
    band_nonplayer = 0; band_labeled = 0
    rally_support = []
    for k in range(2):
        prev = None; prev_t = -1e9
        for i in range(len(times)):
            if not (b_tracks[k, i, 3] > 0):
                continue
            cx, cy = b_tracks[k, i, 0], b_tracks[k, i, 1]
            bl, bd = -1, 1e9
            for ci, c in enumerate(cands[i]):
                d = (c['cx'] - cx) ** 2 + (c['cy'] - cy) ** 2
                if d < bd:
                    bd, bl = d, lab[i, ci]
            if bd > 25 ** 2:
                bl = -2
            if bl >= 0:
                labeled += 1
                if bl not in player_set:
                    nonplayer += 1
                if any(x - 2 <= times[i] <= y + 2 for x, y in bands):
                    band_labeled += 1
                    if bl not in player_set:
                        band_nonplayer += 1
                if prev is not None and times[i] - prev_t <= 3.0 and bl != prev:
                    switches += 1
                prev, prev_t = bl, times[i]
            else:
                prev = None
    res['hop'] = dict(switches=switches, labeled=labeled, nonplayer=nonplayer,
                      nonplayer_rate=nonplayer / max(labeled, 1),
                      band_labeled=band_labeled, band_nonplayer=band_nonplayer,
                      band_nonplayer_rate=band_nonplayer / max(band_labeled, 1))
    print(f'  baseline hops: switches {switches}, non-player samples '
          f'{nonplayer}/{labeled} ({nonplayer / max(labeled, 1):.2f}), '
          f'in break bands {band_nonplayer}/{band_labeled} '
          f'({band_nonplayer / max(band_labeled, 1):.2f})')
    # ベースラインラリーのうち選手クラスタ支持が半分未満のもの
    nonmain = 0
    for a, b in b_rallies:
        tot = 0; pl = 0
        for k in range(2):
            for i in range(len(times)):
                if a <= times[i] <= b and b_tracks[k, i, 3] > 0:
                    cx, cy = b_tracks[k, i, 0], b_tracks[k, i, 1]
                    bl, bd = -1, 1e9
                    for ci, c in enumerate(cands[i]):
                        d = (c['cx'] - cx) ** 2 + (c['cy'] - cy) ** 2
                        if d < bd:
                            bd, bl = d, lab[i, ci]
                    if bd <= 25 ** 2 and bl >= 0:
                        tot += 1
                        if bl in player_set:
                            pl += 1
        if tot >= 4 and pl / tot < 0.5:
            nonmain += 1
    res['base_rallies_nonmain_supported'] = nonmain
    print(f'  baseline rallies mainly supported by NON-player clusters: '
          f'{nonmain}/{len(b_rallies)} ({nonmain / max(len(b_rallies), 1):.2f})')

    # --- v12 選択ロジック ---
    base = dict(BASE, min_len=15)
    out_id = pipeline_v12.run(name, base, P12, rallies=id_rallies, times=times,
                              tracks=id_tracks, verbose=True)
    out_base = pipeline_v12.run(name, base, P12, rallies=b_rallies, times=b_times,
                                tracks=b_tracks, verbose=False)
    res['v12_with_id'] = {k: out_id[k] for k in ('tp', 'fp', 'precision', 'recall', 'rows', 'LS')}
    res['v12_base_repro'] = {k: out_base[k] for k in ('tp', 'fp', 'precision', 'recall')}
    print(f'  v12 base repro: P {out_base["precision"]:.2f} R {out_base["recall"]:.2f} '
          f'(TP{out_base["tp"]}/FP{out_base["fp"]})')
    np.savez_compressed(ROOT / 'runs/v15' / f'{name}_idtracks.npz',
                        times=times, tracks=id_tracks, sel_ids=sel_ids,
                        det_label=det_label)
    (ROOT / 'runs/v15' / f'{name}_v15.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1))
    print('saved', f'runs/v15/{name}_v15.json')

if __name__ == '__main__':
    main()

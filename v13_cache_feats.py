#!/usr/bin/env python3
"""v13 探索: L1 キャッシュ + セグメント動き質特徴 + 候補(境界)特徴。

- L1 は v9 方式B 固定 (pipeline_v9.L1)。tracks/spd/rallies を runs/v13/ に保存。
- セグメント特徴: bob (cy 上下動), rev (方向反転率), tort (迂回度),
  spd 統計, still_before (サーブ前静止), start 位置 (クラスタ距離は後段)。
- 候補特徴: v12 の R/S 候補ごとに、休憩窓 (前ラリー終了→次ラリー開始) の
  内容 (内部セグメント数・被覆・presence・最長両者不在) と、
  前後ラリーの手前/奥選手の胴体色距離 (same / swap) を計算する。
"""
import sys, json
from pathlib import Path
import numpy as np
import cv2

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v9
pipeline_v9.CFG['gltc'] = dict(det='runs/v11/gltc_det_*.npz', min_h=25, y2_min=120,
                               y2_max=360, gt='gt/ground_truth_v11.json')
from segment_v9 import track_players, speed_series, rallies_burst
from eval_v9 import load_chunks
from pipeline_v9 import CFG, L1
from pipeline_v10 import BASE, build_regions, walk_back

VIDEOS = {'pool2': 'testdata/pool_match2.mp4',
          'hillerod': 'testdata/hillerod_v7.mp4',
          'gltc': 'testdata/gltc_v11.mp4'}
OUT = ROOT / 'runs' / 'v13'
OUT.mkdir(parents=True, exist_ok=True)


def get_l1(name):
    cache = OUT / f'{name}_l1.npz'
    if cache.exists():
        d = np.load(cache)
        return d['times'], d['tracks'], d['spd'], [tuple(r) for r in d['rallies']]
    cfg = CFG[name]
    det = load_chunks(cfg['det'])
    times, tracks = track_players(det, cfg['min_h'], cfg['y2_min'], cfg['y2_max'])
    spd = speed_series(times, tracks)
    rallies = rallies_burst(times, spd, L1['act_v'], L1['gap'], L1['min_rally'], L1['smooth_k'])
    np.savez_compressed(cache, times=times, tracks=tracks, spd=spd,
                        rallies=np.array(rallies))
    return times, tracks, spd, rallies


def seg_features(times, tracks, spd, a, b):
    """区間 [a,b] の動き質特徴。tracks: (2,T,4) cx,cy,h,present。"""
    dt = float(np.median(np.diff(times)))
    m = (times >= a) & (times <= b)
    dur = max(b - a, 1e-6)
    ms = np.nanmax(spd[:, m], axis=0) if m.any() else np.array([0.0])
    feats = {'dur': dur,
             'spd_mean': float(np.nanmean(ms)), 'spd_p90': float(np.nanpercentile(ms, 90)),
             'frac_hi': float((ms > 0.9).mean())}
    bobs, revs, torts = [], [], []
    for k in range(2):
        pres = tracks[k, :, 3] > 0
        idx = np.where(pres & m)[0]
        if len(idx) < 4:
            continue
        cx, cy, h = tracks[k, idx, 0], tracks[k, idx, 1], tracks[k, idx, 2]
        hm = float(np.median(h))
        # bob: cy を ~1s 移動平均でデトレンドした RMS とゼロ交差率
        w = max(3, int(round(1.0 / dt)))
        if len(cy) > w:
            ker = np.ones(w) / w
            trend = np.convolve(np.pad(cy, w // 2, mode='edge'), ker, mode='valid')[:len(cy)]
            det = (cy - trend) / hm
            bobs.append(float(np.sqrt(np.mean(det ** 2))))
        # 速度 (連続 present のみ、位置配列ベース)
        pos = {int(ii): (cx[n], cy[n]) for n, ii in enumerate(idx)}
        steps = []
        for x, y in zip(idx[:-1], idx[1:]):
            if y - x <= 2:
                s = (y - x) * dt
                steps.append(((pos[int(y)][0] - pos[int(x)][0]) / s / hm,
                              (pos[int(y)][1] - pos[int(x)][1]) / s / hm))
        if len(steps) >= 4:
            V = np.array(steps)
            rev = 0
            for c in range(2):
                v = V[:, c]
                sgn = np.sign(v)
                strong = np.abs(v) > 0.15
                last = 0
                for s_, st_ in zip(sgn, strong):
                    if st_ and s_ != 0:
                        if last != 0 and s_ != last:
                            rev += 1
                        last = s_
            revs.append(rev / dur)
            path = float(np.sum(np.hypot(np.diff(cx), np.diff(cy))))
            net = float(np.hypot(cx[-1] - cx[0], cy[-1] - cy[0]))
            torts.append(min(path / (net + 0.2 * hm), 10.0))
    feats['bob'] = float(np.mean(bobs)) if bobs else 0.0
    feats['rev'] = float(np.mean(revs)) if revs else 0.0
    feats['tort'] = float(np.mean(torts)) if torts else 0.0
    # still_before: 開始直前 3.5s に両者静止 (>=0.9s) があるか
    mb = (times >= a - 3.5) & (times <= a - 0.1)
    if mb.sum() >= 3:
        both_still = (spd[0, mb] < 0.22) & (spd[1, mb] < 0.22)
        run = mx = 0
        for v in both_still:
            run = run + 1 if v else 0
            mx = max(mx, run)
        feats['still_before'] = float(mx * dt >= 0.9)
        feats['still_frac'] = float(both_still.mean())
    else:
        feats['still_before'] = 0.0
        feats['still_frac'] = 0.0
    # 開始位置 (cy 順: 奥, 手前)
    starts = []
    for k in range(2):
        idx = np.where((tracks[k, :, 3] > 0) & m)[0]
        if len(idx):
            starts.append((tracks[k, idx[0], 0], tracks[k, idx[0], 1]))
    if len(starts) == 2:
        starts.sort(key=lambda p: p[1])
        feats['start_pos'] = [starts[0][0], starts[0][1], starts[1][0], starts[1][1]]
    else:
        feats['start_pos'] = None
    return feats


def torso_color(cap, t, cx, cy, h):
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, fr = cap.read()
    if not ok:
        return None
    H, W = fr.shape[:2]
    x1 = int(max(0, cx - 0.16 * h)); x2 = int(min(W, cx + 0.16 * h))
    y1 = int(max(0, cy - 0.22 * h)); y2 = int(min(H, cy + 0.12 * h))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    crop = fr[y1:y2, x1:x2].reshape(-1, 3)
    return np.median(crop, axis=0) / 255.0  # BGR


def player_colors(cap, times, tracks, t_mid):
    """時刻 t_mid に最も近いサンプルで 奥/手前 選手の胴体色を返す。"""
    i = int(np.argmin(np.abs(times - t_mid)))
    cols = {}
    for k in range(2):
        if tracks[k, i, 3] > 0:
            cx, cy, h = tracks[k, i, 0], tracks[k, i, 1], tracks[k, i, 2]
            c = torso_color(cap, float(times[i]), cx, cy, h)
            if c is not None:
                cols[k] = (cy, c)
    if len(cols) < 2:
        return None
    ks = sorted(cols, key=lambda k: cols[k][0])  # cy 小 = 奥
    return cols[ks[0]][1], cols[ks[1]][1]  # (far, near)


def main():
    base = dict(BASE, min_len=15)
    summary = {}
    for name in ('pool2', 'hillerod', 'gltc'):
        times, tracks, spd, rallies = get_l1(name)
        dur = float(times[-1])
        # --- セグメント特徴 ---
        sfeats = []
        for (a, b) in rallies:
            f = seg_features(times, tracks, spd, a, b)
            f['a'], f['b'] = a, b
            sfeats.append(f)
        # start_pos クラスタ距離 (動画内自己較正, k-means k=6)
        P = np.array([f['start_pos'] for f in sfeats if f['start_pos'] is not None],
                     dtype=float)
        if len(P) > 12:
            Pn = P / np.array([640., 360., 640., 360.])
            rng = np.random.default_rng(0)
            C = Pn[rng.choice(len(Pn), 6, replace=False)]
            for _ in range(30):
                d = np.linalg.norm(Pn[:, None, :] - C[None, :, :], axis=2)
                lab = d.argmin(axis=1)
                for j in range(6):
                    if (lab == j).any():
                        C[j] = Pn[lab == j].mean(axis=0)
            dmin = np.linalg.norm(Pn[:, None, :] - C[None, :, :], axis=2).min(axis=1)
            it = iter(dmin)
            for f in sfeats:
                f['start_dist'] = float(next(it)) if f['start_pos'] is not None else None
        # --- 候補特徴 (v12 と同じ候補生成) ---
        durs = np.array([b - a for a, b in rallies])
        LS = max(base['ls_min'], float(np.percentile(durs, base['ls_pct'])))
        region_len_max = float(np.clip(3.0 * LS, 60, 120))
        act = np.zeros(int(dur) + 1)
        for a, b in rallies:
            act[int(a):int(b) + 1] = 1
        sm = np.convolve(act, np.ones(base['win']) / base['win'], mode='same')
        regs = build_regions(rallies, dur, base)
        events = []
        for a, b in regs:
            if b - a > region_len_max:
                continue
            idx = [i for i, r in enumerate(rallies) if r[1] <= a + 2]
            pred = rallies[idx[-1]][1] if idx else float(a)
            prev3 = max((rallies[j][1] - rallies[j][0] for j in idx[-3:]), default=0.0)
            events.append({'kind': 'R', 'key': a, 'pred': float(pred),
                             'region': [a, b], 'minCov': float(sm[a:b].min()),
                             'prev3': float(prev3)})
        for i, (a, b) in enumerate(rallies):
            if b - a >= LS:
                pred = walk_back(rallies, i, base)
                land = [r for r in rallies if abs(r[1] - pred) < 0.01]
                land_dur = (land[0][1] - land[0][0]) if land else 0.0
                events.append({'kind': 'S', 'key': a, 'pred': float(pred),
                               'seg': [a, b], 'walk': float(a - pred),
                               'land_dur': float(land_dur)})
        events.sort(key=lambda e: e['key'])
        # 休憩窓と色
        cap = cv2.VideoCapture(str(ROOT / VIDEOS[name]))
        starts = np.array([r[0] for r in rallies])
        ends = np.array([r[1] for r in rallies])
        for ev in events:
            pred = ev['pred']
            nxt = starts[starts > pred + 1]
            gap_end = float(nxt[0]) if len(nxt) else dur
            ev['gap'] = [pred, gap_end]
            ev['gap_len'] = gap_end - pred
            inside = [(a, b) for a, b in rallies if a >= pred - 0.5 and b <= gap_end + 0.5]
            ev['n_inside'] = len(inside)
            ev['inside_cov'] = float(sum(b - a for a, b in inside) / max(gap_end - pred, 1e-6))
            gm = (times >= pred) & (times <= gap_end)
            if gm.sum() >= 3:
                pres = tracks[:, gm, 3] > 0
                ev['both_pres'] = float((pres[0] & pres[1]).mean())
                ev['any_pres'] = float((pres[0] | pres[1]).mean())
                none = ~(pres[0] | pres[1])
                run = mx = 0
                dtg = float(np.median(np.diff(times)))
                for v in none:
                    run = run + 1 if v else 0
                    mx = max(mx, run)
                ev['longest_absent'] = float(mx * dtg)
                ev['gap_spd'] = float(np.nanmean(np.nanmax(spd[:, gm], axis=0)))
            # 色: 直前ラリー中点 / 直後ラリー中点
            prev_r = [(a, b) for a, b in rallies if b <= pred + 0.5]
            next_r = [(a, b) for a, b in rallies if a >= gap_end - 0.5]
            ev['color_same'] = ev['color_swap'] = None
            if prev_r and next_r:
                c0 = player_colors(cap, times, tracks, (prev_r[-1][0] + prev_r[-1][1]) / 2)
                c1 = player_colors(cap, times, tracks, (next_r[0][0] + next_r[0][1]) / 2)
                if c0 and c1:
                    d = lambda u, v: float(np.linalg.norm(u - v))
                    ev['color_same'] = d(c0[0], c1[0]) + d(c0[1], c1[1])
                    ev['color_swap'] = d(c0[0], c1[1]) + d(c0[1], c1[0])
            ev['cnt_from_start'] = int((starts < pred).sum())
        cap.release()
        gt = json.loads((ROOT / CFG[name]['gt']).read_text())
        bounds = gt['boundaries_game_end']
        for ev in events:
            hit = [g for g in bounds if abs(ev['pred'] - g) <= 30]
            ev['label'] = f"GT{hit[0]}" if hit else ''
        (OUT / f'{name}_segfeats.json').write_text(json.dumps(sfeats, ensure_ascii=False))
        (OUT / f'{name}_candfeats.json').write_text(json.dumps(
            {'LS': LS, 'region_len_max': region_len_max, 'events': events},
            ensure_ascii=False, indent=1))
        summary[name] = {'n_rallies': len(rallies), 'LS': LS, 'n_events': len(events)}
        print(f"{name}: rallies {len(rallies)} LS {LS:.0f} events {len(events)} "
              f"GT-hit events {sum(1 for e in events if e['label'])}")
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()

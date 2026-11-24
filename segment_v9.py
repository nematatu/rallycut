#!/usr/bin/env python3
"""v9 Layer 1: YOLO 検出をトラッキングし、選手速度特徴からラリー分割する。

v8 の Layer 1 (フレーム差分モーション) の置き換え。特徴は選手 bbox の
中心速度 (身長/秒に正規化) のみを使う:
 - 方式A (stillness): 両選手が同時に静止する区間 = サーブ前の構え → ポイント境界
 - 方式B (burst): 高速移動のクラスタをラリーとし、低速区間で分割

評価 (pool2): gt/points_pool2.json の実ポイント終了時刻列に対し、
 - separation: 実ポイントが単独の検出ラリーとして分離できた割合
 - contamination: 複数ポイントを含む検出ラリーの割合
"""
import argparse, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent

# ---------- tracking ----------

def track_players(det, min_h, y2_min, y2_max, max_dist=90.0, coast=4, accept=None,
                  reinit_accept=None):
    """2本のトラック (cx, cy, h, present) を返す。det は detect_v9 の npz。
    coast はフレーム数 (検出 fps で ~1秒)。
    accept: 任意の述語 accept(cx, cy) -> bool。候補検出の絞り込みに使う
    (v12 のコート領域マスク)。None なら v9 従来動作と同一。
    reinit_accept: 再初期化時 (両トラック喪失時 / 片方喪失時) の候補にだけ
    適用する述語。通常の追跡 (最近傍マッチ) には適用しない (v12 ソフトマスク)。"""
    boxes, counts, times = det['boxes'], det['counts'], det['times']
    T = len(times)
    tracks = np.full((2, T, 4), np.nan)  # cx, cy, h, present(0/1)
    state = [None, None]  # (cx, cy, h, last_seen_idx)
    for i in range(T):
        cands = []
        for j in range(int(counts[i])):
            x1, y1, x2, y2, cf = boxes[i, j]
            h = y2 - y1
            if h >= min_h and y2_min <= y2 <= y2_max:
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                if accept is not None and not accept(cx, cy):
                    continue
                cands.append((cx, cy, h))
        # 初期化/再初期化: 面積最大の2件 (中心が離れていること)
        if state[0] is None or state[1] is None:
            big = sorted(cands, key=lambda c: -c[2])
            if reinit_accept is not None and (state[0] is None and state[1] is None):
                big = [c for c in big if reinit_accept(c[0], c[1])]
            chosen = []
            for c in big:
                if all(abs(c[0] - o[0]) + abs(c[1] - o[1]) > 40 for o in chosen):
                    chosen.append(c)
                if len(chosen) == 2: break
            if len(chosen) == 2 and (state[0] is None and state[1] is None):
                state = [(c[0], c[1], c[2], i) for c in chosen]
                for k in range(2):
                    tracks[k, i] = [state[k][0], state[k][1], state[k][2], 1]
                continue
        used = set()
        for k in range(2):
            if state[k] is None: continue
            px, py, ph, last = state[k]
            if i - last > coast:
                state[k] = None; continue
            best, bd = None, 1e18
            for ci, c in enumerate(cands):
                if ci in used: continue
                d = (c[0] - px) ** 2 + (c[1] - py) ** 2
                if d < bd: bd, best = d, ci
            if best is not None and bd < max_dist ** 2:
                c = cands[best]; used.add(best)
                state[k] = (c[0], c[1], c[2], i)
                tracks[k, i] = [c[0], c[1], c[2], 1]
            else:
                tracks[k, i] = [px, py, ph, 0]  # coast: 位置保持・不在扱い
        # 片方ロストが長引いたら再初期化
        if (state[0] is None) != (state[1] is None):
            alive = 0 if state[0] is not None else 1
            big = [c for c in sorted(cands, key=lambda c: -c[2])
                   if abs(c[0] - state[alive][0]) + abs(c[1] - state[alive][1]) > 40
                   and (reinit_accept is None or reinit_accept(c[0], c[1]))]
            if big:
                c = big[0]
                state[1 - alive] = (c[0], c[1], c[2], i)
                tracks[1 - alive, i] = [c[0], c[1], c[2], 1]
    return times, tracks

def speed_series(times, tracks):
    """各トラックの中心速度 (身長/秒)。present フレーム間のみ計算し補間する。"""
    T = len(times)
    dt = np.median(np.diff(times))
    spd = np.full((2, T), np.nan)
    for k in range(2):
        cx, cy, h, pres = tracks[k, :, 0], tracks[k, :, 1], tracks[k, :, 2], tracks[k, :, 3]
        idx = np.where(pres > 0)[0]
        for a, b in zip(idx[:-1], idx[1:]):
            if b - a <= 3:
                v = np.hypot(cx[b] - cx[a], cy[b] - cy[a]) / ((b - a) * dt) / ((h[a] + h[b]) / 2)
                spd[k, a:b] = v
        # NaN を線形補間
        nans = np.isnan(spd[k])
        if nans.any() and (~nans).sum() > 2:
            spd[k, nans] = np.interp(times[nans], times[~nans], spd[k, ~nans])
    return spd

def smooth(x, k):
    if k <= 1: return x
    pad = k // 2
    xp = np.pad(x, pad, mode='edge')
    return np.convolve(xp, np.ones(k) / k, mode='valid')

# ---------- Layer 1 segmentation ----------

def rallies_stillness(times, spd, still_v=0.22, still_dur=0.9, min_rally=2.0,
                      burst_v=0.9, smooth_k=3):
    """両者静止区間を境界としてラリーを切る。静止区間の中点を境界にする。"""
    dt = times[1] - times[0]
    s = np.stack([smooth(spd[0], smooth_k), smooth(spd[1], smooth_k)])
    both_still = (s[0] < still_v) & (s[1] < still_v)
    # 静止ラン
    runs = []
    st = None
    for i, v in enumerate(both_still):
        if v and st is None: st = i
        elif not v and st is not None:
            runs.append((st, i)); st = None
    if st is not None: runs.append((st, len(both_still)))
    bounds = [0.0]
    for a, b in runs:
        if (b - a) * dt >= still_dur:
            bounds.append(float((times[a] + times[b - 1]) / 2))
    bounds.append(float(times[-1]))
    segs = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a < min_rally: continue
        m = (times >= a) & (times <= b)
        if m.sum() and np.nanmax(s[:, m]) >= burst_v:
            segs.append((a, b))
    return segs

def rallies_burst(times, spd, act_v=0.55, gap=2.2, min_rally=1.8, smooth_k=3):
    """max速度が閾値を超える区間をラリーとしてクラスタリング。"""
    dt = times[1] - times[0]
    act = smooth(np.nanmax(spd, axis=0), smooth_k)
    on = act > act_v
    runs = []
    st = None
    for i, v in enumerate(on):
        if v and st is None: st = i
        elif not v and st is not None:
            runs.append([st, i]); st = None
    if st is not None: runs.append([st, len(on)])
    if not runs: return []
    merged = [runs[0]]
    for r in runs[1:]:
        if (r[0] - merged[-1][1]) * dt <= gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    return [(float(times[a]), float(times[min(b, len(times) - 1)]))
            for a, b in merged if (b - a) * dt >= min_rally]

# ---------- evaluation (pool2 points) ----------

def evaluate_points(segs, point_ends, play_span, censored_windows=()):
    """separation / contamination を計算する (v9 修正版)。
    - separation: 隣接ポイント対 (e_k, e_{k+1}) の間に検出セグメントの端点が
      1つでも入れば「分離できた」と数える。censored 区間を跨ぐ対は除外。
    - contamination: プレー範囲内の検出セグメントのうち、内部 (両端1秒マージン)
      にポイント終了を2つ以上含むものの割合。
    point_ends: 実ポイント終了時刻 (ソート済み)。play_span: 評価対象範囲。"""
    def overlap(a, b, c, d):
        return max(0.0, min(b, d) - max(a, c))
    edges = sorted([x for s in segs for x in s])
    pairs = 0; separated = 0
    for a, b in zip(point_ends[:-1], point_ends[1:]):
        if any(a >= w0 - 3 and b <= w1 + 3 for w0, w1 in censored_windows):
            continue
        pairs += 1
        if any(a < e < b for e in edges):
            separated += 1
    contaminated = 0; total_seg = 0
    for (c, d) in segs:
        if overlap(c, d, play_span[0], play_span[1]) < 0.5 * (d - c): continue
        total_seg += 1
        inside = sum(1 for e in point_ends if c + 1.0 < e < d - 1.0)
        if inside >= 2:
            contaminated += 1
    return {
        'n_points': len(point_ends),
        'n_pairs': pairs,
        'separated': separated,
        'separation_rate': separated / max(pairs, 1),
        'n_segments_in_play': total_seg,
        'contaminated': contaminated,
        'contamination_rate': contaminated / max(total_seg, 1),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('det')
    ap.add_argument('--min-h', type=float, default=55)
    ap.add_argument('--y2-min', type=float, default=110)
    ap.add_argument('--y2-max', type=float, default=360)
    ap.add_argument('--method', default='stillness')
    ap.add_argument('--still-v', type=float, default=0.22)
    ap.add_argument('--still-dur', type=float, default=0.9)
    ap.add_argument('--burst-v', type=float, default=0.9)
    ap.add_argument('--act-v', type=float, default=0.55)
    ap.add_argument('--gap', type=float, default=2.2)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    det = np.load(args.det)
    times, tracks = track_players(det, args.min_h, args.y2_min, args.y2_max)
    spd = speed_series(times, tracks)
    if args.method == 'stillness':
        segs = rallies_stillness(times, spd, args.still_v, args.still_dur, burst_v=args.burst_v)
    else:
        segs = rallies_burst(times, spd, args.act_v, args.gap)
    present = tracks[:, :, 3].mean()
    print(f'frames {len(times)} track-present {present:.2f} segments {len(segs)}')
    if args.out:
        json.dump({'segments': segs, 'track_present': float(present)},
                  open(args.out, 'w'), indent=1)
    for s in segs[:200]:
        print(f'  {s[0]:7.1f} - {s[1]:7.1f}  ({s[1]-s[0]:5.1f}s)')

if __name__ == '__main__':
    main()

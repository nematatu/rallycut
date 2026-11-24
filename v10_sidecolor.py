#!/usr/bin/env python3
"""v10 探索 v5: 「サイド別色」特徴。
トラック同一性を使わず、全検出 bbox をコート軸 s でサイド分けし、
サイドごとのシャツ色 (平均) を休憩前後で比較する。
- swap_side: 入れ替わり対応の方が色距離が小さい (コートチェンジ)
- chg_side: どちらの対応でも色距離が大きい (選手交代)
候補: 静穏スパン + ギャップ>=8s + 長大セグメント(>=28s)の開始点。
"""
import sys, json, subprocess
from pathlib import Path
import numpy as np
import cv2

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from segment_v9 import track_players, speed_series, rallies_burst
from segment_v8 import otsu_threshold
from eval_v9 import load_chunks
from pipeline_v9 import CFG, L1
from pipeline_v9r import quiet_spans

KNOWN_NONBOUND = {
    'pool2': [(185, 'G1インターバル'), (705, 'G2インターバル'), (1200, 'G3インターバル(チェンジ有)')],
    'hillerod': [(1684, 'M1G1内停止'), (2006, 'M1G2内停止'), (2815, 'M2G1内停止'),
                 (2973, 'M2G1内停止'), (3120, 'M2G1内停止')],
}
ZONE = {'hillerod': (3542, 3629)}
VIDEOS = {'pool2': 'testdata/pool_match2.mp4', 'hillerod': 'testdata/hillerod_v7.mp4'}

def side_colors(video, det, times_want, axis, mu, s_lo, s_hi, d_lo, d_hi):
    """times_want の各時刻に最も近いフレームで、サイド別シャツ色を集計する。
    戻り値: dict t -> (colA, colB, nA, nB)  (A: s<0 側, B: s>=0 側)"""
    cap = cv2.VideoCapture(str(ROOT / video))
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    out = {}
    for t in times_want:
        fi = int(round(t * src_fps))
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read()
        if not ok:
            continue
        acc = {0: [], 1: []}
        i = int(np.argmin(np.abs(det['times'] - t)))
        if abs(det['times'][i] - t) > 0.3:
            continue
        for j in range(int(det['counts'][i])):
            x1, y1, x2, y2, cf = det['boxes'][i, j]
            h = y2 - y1
            if h < 45 or h > 220 or cf < 0.3:
                continue
            c = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
            pr = (c - mu) @ axis
            side = 1 if pr >= 0 else 0
            # シャツ色: bbox 上部 15-45%
            xa, xb = int(max(0, x1 + 0.25 * (x2 - x1))), int(min(fr.shape[1], x2 - 0.25 * (x2 - x1)))
            ya, yb = int(max(0, y1 + 0.15 * h)), int(min(fr.shape[0], y1 + 0.45 * h))
            if xb - xa < 3 or yb - ya < 3:
                continue
            crop = fr[ya:yb, xa:xb].reshape(-1, 3).mean(axis=0)[::-1]  # RGB
            acc[side].append(crop)
        out[t] = (np.mean(acc[0], axis=0) if acc[0] else None,
                  np.mean(acc[1], axis=0) if acc[1] else None,
                  len(acc[0]), len(acc[1]))
    cap.release()
    return out

def analyze(name):
    cfg = CFG[name]
    det = load_chunks(cfg['det'])
    times, tracks = track_players(det, cfg['min_h'], cfg['y2_min'], cfg['y2_max'])
    spd = speed_series(times, tracks)
    rallies = rallies_burst(times, spd, L1['act_v'], L1['gap'], L1['min_rally'], L1['smooth_k'])
    gt = json.loads((ROOT / cfg['gt']).read_text())
    bounds = gt['boundaries_game_end']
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
    axis2 = evecs[:, ::-1].T  # row0 = PC1, row1 = PC2
    proj = (pts - mu) @ axis2.T
    s_lo, s_hi = np.percentile(proj[:, 0], [1, 99])
    d_lo, d_hi = np.percentile(proj[:, 1], [1, 99])

    # 候補区間
    cands = {}
    for sp in quiet_spans(rallies):
        cands[(sp['start'], sp['end'])] = 'span'
    for i in range(len(rallies) - 1):
        gs, ge = rallies[i][1], rallies[i + 1][0]
        if ge - gs >= 8:
            cands[(gs, ge)] = 'gap'
    for (a, b) in rallies:
        if b - a >= 28:
            cands[(a, a)] = 'longseg'  # 長大セグメント開始を候補点に
    # 前後窓のサンプル時刻 (ラリー中フレームから 2秒おき)
    want = set()
    for (a, b) in cands:
        for t in np.arange(a - 26, a - 1, 2.0):
            want.add(round(float(t), 1))
        for t in np.arange(b + 1, b + 26, 2.0):
            want.add(round(float(t), 1))
    sc = side_colors(VIDEOS[name], det, sorted(want), axis2[0], mu, s_lo, s_hi, d_lo, d_hi)

    def win(t0, t1):
        A, B = [], []
        for t, (ca, cb, na, nb) in sc.items():
            if t0 <= t <= t1:
                if ca is not None: A.append(ca)
                if cb is not None: B.append(cb)
        return (np.median(A, axis=0) if len(A) >= 2 else None,
                np.median(B, axis=0) if len(B) >= 2 else None)

    def label(t0, t1):
        for b in bounds:
            if t0 - 30 <= b <= t1 + 5:
                return f"GT{b}"
        for t, lab in KNOWN_NONBOUND.get(name, []):
            if t0 - 35 <= t <= t1 + 35:
                return lab
        if name in ZONE and ZONE[name][0] - 5 <= t0 <= ZONE[name][1]:
            return 'ZONE'
        return ''

    def cnt_oracle(gs):
        prev = max([b for b in bounds if b < gs], default=float(times[0]))
        return sum(1 for r in rallies if prev <= r[0] < gs)

    print(f"=== {name}")
    print(f"{'start':>7} {'dur':>5} {'kind':>7} {'cntO':>4} {'sep':>5} {'dDir':>5} {'dCrs':>5} {'swap':>4} {'chg':>4}  label")
    rows = []
    for (a, b), kind in sorted(cands.items()):
        preA, preB = win(a - 26, a - 2)
        postA, postB = win(b + 2, b + 26)
        lab = label(a, b)
        if any(c is None for c in (preA, preB, postA, postB)):
            if lab: print(f"{a:7.0f} {b-a:5.0f} {kind:>7}  (色不足) {lab}")
            continue
        d = lambda u, v: float(np.linalg.norm(u - v))
        sep = d(preA, preB)
        d_dir = d(postA, preA) + d(postB, preB)
        d_crs = d(postA, preB) + d(postB, preA)
        swap = 1 if d_crs < d_dir else 0
        chg = min(d_dir, d_crs) / max(sep, 1e-6)
        print(f"{a:7.0f} {b-a:5.0f} {kind:>7} {cnt_oracle(a):4d} {sep:5.0f} {d_dir:5.0f} {d_crs:5.0f} "
              f"{swap:4d} {chg:4.2f}  {lab}")
        rows.append(dict(a=a, b=b, kind=kind, cnt_oracle=cnt_oracle(a), sep=sep,
                         d_dir=d_dir, d_cross=d_crs, swap=swap, chg=chg, label=lab))
    (ROOT / f'runs/v10/{name}_sidecolor.json').write_text(json.dumps(rows, indent=1))
    print(f'saved runs/v10/{name}_sidecolor.json')

if __name__ == '__main__':
    analyze(sys.argv[1])

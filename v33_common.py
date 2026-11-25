#!/usr/bin/env python3
"""v33 共通基盤: (1) base ラリーからの活動密度ブレーク尺度、
(2) コート幾何のみによる base ラリー検証 (同一性クラスタ不使用)。

設計 (EVALUATION.md v31/v32 節の診断に基づく):
- 密度ブレーク: base (未フィルタ) ラリー列の被覆率を 1 秒グリッドで
  計算し、窓 W 秒の平均被覆率 (密度) が theta 未満の極大連続区間を
  「ブレーク」とする。候補の F-gap [gs, ge] と交わるブレークのうち
  最長ものをその候補のブレーク尺度とする。孤立したノイズラリーは
  窓平均を theta 以上に押し上げにくいため、橋渡しに頑健。
- 幾何検証: 検出 (runs/v15/<name>_feats.npz) を登録 config の
  幾何フィルタ (h / y2) に通し、F ラリー中の検出 cx の [1,99]%
  バンドをコート x 領域、cy の 2-means 分割点をネット位置とする
  (v24_features と同じ幾何のみのサイド分割)。base ラリー区間内に
  x バンド内の検出が両サイドに K 件以上あれば「検証済み」とする。
  外見特徴・同一性クラスタは一切使わない。

キャッシュ: runs/v33/ に被覆グリッドと per-rally サイド件数を保存。
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
CACHE = ROOT / 'runs' / 'v33'
CACHE.mkdir(parents=True, exist_ok=True)

VIDEOS = ['pool2', 'hillerod', 'gltc', 'irish', 'court1', 'court3',
          'court2sf', 'court4', 'court4d2', 'court3d2', 'court5',
          'court5d2', 'ptcourt4', 'dutch1']

# 登録 config の幾何 (min_h, y2_min, y2_max)。出典: pipeline_v9.CFG
# (pool2/hillerod)、v16_l1.py (gltc)、runs/v17..v30 の *_config.json。
CFG33 = {
    'pool2': (55, 110, 360), 'hillerod': (38, 170, 365),
    'gltc': (25, 120, 360), 'irish': (35, 100, 360),
    'court1': (30, 35, 360), 'court3': (28, 65, 360),
    'court2sf': (25, 35, 360), 'court4': (22, 30, 360),
    'court4d2': (25, 35, 360), 'court3d2': (22, 26, 360),
    'court5': (22, 27, 360), 'court5d2': (22, 31, 360),
    'ptcourt4': (21, 113, 360), 'dutch1': (30, 90, 360),
}


def base_rallies(name, ver=16):
    l1 = np.load(ROOT / f'runs/v{ver}/{name}_l1.npz')
    return [tuple(map(float, r)) for r in l1['rallies_base']]


def f_rallies(name, ver=16):
    l1 = np.load(ROOT / f'runs/v{ver}/{name}_l1.npz')
    return [tuple(map(float, r)) for r in l1['rallies_f']]


def video_dur(name):
    cj = json.loads((ROOT / 'runs/v27' / f'{name}_cands.json').read_text())
    return float(cj['dur'])


# ---------------------------------------------------------- 密度ブレーク
def coverage_grid(name):
    """base16 ラリーの 1 秒グリッド被覆率 (各秒について被覆秒数 0..1)。"""
    fp = CACHE / f'{name}_cov.npz'
    if fp.exists():
        d = np.load(fp)
        return d['cov'], float(d['dur'])
    dur = video_dur(name)
    n = int(np.ceil(dur)) + 2
    cov = np.zeros(n, np.float64)
    for a, b in base_rallies(name, 16):
        i0, i1 = int(np.floor(a)), int(np.ceil(b))
        for i in range(max(i0, 0), min(i1, n)):
            cov[i] += max(0.0, min(b, i + 1.0) - max(a, float(i)))
    np.savez_compressed(fp, cov=cov, dur=dur)
    return cov, dur


def low_runs(name, W, theta):
    """密度 (窓 W の平均被覆率) が theta 未満の極大連続区間 [(s, e), ...]。"""
    cov, dur = coverage_grid(name)
    n = len(cov)
    cs = np.concatenate([[0.0], np.cumsum(cov)])
    t = np.arange(n, dtype=np.float64)
    lo = np.clip(t - W / 2.0, 0, n)
    hi = np.clip(t + W / 2.0, 0, n)
    dens = (cs[hi.astype(int)] - cs[lo.astype(int)]) / np.maximum(hi - lo, 1.0)
    low = dens < theta
    runs = []
    i = 0
    while i < n:
        if low[i]:
            j = i
            while j + 1 < n and low[j + 1]:
                j += 1
            runs.append((float(i), float(j + 1)))
            i = j + 1
        else:
            i += 1
    return runs


def density_break(name, gs, ge, W, theta, runs=None):
    """候補 gap [gs, ge] と交わる最長の低密度区間 (s, e, len)。無ければ len 0。"""
    if runs is None:
        runs = low_runs(name, W, theta)
    best = (float(gs), float(gs), 0.0)
    for s, e in runs:
        if e < gs or s > ge:
            continue
        if e - s > best[2]:
            best = (s, e, e - s)
    return best


# ---------------------------------------------------------- 幾何検証
def _filtered_dets(name):
    """登録幾何でフィルタした検出を (times, cx, cy) で返す。"""
    min_h, y2_min, y2_max = CFG33[name]
    d = np.load(ROOT / 'runs/v15' / f'{name}_feats.npz')
    boxes, counts, times = d['boxes'], d['counts'], d['times']
    xs, ys, ts = [], [], []
    for i in range(len(times)):
        for j in range(int(counts[i])):
            x1, y1, x2, y2, cf = boxes[i, j]
            h = y2 - y1
            if h >= min_h and y2_min <= y2 <= y2_max:
                xs.append((x1 + x2) / 2.0)
                ys.append((y1 + y2) / 2.0)
                ts.append(float(times[i]))
    return (np.array(ts), np.array(xs), np.array(ys))


def _two_means_1d(v):
    c = np.array([np.percentile(v, 25), np.percentile(v, 75)])
    for _ in range(50):
        lab = (np.abs(v - c[0]) > np.abs(v - c[1])).astype(int)
        nc = np.array([v[lab == 0].mean() if (lab == 0).any() else c[0],
                       v[lab == 1].mean() if (lab == 1).any() else c[1]])
        if np.allclose(nc, c):
            break
        c = nc
    return c


def geo_setup(name):
    """コート x バンドとネット cy を F ラリー中の検出から決める (幾何のみ)。"""
    fp = CACHE / f'{name}_geo.json'
    if fp.exists():
        return json.loads(fp.read_text())
    ts, xs, ys = _filtered_dets(name)
    fr = f_rallies(name, 16) + f_rallies(name, 18)
    starts = np.array([a for a, b in fr])
    ends = np.array([b for a, b in fr])
    idx = np.searchsorted(starts, ts, side='right') - 1
    inr = (idx >= 0) & (ts <= ends[np.clip(idx, 0, len(ends) - 1)])
    cxr, cyr = xs[inr], ys[inr]
    x_lo, x_hi = float(np.percentile(cxr, 1)), float(np.percentile(cxr, 99))
    cents = _two_means_1d(cyr)
    net_y = float((cents[0] + cents[1]) / 2.0)
    out = dict(x_lo=x_lo, x_hi=x_hi, net_y=net_y,
               side_cents=[float(cents[0]), float(cents[1])],
               n_in_f=int(inr.sum()))
    fp.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    return out


def geo_counts(name, ver=16):
    """base ラリーごとの (far件数, near件数)。x バンド内・幾何フィルタ済み検出。"""
    fp = CACHE / f'{name}_geocounts_v{ver}.npz'
    if fp.exists():
        d = np.load(fp)
        return d['counts'], [tuple(map(float, r)) for r in d['rallies']]
    gs = geo_setup(name)
    ts, xs, ys = _filtered_dets(name)
    inb = (xs >= gs['x_lo']) & (xs <= gs['x_hi'])
    ts, ys = ts[inb], ys[inb]
    far = ys < gs['net_y']
    rallies = base_rallies(name, ver)
    counts = np.zeros((len(rallies), 2), np.int32)
    for i, (a, b) in enumerate(rallies):
        m = (ts >= a) & (ts <= b)
        if m.any():
            counts[i, 0] = int((far[m]).sum())
            counts[i, 1] = int((~far[m]).sum())
    np.savez_compressed(fp, counts=counts,
                        rallies=np.array(rallies, np.float64))
    return counts, rallies


def geo_rallies(name, ver=16, K=3):
    """両サイドに K 件以上の検出がある base ラリーだけを残した列。"""
    counts, rallies = geo_counts(name, ver)
    ok = (counts[:, 0] >= K) & (counts[:, 1] >= K)
    return [r for r, o in zip(rallies, ok) if o]

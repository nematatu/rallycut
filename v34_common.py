#!/usr/bin/env python3
"""v34 共通基盤: tracklet のモーション特徴 (同一性・コート幾何不使用)、
時間ラベル (GT 由来) / 同一性ラベル (測定専用の真値)、モーション
フィルタ済みラリー列の構築。

設計 (EVALUATION.md v33 節の結論に基づく): dutch1 型の崩壊は
ラリー列の選び方 (F/base/幾何) と gap 定義の全変種で解けなかった。
残る方向は同一性と独立な「選手らしい動き」の事前フィルタで
ラリー定義そのものを作り直すこと。本モジュールは:

- 特徴: tracklet (runs/v15/<name>_tracklets.pkl) の cx/cy/h 列と
  feats の bbox 幅だけから計算するモーション特徴。同一性クラスタ・
  コート幾何 (位置バンド/ネット) は一切使わない。h は速度の
  正規化スケールとしてのみ使う。
- ラベル (測定専用、フィルタには使わない):
  - 時間ラベル: GT 境界から作る play zone (ゲーム内部) と
    break zone (ゲーム間休憩) への滞在率で game / break に分類。
  - 同一性ラベル: v15 クラスタの選手集合 (v16_l1.player_set_of) へ
    ヒスト相関で割り当て。健常動画でのみ真値として使う。
- mot34 ラリー: 選択された tracklet のサンプル速度のフレーム最大を
  速度系列とし、base/F と同じ rallies_burst (L1 パラメータ) を
  掛けたラリー列。変種F が「非選手サンプルの速度 0 化」なのに対し、
  mot34 は「モーションで選んだ tracklet の速度だけを使う」。

キャッシュ: runs/v34/ に特徴 npz と規則別ラリー npz を保存。
"""
import json, pickle
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
CACHE = ROOT / 'runs' / 'v34'
CACHE.mkdir(parents=True, exist_ok=True)

VIDEOS = ['pool2', 'hillerod', 'gltc', 'irish', 'court1', 'court3',
          'court2sf', 'court4', 'court4d2', 'court3d2', 'court5',
          'court5d2', 'ptcourt4', 'dutch1']

GT_FILE = {'pool2': 'ground_truth.json', 'hillerod': 'ground_truth_v7.json',
           'gltc': 'ground_truth_v11.json', 'irish': 'ground_truth_v17.json',
           'court1': 'ground_truth_v21.json', 'court3': 'ground_truth_v22.json',
           'court2sf': 'ground_truth_v23.json', 'court4': 'ground_truth_v24.json',
           'court4d2': 'ground_truth_v25.json', 'court3d2': 'ground_truth_v26.json',
           'court5': 'ground_truth_v27.json', 'court5d2': 'ground_truth_v28.json',
           'ptcourt4': 'ground_truth_v29.json', 'dutch1': 'ground_truth_v30.json'}

# L1 (pipeline_v9.L1) のバースト分割パラメータ。base/F と同一。
ACT_V, GAP, MIN_RALLY, SMOOTH_K = 0.4, 1.2, 1.8, 3

# mot34 の選択規則。閾値は健常13動画の同一性ラベル「player」クラスの
# 分布 (q20-q30 付近) から決めた全動画共通値で、dutch1 では調整しない。
# A: 速度・静止率・水平移動量。B: A + 総移動量 (やや厳しい)。
RULES = {
    'A': [('v_p90', '>=', 0.30), ('still_frac', '<=', 0.62),
          ('range_x_h', '>=', 0.18)],
    'B': [('v_p90', '>=', 0.30), ('still_frac', '<=', 0.62),
          ('range_x_h', '>=', 0.18), ('path_h', '>=', 0.55)],
}

FEAT_NAMES = ['dur', 'n', 'h_med', 'h_cv', 'aspect_med', 'aspect_cv',
              'v_mean', 'v_p50', 'v_p90', 'v_max', 'active_frac',
              'move_frac', 'still_frac', 'path_h', 'disp_h', 'tort',
              'rev_x_pm', 'rev_y_pm', 'range_x_h', 'range_y_h',
              'pause_max', 'burst']


def load_tracklets(name):
    with open(ROOT / 'runs/v15' / f'{name}_tracklets.pkl', 'rb') as f:
        d = pickle.load(f)
    return d['times'], d['tracklets']


def _step_speeds(times, tr):
    """連続サンプル間の速度 (身長/秒)。(v, dt) を返す。"""
    fr = tr['frames']
    t = times[fr]
    dt = np.diff(t)
    cx, cy, h = tr['cx'], tr['cy'], tr['h']
    dist = np.hypot(np.diff(cx), np.diff(cy))
    hm = (h[:-1] + h[1:]) / 2.0
    v = dist / np.maximum(dt, 1e-6) / np.maximum(hm, 1e-6)
    return v, dt


def _reversals_pm(vals, h_med, dur):
    """平滑後の符号反転回数/分 (デッドバンド付き)。"""
    if len(vals) < 4 or dur <= 0:
        return 0.0
    k = 3
    pad = k // 2
    s = np.convolve(np.pad(vals, pad, mode='edge'),
                    np.ones(k) / k, mode='valid')
    d = np.diff(s)
    db = 0.02 * h_med
    sgn = np.sign(np.where(np.abs(d) < db, 0.0, d))
    sgn = sgn[sgn != 0]
    if len(sgn) < 2:
        return 0.0
    return float((np.diff(sgn) != 0).sum()) / (dur / 60.0)


def tracklet_features(name):
    """全 tracklet のモーション特徴行列 (キャッシュ付き)。"""
    fp = CACHE / f'{name}_tfeat.npz'
    if fp.exists():
        d = np.load(fp)
        return d['X'], d['t0'], d['t1']
    times, tks = load_tracklets(name)
    # bbox 幅 (アスペクト用)。slot は feats boxes の第2軸インデックス。
    fd = np.load(ROOT / 'runs/v15' / f'{name}_feats.npz')
    boxes = fd['boxes']
    X = np.zeros((len(tks), len(FEAT_NAMES)), np.float64)
    t0s = np.zeros(len(tks)); t1s = np.zeros(len(tks))
    for i, tr in enumerate(tks):
        fr = tr['frames']
        cx, cy, h = (tr['cx'].astype(np.float64), tr['cy'].astype(np.float64),
                     tr['h'].astype(np.float64))
        dur = float(tr['t1'] - tr['t0'])
        n = int(tr['n'])
        h_med = float(np.median(h))
        v, dt = _step_speeds(times, tr)
        if len(v) == 0:
            v = np.zeros(1)
        w = boxes[fr, tr['slot'], 2] - boxes[fr, tr['slot'], 0]
        asp = w / np.maximum(h, 1e-6)
        path = float(np.sum(np.hypot(np.diff(cx), np.diff(cy))))
        disp = float(np.hypot(cx[-1] - cx[0], cy[-1] - cy[0]))
        # 最長静止ラン (速度 < 0.08 の連続ステップ、秒)
        pause = 0.0; cur = 0.0
        for vv, dd in zip(v, dt):
            if vv < 0.08:
                cur += dd; pause = max(pause, cur)
            else:
                cur = 0.0
        X[i] = [
            dur, n, h_med,
            float(np.std(h) / max(np.mean(h), 1e-6)),
            float(np.median(asp)),
            float(np.std(asp) / max(np.mean(asp), 1e-6)),
            float(np.mean(v)), float(np.percentile(v, 50)),
            float(np.percentile(v, 90)), float(np.max(v)),
            float((v > ACT_V).mean()), float((v > 0.15).mean()),
            float((v < 0.08).mean()),
            path / max(h_med, 1e-6), disp / max(h_med, 1e-6),
            disp / max(path, 1e-6),
            _reversals_pm(cx, h_med, dur), _reversals_pm(cy, h_med, dur),
            float((cx.max() - cx.min()) / max(h_med, 1e-6)),
            float((cy.max() - cy.min()) / max(h_med, 1e-6)),
            pause,
            float(np.percentile(v, 90) / max(np.mean(v), 1e-6)),
        ]
        t0s[i] = float(tr['t0']); t1s[i] = float(tr['t1'])
    np.savez_compressed(fp, X=X, t0=t0s, t1=t1s)
    return X, t0s, t1s


# ---------------------------------------------------------- 時間ラベル
def zones(name):
    """GT から (play, break, interval) zone リストを作る。

    play: 各ゲーム区間の内部 [開始+120, 境界-40] (先頭区間は
      サーブ時刻があればそれを開始にする)。
    break: 各境界の後 [境界+25, 境界+95]。次ゲーム開始 (次サーブ
      または次境界) が近い場合は手前で切る。
    interval: GT の non_boundary_breaks_verified のうち 11 点
      インターバルと明記されたもの (dutch1 等のみ)。
    """
    gt = json.loads((ROOT / 'gt' / GT_FILE[name]).read_text())
    bounds = [float(b) for b in gt['boundaries_game_end']]
    dur = float(gt['duration_sec'])
    serves = []
    for m in gt.get('matches') or []:
        if m.get('start_serve_sec') is not None:
            serves.append(float(m['start_serve_sec']))
    edges = [0.0] + bounds
    play = []
    for i, b in enumerate(bounds):
        s = edges[i]
        cand = [sv for sv in serves if s - 5 <= sv < b]
        if cand:
            s = max(s, min(cand))
        lo, hi = s + 120.0, b - 40.0
        if hi - lo >= 120:
            play.append((lo, hi))
    brk = []
    nxt = bounds[1:] + [dur]
    for i, b in enumerate(bounds):
        hi = min(b + 95.0, nxt[i] - 200.0)
        if i + 1 < len(bounds) or True:
            sv = [s2 for s2 in serves if s2 > b]
            if sv:
                hi = min(hi, min(sv) - 25.0)
        if hi - (b + 25.0) >= 30:
            brk.append((b + 25.0, hi))
    iv = []
    for e in gt.get('non_boundary_breaks_verified') or []:
        if not isinstance(e, dict) or 'interval' not in e:
            continue
        w = e.get('what', '')
        if '11' in w and 'インターバル' in w:
            a, b2 = float(e['interval'][0]), float(e['interval'][1])
            iv.append((a + 5.0, b2 - 5.0))
    return play, brk, iv


def _frac_in(times_arr, zs):
    if not zs:
        return np.zeros(len(times_arr))
    tot = np.zeros(len(times_arr))
    for a, b in zs:
        tot += ((times_arr >= a) & (times_arr <= b)).astype(float)
    return tot


def temporal_labels(name):
    """tracklet ごとに game/break/interval/mix の時間ラベルと滞在率。"""
    times, tks = load_tracklets(name)
    play, brk, iv = zones(name)
    lab = []
    for tr in tks:
        t = times[tr['frames']]
        fp_ = _frac_in(t, play).mean()
        fb = _frac_in(t, brk).mean()
        fi = _frac_in(t, iv).mean()
        # interval zone は play zone の内側にあるため最優先で判定する
        if fi >= 0.8:
            lab.append('interval')
        elif fp_ >= 0.8:
            lab.append('game')
        elif fb >= 0.8:
            lab.append('break')
        else:
            lab.append('mix')
    return lab


def identity_labels(name):
    """v15 クラスタ選手集合への割り当てによる同一性ラベル (測定専用)。"""
    import sys
    sys.path.insert(0, str(ROOT))
    from v15_identity import hist_corr
    from v16_l1 import player_set_of
    cents, pset, _ = player_set_of(name)
    times, tks = load_tracklets(name)
    ids = sorted(cents.keys())
    lab = []
    for tr in tks:
        best, bc = -1, 0.5
        for cid in ids:
            r = hist_corr(cents[cid], tr['hist'])
            if r > bc:
                bc, best = r, cid
        if best < 0:
            lab.append('none')
        elif best in pset:
            lab.append('player')
        else:
            lab.append('other')
    return lab


# ---------------------------------------------------------- mot34 ラリー
def select_mask(X, rule):
    """特徴行列への規則適用。rule = [(feat, op, val), ...] の AND。"""
    idx = {n: i for i, n in enumerate(FEAT_NAMES)}
    m = np.ones(len(X), bool)
    for f, op, val in rule:
        col = X[:, idx[f]]
        if op == '>=':
            m &= col >= val
        elif op == '<=':
            m &= col <= val
        elif op == '>':
            m &= col > val
        elif op == '<':
            m &= col < val
        else:
            raise ValueError(op)
    return m


def mot_rallies(name, rule, tag):
    """モーション選択 tracklet の速度最大系列から rallies_burst で構築。"""
    fp = CACHE / f'{name}_mot_{tag}.npz'
    if fp.exists():
        d = np.load(fp)
        return [tuple(map(float, r)) for r in d['rallies']]
    import sys
    sys.path.insert(0, str(ROOT))
    from segment_v9 import rallies_burst
    times, tks = load_tracklets(name)
    X, _, _ = tracklet_features(name)
    sel = select_mask(X, rule)
    T = len(times)
    spd = np.full(T, np.nan)
    for tr, s in zip(tks, sel):
        if not s:
            continue
        v, _ = _step_speeds(times, tr)
        fr = tr['frames']
        for j in range(len(v)):
            a = fr[j]
            if np.isnan(spd[a]) or v[j] > spd[a]:
                spd[a] = v[j]
    if np.isnan(spd).all():
        rallies = []
    else:
        nan = np.isnan(spd)
        if nan.any() and (~nan).sum() > 2:
            spd[nan] = np.interp(times[nan], times[~nan], spd[~nan])
        rallies = rallies_burst(times, spd[None, :].copy(), ACT_V, GAP,
                                MIN_RALLY, SMOOTH_K)
    np.savez_compressed(fp, rallies=np.array(rallies, np.float64)
                        .reshape(-1, 2))
    return [tuple(map(float, r)) for r in rallies]


def motf_rallies(name, rule, tag):
    """変種F の同一性ラベルをモーション選択に置き換えたラリー列。

    v16_l1.filtered_rallies と同一手順: ベースライン2トラックの
    各 present サンプルについて最寄り候補検出 (25px 以内) を求め、
    その検出が属する tracklet がモーション規則で選択されて
    いなければ速度を 0 化して rallies_burst を掛ける。同一性
    ラベルとの唯一の違いは「サンプルを残すか」の判定方法。
    """
    fp = CACHE / f'{name}_motf_{tag}.npz'
    if fp.exists():
        d = np.load(fp)
        return [tuple(map(float, r)) for r in d['rallies']]
    import sys
    sys.path.insert(0, str(ROOT))
    import v33_common as V33
    from segment_v9 import speed_series, rallies_burst
    times, tks = load_tracklets(name)
    X, _, _ = tracklet_features(name)
    sel = select_mask(X, rule)
    # (frame, slot) -> tracklet 選択フラグ
    tk_of = {}
    for ti, tr in enumerate(tks):
        for f, s in zip(tr['frames'], tr['slot']):
            tk_of[(int(f), int(s))] = bool(sel[ti])
    # 候補検出は load_candidates と同一規則 (登録幾何) で feats から再構築
    min_h, y2_min, y2_max = V33.CFG33[name]
    fd = np.load(ROOT / 'runs/v15' / f'{name}_feats.npz')
    boxes, counts = fd['boxes'], fd['counts']
    cands = []
    for i in range(len(times)):
        lst = []
        for j in range(int(counts[i])):
            x1, y1, x2, y2, cf = boxes[i, j]
            hh = y2 - y1
            if hh >= min_h and y2_min <= y2 <= y2_max:
                lst.append(dict(slot=j, cx=(x1 + x2) / 2.0,
                                cy=(y1 + y2) / 2.0))
        cands.append(lst)
    # ベースライン2トラックは v16_l1 が保存したものをそのまま使う
    l1 = np.load(ROOT / 'runs/v16' / f'{name}_l1.npz')
    b_times, b_tracks = l1['times'], l1['tracks']
    assert len(b_times) == len(times)
    spd = speed_series(b_times, b_tracks)
    spd_f = spd.copy()
    T = len(times)
    for k in range(2):
        for i in range(T):
            if not (b_tracks[k, i, 3] > 0):
                continue
            cx, cy = b_tracks[k, i, 0], b_tracks[k, i, 1]
            bd, bslot = 1e18, -1
            for c in cands[i]:
                d = (c['cx'] - cx) ** 2 + (c['cy'] - cy) ** 2
                if d < bd:
                    bd, bslot = d, c['slot']
            if bd <= 25 ** 2 and bslot >= 0:
                if not tk_of.get((i, int(bslot)), False):
                    spd_f[k, i] = 0.0
    rallies = rallies_burst(times, spd_f, ACT_V, GAP, MIN_RALLY, SMOOTH_K)
    np.savez_compressed(fp, rallies=np.array(rallies, np.float64)
                        .reshape(-1, 2))
    return [tuple(map(float, r)) for r in rallies]

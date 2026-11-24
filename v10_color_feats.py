#!/usr/bin/env python3
"""v10 探索 v4: ギャップ/スパンごとに色同一性特徴を計算する。
- sep_pre: 前窓の2スロット色距離 (同一性の分離度)
- d_dir / d_cross: 後窓スロット色との対応コスト (直結 / 入替)
- change_ratio: min(d_dir, d_cross) / sep_pre (選手交代の指標)
- swap: 色対応で入れ替わり かつ 軸側も入れ替わったか
"""
import sys, json
from pathlib import Path
import numpy as np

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

def analyze(name):
    cfg = CFG[name]
    det = load_chunks(cfg['det'])
    times, tracks = track_players(det, cfg['min_h'], cfg['y2_min'], cfg['y2_max'])
    spd = speed_series(times, tracks)
    rallies = rallies_burst(times, spd, L1['act_v'], L1['gap'], L1['min_rally'], L1['smooth_k'])
    gt = json.loads((ROOT / cfg['gt']).read_text())
    bounds = gt['boundaries_game_end']
    col = np.load(ROOT / f'runs/v10/{name}_colors.npz')
    rgb = col['rgb']  # (T,2,3) RGB 0-255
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
    axis = evecs[:, -1]
    s_all = (pos - mu) @ axis
    s_rally = s_all[rally_mask][pres[rally_mask]]
    s_net = otsu_threshold(s_rally[~np.isnan(s_rally)])
    s = s_all - s_net

    def win_colors(t0, t1):
        m = (times >= t0) & (times <= t1) & rally_mask
        cols, meds = [], []
        for k in range(2):
            v = rgb[m & pres[:, k], k]
            v = v[~np.isnan(v).any(axis=1)]
            cols.append(np.median(v, axis=0) if len(v) >= 3 else None)
            sv = s[m & pres[:, k], k]
            meds.append(float(np.median(sv)) if len(sv) >= 3 else np.nan)
        return cols, meds

    def feats(gs, ge):
        cpre, spre = win_colors(gs - 30, gs - 1)
        cpost, spost = win_colors(ge + 1, ge + 30)
        if any(c is None for c in cpre + cpost):
            return None
        d = lambda a, b: float(np.linalg.norm(a - b))
        sep = d(cpre[0], cpre[1])
        d_dir = d(cpost[0], cpre[0]) + d(cpost[1], cpre[1])
        d_cross = d(cpost[0], cpre[1]) + d(cpost[1], cpre[0])
        # 色対応 (小さい方) で同一人物の軸側が入れ替わったか
        swap_geo = np.nan
        if not any(np.isnan(spre + spost)):
            if d_cross < d_dir:  # post0 は pre1 と同一人物
                pairs = [(spre[1], spost[0]), (spre[0], spost[1])]
            else:
                pairs = [(spre[0], spost[0]), (spre[1], spost[1])]
            if all((a > 0) != (b > 0) for a, b in pairs if abs(a) > 20 and abs(b) > 20) and \
               any(abs(a) > 20 and abs(b) > 20 for a, b in pairs):
                swap_geo = 1.0
            elif any((a > 0) == (b > 0) for a, b in pairs if abs(a) > 20 and abs(b) > 20):
                swap_geo = 0.0
        return dict(sep=sep, d_dir=d_dir, d_cross=d_cross,
                    change_ratio=min(d_dir, d_cross) / max(sep, 1e-6),
                    swap_color=1.0 if d_cross < d_dir else 0.0, swap_geo=swap_geo)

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
    print(f"{'gs':>7} {'dur':>5} {'cntO':>4} {'sep':>5} {'dDir':>5} {'dCrs':>5} {'chgR':>5} {'swC':>3} {'swG':>3}  label")
    seen = []
    items = []
    for sp in quiet_spans(rallies):
        items.append((sp['start'], sp['end']))
    for i in range(len(rallies) - 1):
        items.append((rallies[i][1], rallies[i + 1][0]))
    for gs, ge in sorted(set(items)):
        if ge - gs < 6:
            continue
        f = feats(gs, ge)
        lab = label(gs, ge)
        if f is None:
            if lab:
                print(f"{gs:7.0f} {ge-gs:5.0f}  (色なし) {lab}")
            continue
        print(f"{gs:7.0f} {ge-gs:5.0f} {cnt_oracle(gs):4d} {f['sep']:5.0f} {f['d_dir']:5.0f} "
              f"{f['d_cross']:5.0f} {f['change_ratio']:5.2f} {f['swap_color']:3.0f} {f['swap_geo']:3.0f}  {lab}")
        seen.append(dict(gs=gs, ge=ge, dur=ge - gs, cnt_oracle=cnt_oracle(gs), **f, label=lab))
    clean = [{k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items()} for r in seen]
    (ROOT / f'runs/v10/{name}_colorfeats.json').write_text(json.dumps(clean, indent=1))
    print(f'saved runs/v10/{name}_colorfeats.json')

if __name__ == '__main__':
    analyze(sys.argv[1])

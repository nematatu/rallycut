#!/usr/bin/env python3
"""v10 探索 v2: コート軸をラリー中位置の PCA 第1主成分で自己較正し、
軸座標 s (ネット位置で 0, 標準偏差で正規化) で文脈特徴を計算する。
対象は (a) ラリー間ギャップ >=4s, (b) v9r 式の静穏スパン。
GT境界 / 既知の非境界と比較する分析専用。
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
    cx = tracks[:, :, 0].T; cy = tracks[:, :, 1].T; pres = tracks[:, :, 3].T > 0
    pos = np.stack([cx, cy], axis=-1)  # (T,2,2)

    rally_mask = np.zeros(len(times), bool)
    for a, b in rallies:
        rally_mask |= (times >= a) & (times <= b)
    # コート軸: ラリー中・present の全位置で PCA
    pts = pos[rally_mask][pres[rally_mask]]
    pts = pts[~np.isnan(pts).any(axis=1)]
    mu = pts.mean(axis=0)
    cov = np.cov((pts - mu).T)
    evals, evecs = np.linalg.eigh(cov)
    axis = evecs[:, -1]
    s_all = (pos - mu) @ axis  # (T,2)
    s_rally = s_all[rally_mask][pres[rally_mask]]
    s_net = otsu_threshold(s_rally[~np.isnan(s_rally)])
    s_sd = float(np.std(s_rally[~np.isnan(s_rally)]))
    s = (s_all - s_net) / s_sd  # 正規化軸座標: ネット=0
    print(f"=== {name}: rallies {len(rallies)}, axis={axis.round(2)}, s_net(raw)={s_net:.0f}, s_sd={s_sd:.0f}")

    def side_feats(mask):
        """mask フレーム群について: 両者present率, 対向率, 同側率, 各スロット s 中央値"""
        both = mask & pres[:, 0] & pres[:, 1]
        out = {}
        out['p_both'] = float(both.mean()) if mask.sum() else np.nan
        if both.sum() >= 3:
            sg0 = s[both, 0] > 0; sg1 = s[both, 1] > 0
            out['opp'] = float((sg0 != sg1).mean())
            out['same'] = float((sg0 == sg1).mean())
            out['mid_s'] = float(np.median((s[both, 0] + s[both, 1]) / 2))
        else:
            out['opp'] = out['same'] = out['mid_s'] = np.nan
        med = []
        for k in range(2):
            v = s[mask & pres[:, k], k]
            med.append(float(np.median(v)) if len(v) >= 3 else np.nan)
        out['med'] = med
        out['p_none'] = float((mask & ~pres[:, 0] & ~pres[:, 1]).mean()) if mask.sum() else np.nan
        out['p_one'] = float((mask & (pres[:, 0] ^ pres[:, 1])).mean()) if mask.sum() else np.nan
        return out

    def label(t0, t1):
        for b in bounds:
            if t0 - 30 <= b <= t1 + 5 or abs(t0 - b) <= 30:
                return f"GT{b}"
        for t, lab in KNOWN_NONBOUND.get(name, []):
            if t0 - 35 <= t <= t1 + 35:
                return lab
        if name in ZONE and ZONE[name][0] - 5 <= t0 <= ZONE[name][1]:
            return 'ZONE(継続プレー)'
        return ''

    def ctx(gs, ge):
        pre = side_feats((times >= gs - 30) & (times <= gs) & rally_mask)
        post = side_feats((times >= ge) & (times <= ge + 30) & rally_mask)
        dur = side_feats((times >= gs) & (times <= ge))
        swap = np.nan
        mp, mq = pre['med'], post['med']
        if not any(np.isnan(mp + mq)) and (mp[0] > 0) != (mp[1] > 0):
            swap = 1.0 if ((mq[0] > 0) != (mp[0] > 0) and (mq[1] > 0) != (mp[1] > 0)) else 0.0
        return pre, dur, post, swap

    print("--- 静穏スパン (v9r式) ---")
    spans = quiet_spans(rallies)
    hdr = (f"{'start':>7} {'dur':>5} {'cov':>4} {'cnt':>4} {'pNon':>5} {'pOne':>5} {'sameD':>5} "
           f"{'midS':>5} {'oppPre':>6} {'oppPst':>6} {'swap':>4}  label")
    print(hdr)
    span_rows = []
    last = float(times[0])
    for sp in spans:
        gs, ge = sp['start'], sp['end']
        cnt = sum(1 for r in rallies if last <= r[0] < gs)
        pre, durf, post, swap = ctx(gs, ge)
        cov = sp['rally_in'] / (ge - gs)
        lab = label(gs, ge)
        print(f"{gs:7.0f} {ge-gs:5.0f} {cov:4.2f} {cnt:4d} {durf['p_none']:5.2f} {durf['p_one']:5.2f} "
              f"{durf['same']:5.2f} {durf['mid_s']:5.2f} {pre['opp']:6.2f} {post['opp']:6.2f} {swap:4.0f}  {lab}")
        span_rows.append(dict(gs=gs, ge=ge, dur=ge - gs, cov=cov, cnt_from_start=
                              sum(1 for r in rallies if r[0] < gs),
                              p_none=durf['p_none'], p_one=durf['p_one'], same_dur=durf['same'],
                              mid_s=durf['mid_s'], opp_pre=pre['opp'], opp_post=post['opp'],
                              swap=swap, med_pre=pre['med'], med_post=post['med'], label=lab))
    print("--- ギャップ >=12s ---")
    print(hdr.replace('cov', '    ').replace('start', '   gs'))
    gap_rows = []
    for i in range(len(rallies) - 1):
        gs, ge = rallies[i][1], rallies[i + 1][0]
        if ge - gs < 12:
            continue
        pre, durf, post, swap = ctx(gs, ge)
        lab = label(gs, ge)
        print(f"{gs:7.0f} {ge-gs:5.0f}      {i+1:4d} {durf['p_none']:5.2f} {durf['p_one']:5.2f} "
              f"{durf['same']:5.2f} {durf['mid_s']:5.2f} {pre['opp']:6.2f} {post['opp']:6.2f} {swap:4.0f}  {lab}")
        gap_rows.append(dict(gs=gs, ge=ge, dur=ge - gs, cnt=i + 1,
                             p_none=durf['p_none'], p_one=durf['p_one'], same_dur=durf['same'],
                             mid_s=durf['mid_s'], opp_pre=pre['opp'], opp_post=post['opp'],
                             swap=swap, label=lab))
    clean = lambda rows: [{k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items()} for r in rows]
    (ROOT / f'runs/v10/{name}_spanfeats.json').write_text(json.dumps(clean(span_rows), indent=1))
    (ROOT / f'runs/v10/{name}_gapfeats.json').write_text(json.dumps(clean(gap_rows), indent=1))
    print(f'saved runs/v10/{name}_spanfeats.json / _gapfeats.json')

if __name__ == '__main__':
    (ROOT / 'runs/v10').mkdir(exist_ok=True)
    analyze(sys.argv[1])

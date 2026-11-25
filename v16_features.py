#!/usr/bin/env python3
"""v16 手順2 (改訂): 同一性 L1 (変種F) 上の候補生成 + 恒常トラック swap 測定。

候補生成の v12 からの再設計 (同一性 L1 の実測統計に基づく):
 - R (低活動領域): pred を「領域開始時刻」とする。v12 の「最後のラリー
   終了」は的中時も誤差 -28..-10 と系統的に早い (最終ラリー自体の検出
   漏れ/短縮のため)。領域開始は被覆率低下の時刻で GT により近い。
   region_len_max は LS_F 連動のまま係数を 3->6、clip(6*LS_F, 90, 180)
   とする。LS_F が下がった (hillerod 29->17.4) ことで 3 倍では本物の
   休憩領域 (len 91/94) が落ちたため。
 - S (長大セグメント遡行): v12 と同一。
 - Q (静穏スパン): 各ラリー終了から、次の実質ラリー (長さ >= 6s) が
   始まるまでのスパンを測り、>= 20s なら候補とする。休憩が動画末尾の
   空転と繋がって領域 pred がずれるケース (hillerod GT3862) を拾う。

swap 特徴 (v15 の恒常 idtracks を使用、全候補で測定可能):
 - gap_end は「次のラリー開始」ではなく「次の実質ラリー開始」とする
   (休憩帯内の偽ラリーを post アンカーに拾わないため)。
 - アンカー: 休憩前後の各3ラリーの開始 2.5s (サーブ体勢)。各恒常
   トラックの存在率 >= 0.35 のラリーで半面を投票。
 - swap_cluster: 前後とも active なトラックの半面変化率 (投票重み)。
 - swap_sig: 半面別外見シグネチャの割当コスト比較 (same vs crossed)。
 - turnover: 前後 active セットの存在重みの非重なり率。
 - absence: ギャップ内で選手トラック全不在の最長区間。

出力: runs/v16/<name>_cands.json + 測定表。
"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import pipeline_v9
pipeline_v9.CFG['gltc'] = dict(det='runs/v11/gltc_det_*.npz', min_h=25, y2_min=120,
                               y2_max=360, gt='gt/ground_truth_v11.json')
from pipeline_v9 import CFG
from pipeline_v10 import BASE, build_regions, walk_back
from v15_identity import hist_corr

OUT = ROOT / 'runs' / 'v16'
BASE16 = dict(BASE, min_len=15)
ANCHOR_WIN = 2.5
PRES_THR = 0.35
SUBST = 6.0           # 実質ラリーとみなす長さ (walk_seg と同一)
Q_MIN = 20.0          # Q 候補の最小スパン


def net_split(itimes, itracks, rallies):
    m = np.zeros(len(itimes), dtype=bool)
    for a, b in rallies:
        m |= (itimes >= a) & (itimes <= b)
    pres = itracks[:, :, 3] > 0
    cy = np.concatenate([itracks[k, m & pres[k], 1] for k in range(itracks.shape[0])])
    c = np.array([np.percentile(cy, 25), np.percentile(cy, 75)])
    for _ in range(50):
        lab = (np.abs(cy - c[0]) > np.abs(cy - c[1])).astype(int)
        nc = np.array([cy[lab == 0].mean() if (lab == 0).any() else c[0],
                       cy[lab == 1].mean() if (lab == 1).any() else c[1]])
        if np.allclose(nc, c):
            break
        c = nc
    return float((c[0] + c[1]) / 2)


def next_subst_start(rallies, pred, dur):
    """pred より後に始まる最初の実質ラリー (長さ >= SUBST) の開始時刻。"""
    for a, b in rallies:
        if a > pred + 1 and b - a >= SUBST:
            return float(a)
    return float(dur)


def quiet_span(rallies, i, dur):
    """rallies[i] 終了から次の実質ラリー開始までのスパン。"""
    return next_subst_start(rallies, rallies[i][1] - 1, dur) - rallies[i][1]


def anchor_state(itimes, itracks, rally_list, split):
    K = itracks.shape[0]
    votes = {k: [] for k in range(K)}
    for a, b in rally_list:
        m = (itimes >= a) & (itimes <= min(b, a + ANCHOR_WIN))
        if m.sum() < 2:
            continue
        for k in range(K):
            pres = itracks[k, m, 3] > 0
            if pres.mean() >= PRES_THR and pres.sum() >= 2:
                half = int(np.median(itracks[k, m, 1][pres]) > split)
                votes[k].append(half)
    return {k: (int(round(float(np.mean(v)))), len(v))
            for k, v in votes.items() if v}


def playing_swap(itimes, itracks, prev_r, next_r, split):
    """プレー集合ベースの swap: 各アンカーラリーの全長で存在率 >= 0.4 の
    トラックを「プレー中」とし、過半のアンカーでプレーしていたトラック
    集合について、開始 2.5s の半面が休憩前後で変わった割合を測る。
    対象コート外のトラック (観客・隣コート) はプレー集合に入らないため、
    anchor_state の投票希釈を受けない。"""
    def play_state(rally_list):
        K = itracks.shape[0]
        cnt = {k: 0 for k in range(K)}
        halves = {k: [] for k in range(K)}
        for a, b in rally_list:
            m = (itimes >= a) & (itimes <= b)
            if m.sum() < 3:
                continue
            for k in range(K):
                pres = itracks[k, m, 3] > 0
                if pres.mean() >= 0.4:
                    cnt[k] += 1
                    w = (itimes >= a) & (itimes <= min(b, a + ANCHOR_WIN))
                    pw = itracks[k, w, 3] > 0
                    if pw.sum() >= 2:
                        halves[k].append(int(np.median(itracks[k, w, 1][pw]) > split))
                    elif pres.sum() >= 2:
                        halves[k].append(int(np.median(itracks[k, m, 1][pres]) > split))
        need = max(1, len(rally_list) // 2 + (1 if len(rally_list) % 2 else 0))
        return {k: int(round(float(np.mean(halves[k]))))
                for k in range(K) if cnt[k] >= need and halves[k]}, cnt
    pre, _ = play_state(prev_r[-3:])
    post, _ = play_state(next_r[:3])
    matched = [k for k in pre if k in post]
    out = {'play_pre': {str(k): v for k, v in pre.items()},
           'play_post': {str(k): v for k, v in post.items()},
           'n_play_matched': len(matched)}
    if matched:
        out['swap_play'] = float(np.mean([pre[k] != post[k] for k in matched]))
    else:
        out['swap_play'] = None
    return out


def swap_features(itimes, itracks, cents_by_pos, rallies, pred, gap_end, split):
    prev_r = [r for r in rallies if r[1] <= pred + 2]
    next_r = [r for r in rallies if r[0] >= gap_end - 2]
    pre = anchor_state(itimes, itracks, prev_r[-3:], split)
    post = anchor_state(itimes, itracks, next_r[:3], split)
    out = {'pre': {str(k): v for k, v in pre.items()},
           'post': {str(k): v for k, v in post.items()}}
    matched = [k for k in pre if k in post]
    if matched:
        num = sum(min(pre[k][1], post[k][1]) * (pre[k][0] != post[k][0]) for k in matched)
        den = sum(min(pre[k][1], post[k][1]) for k in matched)
        out['swap_cluster'] = float(num / den) if den else None
    else:
        out['swap_cluster'] = None
    out['n_matched'] = len(matched)
    keys = set(pre) | set(post)
    if keys:
        inter = sum(min(pre.get(k, (0, 0))[1], post.get(k, (0, 0))[1]) for k in keys)
        union = sum(max(pre.get(k, (0, 0))[1], post.get(k, (0, 0))[1]) for k in keys)
        out['turnover'] = float(1.0 - inter / union) if union else None
    else:
        out['turnover'] = None

    def sig(state):
        s = {}
        for half in (0, 1):
            ks = [k for k, (h, v) in state.items() if h == half]
            if ks:
                w = np.array([state[k][1] for k in ks], dtype=float)
                C = np.stack([cents_by_pos[k] for k in ks])
                s[half] = (C * w[:, None]).sum(axis=0) / w.sum()
        return s
    sp, sq = sig(pre), sig(post)
    if len(sp) == 2 and len(sq) == 2:
        d = lambda a, b: 1.0 - hist_corr(a, b)
        cs = d(sp[0], sq[0]) + d(sp[1], sq[1])
        cw = d(sp[0], sq[1]) + d(sp[1], sq[0])
        out['swap_sig'] = 1.0 if cw < cs else 0.0
        out['sig_margin'] = float(abs(cs - cw))
        out['sig_costs'] = [float(cs), float(cw)]
    else:
        out['swap_sig'] = None
        out['sig_margin'] = 0.0
    out.update(playing_swap(itimes, itracks, prev_r, next_r, split))
    gm = (itimes >= pred) & (itimes <= gap_end)
    if gm.sum() >= 3:
        any_pres = (itracks[:, gm, 3] > 0).any(axis=0)
        out['player_pres_frac'] = float(any_pres.mean())
        dtg = float(np.median(np.diff(itimes)))
        run = mx = 0
        for v in ~any_pres:
            run = run + 1 if v else 0
            mx = max(mx, run)
        out['longest_absent'] = float(mx * dtg)
    return out


def gen_candidates(rallies, dur, LS):
    region_len_max = float(np.clip(6.0 * LS, 90, 180))
    act = np.zeros(int(dur) + 1)
    for a, b in rallies:
        act[int(a):int(b) + 1] = 1
    sm = np.convolve(act, np.ones(BASE16['win']) / BASE16['win'], mode='same')
    cands = []
    for a, b in build_regions(rallies, dur, BASE16):
        if b - a > region_len_max:
            continue
        idx = [i for i, r in enumerate(rallies) if r[1] <= a + 2]
        prev3 = max((rallies[j][1] - rallies[j][0] for j in idx[-3:]), default=0.0)
        cands.append(dict(kind='R', key=float(a), pred=float(a),
                          region=[int(a), int(b)], region_len=int(b - a),
                          minCov=float(sm[a:b].min()), prev3=float(prev3)))
    for i, (a, b) in enumerate(rallies):
        if b - a >= LS:
            pred = walk_back(rallies, i, BASE16)
            land = [r for r in rallies if abs(r[1] - pred) < 0.01]
            land_dur = (land[0][1] - land[0][0]) if land else 0.0
            cands.append(dict(kind='S', key=float(a), pred=float(pred),
                              walk=float(a - pred), land_dur=float(land_dur),
                              seg=[float(a), float(b)], seg_len=float(b - a)))
    for i, (a, b) in enumerate(rallies):
        span = quiet_span(rallies, i, dur)
        if span >= Q_MIN:
            cands.append(dict(kind='Q', key=float(b), pred=float(b), span=float(span)))
    cands.sort(key=lambda c: c['pred'])
    return cands, region_len_max


def main():
    for name in ('pool2', 'hillerod', 'gltc'):
        l1 = np.load(ROOT / f'runs/v16/{name}_l1.npz')
        times, rallies = l1['times'], [tuple(map(float, r)) for r in l1['rallies_f']]
        dur = float(times[-1])
        durs = np.array([b - a for a, b in rallies])
        LS = max(BASE16['ls_min'], float(np.percentile(durs, BASE16['ls_pct'])))
        idz = np.load(ROOT / f'runs/v15/{name}_idtracks.npz')
        itimes, itracks, sel_ids = idz['times'], idz['tracks'], [int(x) for x in idz['sel_ids']]
        cj = json.loads((ROOT / f'runs/v15/{name}_clusters.json').read_text())
        cents_all = {int(k): np.array(v, np.float32) for k, v in cj['cents'].items()}
        cents_by_pos = [cents_all[i] for i in sel_ids]
        cands, rlm = gen_candidates(rallies, dur, LS)
        split = net_split(itimes, itracks, rallies)
        starts = np.array([r[0] for r in rallies])
        gt = json.loads((ROOT / CFG[name]['gt']).read_text())
        bounds = list(gt['boundaries_game_end'])
        for c in cands:
            pred = c['pred']
            gap_end = next_subst_start(rallies, pred, dur)
            c['gap'] = [pred, gap_end]
            c['gap_len'] = gap_end - pred
            inside = [(a, b) for a, b in rallies if a >= pred - 0.5 and b <= gap_end + 0.5]
            c['n_inside'] = len(inside)
            c['cnt_from_start'] = int((starts < pred).sum())
            prev_b = max([0.0] + [float(b) for b in bounds if b < pred - 30])
            c['cnt_since_gt'] = int(((starts >= prev_b) & (starts < pred)).sum())
            c.update(swap_features(itimes, itracks, cents_by_pos, rallies, pred, gap_end, split))
            hit = [g for g in bounds if abs(pred - g) <= 30]
            c['label'] = f'GT{hit[0]}' if hit else ''
        out = dict(video=name, LS=float(LS), region_len_max=rlm, dur=dur,
                   net_split=float(split), sel_ids=sel_ids, gt=bounds, candidates=cands)
        (OUT / f'{name}_cands.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
        cov = {g: any(abs(c['pred'] - g) <= 30 for c in cands) for g in bounds}
        print(f"== {name}: LS_F {LS:.1f} rlm {rlm:.0f} split {split:.0f} "
              f"cands {len(cands)} (R {sum(1 for c in cands if c['kind']=='R')} "
              f"S {sum(1 for c in cands if c['kind']=='S')} Q {sum(1 for c in cands if c['kind']=='Q')}) "
              f"GT候補カバー {cov}")
        for c in cands:
            if c['label'] or c['kind'] != 'Q':
                print(f"   {c['kind']} pred {c['pred']:7.1f} {c['label']:>7} "
                      f"cntGT {c['cnt_since_gt']:3d} gap {c['gap_len']:5.0f} "
                      f"swapC {None if c['swap_cluster'] is None else round(c['swap_cluster'], 2)} (n{c['n_matched']}) "
                      f"swapSig {c['swap_sig']} m{c['sig_margin']:.2f} "
                      f"turn {None if c['turnover'] is None else round(c['turnover'], 2)} "
                      f"abs {c.get('longest_absent', 0):.0f} "
                      + (f"minCov {c['minCov']:.2f} prev3 {c['prev3']:.0f} len {c['region_len']}"
                         if c['kind'] == 'R' else
                         f"walk {c['walk']:.0f} land {c['land_dur']:.0f} seg {c['seg_len']:.0f}"
                         if c['kind'] == 'S' else f"span {c['span']:.0f}"))


if __name__ == '__main__':
    main()

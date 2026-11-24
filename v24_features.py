#!/usr/bin/env python3
"""v24 特徴生成: 区間ローカル同一性 (li_*) を候補に追加する。

v23 の held-out (court2sf) 敗因は同一性割当そのものの崩壊だった:
全編一括クラスタリング (v15) が種目をまたいで選手を同一クラスタに
混ぜ、完全な顔ぶれ交代でも swapC=0.0 を返した。v24 では同一性を
「全編一括」から「区間ローカル」に作り替える:

 1. union ラリー (v16 F + v18 F) の列を、ラリー間ギャップ >= SEG_GAP
    の点で区間に切る。
 2. 各区間の中だけでトラックレットを凝集クラスタリングする
    (v15_cluster.agglomerative を再利用。区間内の出場者は最大
    4-6 人なので割当が潰れにくい)。入力は区間のラリー内サンプル
    のみに絞る。
 3. 選手クラスタの選出は区間ローカル統計 (滞在時間・位置の広がり・
    移動速度) で行う。静止クラスタ (着席審判等) は spread / speed
    で落とす。
 4. 候補ごとに、前後アンカー (頑健 gap 基準・前後各3ラリー) の
    区間クラスタ状態 (半面投票) を作り、同一区間内ならクラスタ
    同士を直接、別区間なら重心ヒストグラムの貪欲マッチングで
    対応付けて、swap_features と同じ定義の li_* を出す:
    li_swap_cluster / li_n_matched / li_turnover / li_swap_sig /
    li_sig_margin / li_swap_play / li_n_play_matched /
    li_n_pre / li_n_post / li_pre / li_post。
    全編共通のクラスタ ID は一切使わない。

入力は runs/v23/<name>_cands.json (fb_* 等を含む)、出力は
<outdir>/<name>_cands.json と <outdir>/<name>_segments.json。
"""
import sys, json, pickle
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import v16_features as F
from v15_identity import hist_corr
from v15_cluster import agglomerative
from v23_features import union_rallies

VIDEOS = ('pool2', 'hillerod', 'gltc', 'irish', 'court1', 'court3',
          'court2sf')
ANCHOR_WIN = 2.5
PRES_THR = 0.35          # anchor_state と同じ
PLAY_PRES = 0.4          # playing_swap と同じ
MATCH_CORR = 0.5         # 区間間マッチングの相関下限 (fb と同じ)
MERGE_THR = 0.30         # v15_cluster と同じ
FRAG_THR = 0.55
KMAX = 6                 # 区間内の選手クラスタ上限
MIN_DUR = 12.0           # 選出する最小滞在 (秒)
REL_DUR = 0.10           # 区間内最大滞在に対する相対下限
STATIC_SPREAD = 70.0     # 広がりがこれ未満で
STATIC_SPEED = 0.12      # 速度もこれ未満 (h/秒) なら静止物とみなす
                         # (実測: 着席審判は speed 0.02-0.09 / spread
                         # 37-64、選手は speed >= 0.2 か spread >= 77)
POS_STD_MIN = 5.0        # アンカー窓位置のラリー間ばらつきの下限 (px)
                         # 固定誤検出・着席審判は ~0-3、選手は >= 10
PATHO_GAP = 300.0        # 元 gap_len がこれ以上なら病理的欠落とみなす
                         # (v23 の patho_thr と同じ)
POST_DELAY = 45.0        # post アンカーは pred から最低この秒数先
                         # (実測の最短 game 間休憩は 76 秒)


def build_segments(union, seg_gap):
    segs = []
    cur = [union[0]]
    for r in union[1:]:
        if r[0] - cur[-1][1] >= seg_gap:
            segs.append(cur)
            cur = [r]
        else:
            cur.append(r)
    segs.append(cur)
    return [(float(s[0][0]), float(s[-1][1]), s) for s in segs]


def in_rallies_mask(tt, starts, ends, pad=0.0):
    """時刻配列 tt がソート済みラリー区間のいずれかに入るかのマスク。"""
    pos = np.searchsorted(starts, tt, side='right') - 1
    ok = pos >= 0
    m = np.zeros(len(tt), bool)
    if ok.any():
        m[ok] = tt[ok] <= ends[pos[ok]] + pad
    return m


def net_split_local(tracklets, times, union):
    """union ラリー中のトラックレットサンプル cy で 2-means 分割。"""
    cys = []
    starts = np.array([a for a, b in union])
    ends = np.array([b for a, b in union])
    for tr in tracklets:
        tt = times[tr['frames']]
        m = in_rallies_mask(tt, starts, ends)
        if m.any():
            cys.extend(float(x) for x in tr['cy'][m])
    cy = np.array(cys)
    c = np.array([np.percentile(cy, 25), np.percentile(cy, 75)])
    for _ in range(50):
        lab = (np.abs(cy - c[0]) > np.abs(cy - c[1])).astype(int)
        nc = np.array([cy[lab == 0].mean() if (lab == 0).any() else c[0],
                       cy[lab == 1].mean() if (lab == 1).any() else c[1]])
        if np.allclose(nc, c):
            break
        c = nc
    return float((c[0] + c[1]) / 2)


def seg_tracklets(tracklets, times, seg_rallies):
    """区間のラリー内サンプルだけに絞ったトラックレットビュー。"""
    starts = np.array([a for a, b in seg_rallies])
    ends = np.array([b for a, b in seg_rallies])
    out = []
    for tr in tracklets:
        tt = times[tr['frames']]
        m = in_rallies_mask(tt, starts, ends, pad=0.1)
        if m.sum() < 5:
            continue
        F_ = tr['feat'][m]
        med = np.median(F_, axis=0)
        if med.sum() > 0:
            med = med / med.sum()
        out.append(dict(frames=tr['frames'][m], cx=tr['cx'][m],
                        cy=tr['cy'][m], h=tr['h'][m], feat=F_,
                        hist=med.astype(np.float32),
                        t0=float(tt[m][0]), t1=float(tt[m][-1]),
                        n=int(m.sum())))
    return out


def cluster_segment(strk, times, dt, seg_rallies):
    """区間内クラスタリング + 選手クラスタ選出。
    戻り値: (選出クラスタのリスト, 全クラスタ統計)。
    各クラスタ: hist (重心), frames (np.array), cy_by_frame (dict),
    dur_sec, spread, mean_speed, anchor_pos_std。
    静止物の除去は anchor_pos_std で行う: 区間内ラリーの開始 2.5s
    窓におけるクラスタ位置 (中央値) のラリー間ばらつき。着席審判や
    固定誤検出 (cy が完全不動の検出) は位置がラリー間でほぼ変わら
    ないが、選手はサーブ/レシーブ位置がラリーごとに変わる。"""
    if len(strk) < 4:
        return [], []
    clus = agglomerative(strk, MERGE_THR, FRAG_THR)
    stats = []
    for c in clus:
        frames = {}
        steps, allx, ally = [], [], []
        for mi in c.members:
            tr = strk[mi]
            for q in range(len(tr['frames'])):
                f = int(tr['frames'][q])
                frames.setdefault(f, []).append(
                    (float(tr['cx'][q]), float(tr['cy'][q])))
            if len(tr['frames']) > 1:
                dsp = np.hypot(np.diff(tr['cx']), np.diff(tr['cy'])) / \
                    ((tr['h'][:-1] + tr['h'][1:]) / 2) / dt
                steps.extend(float(x) for x in dsp)
            allx.extend(float(x) for x in tr['cx'])
            ally.extend(float(x) for x in tr['cy'])
        cyf = {f: float(np.median([v[1] for v in vs]))
               for f, vs in frames.items()}
        cxf = {f: float(np.median([v[0] for v in vs]))
               for f, vs in frames.items()}
        fr_arr = np.array(sorted(cyf.keys()), dtype=np.int64)
        # アンカー窓位置のラリー間ばらつき (静止判定)
        meds_x, meds_y = [], []
        for a, b in seg_rallies:
            lo = int(np.searchsorted(times, a))
            hi = int(np.searchsorted(times, min(b, a + ANCHOR_WIN),
                                     side='right'))
            if hi - lo < 2:
                continue
            j0 = int(np.searchsorted(fr_arr, lo))
            j1 = int(np.searchsorted(fr_arr, hi))
            pres = fr_arr[j0:j1]
            if len(pres) >= 2 and len(pres) / max(hi - lo, 1) >= PRES_THR:
                meds_x.append(float(np.median([cxf[int(f)] for f in pres])))
                meds_y.append(float(np.median([cyf[int(f)] for f in pres])))
        pos_std = float(np.std(meds_x) + np.std(meds_y)) \
            if len(meds_x) >= 3 else None
        stats.append(dict(
            hist=np.asarray(c.hist, np.float64),
            frames=fr_arr,
            cy_by_frame=cyf,
            dur_sec=len(cyf) * dt,
            n_det=int(c.n),
            spread=float(np.std(allx) + np.std(ally)) if allx else 0.0,
            mean_speed=float(np.mean(steps)) if steps else 0.0,
            anchor_pos_std=pos_std,
            n_anchor_rallies=len(meds_x)))
    stats.sort(key=lambda s: -s['dur_sec'])
    top = stats[0]['dur_sec'] if stats else 0.0
    sel = []
    for s in stats:
        if len(sel) >= KMAX:
            break
        if s['dur_sec'] < max(MIN_DUR, REL_DUR * top):
            continue
        if s['anchor_pos_std'] is not None \
                and s['anchor_pos_std'] < POS_STD_MIN:
            continue
        if s['spread'] < STATIC_SPREAD and s['mean_speed'] < STATIC_SPEED:
            continue
        sel.append(s)
    return sel, stats


def anchor_state_local(clusters, rally_list, times, split):
    """anchor_state の区間ローカル版: クラスタ -> (半面, 投票数)。"""
    votes = {k: [] for k in range(len(clusters))}
    for a, b in rally_list:
        lo = int(np.searchsorted(times, a))
        hi = int(np.searchsorted(times, min(b, a + ANCHOR_WIN),
                                 side='right'))
        if hi - lo < 2:
            continue
        win = set(range(lo, hi))
        for k, cl in enumerate(clusters):
            fr = cl['frames']
            j0 = int(np.searchsorted(fr, lo))
            j1 = int(np.searchsorted(fr, hi))
            pres = fr[j0:j1]
            if len(pres) >= 2 and len(pres) / max(hi - lo, 1) >= PRES_THR:
                half = int(np.median([cl['cy_by_frame'][int(f)]
                                      for f in pres]) > split)
                votes[k].append(half)
    return {k: (int(round(float(np.mean(v)))), len(v))
            for k, v in votes.items() if v}


def play_state_local(clusters, rally_list, times, split):
    """playing_swap の区間ローカル版。"""
    cnt = {k: 0 for k in range(len(clusters))}
    halves = {k: [] for k in range(len(clusters))}
    for a, b in rally_list:
        lo = int(np.searchsorted(times, a))
        hi = int(np.searchsorted(times, b, side='right'))
        if hi - lo < 3:
            continue
        wlo, whi = lo, int(np.searchsorted(
            times, min(b, a + ANCHOR_WIN), side='right'))
        for k, cl in enumerate(clusters):
            fr = cl['frames']
            j0 = int(np.searchsorted(fr, lo))
            j1 = int(np.searchsorted(fr, hi))
            pres = fr[j0:j1]
            if len(pres) / max(hi - lo, 1) >= PLAY_PRES:
                cnt[k] += 1
                pw = [f for f in pres if wlo <= f < whi]
                use = pw if len(pw) >= 2 else pres
                halves[k].append(int(np.median(
                    [cl['cy_by_frame'][int(f)] for f in use]) > split))
    need = max(1, len(rally_list) // 2 + (1 if len(rally_list) % 2 else 0))
    return {k: int(round(float(np.mean(halves[k]))))
            for k in range(len(clusters))
            if cnt[k] >= need and halves[k]}, cnt


def seg_index_of(t, seg_spans, seg_clusters):
    """時刻 t (ラリー中点) を含む区間の番号。選出クラスタが空の
    区間は飛ばし、無ければ最も近い (クラスタのある) 区間。"""
    nonempty = [si for si in range(len(seg_spans)) if seg_clusters[si]]
    if not nonempty:
        return -1
    for si in nonempty:
        a, b = seg_spans[si]
        if a - 1 <= t <= b + 1:
            return si
    return min(nonempty,
               key=lambda si: min(abs(t - seg_spans[si][0]),
                                  abs(t - seg_spans[si][1])))


def li_features(cand, union, seg_spans, seg_clusters, times, split):
    """アンカーは union ラリー。gap_end は v23 の patho 規則:
    元の gap_len が病的に長い (>= PATHO_GAP、v16 F の実質ラリー
    欠落で飛んだ場合) 場合だけ頑健 gap_end を使い、それ以外は
    元の gap_end (較正済み) を使う。同一性だけを区間ローカルに
    差し替えるのが目的で、アンカー定義の変更は最小限にする。"""
    pred = float(cand['pred'])
    orig = cand.get('orig') or {}
    if float(orig.get('gap_len', 0.0)) >= PATHO_GAP:
        gap_end = float(cand['gap'][1])
    else:
        gap_end = float(orig.get('gap', cand['gap'])[1])
    pre_r = [r for r in union if r[1] <= pred + 2][-3:]
    # post アンカーは gap_end 以降かつ pred から POST_DELAY 秒以上先。
    # 休憩序盤の練習打撃 (game 終了直後の 10-60 秒に v18 が拾う
    # ラリー) をアンカーに混ぜないため。
    post_from = max(gap_end - 2, pred + POST_DELAY)
    post_r = [r for r in union if r[0] >= post_from][:3]
    out = {'li_swap_cluster': None, 'li_n_matched': 0,
           'li_turnover': None, 'li_swap_sig': None,
           'li_sig_margin': 0.0, 'li_swap_play': None,
           'li_n_play_matched': 0, 'li_n_pre': 0, 'li_n_post': 0,
           'li_pre': {}, 'li_post': {}, 'li_seg_pre': -1,
           'li_seg_post': -1}
    if not pre_r or not post_r:
        return out
    si_pre = seg_index_of((pre_r[-1][0] + pre_r[-1][1]) / 2,
                          seg_spans, seg_clusters)
    si_post = seg_index_of((post_r[0][0] + post_r[0][1]) / 2,
                           seg_spans, seg_clusters)
    if si_pre < 0 or si_post < 0:
        return out
    out['li_seg_pre'], out['li_seg_post'] = si_pre, si_post
    cl_pre = seg_clusters[si_pre]
    cl_post = seg_clusters[si_post]
    if not cl_pre or not cl_post:
        return out
    spre = anchor_state_local(cl_pre, pre_r, times, split)
    spost = anchor_state_local(cl_post, post_r, times, split)
    out['li_n_pre'], out['li_n_post'] = len(spre), len(spost)
    out['li_pre'] = {str(k): list(v) for k, v in spre.items()}
    out['li_post'] = {str(k): list(v) for k, v in spost.items()}
    # 対応付け: 同一区間・別区間を問わず重心相関の貪欲マッチ。
    # 同一区間では同一クラスタ同士が corr=1.0 で最初にマッチする
    # (恒等対応付けと等価) が、区間内で断片化した同一人物の別
    # クラスタも corr >= MATCH_CORR なら対応付けられ、見かけの
    # turnover (断片の入れ替わり) を防げる。
    pairs = []  # (pre_idx, post_idx)
    cand_pairs = []
    for i in spre:
        for j in spost:
            c = hist_corr(cl_pre[i]['hist'], cl_post[j]['hist'])
            if c >= MATCH_CORR:
                cand_pairs.append((c, i, j))
    cand_pairs.sort(reverse=True)
    used_i, used_j = set(), set()
    for c, i, j in cand_pairs:
        if i in used_i or j in used_j:
            continue
        used_i.add(i); used_j.add(j)
        pairs.append((i, j))
    out['li_n_matched'] = len(pairs)
    if pairs:
        num = sum(min(spre[i][1], spost[j][1]) * (spre[i][0] != spost[j][0])
                  for i, j in pairs)
        den = sum(min(spre[i][1], spost[j][1]) for i, j in pairs)
        out['li_swap_cluster'] = float(num / den) if den else None
    pmap = dict(pairs)
    ents = []
    for i, (h, v) in spre.items():
        if i in pmap:
            j = pmap[i]
            ents.append((min(v, spost[j][1]), max(v, spost[j][1])))
        else:
            ents.append((0, v))
    matched_j = {j for _, j in pairs}
    for j, (h, v) in spost.items():
        if j not in matched_j:
            ents.append((0, v))
    if ents:
        inter = sum(e[0] for e in ents)
        unio = sum(e[1] for e in ents)
        out['li_turnover'] = float(1.0 - inter / unio) if unio else None

    def sig(state, clusters):
        s = {}
        for half in (0, 1):
            ks = [k for k, (h, v) in state.items() if h == half]
            if ks:
                w = np.array([state[k][1] for k in ks], dtype=float)
                C = np.stack([clusters[k]['hist'] for k in ks])
                s[half] = (C * w[:, None]).sum(axis=0) / w.sum()
        return s
    sp, sq = sig(spre, cl_pre), sig(spost, cl_post)
    if len(sp) == 2 and len(sq) == 2:
        d = lambda a, b: 1.0 - hist_corr(a, b)
        cs = d(sp[0], sq[0]) + d(sp[1], sq[1])
        cw = d(sp[0], sq[1]) + d(sp[1], sq[0])
        out['li_swap_sig'] = 1.0 if cw < cs else 0.0
        out['li_sig_margin'] = float(abs(cs - cw))
    ppre, _ = play_state_local(cl_pre, pre_r, times, split)
    ppost, _ = play_state_local(cl_post, post_r, times, split)
    mp = [(i, j) for i, j in pairs if i in ppre and j in ppost]
    out['li_n_play_matched'] = len(mp)
    if mp:
        out['li_swap_play'] = float(
            np.mean([ppre[i] != ppost[j] for i, j in mp]))
    return out


def process(name, seg_gap, outdir, verbose=True):
    cj = json.loads((ROOT / 'runs/v23' / f'{name}_cands.json').read_text())
    l16 = np.load(ROOT / f'runs/v16/{name}_l1.npz')
    rallies16 = [tuple(map(float, r)) for r in l16['rallies_f']]
    l18 = np.load(ROOT / f'runs/v18/{name}_l1.npz')
    rallies18 = [tuple(map(float, r)) for r in l18['rallies_f']]
    union = union_rallies(rallies16, rallies18)
    with open(ROOT / 'runs/v15' / f'{name}_tracklets.pkl', 'rb') as f:
        data = pickle.load(f)
    times, tracklets = data['times'], data['tracklets']
    dt = float(np.median(np.diff(times)))
    split = net_split_local(tracklets, times, union)
    segs = build_segments(union, seg_gap)
    seg_spans = [(a, b) for a, b, rs in segs]
    seg_clusters = []
    seg_info = []
    for si, (a, b, rs) in enumerate(segs):
        strk = seg_tracklets(tracklets, times, rs)
        sel, allstats = cluster_segment(strk, times, dt, rs)
        seg_clusters.append(sel)
        seg_info.append(dict(seg=si, start=a, end=b, n_rallies=len(rs),
                             n_tracklets=len(strk),
                             n_clusters=len(allstats),
                             selected=[dict(dur_sec=round(s['dur_sec'], 1),
                                            spread=round(s['spread'], 1),
                                            mean_speed=round(
                                                s['mean_speed'], 3),
                                            anchor_pos_std=(
                                                None if s['anchor_pos_std']
                                                is None else round(
                                                    s['anchor_pos_std'], 1)),
                                            n_det=s['n_det'])
                                       for s in sel]))
    for c in cj['candidates']:
        c.update(li_features(c, union, seg_spans, seg_clusters,
                             times, split))
    out = dict(cj)
    out['v24_note'] = f'segment-local identity (seg_gap={seg_gap})'
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / f'{name}_cands.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=1))
    (outdir / f'{name}_segments.json').write_text(json.dumps(
        dict(video=name, seg_gap=seg_gap, net_split=split,
             segments=seg_info), ensure_ascii=False, indent=1))
    if verbose:
        bounds = cj['gt']
        print(f"== {name}: segs {len(segs)} split {split:.0f} "
              f"sel/seg {[len(s) for s in seg_clusters]}")
        for g in bounds:
            near = [c for c in cj['candidates'] if abs(c['pred'] - g) <= 35]
            for c in near:
                print(f"   GT{g} {c['kind']}@{c['pred']:.0f} "
                      f"seg {c['li_seg_pre']}->{c['li_seg_post']} "
                      f"li_swapC {None if c['li_swap_cluster'] is None else round(c['li_swap_cluster'], 2)} "
                      f"(n{c['li_n_matched']}) sig {c['li_swap_sig']} "
                      f"turn {None if c['li_turnover'] is None else round(c['li_turnover'], 2)} "
                      f"play {None if c['li_swap_play'] is None else round(c['li_swap_play'], 2)} "
                      f"| global swapC {c['swap_cluster']} nm {c['n_matched']} "
                      f"sig {c['swap_sig']} turn {c['turnover']}")
    return seg_info


def main():
    seg_gap = float(sys.argv[1]) if len(sys.argv) > 1 else 120.0
    outdir = ROOT / 'runs' / (sys.argv[2] if len(sys.argv) > 2
                             else 'v24')
    for name in VIDEOS:
        process(name, seg_gap, outdir)
    print(f'saved {outdir}/*_cands.json (seg_gap={seg_gap})')


if __name__ == '__main__':
    main()

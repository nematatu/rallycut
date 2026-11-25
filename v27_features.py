#!/usr/bin/env python3
"""v27 特徴生成: v24 の区間ローカル同一性 (li_*) に割当の頑健化を加える。

v26 held-out (court3d2) の診断 (diag_v27.py) で特定した li 崩壊の
内訳と原因:
 - 候補の 22% が「post 側の状態が空 (li_n_post=0)」で li_swap が
   立たない。GT3715 近傍は 22候補すべてがこの型だった。
 - 原因1 (区間割当): アンカーのラリーを含む区間自体に選択クラスタ
   が 0 個のことがあり (court3d2 は 15区間中6区間が空)、v24 の
   seg_index_of は「最も近い空でない区間」に読み替えるため、その
   区間のクラスタはアンカー窓に存在せず状態が空になる。
 - 原因2 (アンカー自体): GT3715 の post アンカー (頑健 gap_end の
   直後の3ラリー, 3821-3961) は休憩序盤の断片で、検出・トラック
   レットがほぼ存在しない (検出 71+49 件 / トラックレットサンプル
   79 件)。実質的な次試合の活動は 4142 以降にあり、アンカーが
   「人のいないラリー」に固定されると同一性は原理的に測れない。

v27 の対策 (li_features27):
 1. アンカーの区間は「そのラリーを含む区間」を常に使う
    (最近傍への読み替えをしない)。
 2. 状態解決は片側ごとに段階的に行う:
    a. seg: 自区間の選択クラスタ (v24 と同一計算)。
    b. segx: 自区間の緩和選出クラスタ (滞在下限 4s・相対下限なし・
       pos_std / 静止フィルタなし、上位 KMAX)。
    c. loc: アンカーのラリーだけに絞ったトラックレットの局所
       クラスタリング (区間割当を経由しない)。
    d. アンカーシフト: a-c で状態が立たなければ、アンカー窓を
       次の3ラリーへずらして a-c を再試行 (post は前方、pre は
       後方へ最大2回)。人がいるラリーまでアンカーを進める。
 3. 両側の状態が立っても対応付け (corr>=0.5) が 0 件なら、直接
    証拠 (li_src='raw') に落とす: アンカー窓内のトラックレット
    ユニット同士を直接比較し、半面平均の sig と貪欲マッチングで
    swap / turnover を測る (定義はクラスタ版に揃える)。
 4. 片側だけ解決した場合は v24 と同じ部分記録 (解決側の n と
    turnover=1.0) を残す。一次経路 (seg・シフト0) で完結する候補
    の値は v24 と完全に同じになる。

入力は runs/v23/<name>_cands.json、出力は runs/v27/<name>_cands.json
と <name>_segments.json (v24 形式 + n_relaxed / li_src 統計)。
"""
import sys, json, pickle
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import v24_features as V24
from v15_identity import hist_corr
from v15_cluster import agglomerative
from v23_features import union_rallies

VIDEOS = ('pool2', 'hillerod', 'gltc', 'irish', 'court1', 'court3',
          'court2sf', 'court4', 'court4d2', 'court3d2')
ANCHOR_WIN = V24.ANCHOR_WIN
PRES_THR = V24.PRES_THR
MATCH_CORR = V24.MATCH_CORR
MERGE_THR = V24.MERGE_THR
FRAG_THR = V24.FRAG_THR
KMAX = V24.KMAX
PATHO_GAP = V24.PATHO_GAP
POST_DELAY = V24.POST_DELAY
# 緩和選出のパラメータ
RELAX_MIN_DUR = 4.0
LOCAL_MIN_DUR = 2.0
RAW_MIN_SAMPLES = 3      # 直接証拠のユニットに必要な最小サンプル数
RAW_MIN_UNITS = 2        # 直接証拠が立つための pre/post 各最小ユニット数
MAX_SHIFT = 2            # アンカーシフトの最大回数 (窓は3ラリー単位)


def cluster_segment_relaxed(strk, times, dt, seg_rallies,
                            min_dur=RELAX_MIN_DUR):
    """v24 cluster_segment の緩和選出版: 統計計算は同一、選出は
    滞在 >= min_dur のみで上位 KMAX (pos_std / 静止フィルタなし)。"""
    if len(strk) < 2:
        return []
    clus = agglomerative(strk, MERGE_THR, FRAG_THR)
    stats = []
    for c in clus:
        frames = {}
        for mi in c.members:
            tr = strk[mi]
            for q in range(len(tr['frames'])):
                f = int(tr['frames'][q])
                frames.setdefault(f, []).append(
                    (float(tr['cx'][q]), float(tr['cy'][q])))
        cyf = {f: float(np.median([v[1] for v in vs]))
               for f, vs in frames.items()}
        stats.append(dict(hist=np.asarray(c.hist, np.float64),
                          frames=np.array(sorted(cyf.keys()),
                                          dtype=np.int64),
                          cy_by_frame=cyf,
                          dur_sec=len(cyf) * dt,
                          n_det=int(c.n)))
    stats.sort(key=lambda s: -s['dur_sec'])
    return [s for s in stats if s['dur_sec'] >= min_dur][:KMAX]


def _match_states(cl_pre, spre, cl_post, spost):
    """v24 li_features の対応付け部分をそのまま切り出したもの。
    戻り値: (pairs, swap_cluster, turnover, swap_sig, sig_margin)。"""
    out = dict(pairs=[], swap=None, turnover=None, sig=None, margin=0.0)
    cand_pairs = []
    for i in spre:
        for j in spost:
            c = hist_corr(cl_pre[i]['hist'], cl_post[j]['hist'])
            if c >= MATCH_CORR:
                cand_pairs.append((c, i, j))
    cand_pairs.sort(reverse=True)
    used_i, used_j = set(), set()
    pairs = []
    for c, i, j in cand_pairs:
        if i in used_i or j in used_j:
            continue
        used_i.add(i); used_j.add(j)
        pairs.append((i, j))
    out['pairs'] = pairs
    if pairs:
        num = sum(min(spre[i][1], spost[j][1])
                  * (spre[i][0] != spost[j][0]) for i, j in pairs)
        den = sum(min(spre[i][1], spost[j][1]) for i, j in pairs)
        out['swap'] = float(num / den) if den else None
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
        out['turnover'] = float(1.0 - inter / unio) if unio else None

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
        out['sig'] = 1.0 if cw < cs else 0.0
        out['margin'] = float(abs(cs - cw))
    return out


def _units_from_windows(tracklets, times, windows, split):
    """アンカー窓内のトラックレットサンプルをユニット化する。
    ユニット = (中央値ヒストグラム, 多数半面, サンプル数)。"""
    units = []
    for tr in tracklets:
        tt = times[tr['frames']]
        m = np.zeros(len(tt), bool)
        for a, b in windows:
            m |= (tt >= a) & (tt <= b)
        if m.sum() < RAW_MIN_SAMPLES:
            continue
        F_ = tr['feat'][m]
        med = np.median(F_, axis=0)
        if med.sum() > 0:
            med = med / med.sum()
        halves = (tr['cy'][m] > split).astype(int)
        units.append((med.astype(np.float64),
                      int(round(float(halves.mean()))),
                      int(m.sum())))
    return units


def _raw_fallback(tracklets, times, pre_r, post_r, split):
    """区間割当を経由しない直接証拠。pre/post のアンカー窓の
    トラックレットユニット同士を直接比較する。
    戻り値: li 値の dict (発火しなければ None)。"""
    win = lambda rs: [(a, min(b, a + ANCHOR_WIN)) for a, b in rs]
    U0 = _units_from_windows(tracklets, times, win(pre_r), split)
    U1 = _units_from_windows(tracklets, times, win(post_r), split)
    if len(U0) < RAW_MIN_UNITS or len(U1) < RAW_MIN_UNITS:
        return None
    out = {'li_n_pre': len(U0), 'li_n_post': len(U1),
           'li_pre': {str(k): [h, n] for k, (_, h, n) in enumerate(U0)},
           'li_post': {str(k): [h, n] for k, (_, h, n) in enumerate(U1)}}
    def half_mean(U, half):
        sel = [(med, n) for med, h, n in U if h == half]
        if not sel:
            return None
        w = np.array([n for _, n in sel], dtype=float)
        C = np.stack([med for med, _ in sel])
        return (C * w[:, None]).sum(axis=0) / w.sum()
    sp = {h: half_mean(U0, h) for h in (0, 1)}
    sq = {h: half_mean(U1, h) for h in (0, 1)}
    out['li_swap_sig'] = None
    out['li_sig_margin'] = 0.0
    if all(v is not None for v in list(sp.values()) + list(sq.values())):
        d = lambda a, b: 1.0 - hist_corr(a, b)
        cs = d(sp[0], sq[0]) + d(sp[1], sq[1])
        cw = d(sp[0], sq[1]) + d(sp[1], sq[0])
        out['li_swap_sig'] = 1.0 if cw < cs else 0.0
        out['li_sig_margin'] = float(abs(cs - cw))
    cand_pairs = []
    for i, (mi, hi, ni) in enumerate(U0):
        for j, (mj, hj, nj) in enumerate(U1):
            c = hist_corr(mi, mj)
            if c >= MATCH_CORR:
                cand_pairs.append((c, i, j))
    cand_pairs.sort(reverse=True)
    used_i, used_j = set(), set()
    pairs = []
    for c, i, j in cand_pairs:
        if i in used_i or j in used_j:
            continue
        used_i.add(i); used_j.add(j)
        pairs.append((i, j))
    out['li_n_matched'] = len(pairs)
    out['li_swap_cluster'] = None
    if pairs:
        num = sum(min(U0[i][2], U1[j][2]) * (U0[i][1] != U1[j][1])
                  for i, j in pairs)
        den = sum(min(U0[i][2], U1[j][2]) for i, j in pairs)
        out['li_swap_cluster'] = float(num / den) if den else None
    pmap = dict(pairs)
    ents = []
    for i, (_, h, n) in enumerate(U0):
        if i in pmap:
            j = pmap[i]
            ents.append((min(n, U1[j][2]), max(n, U1[j][2])))
        else:
            ents.append((0, n))
    matched_j = {j for _, j in pairs}
    for j, (_, h, n) in enumerate(U1):
        if j not in matched_j:
            ents.append((0, n))
    inter = sum(e[0] for e in ents)
    unio = sum(e[1] for e in ents)
    out['li_turnover'] = float(1.0 - inter / unio) if unio else None
    out['li_swap_play'] = None
    out['li_n_play_matched'] = 0
    return out


def _v24_core(cand, union, seg_spans, seg_clusters, times, split):
    """v24 li_features の計算をそのまま行い、内部状態も返す。
    戻り値: (out, cl_pre, spre, cl_post, spost, pre_r, post_r)。
    v24 との唯一の違いは戻り値に内部状態を含むことだけ。"""
    pred = float(cand['pred'])
    orig = cand.get('orig') or {}
    if float(orig.get('gap_len', 0.0)) >= PATHO_GAP:
        gap_end = float(cand['gap'][1])
    else:
        gap_end = float(orig.get('gap', cand['gap'])[1])
    pre_r = [r for r in union if r[1] <= pred + 2][-3:]
    post_from = max(gap_end - 2, pred + POST_DELAY)
    post_r = [r for r in union if r[0] >= post_from][:3]
    out = {'li_swap_cluster': None, 'li_n_matched': 0,
           'li_turnover': None, 'li_swap_sig': None,
           'li_sig_margin': 0.0, 'li_swap_play': None,
           'li_n_play_matched': 0, 'li_n_pre': 0, 'li_n_post': 0,
           'li_pre': {}, 'li_post': {}, 'li_seg_pre': -1,
           'li_seg_post': -1}
    if not pre_r or not post_r:
        return out, [], {}, [], {}, pre_r, post_r
    si_pre = V24.seg_index_of((pre_r[-1][0] + pre_r[-1][1]) / 2,
                              seg_spans, seg_clusters)
    si_post = V24.seg_index_of((post_r[0][0] + post_r[0][1]) / 2,
                               seg_spans, seg_clusters)
    if si_pre < 0 or si_post < 0:
        return out, [], {}, [], {}, pre_r, post_r
    out['li_seg_pre'], out['li_seg_post'] = si_pre, si_post
    cl_pre = seg_clusters[si_pre]
    cl_post = seg_clusters[si_post]
    if not cl_pre or not cl_post:
        return out, [], {}, [], {}, pre_r, post_r
    spre = V24.anchor_state_local(cl_pre, pre_r, times, split)
    spost = V24.anchor_state_local(cl_post, post_r, times, split)
    out['li_n_pre'], out['li_n_post'] = len(spre), len(spost)
    out['li_pre'] = {str(k): list(v) for k, v in spre.items()}
    out['li_post'] = {str(k): list(v) for k, v in spost.items()}
    m = _match_states(cl_pre, spre, cl_post, spost)
    out['li_n_matched'] = len(m['pairs'])
    out['li_swap_cluster'] = m['swap']
    out['li_turnover'] = m['turnover']
    out['li_swap_sig'] = m['sig']
    out['li_sig_margin'] = m['margin']
    if m['pairs']:
        ppre, _ = V24.play_state_local(cl_pre, pre_r, times, split)
        ppost, _ = V24.play_state_local(cl_post, post_r, times, split)
        mp = [(i, j) for i, j in m['pairs'] if i in ppre and j in ppost]
        out['li_n_play_matched'] = len(mp)
        if mp:
            out['li_swap_play'] = float(np.mean(
                [ppre[i] != ppost[j] for i, j in mp]))
    return out, cl_pre, spre, cl_post, spost, pre_r, post_r


def li_features27(cand, union, seg_spans, seg_clusters, seg_relaxed,
                  seg_of_rally, tracklets, times, split, dt):
    """v24 の値を一次経路として完全保存し、片側の状態が欠けた
    場合だけフォールバックでその側を補う頑健版。

    v24 が両側の状態を返した候補 (対応 0 件の場合を含む) は
    v24 の値を一字一句そのまま返す (較正済みベースラインの
    保存が最優先。court4d2 GT2300 の xmatch は「v24 の post
    状態が薄く対応 0 件」という形そのものに依存している)。
    片側の状態が空の場合だけ、その側を段階的に解決する:
    自区間 (包含) の選択 → 自区間の緩和選出 → アンカー局所
    クラスタリング → アンカーシフト (次の3ラリーで同じ段階を
    再試行)。状態は投票総数 >= 2 を十分性条件とする。"""
    base, cl_pre0, spre0, cl_post0, spost0, pre_r0, post_r0 = \
        _v24_core(cand, union, seg_spans, seg_clusters, times, split)
    base['li_src'] = 'seg' if (spre0 or spost0) else 'none'
    base['li_shift'] = 0
    if spre0 and spost0:
        return base
    if not pre_r0 or not post_r0:
        return base
    pred = float(cand['pred'])
    orig = cand.get('orig') or {}
    if float(orig.get('gap_len', 0.0)) >= PATHO_GAP:
        gap_end = float(cand['gap'][1])
    else:
        gap_end = float(orig.get('gap', cand['gap'])[1])
    pre_all = [r for r in union if r[1] <= pred + 2]
    post_from = max(gap_end - 2, pred + POST_DELAY)
    post_all = [r for r in union if r[0] >= post_from]
    pre_wins = [pre_all[max(0, len(pre_all) - 3 * (k + 1)):
                        len(pre_all) - 3 * k if k else len(pre_all)]
                for k in range(MAX_SHIFT + 1)]
    pre_wins = [w for w in pre_wins if w]
    post_wins = [post_all[3 * k:3 * k + 3]
                 for k in range(MAX_SHIFT + 1)]
    post_wins = [w for w in post_wins if w]

    local_cache = {}

    def local_clusters(rallies):
        key = (rallies[0][0], rallies[-1][0])
        if key not in local_cache:
            strk = V24.seg_tracklets(tracklets, times, rallies)
            local_cache[key] = cluster_segment_relaxed(
                strk, times, dt, rallies, min_dur=LOCAL_MIN_DUR)
        return local_cache[key]

    def resolve(wins):
        """欠けた側の状態解決 (自区間ベース)。戻り値
        (clusters, state, stage, shift, rallies) または None。"""
        for shift, rallies in enumerate(wins):
            touched = sorted({seg_of_rally.get(r[0], -1)
                              for r in rallies} - {-1})
            for stage, cls in (
                    ('seg', [c for si in touched
                             for c in seg_clusters[si]]),
                    ('segx', [c for si in touched
                              for c in seg_relaxed[si]]),
                    ('loc', local_clusters(rallies))):
                if not cls:
                    continue
                st = V24.anchor_state_local(cls, rallies, times, split)
                if st and sum(v for _, v in st.values()) >= 2:
                    return cls, st, stage, shift, rallies
        return None

    got_pre = (cl_pre0, spre0, 'seg', 0, pre_r0) if spre0 \
        else resolve(pre_wins)
    got_post = (cl_post0, spost0, 'seg', 0, post_r0) if spost0 \
        else resolve(post_wins)
    out = dict(base)
    if got_pre is not None:
        out['li_n_pre'] = len(got_pre[1])
        out['li_pre'] = {str(k): list(v) for k, v in got_pre[1].items()}
    if got_post is not None:
        out['li_n_post'] = len(got_post[1])
        out['li_post'] = {str(k): list(v)
                          for k, v in got_post[1].items()}
    if got_pre is None or got_post is None:
        if got_pre is not None or got_post is not None:
            cl_a = got_pre[0] if got_pre else []
            st_a = got_pre[1] if got_pre else {}
            cl_b = got_post[0] if got_post else []
            st_b = got_post[1] if got_post else {}
            m = _match_states(cl_a, st_a, cl_b, st_b)
            out['li_turnover'] = m['turnover']
        return out
    cl_pre, spre, stage_pre, shift_pre, pre_r = got_pre
    cl_post, spost, stage_post, shift_post, post_r = got_post
    out['li_shift'] = max(shift_pre, shift_post)
    stage_rank = {'seg': 0, 'segx': 1, 'loc': 2}
    out['li_src'] = stage_pre if stage_rank[stage_pre] \
        >= stage_rank[stage_post] else stage_post
    m = _match_states(cl_pre, spre, cl_post, spost)
    out['li_n_matched'] = len(m['pairs'])
    out['li_swap_cluster'] = m['swap']
    out['li_turnover'] = m['turnover']
    out['li_swap_sig'] = m['sig']
    out['li_sig_margin'] = m['margin']
    if m['pairs']:
        ppre, _ = V24.play_state_local(cl_pre, pre_r, times, split)
        ppost, _ = V24.play_state_local(cl_post, post_r, times, split)
        mp = [(i, j) for i, j in m['pairs'] if i in ppre and j in ppost]
        out['li_n_play_matched'] = len(mp)
        if mp:
            out['li_swap_play'] = float(np.mean(
                [ppre[i] != ppost[j] for i, j in mp]))
        return out
    raw = _raw_fallback(tracklets, times, pre_r, post_r, split)
    if raw is not None and raw['li_n_matched'] > 0:
        keep = (out['li_seg_pre'], out['li_seg_post'], out['li_shift'])
        out.update(raw)
        out['li_seg_pre'], out['li_seg_post'], out['li_shift'] = keep
        out['li_src'] = 'raw'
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
    split = V24.net_split_local(tracklets, times, union)
    segs = V24.build_segments(union, seg_gap)
    seg_spans = [(a, b) for a, b, rs in segs]
    seg_of_rally = {}
    for si, (a, b, rs) in enumerate(segs):
        for r in rs:
            seg_of_rally[float(r[0])] = si
    seg_clusters, seg_relaxed, seg_info = [], [], []
    for si, (a, b, rs) in enumerate(segs):
        strk = V24.seg_tracklets(tracklets, times, rs)
        sel, allstats = V24.cluster_segment(strk, times, dt, rs)
        rel = cluster_segment_relaxed(strk, times, dt, rs)
        seg_clusters.append(sel)
        seg_relaxed.append(rel)
        seg_info.append(dict(seg=si, start=a, end=b, n_rallies=len(rs),
                             n_tracklets=len(strk),
                             n_clusters=len(allstats),
                             n_relaxed=len(rel),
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
    from collections import Counter
    src_cnt = Counter()
    for c in cj['candidates']:
        c.update(li_features27(c, union, seg_spans, seg_clusters,
                               seg_relaxed, seg_of_rally, tracklets,
                               times, split, dt))
        src_cnt[(c['li_src'], c['li_shift'])] += 1
    out = dict(cj)
    out['v27_note'] = f'segment-local identity robust (seg_gap={seg_gap})'
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / f'{name}_cands.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=1))
    (outdir / f'{name}_segments.json').write_text(json.dumps(
        dict(video=name, seg_gap=seg_gap, net_split=split,
             segments=seg_info), ensure_ascii=False, indent=1))
    if verbose:
        n = len(cj['candidates'])
        none27 = sum(1 for c in cj['candidates']
                     if c['li_swap_cluster'] is None)
        print(f"== {name}: segs {len(segs)} li_src/shift "
              f"{dict(src_cnt)} li_swap None {none27}/{n}")
    return seg_info


def main():
    seg_gap = float(sys.argv[1]) if len(sys.argv) > 1 else 60.0
    outdir = ROOT / 'runs' / (sys.argv[2] if len(sys.argv) > 2
                              else 'v27')
    names = sys.argv[3:] if len(sys.argv) > 3 else VIDEOS
    for name in names:
        process(name, seg_gap, outdir)
    print(f'saved {outdir}/*_cands.json (seg_gap={seg_gap})')


if __name__ == '__main__':
    main()

"""Boundary candidate generation (R/S/Q/V/J), global swap, direct HSV fallback, and local identity."""

from collections import Counter

import numpy as np

from .config import FRAG_THR, JOINT_PARAMS, MERGE_THR, REGION_BASE
from .identity import agglomerative, hist_corr
from .rallies import union_rallies
from .tracking import build_regions, walk_back

ANCHOR_WIN = 2.5
PRES_THR = 0.35
PLAY_PRES = 0.4
SUBST_DUR = 6.0
Q_MIN_SPAN = 20.0

V_WINDOW = 90.0
V_GAP_END_TOL = 15.0
J_DUR_MIN = JOINT_PARAMS["split_dur"]

FB_CORR_THR = 0.5
FB_MAX_DET = 60
SWAP_KEYS = (
    "turnover",
    "swap_cluster",
    "n_matched",
    "swap_sig",
    "sig_margin",
    "sig_costs",
    "swap_play",
    "n_play_matched",
    "play_pre",
    "play_post",
    "pre",
    "post",
    "player_pres_frac",
    "longest_absent",
)

# Segment-local identity constants
LI_MATCH_CORR = 0.5
LI_KMAX = 6
LI_MIN_DUR = 12.0
LI_REL_DUR = 0.10
LI_STATIC_SPREAD = 70.0
LI_STATIC_SPEED = 0.12
LI_POS_STD_MIN = 5.0
LI_PATHO_GAP = 300.0
LI_POST_DELAY = 45.0
LI_RELAX_MIN_DUR = 4.0
LI_LOCAL_MIN_DUR = 2.0
LI_RAW_MIN_SAMPLES = 3
LI_RAW_MIN_UNITS = 2
LI_MAX_SHIFT = 2


# ------------------------------------------------------------------ Shared helpers


def _two_means_1d(values):
    arr = np.asarray(values, dtype=float)
    c = np.array([np.percentile(arr, 25), np.percentile(arr, 75)])
    for _ in range(50):
        lab = (np.abs(arr - c[0]) > np.abs(arr - c[1])).astype(int)
        nc = np.array(
            [
                arr[lab == 0].mean() if (lab == 0).any() else c[0],
                arr[lab == 1].mean() if (lab == 1).any() else c[1],
            ]
        )
        if np.allclose(nc, c):
            break
        c = nc
    return float((c[0] + c[1]) / 2)


def net_split(itimes, itracks, rallies):
    """Estimate court net y-coordinate via 1D 2-means on in-rally player positions."""
    m = np.zeros(len(itimes), dtype=bool)
    for a, b in rallies:
        m |= (itimes >= a) & (itimes <= b)
    pres = itracks[:, :, 3] > 0
    cy = np.concatenate([itracks[k, m & pres[k], 1] for k in range(itracks.shape[0])])
    return _two_means_1d(cy)


def next_subst_start(rallies, pred, dur):
    """Start time of the first substantive rally (duration >= SUBST_DUR) after ``pred``."""
    for a, b in rallies:
        if a > pred + 1 and b - a >= SUBST_DUR:
            return float(a)
    return float(dur)


def _quiet_span(rallies, i, dur):
    return next_subst_start(rallies, rallies[i][1] - 1, dur) - rallies[i][1]


# ------------------------------------------------------------------ Global swap features


def _anchor_state(itimes, itracks, rally_list, split):
    n_players = itracks.shape[0]
    votes = {k: [] for k in range(n_players)}
    for a, b in rally_list:
        m = (itimes >= a) & (itimes <= min(b, a + ANCHOR_WIN))
        if m.sum() < 2:
            continue
        for k in range(n_players):
            pres = itracks[k, m, 3] > 0
            if pres.mean() >= PRES_THR and pres.sum() >= 2:
                half = int(np.median(itracks[k, m, 1][pres]) > split)
                votes[k].append(half)
    return {k: (int(round(float(np.mean(v)))), len(v)) for k, v in votes.items() if v}


def _playing_swap(itimes, itracks, prev_r, next_r, split):
    def play_state(rally_list):
        n_players = itracks.shape[0]
        cnt = {k: 0 for k in range(n_players)}
        halves = {k: [] for k in range(n_players)}
        for a, b in rally_list:
            m = (itimes >= a) & (itimes <= b)
            if m.sum() < 3:
                continue
            for k in range(n_players):
                pres = itracks[k, m, 3] > 0
                if pres.mean() >= PLAY_PRES:
                    cnt[k] += 1
                    w = (itimes >= a) & (itimes <= min(b, a + ANCHOR_WIN))
                    pw = itracks[k, w, 3] > 0
                    if pw.sum() >= 2:
                        halves[k].append(int(np.median(itracks[k, w, 1][pw]) > split))
                    elif pres.sum() >= 2:
                        halves[k].append(int(np.median(itracks[k, m, 1][pres]) > split))
        need = max(1, len(rally_list) // 2 + (1 if len(rally_list) % 2 else 0))
        return {
            k: int(round(float(np.mean(halves[k]))))
            for k in range(n_players)
            if cnt[k] >= need and halves[k]
        }, cnt

    pre, _ = play_state(prev_r[-3:])
    post, _ = play_state(next_r[:3])
    matched = [k for k in pre if k in post]
    out = {
        "play_pre": {str(k): v for k, v in pre.items()},
        "play_post": {str(k): v for k, v in post.items()},
        "n_play_matched": len(matched),
        "swap_play": float(np.mean([pre[k] != post[k] for k in matched])) if matched else None,
    }
    return out


def swap_features(itimes, itracks, cents_by_pos, rallies, pred, gap_end, split):
    """Compute pre/post anchor swap, turnover, signature margin, and absence features."""
    prev_r = [r for r in rallies if r[1] <= pred + 2]
    next_r = [r for r in rallies if r[0] >= gap_end - 2]
    pre = _anchor_state(itimes, itracks, prev_r[-3:], split)
    post = _anchor_state(itimes, itracks, next_r[:3], split)
    out = {
        "pre": {str(k): v for k, v in pre.items()},
        "post": {str(k): v for k, v in post.items()},
    }
    matched = [k for k in pre if k in post]
    if matched:
        num = sum(min(pre[k][1], post[k][1]) * (pre[k][0] != post[k][0]) for k in matched)
        den = sum(min(pre[k][1], post[k][1]) for k in matched)
        out["swap_cluster"] = float(num / den) if den else None
    else:
        out["swap_cluster"] = None
    out["n_matched"] = len(matched)
    keys = set(pre) | set(post)
    if keys:
        inter = sum(min(pre.get(k, (0, 0))[1], post.get(k, (0, 0))[1]) for k in keys)
        union = sum(max(pre.get(k, (0, 0))[1], post.get(k, (0, 0))[1]) for k in keys)
        out["turnover"] = float(1.0 - inter / union) if union else None
    else:
        out["turnover"] = None

    def sig(state):
        s = {}
        for half in (0, 1):
            ks = [k for k, (h, _) in state.items() if h == half]
            if ks:
                w = np.array([state[k][1] for k in ks], dtype=float)
                c_mat = np.stack([cents_by_pos[k] for k in ks])
                s[half] = (c_mat * w[:, None]).sum(axis=0) / w.sum()
        return s

    sp, sq = sig(pre), sig(post)
    if len(sp) == 2 and len(sq) == 2:
        dist = lambda a, b: 1.0 - hist_corr(a, b)
        cs = dist(sp[0], sq[0]) + dist(sp[1], sq[1])
        cw = dist(sp[0], sq[1]) + dist(sp[1], sq[0])
        out["swap_sig"] = 1.0 if cw < cs else 0.0
        out["sig_margin"] = float(abs(cs - cw))
        out["sig_costs"] = [float(cs), float(cw)]
    else:
        out["swap_sig"] = None
        out["sig_margin"] = 0.0
    out.update(_playing_swap(itimes, itracks, prev_r, next_r, split))
    gm = (itimes >= pred) & (itimes <= gap_end)
    if gm.sum() >= 3:
        any_pres = (itracks[:, gm, 3] > 0).any(axis=0)
        out["player_pres_frac"] = float(any_pres.mean())
        dtg = float(np.median(np.diff(itimes)))
        run = mx = 0
        for v in ~any_pres:
            run = run + 1 if v else 0
            mx = max(mx, run)
        out["longest_absent"] = float(mx * dtg)
    return out


# ------------------------------------------------------------------ Candidate generation (R/S/Q)


def gen_candidates(rallies, dur, ls_thr):
    """Generate R (low-activity region), S (long segment walkback), and Q (quiet span) candidates."""
    region_len_max = float(np.clip(6.0 * ls_thr, 90, 180))
    act = np.zeros(int(dur) + 1)
    for a, b in rallies:
        act[int(a) : int(b) + 1] = 1
    sm = np.convolve(act, np.ones(REGION_BASE["win"]) / REGION_BASE["win"], mode="same")
    cands = []
    for a, b in build_regions(rallies, dur, REGION_BASE):
        if b - a > region_len_max:
            continue
        idx = [i for i, r in enumerate(rallies) if r[1] <= a + 2]
        prev3 = max((rallies[j][1] - rallies[j][0] for j in idx[-3:]), default=0.0)
        cands.append(
            dict(
                kind="R",
                key=float(a),
                pred=float(a),
                region=[int(a), int(b)],
                region_len=int(b - a),
                minCov=float(sm[a:b].min()),
                prev3=float(prev3),
            )
        )
    for i, (a, b) in enumerate(rallies):
        if b - a >= ls_thr:
            pred = walk_back(rallies, i, REGION_BASE)
            land = [r for r in rallies if abs(r[1] - pred) < 0.01]
            land_dur = (land[0][1] - land[0][0]) if land else 0.0
            cands.append(
                dict(
                    kind="S",
                    key=float(a),
                    pred=float(pred),
                    walk=float(a - pred),
                    land_dur=float(land_dur),
                    seg=[float(a), float(b)],
                    seg_len=float(b - a),
                )
            )
    for i, (_a, b) in enumerate(rallies):
        span = _quiet_span(rallies, i, dur)
        if span >= Q_MIN_SPAN:
            cands.append(dict(kind="Q", key=float(b), pred=float(b), span=float(span)))
    cands.sort(key=lambda c: c["pred"])
    return cands, region_len_max


def build_stage_candidates(
    name,
    times,
    rallies,
    itimes,
    itracks,
    sel_ids,
    cents,
    gt_bounds=(),
    include_rally_dur=False,
):
    """Generate R/S/Q candidates and attach swap features for a single L1 pass."""
    dur = float(times[-1])
    durs = np.array([b - a for a, b in rallies])
    ls_thr = max(REGION_BASE["ls_min"], float(np.percentile(durs, REGION_BASE["ls_pct"])))
    cents_by_pos = [cents[cid] for cid in sel_ids]
    cands, rlm = gen_candidates(rallies, dur, ls_thr)
    dur_by_end = {round(b, 1): b - a for a, b in rallies}
    split = net_split(itimes, itracks, rallies)
    starts = np.array([r[0] for r in rallies])
    bounds = list(gt_bounds)
    for c in cands:
        pred = c["pred"]
        if include_rally_dur and c["kind"] == "Q":
            c["rally_dur"] = float(dur_by_end.get(round(pred, 1), 0.0))
        gap_end = next_subst_start(rallies, pred, dur)
        c["gap"] = [pred, gap_end]
        c["gap_len"] = gap_end - pred
        inside = [(a, b) for a, b in rallies if a >= pred - 0.5 and b <= gap_end + 0.5]
        c["n_inside"] = len(inside)
        c["cnt_from_start"] = int((starts < pred).sum())
        prev_b = max([0.0] + [float(b) for b in bounds if b < pred - 30])
        c["cnt_since_gt"] = int(((starts >= prev_b) & (starts < pred)).sum())
        c.update(swap_features(itimes, itracks, cents_by_pos, rallies, pred, gap_end, split))
        hit = [g for g in bounds if abs(pred - g) <= 30]
        c["label"] = f"GT{hit[0]}" if hit else ""
    return dict(
        video=name,
        LS=float(ls_thr),
        region_len_max=rlm,
        dur=dur,
        net_split=float(split),
        sel_ids=list(sel_ids),
        gt=bounds,
        candidates=cands,
    )


# ------------------------------------------------------------------ V and J candidates


def synth_v_candidates(c_global, c_block):
    """Import block-identity candidates far (>90s) from any global candidate and group by gap_end."""
    p_glob = [c["pred"] for c in c_global["candidates"]]
    imports = [
        c
        for c in c_block["candidates"]
        if (not p_glob) or min(abs(c["pred"] - q) for q in p_glob) > V_WINDOW
    ]
    imports.sort(key=lambda c: c["gap"][1])
    groups = []
    for c in imports:
        if groups and abs(c["gap"][1] - groups[-1][0]["gap"][1]) <= V_GAP_END_TOL:
            groups[-1].append(c)
        else:
            groups.append([c])
    out = []
    for g in groups:
        mg = max(g, key=lambda c: c["gap_len"])
        pred = max(float(c["pred"]) for c in g)
        v = dict(mg)
        v["pred"] = pred
        v["key"] = pred
        v["gap"] = [pred, float(mg["gap"][1])]
        v["gap_len"] = float(mg["gap"][1]) - pred
        v["src"] = "v18V"
        v["n_members"] = len(g)
        v["member_preds"] = [float(c["pred"]) for c in g]
        sw = [
            c["swap_cluster"]
            for c in g
            if c["swap_cluster"] is not None and c["n_matched"] >= 2
        ]
        v["agg_swapC_max"] = max(sw) if sw else None
        qual = [
            c
            for c in g
            if c["swap_cluster"] is not None
            and c["swap_cluster"] >= 0.5
            and c["n_matched"] >= 2
            and c["swap_sig"] == 1.0
            and (c["swap_play"] is None or c["swap_play"] >= 0.5)
        ]
        v["agg_qual"] = (
            {
                "pred": float(max(qual, key=lambda c: c["swap_cluster"])["pred"]),
                "swap_cluster": max(c["swap_cluster"] for c in qual),
            }
            if qual
            else None
        )
        out.append(v)
    return out, imports


def gen_j_candidates(
    times,
    joint,
    host_rallies,
    rallies_global,
    dur_global,
    itimes,
    itracks,
    cents_by_pos,
    split,
    bounds,
):
    """Generate direct joint-activity lull (J) candidates inside host rallies."""
    lo = JOINT_PARAMS["joint_lo"]
    dt = float(np.median(np.diff(times)))
    starts_g = np.array([r[0] for r in rallies_global])
    js = []
    for a, b in host_rallies:
        ia = int(np.searchsorted(times, a))
        ib = int(np.searchsorted(times, b))
        if ib - ia < 3:
            continue
        low = joint[ia:ib] < lo
        spans, st = [], None
        for j, v in enumerate(low):
            if v and st is None:
                st = j
            elif not v and st is not None:
                spans.append((st, j))
                st = None
        if st is not None:
            spans.append((st, len(low)))
        spans = [(s0, s1) for s0, s1 in spans if (s1 - s0) * dt >= J_DUR_MIN]
        if not spans:
            continue
        s0, s1 = max(spans, key=lambda s: s[1] - s[0])
        pred = float(times[ia + s0])
        lend = float(times[min(ia + s1, len(times) - 1)])
        internal = (
            s0 > 0
            and bool((joint[ia : ia + s0] >= lo).any())
            and s1 < (ib - ia)
            and bool((joint[ia + s1 : ib] >= lo).any())
        )
        gap_end = next_subst_start(rallies_global, pred, dur_global)
        c = dict(
            kind="J",
            key=pred,
            pred=pred,
            lull=[pred, lend],
            lull_len=float(lend - pred),
            j_internal=bool(internal),
            walk=0.0,
            land_dur=0.0,
            host=[float(a), float(b)],
            src="v20J",
        )
        c["gap"] = [pred, gap_end]
        c["gap_len"] = gap_end - pred
        inside = [(x, y) for x, y in rallies_global if x >= pred - 0.5 and y <= gap_end + 0.5]
        c["n_inside"] = len(inside)
        c["cnt_from_start"] = int((starts_g < pred).sum())
        prev_b = max([0.0] + [float(x) for x in bounds if x < pred - 30])
        c["cnt_since_gt"] = int(((starts_g >= prev_b) & (starts_g < pred)).sum())
        c.update(swap_features(itimes, itracks, cents_by_pos, rallies_global, pred, gap_end, split))
        hit = [g for g in bounds if abs(pred - g) <= 30]
        c["label"] = f"GT{hit[0]}" if hit else ""
        js.append(c)
    return js


def merge_vj_candidates(
    c_global,
    c_block,
    times,
    joint,
    rallies_global,
    rallies_block,
    block_tracks,
    block_sel_ids,
    cents,
):
    """Combine global R/S/Q candidates with imported V candidates and joint-lull J candidates."""
    bounds = c_global["gt"]
    vs, _ = synth_v_candidates(c_global, c_block)
    for v in vs:
        hit = [g for g in bounds if abs(v["pred"] - g) <= 30]
        v["label"] = f"GT{hit[0]}" if hit else ""
    dur_g = float(times[-1])
    cents_by_pos = [cents[cid] for cid in block_sel_ids]
    split = net_split(times, block_tracks, rallies_global)
    js = gen_j_candidates(
        times,
        joint,
        rallies_block,
        rallies_global,
        dur_g,
        times,
        block_tracks,
        cents_by_pos,
        split,
        bounds,
    )
    cands = list(c_global["candidates"]) + vs + js
    cands.sort(key=lambda c: c["pred"])
    out = dict(c_global)
    out["candidates"] = cands
    return out


# ------------------------------------------------------------------ Robust gap & direct HSV fallback


def _det_split(boxes, counts, times, feats, geom, union):
    cys = []
    for i in range(len(times)):
        t = times[i]
        if not any(a - 0.1 <= t <= b + 0.1 for a, b in union):
            continue
        for j in range(int(counts[i])):
            _, y1, _, y2, _ = boxes[i, j]
            if (
                (y2 - y1) >= geom["min_h"]
                and geom["y2_min"] <= y2 <= geom["y2_max"]
                and feats[i, j].sum() > 0
            ):
                cys.append((y1 + y2) / 2)
    return _two_means_1d(cys)


def _collect_window_dets(boxes, counts, times, feats, geom, split, windows):
    hs, halves = [], []
    for i in range(len(times)):
        t = times[i]
        if not any(a <= t <= b for a, b in windows):
            continue
        for j in range(int(counts[i])):
            _, y1, _, y2, _ = boxes[i, j]
            if (y2 - y1) < geom["min_h"] or not (geom["y2_min"] <= y2 <= geom["y2_max"]):
                continue
            f = feats[i, j]
            if f.sum() <= 0:
                continue
            hs.append(f)
            halves.append(int(((y1 + y2) / 2) > split))
    if not hs:
        return np.zeros((0, 72), np.float32), np.zeros(0, int)
    return np.stack(hs), np.array(halves)


def _fb_features(boxes, counts, times, feats, geom, split, union, pred, gap_end):
    pre_r = [r for r in union if r[1] <= pred + 2][-3:]
    post_r = [r for r in union if r[0] >= gap_end - 2][:3]
    win = lambda rs: [(a, min(b, a + ANCHOR_WIN)) for a, b in rs]
    h0, hf0 = _collect_window_dets(boxes, counts, times, feats, geom, split, win(pre_r))
    h1, hf1 = _collect_window_dets(boxes, counts, times, feats, geom, split, win(post_r))
    out = {
        "fb_n_pre": int(len(h0)),
        "fb_n_post": int(len(h1)),
        "fb_swap_sig": None,
        "fb_sig_margin": 0.0,
        "fb_n_match": 0,
        "fb_swap_frac": None,
        "fb_turn": None,
        "fb_match_corr": None,
    }
    if len(h0) < 6 or len(h1) < 6:
        return out

    def half_mean(h_arr, hf_arr, half):
        m = hf_arr == half
        return h_arr[m].mean(axis=0) if m.sum() >= 2 else None

    sp = {h: half_mean(h0, hf0, h) for h in (0, 1)}
    sq = {h: half_mean(h1, hf1, h) for h in (0, 1)}
    if all(v is not None for v in list(sp.values()) + list(sq.values())):
        dist = lambda a, b: 1.0 - hist_corr(a, b)
        cs = dist(sp[0], sq[0]) + dist(sp[1], sq[1])
        cw = dist(sp[0], sq[1]) + dist(sp[1], sq[0])
        out["fb_swap_sig"] = 1.0 if cw < cs else 0.0
        out["fb_sig_margin"] = float(abs(cs - cw))

    def subsample(h_arr, hf_arr):
        if len(h_arr) <= FB_MAX_DET:
            return h_arr, hf_arr
        idx = np.linspace(0, len(h_arr) - 1, FB_MAX_DET).astype(int)
        return h_arr[idx], hf_arr[idx]

    a_arr, ha = subsample(h0, hf0)
    b_arr, hb = subsample(h1, hf1)
    az = a_arr - a_arr.mean(axis=1, keepdims=True)
    bz = b_arr - b_arr.mean(axis=1, keepdims=True)
    an = np.sqrt((az * az).sum(axis=1))
    bn = np.sqrt((bz * bz).sum(axis=1))
    corr = (az @ bz.T) / np.maximum(np.outer(an, bn), 1e-9)
    used_a, used_b = set(), set()
    pairs = []
    flat = np.dstack(np.unravel_index(np.argsort(-corr, axis=None), corr.shape))[0]
    for i, j in flat:
        if corr[i, j] < FB_CORR_THR:
            break
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        pairs.append((float(corr[i, j]), int(ha[i] != hb[j])))
    if pairs:
        out["fb_n_match"] = len(pairs)
        out["fb_swap_frac"] = float(np.mean([s for _, s in pairs]))
        out["fb_match_corr"] = float(np.mean([c for c, _ in pairs]))
        out["fb_turn"] = float(1.0 - sum(c for c, _ in pairs) / max(len(a_arr), len(b_arr)))
    return out


def add_robust_gap_and_fb(
    cand_bundle,
    rallies_global,
    rallies_block,
    global_tracks,
    global_sel_ids,
    cents,
    feat_data,
    geom,
):
    """Attach robust union-rally gap_end and direct raw-HSV fallback features."""
    dur = cand_bundle["dur"]
    union = union_rallies(rallies_global, rallies_block)
    itimes = feat_data["times"]
    cents_by_pos = [cents[cid] for cid in global_sel_ids]
    split_global = net_split(itimes, global_tracks, rallies_global)
    boxes, counts, times, feats = (
        feat_data["boxes"],
        feat_data["counts"],
        feat_data["times"],
        feat_data["feats"],
    )
    dsplit = _det_split(boxes, counts, times, feats, geom, union)
    for c in cand_bundle["candidates"]:
        pred = float(c["pred"])
        ge_r = next_subst_start(union, pred, dur)
        orig = {"gap": c["gap"], "gap_len": c["gap_len"]}
        for k in SWAP_KEYS:
            if k in c:
                orig[k] = c[k]
        c["orig"] = orig
        if abs(ge_r - float(c["gap"][1])) > 1.0:
            c.update(
                swap_features(
                    itimes, global_tracks, cents_by_pos, rallies_global, pred, ge_r, split_global
                )
            )
        c["gap"] = [pred, float(ge_r)]
        c["gap_len"] = float(ge_r) - pred
        c["gap_len_orig"] = float(orig["gap_len"])
        c.update(_fb_features(boxes, counts, times, feats, geom, dsplit, union, pred, ge_r))
    return cand_bundle


# ------------------------------------------------------------------ Segment-local identity (li_*)


def _build_segments(union, seg_gap):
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


def _in_rallies_mask(tt, starts, ends, pad=0.0):
    pos = np.searchsorted(starts, tt, side="right") - 1
    ok = pos >= 0
    m = np.zeros(len(tt), bool)
    if ok.any():
        m[ok] = tt[ok] <= ends[pos[ok]] + pad
    return m


def _net_split_local(tracklets, times, union):
    cys = []
    starts = np.array([a for a, _ in union])
    ends = np.array([b for _, b in union])
    for tr in tracklets:
        tt = times[tr["frames"]]
        m = _in_rallies_mask(tt, starts, ends)
        if m.any():
            cys.extend(float(x) for x in tr["cy"][m])
    return _two_means_1d(cys)


def _seg_tracklets(tracklets, times, seg_rallies):
    starts = np.array([a for a, _ in seg_rallies])
    ends = np.array([b for _, b in seg_rallies])
    out = []
    for tr in tracklets:
        tt = times[tr["frames"]]
        m = _in_rallies_mask(tt, starts, ends, pad=0.1)
        if m.sum() < 5:
            continue
        f_sub = tr["feat"][m]
        med = np.median(f_sub, axis=0)
        if med.sum() > 0:
            med = med / med.sum()
        out.append(
            dict(
                frames=tr["frames"][m],
                cx=tr["cx"][m],
                cy=tr["cy"][m],
                h=tr["h"][m],
                feat=f_sub,
                hist=med.astype(np.float32),
                t0=float(tt[m][0]),
                t1=float(tt[m][-1]),
                n=int(m.sum()),
            )
        )
    return out


def _cluster_segment(strk, times, dt, seg_rallies):
    if len(strk) < 4:
        return [], []
    clus = agglomerative(strk, MERGE_THR, FRAG_THR)
    stats = []
    for c in clus:
        frames = {}
        steps, allx, ally = [], [], []
        for mi in c.members:
            tr = strk[mi]
            for q in range(len(tr["frames"])):
                f = int(tr["frames"][q])
                frames.setdefault(f, []).append((float(tr["cx"][q]), float(tr["cy"][q])))
            if len(tr["frames"]) > 1:
                dsp = (
                    np.hypot(np.diff(tr["cx"]), np.diff(tr["cy"]))
                    / ((tr["h"][:-1] + tr["h"][1:]) / 2)
                    / dt
                )
                steps.extend(float(x) for x in dsp)
            allx.extend(float(x) for x in tr["cx"])
            ally.extend(float(x) for x in tr["cy"])
        cyf = {f: float(np.median([v[1] for v in vs])) for f, vs in frames.items()}
        cxf = {f: float(np.median([v[0] for v in vs])) for f, vs in frames.items()}
        fr_arr = np.array(sorted(cyf.keys()), dtype=np.int64)
        meds_x, meds_y = [], []
        for a, b in seg_rallies:
            lo = int(np.searchsorted(times, a))
            hi = int(np.searchsorted(times, min(b, a + ANCHOR_WIN), side="right"))
            if hi - lo < 2:
                continue
            j0 = int(np.searchsorted(fr_arr, lo))
            j1 = int(np.searchsorted(fr_arr, hi))
            pres = fr_arr[j0:j1]
            if len(pres) >= 2 and len(pres) / max(hi - lo, 1) >= PRES_THR:
                meds_x.append(float(np.median([cxf[int(f)] for f in pres])))
                meds_y.append(float(np.median([cyf[int(f)] for f in pres])))
        pos_std = float(np.std(meds_x) + np.std(meds_y)) if len(meds_x) >= 3 else None
        stats.append(
            dict(
                hist=np.asarray(c.hist, np.float64),
                frames=fr_arr,
                cy_by_frame=cyf,
                dur_sec=len(cyf) * dt,
                n_det=int(c.n),
                spread=float(np.std(allx) + np.std(ally)) if allx else 0.0,
                mean_speed=float(np.mean(steps)) if steps else 0.0,
                anchor_pos_std=pos_std,
                n_anchor_rallies=len(meds_x),
            )
        )
    stats.sort(key=lambda s: -s["dur_sec"])
    top = stats[0]["dur_sec"] if stats else 0.0
    sel = []
    for s in stats:
        if len(sel) >= LI_KMAX:
            break
        if s["dur_sec"] < max(LI_MIN_DUR, LI_REL_DUR * top):
            continue
        if s["anchor_pos_std"] is not None and s["anchor_pos_std"] < LI_POS_STD_MIN:
            continue
        if s["spread"] < LI_STATIC_SPREAD and s["mean_speed"] < LI_STATIC_SPEED:
            continue
        sel.append(s)
    return sel, stats


def _cluster_segment_relaxed(strk, dt, min_dur=LI_RELAX_MIN_DUR):
    if len(strk) < 2:
        return []
    clus = agglomerative(strk, MERGE_THR, FRAG_THR)
    stats = []
    for c in clus:
        frames = {}
        for mi in c.members:
            tr = strk[mi]
            for q in range(len(tr["frames"])):
                f = int(tr["frames"][q])
                frames.setdefault(f, []).append((float(tr["cx"][q]), float(tr["cy"][q])))
        cyf = {f: float(np.median([v[1] for v in vs])) for f, vs in frames.items()}
        stats.append(
            dict(
                hist=np.asarray(c.hist, np.float64),
                frames=np.array(sorted(cyf.keys()), dtype=np.int64),
                cy_by_frame=cyf,
                dur_sec=len(cyf) * dt,
                n_det=int(c.n),
            )
        )
    stats.sort(key=lambda s: -s["dur_sec"])
    return [s for s in stats if s["dur_sec"] >= min_dur][:LI_KMAX]


def _anchor_state_local(clusters, rally_list, times, split):
    votes = {k: [] for k in range(len(clusters))}
    for a, b in rally_list:
        lo = int(np.searchsorted(times, a))
        hi = int(np.searchsorted(times, min(b, a + ANCHOR_WIN), side="right"))
        if hi - lo < 2:
            continue
        for k, cl in enumerate(clusters):
            fr = cl["frames"]
            j0 = int(np.searchsorted(fr, lo))
            j1 = int(np.searchsorted(fr, hi))
            pres = fr[j0:j1]
            if len(pres) >= 2 and len(pres) / max(hi - lo, 1) >= PRES_THR:
                half = int(np.median([cl["cy_by_frame"][int(f)] for f in pres]) > split)
                votes[k].append(half)
    return {k: (int(round(float(np.mean(v)))), len(v)) for k, v in votes.items() if v}


def _play_state_local(clusters, rally_list, times, split):
    cnt = {k: 0 for k in range(len(clusters))}
    halves = {k: [] for k in range(len(clusters))}
    for a, b in rally_list:
        lo = int(np.searchsorted(times, a))
        hi = int(np.searchsorted(times, b, side="right"))
        if hi - lo < 3:
            continue
        wlo = lo
        whi = int(np.searchsorted(times, min(b, a + ANCHOR_WIN), side="right"))
        for k, cl in enumerate(clusters):
            fr = cl["frames"]
            j0 = int(np.searchsorted(fr, lo))
            j1 = int(np.searchsorted(fr, hi))
            pres = fr[j0:j1]
            if len(pres) / max(hi - lo, 1) >= PLAY_PRES:
                cnt[k] += 1
                pw = [f for f in pres if wlo <= f < whi]
                use = pw if len(pw) >= 2 else pres
                halves[k].append(int(np.median([cl["cy_by_frame"][int(f)] for f in use]) > split))
    need = max(1, len(rally_list) // 2 + (1 if len(rally_list) % 2 else 0))
    return {
        k: int(round(float(np.mean(halves[k]))))
        for k in range(len(clusters))
        if cnt[k] >= need and halves[k]
    }, cnt


def _seg_index_of(t, seg_spans, seg_clusters):
    nonempty = [si for si in range(len(seg_spans)) if seg_clusters[si]]
    if not nonempty:
        return -1
    for si in nonempty:
        a, b = seg_spans[si]
        if a - 1 <= t <= b + 1:
            return si
    return min(nonempty, key=lambda si: min(abs(t - seg_spans[si][0]), abs(t - seg_spans[si][1])))


def _match_states(cl_pre, spre, cl_post, spost):
    out = dict(pairs=[], swap=None, turnover=None, sig=None, margin=0.0)
    cand_pairs = []
    for i in spre:
        for j in spost:
            c = hist_corr(cl_pre[i]["hist"], cl_post[j]["hist"])
            if c >= LI_MATCH_CORR:
                cand_pairs.append((c, i, j))
    cand_pairs.sort(reverse=True)
    used_i, used_j = set(), set()
    pairs = []
    for _, i, j in cand_pairs:
        if i in used_i or j in used_j:
            continue
        used_i.add(i)
        used_j.add(j)
        pairs.append((i, j))
    out["pairs"] = pairs
    if pairs:
        num = sum(min(spre[i][1], spost[j][1]) * (spre[i][0] != spost[j][0]) for i, j in pairs)
        den = sum(min(spre[i][1], spost[j][1]) for i, j in pairs)
        out["swap"] = float(num / den) if den else None
    pmap = dict(pairs)
    ents = []
    for i, (_, v) in spre.items():
        if i in pmap:
            j = pmap[i]
            ents.append((min(v, spost[j][1]), max(v, spost[j][1])))
        else:
            ents.append((0, v))
    matched_j = {j for _, j in pairs}
    for j, (_, v) in spost.items():
        if j not in matched_j:
            ents.append((0, v))
    if ents:
        inter = sum(e[0] for e in ents)
        unio = sum(e[1] for e in ents)
        out["turnover"] = float(1.0 - inter / unio) if unio else None

    def sig(state, clusters):
        s = {}
        for half in (0, 1):
            ks = [k for k, (h, _) in state.items() if h == half]
            if ks:
                w = np.array([state[k][1] for k in ks], dtype=float)
                c_mat = np.stack([clusters[k]["hist"] for k in ks])
                s[half] = (c_mat * w[:, None]).sum(axis=0) / w.sum()
        return s

    sp, sq = sig(spre, cl_pre), sig(spost, cl_post)
    if len(sp) == 2 and len(sq) == 2:
        dist = lambda a, b: 1.0 - hist_corr(a, b)
        cs = dist(sp[0], sq[0]) + dist(sp[1], sq[1])
        cw = dist(sp[0], sq[1]) + dist(sp[1], sq[0])
        out["sig"] = 1.0 if cw < cs else 0.0
        out["margin"] = float(abs(cs - cw))
    return out


def _units_from_windows(tracklets, times, windows, split):
    units = []
    for tr in tracklets:
        tt = times[tr["frames"]]
        m = np.zeros(len(tt), bool)
        for a, b in windows:
            m |= (tt >= a) & (tt <= b)
        if m.sum() < LI_RAW_MIN_SAMPLES:
            continue
        f_sub = tr["feat"][m]
        med = np.median(f_sub, axis=0)
        if med.sum() > 0:
            med = med / med.sum()
        halves = (tr["cy"][m] > split).astype(int)
        units.append((med.astype(np.float64), int(round(float(halves.mean()))), int(m.sum())))
    return units


def _raw_fallback(tracklets, times, pre_r, post_r, split):
    win = lambda rs: [(a, min(b, a + ANCHOR_WIN)) for a, b in rs]
    u0 = _units_from_windows(tracklets, times, win(pre_r), split)
    u1 = _units_from_windows(tracklets, times, win(post_r), split)
    if len(u0) < LI_RAW_MIN_UNITS or len(u1) < LI_RAW_MIN_UNITS:
        return None
    out = {
        "li_n_pre": len(u0),
        "li_n_post": len(u1),
        "li_pre": {str(k): [h, n] for k, (_, h, n) in enumerate(u0)},
        "li_post": {str(k): [h, n] for k, (_, h, n) in enumerate(u1)},
    }

    def half_mean(units, half):
        sel = [(med, n) for med, h, n in units if h == half]
        if not sel:
            return None
        w = np.array([n for _, n in sel], dtype=float)
        c_mat = np.stack([med for med, _ in sel])
        return (c_mat * w[:, None]).sum(axis=0) / w.sum()

    sp = {h: half_mean(u0, h) for h in (0, 1)}
    sq = {h: half_mean(u1, h) for h in (0, 1)}
    out["li_swap_sig"] = None
    out["li_sig_margin"] = 0.0
    if all(v is not None for v in list(sp.values()) + list(sq.values())):
        dist = lambda a, b: 1.0 - hist_corr(a, b)
        cs = dist(sp[0], sq[0]) + dist(sp[1], sq[1])
        cw = dist(sp[0], sq[1]) + dist(sp[1], sq[0])
        out["li_swap_sig"] = 1.0 if cw < cs else 0.0
        out["li_sig_margin"] = float(abs(cs - cw))
    cand_pairs = []
    for i, (mi, _, _) in enumerate(u0):
        for j, (mj, _, _) in enumerate(u1):
            c = hist_corr(mi, mj)
            if c >= LI_MATCH_CORR:
                cand_pairs.append((c, i, j))
    cand_pairs.sort(reverse=True)
    used_i, used_j = set(), set()
    pairs = []
    for _, i, j in cand_pairs:
        if i in used_i or j in used_j:
            continue
        used_i.add(i)
        used_j.add(j)
        pairs.append((i, j))
    out["li_n_matched"] = len(pairs)
    out["li_swap_cluster"] = None
    if pairs:
        num = sum(min(u0[i][2], u1[j][2]) * (u0[i][1] != u1[j][1]) for i, j in pairs)
        den = sum(min(u0[i][2], u1[j][2]) for i, j in pairs)
        out["li_swap_cluster"] = float(num / den) if den else None
    pmap = dict(pairs)
    ents = []
    for i, (_, _, n) in enumerate(u0):
        if i in pmap:
            j = pmap[i]
            ents.append((min(n, u1[j][2]), max(n, u1[j][2])))
        else:
            ents.append((0, n))
    matched_j = {j for _, j in pairs}
    for j, (_, _, n) in enumerate(u1):
        if j not in matched_j:
            ents.append((0, n))
    inter = sum(e[0] for e in ents)
    unio = sum(e[1] for e in ents)
    out["li_turnover"] = float(1.0 - inter / unio) if unio else None
    out["li_swap_play"] = None
    out["li_n_play_matched"] = 0
    return out


def _li_primary(cand, union, seg_spans, seg_clusters, times, split):
    pred = float(cand["pred"])
    orig = cand.get("orig") or {}
    if float(orig.get("gap_len", 0.0)) >= LI_PATHO_GAP:
        gap_end = float(cand["gap"][1])
    else:
        gap_end = float(orig.get("gap", cand["gap"])[1])
    pre_r = [r for r in union if r[1] <= pred + 2][-3:]
    post_from = max(gap_end - 2, pred + LI_POST_DELAY)
    post_r = [r for r in union if r[0] >= post_from][:3]
    out = {
        "li_swap_cluster": None,
        "li_n_matched": 0,
        "li_turnover": None,
        "li_swap_sig": None,
        "li_sig_margin": 0.0,
        "li_swap_play": None,
        "li_n_play_matched": 0,
        "li_n_pre": 0,
        "li_n_post": 0,
        "li_pre": {},
        "li_post": {},
        "li_seg_pre": -1,
        "li_seg_post": -1,
    }
    if not pre_r or not post_r:
        return out, [], {}, [], {}, pre_r, post_r
    si_pre = _seg_index_of((pre_r[-1][0] + pre_r[-1][1]) / 2, seg_spans, seg_clusters)
    si_post = _seg_index_of((post_r[0][0] + post_r[0][1]) / 2, seg_spans, seg_clusters)
    if si_pre < 0 or si_post < 0:
        return out, [], {}, [], {}, pre_r, post_r
    out["li_seg_pre"], out["li_seg_post"] = si_pre, si_post
    cl_pre = seg_clusters[si_pre]
    cl_post = seg_clusters[si_post]
    if not cl_pre or not cl_post:
        return out, [], {}, [], {}, pre_r, post_r
    spre = _anchor_state_local(cl_pre, pre_r, times, split)
    spost = _anchor_state_local(cl_post, post_r, times, split)
    out["li_n_pre"], out["li_n_post"] = len(spre), len(spost)
    out["li_pre"] = {str(k): list(v) for k, v in spre.items()}
    out["li_post"] = {str(k): list(v) for k, v in spost.items()}
    m = _match_states(cl_pre, spre, cl_post, spost)
    out["li_n_matched"] = len(m["pairs"])
    out["li_swap_cluster"] = m["swap"]
    out["li_turnover"] = m["turnover"]
    out["li_swap_sig"] = m["sig"]
    out["li_sig_margin"] = m["margin"]
    if m["pairs"]:
        ppre, _ = _play_state_local(cl_pre, pre_r, times, split)
        ppost, _ = _play_state_local(cl_post, post_r, times, split)
        mp = [(i, j) for i, j in m["pairs"] if i in ppre and j in ppost]
        out["li_n_play_matched"] = len(mp)
        if mp:
            out["li_swap_play"] = float(np.mean([ppre[i] != ppost[j] for i, j in mp]))
    return out, cl_pre, spre, cl_post, spost, pre_r, post_r


def _li_features_robust(
    cand,
    union,
    seg_spans,
    seg_clusters,
    seg_relaxed,
    seg_of_rally,
    tracklets,
    times,
    split,
    dt,
):
    base, cl_pre0, spre0, cl_post0, spost0, pre_r0, post_r0 = _li_primary(
        cand, union, seg_spans, seg_clusters, times, split
    )
    base["li_src"] = "seg" if (spre0 or spost0) else "none"
    base["li_shift"] = 0
    if spre0 and spost0:
        return base
    if not pre_r0 or not post_r0:
        return base
    pred = float(cand["pred"])
    orig = cand.get("orig") or {}
    if float(orig.get("gap_len", 0.0)) >= LI_PATHO_GAP:
        gap_end = float(cand["gap"][1])
    else:
        gap_end = float(orig.get("gap", cand["gap"])[1])
    pre_all = [r for r in union if r[1] <= pred + 2]
    post_from = max(gap_end - 2, pred + LI_POST_DELAY)
    post_all = [r for r in union if r[0] >= post_from]
    pre_wins = [
        pre_all[max(0, len(pre_all) - 3 * (k + 1)) : len(pre_all) - 3 * k if k else len(pre_all)]
        for k in range(LI_MAX_SHIFT + 1)
    ]
    pre_wins = [w for w in pre_wins if w]
    post_wins = [post_all[3 * k : 3 * k + 3] for k in range(LI_MAX_SHIFT + 1)]
    post_wins = [w for w in post_wins if w]

    local_cache = {}

    def local_clusters(rallies):
        key = (rallies[0][0], rallies[-1][0])
        if key not in local_cache:
            strk = _seg_tracklets(tracklets, times, rallies)
            local_cache[key] = _cluster_segment_relaxed(strk, dt, min_dur=LI_LOCAL_MIN_DUR)
        return local_cache[key]

    def resolve(wins):
        for shift, rallies in enumerate(wins):
            touched = sorted({seg_of_rally.get(r[0], -1) for r in rallies} - {-1})
            for stage, cls in (
                ("seg", [c for si in touched for c in seg_clusters[si]]),
                ("segx", [c for si in touched for c in seg_relaxed[si]]),
                ("loc", local_clusters(rallies)),
            ):
                if not cls:
                    continue
                st = _anchor_state_local(cls, rallies, times, split)
                if st and sum(v for _, v in st.values()) >= 2:
                    return cls, st, stage, shift, rallies
        return None

    got_pre = (cl_pre0, spre0, "seg", 0, pre_r0) if spre0 else resolve(pre_wins)
    got_post = (cl_post0, spost0, "seg", 0, post_r0) if spost0 else resolve(post_wins)
    out = dict(base)
    if got_pre is not None:
        out["li_n_pre"] = len(got_pre[1])
        out["li_pre"] = {str(k): list(v) for k, v in got_pre[1].items()}
    if got_post is not None:
        out["li_n_post"] = len(got_post[1])
        out["li_post"] = {str(k): list(v) for k, v in got_post[1].items()}
    if got_pre is None or got_post is None:
        if got_pre is not None or got_post is not None:
            cl_a = got_pre[0] if got_pre else []
            st_a = got_pre[1] if got_pre else {}
            cl_b = got_post[0] if got_post else []
            st_b = got_post[1] if got_post else {}
            m = _match_states(cl_a, st_a, cl_b, st_b)
            out["li_turnover"] = m["turnover"]
        return out
    cl_pre, spre, stage_pre, shift_pre, pre_r = got_pre
    cl_post, spost, stage_post, shift_post, post_r = got_post
    out["li_shift"] = max(shift_pre, shift_post)
    stage_rank = {"seg": 0, "segx": 1, "loc": 2}
    out["li_src"] = stage_pre if stage_rank[stage_pre] >= stage_rank[stage_post] else stage_post
    m = _match_states(cl_pre, spre, cl_post, spost)
    out["li_n_matched"] = len(m["pairs"])
    out["li_swap_cluster"] = m["swap"]
    out["li_turnover"] = m["turnover"]
    out["li_swap_sig"] = m["sig"]
    out["li_sig_margin"] = m["margin"]
    if m["pairs"]:
        ppre, _ = _play_state_local(cl_pre, pre_r, times, split)
        ppost, _ = _play_state_local(cl_post, post_r, times, split)
        mp = [(i, j) for i, j in m["pairs"] if i in ppre and j in ppost]
        out["li_n_play_matched"] = len(mp)
        if mp:
            out["li_swap_play"] = float(np.mean([ppre[i] != ppost[j] for i, j in mp]))
        return out
    raw = _raw_fallback(tracklets, times, pre_r, post_r, split)
    if raw is not None and raw["li_n_matched"] > 0:
        keep = (out["li_seg_pre"], out["li_seg_post"], out["li_shift"])
        out.update(raw)
        out["li_seg_pre"], out["li_seg_post"], out["li_shift"] = keep
        out["li_src"] = "raw"
    return out


def add_local_identity(cand_bundle, rallies_global, rallies_block, times, tracklets, seg_gap=60.0):
    """Attach segment-local identity features (``li_*``) with staged fallback."""
    union = union_rallies(rallies_global, rallies_block)
    dt = float(np.median(np.diff(times)))
    split = _net_split_local(tracklets, times, union)
    segs = _build_segments(union, seg_gap)
    seg_spans = [(a, b) for a, b, _ in segs]
    seg_of_rally = {}
    for si, (_a, _b, rs) in enumerate(segs):
        for r in rs:
            seg_of_rally[float(r[0])] = si
    seg_clusters, seg_relaxed = [], []
    for _si, (_a, _b, rs) in enumerate(segs):
        strk = _seg_tracklets(tracklets, times, rs)
        sel, _ = _cluster_segment(strk, times, dt, rs)
        rel = _cluster_segment_relaxed(strk, dt)
        seg_clusters.append(sel)
        seg_relaxed.append(rel)
    src_cnt = Counter()
    for c in cand_bundle["candidates"]:
        c.update(
            _li_features_robust(
                c,
                union,
                seg_spans,
                seg_clusters,
                seg_relaxed,
                seg_of_rally,
                tracklets,
                times,
                split,
                dt,
            )
        )
        src_cnt[(c["li_src"], c["li_shift"])] += 1
    n_cands = len(cand_bundle["candidates"])
    n_none = sum(1 for c in cand_bundle["candidates"] if c["li_swap_cluster"] is None)
    print(
        f"local-id: segs={len(segs)} li_src/shift={dict(src_cnt)} li_swap_none={n_none}/{n_cands}",
        flush=True,
    )
    return cand_bundle

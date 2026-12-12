"""Torso HSV feature extraction, tracklets, agglomerative clustering, and persistent player IDs."""

import numpy as np

from .config import (
    ASSIGN_PARAMS,
    BLOCK_PARAMS,
    BLOCK_QUAL,
    FRAG_THR,
    GLOBAL_SEL,
    LINK_PARAMS,
    MERGE_THR,
    OVERLAP_DIST_H,
    OVERLAP_FRAMES,
)
from .tracking import estimate_mask, make_accept

H_BINS, S_BINS = 12, 6


def hist_corr(a, b):
    """Pearson correlation between two histograms (returns 0 if either is empty)."""
    if a.sum() <= 0 or b.sum() <= 0:
        return 0.0
    aa = a - a.mean()
    bb = b - b.mean()
    denom = np.sqrt((aa * aa).sum() * (bb * bb).sum())
    return float((aa * bb).sum() / denom) if denom > 0 else 0.0


def _corr_matrix(h_mat):
    hc = h_mat - h_mat.mean(axis=1, keepdims=True)
    norms = np.sqrt((hc * hc).sum(axis=1))
    hn = hc / np.maximum(norms, 1e-12)[:, None]
    return hn @ hn.T


def _corr_vec(h_vec, h_mat):
    hc = h_vec - h_vec.mean()
    hm = h_mat - h_mat.mean(axis=1, keepdims=True)
    nh = np.sqrt((hc * hc).sum())
    nm = np.sqrt((hm * hm).sum(axis=1))
    return (hm @ hc) / np.maximum(nm * nh, 1e-12)


def torso_hist(frame, x1, y1, x2, y2):
    """Extract L1-normalized 12x6 HSV histogram from the central torso region."""
    import cv2

    w, h = x2 - x1, y2 - y1
    if w < 8 or h < 16:
        return None
    cx1 = int(x1 + 0.22 * w)
    cx2 = int(x2 - 0.22 * w)
    cy1 = int(y1 + 0.28 * h)
    cy2 = int(y1 + 0.62 * h)
    if cx2 - cx1 < 3 or cy2 - cy1 < 3:
        return None
    crop = frame[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [H_BINS, S_BINS], [0, 180, 0, 256]).astype(
        np.float32
    ).ravel()
    total = hist.sum()
    if total <= 0:
        return None
    return hist / total


def extract_torso_features(video, det, out_path=None):
    """Extract torso HSV histograms for every YOLO detection in ``det``."""
    import cv2

    boxes, counts, times = det["boxes"], det["counts"], det["times"]
    n_frames, max_b = boxes.shape[0], boxes.shape[1]
    feats = np.zeros((n_frames, max_b, H_BINS * S_BINS), np.float32)
    cap = cv2.VideoCapture(str(video))
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    print(
        f"extract: src_fps={src_fps:.2f} det_frames={n_frames} "
        f"span={times[0]:.0f}-{times[-1]:.0f}s",
        flush=True,
    )
    fi = -1
    for i in range(n_frames):
        target = int(round(float(times[i]) * src_fps))
        while fi < target:
            ok = cap.grab()
            if not ok:
                break
            fi += 1
        ok, frame = cap.retrieve()
        if not ok:
            print(f"  frame {target} retrieve failed at det idx {i}", flush=True)
            continue
        for j in range(int(counts[i])):
            x1, y1, x2, y2, _ = boxes[i, j]
            hh = torso_hist(frame, int(x1), int(y1), int(x2), int(y2))
            if hh is not None:
                feats[i, j] = hh
        if i % 1000 == 0:
            print(f"  {i}/{n_frames} ({times[i]:.0f}s)", flush=True)
    cap.release()
    result = dict(boxes=boxes, counts=counts, times=times, feats=feats)
    if out_path is not None:
        np.savez_compressed(out_path, **result)
    return result


def filter_candidates(feat_data, geom):
    """Filter raw detections by court geometry ``(min_h, y2_min, y2_max)``."""
    boxes, counts, times, feats = (
        feat_data["boxes"],
        feat_data["counts"],
        feat_data["times"],
        feat_data["feats"],
    )
    cands = []
    for i in range(len(times)):
        lst = []
        for j in range(int(counts[i])):
            x1, y1, x2, y2, _ = boxes[i, j]
            h = y2 - y1
            if h >= geom["min_h"] and geom["y2_min"] <= y2 <= geom["y2_max"]:
                lst.append(
                    dict(
                        slot=j,
                        cx=(x1 + x2) / 2,
                        cy=(y1 + y2) / 2,
                        h=float(h),
                        feat=feats[i, j],
                    )
                )
        cands.append(lst)
    return times, cands


def build_tracklets(times, cands):
    """Link frame detections into appearance+proximity tracklets."""
    active = []
    done = []
    for i, lst in enumerate(cands):
        pairs = []
        for ti, tr in enumerate(active):
            a = tr["last"]
            for ci, c in enumerate(lst):
                dist = np.hypot(c["cx"] - a["cx"], c["cy"] - a["cy"])
                ha = (c["h"] + a["h"]) / 2
                if dist > LINK_PARAMS["max_dist_h"] * ha:
                    continue
                hd = 1.0 - hist_corr(a["feat"], c["feat"])
                if hd > LINK_PARAMS["hist_cap"]:
                    continue
                cost = dist / ha + LINK_PARAMS["w_hist"] * hd
                if cost <= LINK_PARAMS["cost_thr"]:
                    pairs.append((cost, ti, ci))
        pairs.sort()
        used_t, used_c = set(), set()
        for _, ti, ci in pairs:
            if ti in used_t or ci in used_c:
                continue
            used_t.add(ti)
            used_c.add(ci)
            tr = active[ti]
            tr["frames"].append(i)
            tr["cands"].append(lst[ci])
            tr["last"] = lst[ci]
            tr["last_i"] = i
        new_active = []
        for ti, tr in enumerate(active):
            if ti in used_t:
                new_active.append(tr)
            else:
                done.append(tr)
        for ci, c in enumerate(lst):
            if ci not in used_c:
                new_active.append(dict(frames=[i], cands=[c], last=c, last_i=i))
        active = new_active
    done.extend(active)
    slim = []
    for tr in done:
        if len(tr["frames"]) < LINK_PARAMS["min_len"]:
            continue
        f_mat = np.stack([c["feat"] for c in tr["cands"]]).astype(np.float32)
        med = np.median(f_mat, axis=0)
        if med.sum() > 0:
            med = med / med.sum()
        slim.append(
            dict(
                frames=np.array(tr["frames"], np.int32),
                cx=np.array([c["cx"] for c in tr["cands"]], np.float32),
                cy=np.array([c["cy"] for c in tr["cands"]], np.float32),
                h=np.array([c["h"] for c in tr["cands"]], np.float32),
                slot=np.array([c["slot"] for c in tr["cands"]], np.int32),
                feat=f_mat,
                hist=med.astype(np.float32),
                t0=float(times[tr["frames"][0]]),
                t1=float(times[tr["frames"][-1]]),
                n=len(tr["frames"]),
            )
        )
    return slim


class TrackletCluster:
    __slots__ = ("members", "hist", "n", "fpos", "fset", "fmin", "fmax")

    def __init__(self, members, hist, n, fpos):
        self.members = members
        self.hist = hist
        self.n = n
        self.fpos = fpos
        self.fset = set(fpos.keys())
        self.fmin = min(self.fset) if self.fset else 0
        self.fmax = max(self.fset) if self.fset else 0


def _clusters_conflict(a, b):
    small, big = (a, b) if len(a.fset) < len(b.fset) else (b, a)
    shared = [f for f in small.fset if f in big.fset]
    if len(shared) <= OVERLAP_FRAMES:
        return False
    ds = []
    for f in shared[:8]:
        for x1, y1, h1 in a.fpos[f]:
            for x2, y2, h2 in b.fpos[f]:
                ds.append(np.hypot(x1 - x2, y1 - y2) / ((h1 + h2) / 2))
    return bool(ds) and np.median(ds) > OVERLAP_DIST_H


def _merge_clusters(a, b):
    hist = (a.hist * a.n + b.hist * b.n) / (a.n + b.n)
    fpos = dict(a.fpos)
    for f, ps in b.fpos.items():
        fpos.setdefault(f, []).extend(ps)
    return TrackletCluster(a.members + b.members, hist, a.n + b.n, fpos)


def agglomerative(tracklets, merge_thr=MERGE_THR, frag_thr=FRAG_THR):
    """Agglomerative appearance clustering with cannot-link overlap & fragment merge."""
    h_mat = np.stack([tr["hist"] for tr in tracklets]).astype(np.float64)
    dist_mat = 1.0 - _corr_matrix(h_mat)
    np.fill_diagonal(dist_mat, np.inf)
    clus = []
    for k, tr in enumerate(tracklets):
        fpos = {
            int(f): [(float(tr["cx"][m]), float(tr["cy"][m]), float(tr["h"][m]))]
            for m, f in enumerate(tr["frames"])
        }
        clus.append(TrackletCluster([k], h_mat[k].copy(), int(tr["n"]), fpos))
    blocked = set()
    while True:
        i, j = np.unravel_index(np.argmin(dist_mat), dist_mat.shape)
        if not np.isfinite(dist_mat[i, j]) or dist_mat[i, j] >= merge_thr:
            break
        if (i, j) in blocked or _clusters_conflict(clus[i], clus[j]):
            dist_mat[i, j] = dist_mat[j, i] = np.inf
            blocked.add((i, j))
            continue
        clus[i] = _merge_clusters(clus[i], clus[j])
        clus.pop(j)
        dist_mat = np.delete(np.delete(dist_mat, j, axis=0), j, axis=1)
        hc = np.stack([c.hist for c in clus])
        row = 1.0 - _corr_vec(clus[i].hist, hc)
        row[i] = np.inf
        dist_mat[i, :] = row
        dist_mat[:, i] = row
    changed = True
    while changed:
        changed = False
        pairs = []
        for i in range(len(clus)):
            for j in range(i + 1, len(clus)):
                a, b = clus[i], clus[j]
                span_ov = (min(a.fmax, b.fmax) - max(a.fmin, b.fmin) + 1) / max(
                    1, min(a.fmax - a.fmin, b.fmax - b.fmin) + 1
                )
                if span_ov <= 0.5:
                    continue
                shared = len(a.fset & b.fset)
                cooc = shared / max(1, min(len(a.fset), len(b.fset)))
                if cooc >= 0.03:
                    continue
                d = 1.0 - float(_corr_vec(a.hist, b.hist[None])[0])
                if d < frag_thr:
                    pairs.append((d, i, j))
        pairs.sort()
        used = set()
        for _, i, j in pairs:
            if i in used or j in used:
                continue
            if _clusters_conflict(clus[i], clus[j]):
                continue
            clus[i] = _merge_clusters(clus[i], clus[j])
            used.add(i)
            used.add(j)
            clus[j] = None
            changed = True
        clus = [c for c in clus if c is not None]
    return clus


def compute_global_clusters(times, tracklets, base_tracks):
    """Cluster all tracklets globally and compute court/motion statistics."""
    mask, _ = estimate_mask(base_tracks, 0.85)
    accept = make_accept(mask)
    clus = agglomerative(tracklets, MERGE_THR, FRAG_THR)
    dt = float(np.median(np.diff(times)))
    stats = []
    for cid, c in enumerate(clus):
        hs = []
        steps, allx, ally = [], [], []
        for mi in c.members:
            tr = tracklets[mi]
            hs.extend(float(x) for x in tr["h"])
            if len(tr["frames"]) > 1:
                dsp = (
                    np.hypot(np.diff(tr["cx"]), np.diff(tr["cy"]))
                    / ((tr["h"][:-1] + tr["h"][1:]) / 2)
                    / dt
                )
                steps.extend(float(x) for x in dsp)
            allx.extend(float(x) for x in tr["cx"])
            ally.extend(float(x) for x in tr["cy"])
        n_fr = len(c.fset)
        court_frames = sorted(
            f for f, ps in c.fpos.items() if any(accept(x, y) for x, y, _ in ps)
        )
        n_court = len(court_frames)
        mem_d = [
            1.0 - float(_corr_vec(tracklets[mi]["hist"].astype(np.float64), c.hist[None])[0])
            for mi in c.members
        ]
        mem_w = [tracklets[mi]["n"] for mi in c.members]
        purity = float(np.average(mem_d, weights=mem_w)) if mem_w else 1.0
        stats.append(
            dict(
                id=cid,
                n_tracklets=len(c.members),
                dur_sec=n_fr * dt,
                court_sec=n_court * dt,
                med_h=float(np.median(hs)) if hs else 0.0,
                purity=purity,
                mean_speed=float(np.mean(steps)) if steps else 0.0,
                spread=float(np.std(allx) + np.std(ally)) if allx else 0.0,
                t0=float(times[c.fmin]),
                t1=float(times[c.fmax]),
                hist=c.hist.astype(np.float32),
                court_frames=court_frames,
            )
        )
    stats.sort(key=lambda s: -s["court_sec"])
    for rank, s in enumerate(stats):
        s["rank"] = rank
    cents = {s["id"]: s["hist"] for s in stats}
    return stats, cents, dt


def select_global_players(cluster_stats):
    """Select top-K active player clusters across the full video."""
    sel = [
        s
        for s in cluster_stats
        if s["court_sec"] >= GLOBAL_SEL["court_min"]
        and s["mean_speed"] >= GLOBAL_SEL["spd_min"]
        and s["spread"] >= GLOBAL_SEL["spread_min"]
    ]
    sel = sorted(sel, key=lambda s: -s["court_sec"])[: GLOBAL_SEL["kmax"]]
    return [s["id"] for s in sel]


def blocks_from_rallies(rallies, dur):
    """Partition timeline into temporal blocks separated by gaps >= 60s."""
    cuts = [0.0]
    for (_, b1), (a2, _) in zip(rallies[:-1], rallies[1:]):
        if a2 - b1 >= BLOCK_PARAMS["gap"]:
            cuts.append((b1 + a2) / 2)
    cuts.append(dur)
    blocks = [[cuts[i], cuts[i + 1]] for i in range(len(cuts) - 1)]
    merged = []
    for b in blocks:
        if merged and b[1] - b[0] < BLOCK_PARAMS["min_block"]:
            merged[-1][1] = b[1]
        else:
            merged.append(list(b))
    if len(merged) >= 2 and merged[-1][1] - merged[-1][0] < BLOCK_PARAMS["min_block"]:
        merged[-2][1] = merged[-1][1]
        merged.pop()
    return [tuple(b) for b in merged]


def select_block_players(times, cluster_stats, base_rallies, dt):
    """Select player clusters per temporal block and take their union."""
    dur = float(times[-1])
    blocks = blocks_from_rallies(base_rallies, dur)
    qual = [
        c
        for c in cluster_stats
        if c["mean_speed"] >= BLOCK_QUAL["spd_min"] and c["spread"] >= BLOCK_QUAL["spread_min"]
    ]
    union = []
    for b0, b1 in blocks:
        cand = []
        for c in qual:
            sec = sum(1 for f in c["court_frames"] if b0 <= times[f] < b1) * dt
            if sec >= BLOCK_PARAMS["court_min"]:
                cand.append((c["id"], sec))
        cand.sort(key=lambda x: -x[1])
        for cid, _ in cand[: BLOCK_PARAMS["kmax"]]:
            if cid not in union:
                union.append(cid)
    total = {c["id"]: c["court_sec"] for c in cluster_stats}
    union.sort(key=lambda cid: -total[cid])
    return union, blocks


def assign_tracks(times, cands, sel_ids, cents):
    """Assign detections to persistent player tracks via appearance + position memory."""
    n_frames = len(times)
    n_players = len(sel_ids)
    cent_list = [np.asarray(cents[cid], np.float32) for cid in sel_ids]
    tracks = np.full((n_players, n_frames, 4), np.nan)
    last_pos = [None] * n_players
    last_h = [0.0] * n_players
    det_label = np.full((n_frames, 64), -1, np.int32)
    n_cand = np.zeros(n_frames, np.int32)
    for i in range(n_frames):
        lst = cands[i]
        n_cand[i] = len(lst)
        triples = []
        for k in range(n_players):
            for ci, c in enumerate(lst):
                corr = hist_corr(cent_list[k], c["feat"])
                if corr < ASSIGN_PARAMS["corr_min"]:
                    continue
                score = corr
                if (
                    last_pos[k] is not None
                    and times[i] - last_pos[k][2] <= ASSIGN_PARAMS["pos_memory_sec"]
                ):
                    d = np.hypot(c["cx"] - last_pos[k][0], c["cy"] - last_pos[k][1]) / c["h"]
                    score -= ASSIGN_PARAMS["pos_w"] * min(d, ASSIGN_PARAMS["pos_cap"])
                triples.append((score, k, ci))
        triples.sort(reverse=True)
        used_k, used_c = set(), set()
        for _, k, ci in triples:
            if k in used_k or ci in used_c:
                continue
            used_k.add(k)
            used_c.add(ci)
            c = lst[ci]
            tracks[k, i] = [c["cx"], c["cy"], c["h"], 1]
            last_pos[k] = (c["cx"], c["cy"], float(times[i]))
            last_h[k] = c["h"]
            det_label[i, ci] = k
        for k in range(n_players):
            if k not in used_k and last_pos[k] is not None:
                tracks[k, i] = [last_pos[k][0], last_pos[k][1], last_h[k], 0]
    return tracks, det_label, n_cand

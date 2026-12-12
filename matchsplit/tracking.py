"""Baseline 2-player tracking, speed series, burst rallies, court mask, and evaluation."""

import numpy as np

from .config import L1_PARAMS, MASK_PARAMS

GRID_W, GRID_H = 32, 18
FRAME_W, FRAME_H = 640.0, 360.0


def track_players(
    det,
    min_h,
    y2_min,
    y2_max,
    max_dist=90.0,
    coast=4,
    accept=None,
    reinit_accept=None,
):
    """Track 2 players as ``(cx, cy, h, present)`` over all frames."""
    boxes, counts, times = det["boxes"], det["counts"], det["times"]
    n_frames = len(times)
    tracks = np.full((2, n_frames, 4), np.nan)
    state = [None, None]
    for i in range(n_frames):
        cands = []
        for j in range(int(counts[i])):
            x1, y1, x2, y2, _ = boxes[i, j]
            h = y2 - y1
            if h >= min_h and y2_min <= y2 <= y2_max:
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                if accept is not None and not accept(cx, cy):
                    continue
                cands.append((cx, cy, h))
        if state[0] is None or state[1] is None:
            big = sorted(cands, key=lambda c: -c[2])
            if reinit_accept is not None and (state[0] is None and state[1] is None):
                big = [c for c in big if reinit_accept(c[0], c[1])]
            chosen = []
            for c in big:
                if all(abs(c[0] - o[0]) + abs(c[1] - o[1]) > 40 for o in chosen):
                    chosen.append(c)
                if len(chosen) == 2:
                    break
            if len(chosen) == 2 and (state[0] is None and state[1] is None):
                state = [(c[0], c[1], c[2], i) for c in chosen]
                for k in range(2):
                    tracks[k, i] = [state[k][0], state[k][1], state[k][2], 1]
                continue
        used = set()
        for k in range(2):
            if state[k] is None:
                continue
            px, py, ph, last = state[k]
            if i - last > coast:
                state[k] = None
                continue
            best, bd = None, 1e18
            for ci, c in enumerate(cands):
                if ci in used:
                    continue
                d = (c[0] - px) ** 2 + (c[1] - py) ** 2
                if d < bd:
                    bd, best = d, ci
            if best is not None and bd < max_dist**2:
                c = cands[best]
                used.add(best)
                state[k] = (c[0], c[1], c[2], i)
                tracks[k, i] = [c[0], c[1], c[2], 1]
            else:
                tracks[k, i] = [px, py, ph, 0]
        if (state[0] is None) != (state[1] is None):
            alive = 0 if state[0] is not None else 1
            big = [
                c
                for c in sorted(cands, key=lambda c: -c[2])
                if abs(c[0] - state[alive][0]) + abs(c[1] - state[alive][1]) > 40
                and (reinit_accept is None or reinit_accept(c[0], c[1]))
            ]
            if big:
                c = big[0]
                state[1 - alive] = (c[0], c[1], c[2], i)
                tracks[1 - alive, i] = [c[0], c[1], c[2], 1]
    return times, tracks


def speed_series(times, tracks):
    """Per-track center speed in heights/sec (linearly interpolated across gaps)."""
    n_frames = len(times)
    dt = np.median(np.diff(times))
    spd = np.full((2, n_frames), np.nan)
    for k in range(2):
        cx, cy, h, pres = tracks[k, :, 0], tracks[k, :, 1], tracks[k, :, 2], tracks[k, :, 3]
        idx = np.where(pres > 0)[0]
        for a, b in zip(idx[:-1], idx[1:]):
            if b - a <= 3:
                v = np.hypot(cx[b] - cx[a], cy[b] - cy[a]) / ((b - a) * dt) / ((h[a] + h[b]) / 2)
                spd[k, a:b] = v
        nans = np.isnan(spd[k])
        if nans.any() and (~nans).sum() > 2:
            spd[k, nans] = np.interp(times[nans], times[~nans], spd[k, ~nans])
    return spd


def speed_series_k(times, tracks):
    """Per-track speed for K persistent tracks (absent frames = 0, no long interpolation)."""
    n_tracks, n_frames = tracks.shape[0], len(times)
    dt = float(np.median(np.diff(times)))
    spd = np.zeros((n_tracks, n_frames))
    for k in range(n_tracks):
        cx, cy, h, pres = tracks[k, :, 0], tracks[k, :, 1], tracks[k, :, 2], tracks[k, :, 3]
        idx = np.where(pres > 0)[0]
        vals = np.full(n_frames, np.nan)
        for a, b in zip(idx[:-1], idx[1:]):
            if b - a <= 6:
                v = np.hypot(cx[b] - cx[a], cy[b] - cy[a]) / ((b - a) * dt) / ((h[a] + h[b]) / 2)
                vals[a:b] = v
        spd[k] = np.where(np.isnan(vals), 0.0, vals)
    return spd


def smooth(x, k):
    if k <= 1:
        return x
    pad = k // 2
    xp = np.pad(x, pad, mode="edge")
    return np.convolve(xp, np.ones(k) / k, mode="valid")


def rallies_burst(times, spd, act_v=0.55, gap=2.2, min_rally=1.8, smooth_k=3):
    """Cluster frames where max player speed exceeds ``act_v`` into rally intervals."""
    dt = times[1] - times[0]
    act = smooth(np.nanmax(spd, axis=0), smooth_k)
    on = act > act_v
    runs = []
    st = None
    for i, v in enumerate(on):
        if v and st is None:
            st = i
        elif not v and st is not None:
            runs.append([st, i])
            st = None
    if st is not None:
        runs.append([st, len(on)])
    if not runs:
        return []
    merged = [runs[0]]
    for r in runs[1:]:
        if (r[0] - merged[-1][1]) * dt <= gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    return [
        (float(times[a]), float(times[min(b, len(times) - 1)]))
        for a, b in merged
        if (b - a) * dt >= min_rally
    ]


def estimate_mask(tracks, cover=0.85):
    """Estimate primary court region from pooled track center heatmap."""
    pooled = np.zeros((GRID_H, GRID_W))
    for k in range(2):
        pres = tracks[k, :, 3] > 0
        cx, cy = tracks[k, pres, 0], tracks[k, pres, 1]
        gx = np.clip((cx / FRAME_W * GRID_W).astype(int), 0, GRID_W - 1)
        gy = np.clip((cy / FRAME_H * GRID_H).astype(int), 0, GRID_H - 1)
        np.add.at(pooled, (gy, gx), 1)
    flat = np.sort(pooled.ravel())[::-1]
    if flat.sum() == 0:
        return np.ones((GRID_H, GRID_W), dtype=bool), pooled
    cum = np.cumsum(flat)
    n = int(np.searchsorted(cum, cover * flat.sum())) + 1
    thr = flat[min(n - 1, len(flat) - 1)]
    mask = pooled >= max(thr, 1)
    dilated = mask.copy()
    dilated[1:, :] |= mask[:-1, :]
    dilated[:-1, :] |= mask[1:, :]
    dilated[:, 1:] |= mask[:, :-1]
    dilated[:, :-1] |= mask[:, 1:]
    return dilated, pooled


def make_accept(mask):
    def accept(cx, cy):
        gx = min(GRID_W - 1, max(0, int(cx / FRAME_W * GRID_W)))
        gy = min(GRID_H - 1, max(0, int(cy / FRAME_H * GRID_H)))
        return bool(mask[gy, gx])

    return accept


def baseline_rallies(det, geom, mask_params=MASK_PARAMS):
    """Run baseline 2-player tracker and return ``(times, tracks, rallies)``."""
    times, tr_a = track_players(det, geom["min_h"], geom["y2_min"], geom["y2_max"])
    if mask_params["mask_mode"] == "none":
        tr_b = tr_a
    else:
        mask, _ = estimate_mask(tr_a, mask_params["cover"])
        acc = make_accept(mask)
        if mask_params["mask_mode"] == "hard":
            _, tr_b = track_players(det, geom["min_h"], geom["y2_min"], geom["y2_max"], accept=acc)
        else:
            _, tr_b = track_players(
                det, geom["min_h"], geom["y2_min"], geom["y2_max"], reinit_accept=acc
            )
    spd = speed_series(times, tr_b)
    rallies = rallies_burst(
        times, spd, L1_PARAMS["act_v"], L1_PARAMS["gap"], L1_PARAMS["min_rally"], L1_PARAMS["smooth_k"]
    )
    return times, tr_b, rallies


def build_regions(rallies, dur, p):
    """Detect low-activity spans where smoothed rally coverage stays below ``thr``."""
    act = np.zeros(int(dur) + 1)
    for a, b in rallies:
        act[int(a) : int(b) + 1] = 1
    sm = np.convolve(act, np.ones(p["win"]) / p["win"], mode="same")
    low = sm < p["thr"]
    regs = []
    st = None
    for i, v in enumerate(low):
        if v and st is None:
            st = i
        elif not v and st is not None:
            if i - st >= p["min_len"]:
                regs.append((st, i))
            st = None
    if st is not None and len(low) - st >= p["min_len"]:
        regs.append((st, len(low)))
    return regs


def walk_back(rallies, idx, p):
    """Walk backward from a long segment to the preceding substantive rally end."""
    j = idx - 1
    while j >= 0:
        a, b = rallies[j]
        if b - a >= p["walk_seg"]:
            return b
        if j == 0:
            return a
        gap = a - rallies[j - 1][1]
        if gap >= p["walk_gap"]:
            return b
        j -= 1
    return rallies[0][0]


def evaluate_boundaries(preds, gt_bounds, tol=30):
    """Evaluate predicted boundaries against ground truth within ``±tol`` seconds."""
    hit = {}
    fps = []
    for t, _g, reason in preds:
        matches = [b for b in gt_bounds if abs(t - b) <= tol]
        if matches:
            hit[matches[0]] = (t, reason)
        else:
            fps.append((t, reason))
    tp = len(hit)
    prec = tp / len(preds) if preds else 0.0
    rec = tp / len(gt_bounds) if gt_bounds else 0.0
    return tp, fps, hit, prec, rec

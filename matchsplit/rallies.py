"""Identity-filtered Layer 1 rallies, joint-activity signals, and union rallies."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .config import JOINT_PARAMS, L1_PARAMS
from .identity import hist_corr
from .tracking import rallies_burst, speed_series, speed_series_k


def filtered_rallies(times, base_tracks, cands, cents, player_ids):
    """Zero out baseline speed on samples assigned to non-player clusters, then burst-segment."""
    player_set = set(player_ids)
    all_ids = sorted(cents.keys())
    spd = speed_series(times, base_tracks)
    spd_f = spd.copy()
    n_frames = len(times)
    n_zero = 0
    n_tot = 0
    for k in range(2):
        for i in range(n_frames):
            if not (base_tracks[k, i, 3] > 0):
                continue
            cx, cy = base_tracks[k, i, 0], base_tracks[k, i, 1]
            bl, bd = -1, 1e9
            for c in cands[i]:
                d = (c["cx"] - cx) ** 2 + (c["cy"] - cy) ** 2
                if d < bd:
                    bd = d
                    best, bc = -1, 0.5
                    for cid in all_ids:
                        r = hist_corr(cents[cid], c["feat"])
                        if r > bc:
                            bc, best = r, cid
                    bl = best
            n_tot += 1
            if bd <= 25**2 and bl >= 0 and bl not in player_set:
                spd_f[k, i] = 0.0
                n_zero += 1
    rallies_f = rallies_burst(
        times,
        spd_f,
        L1_PARAMS["act_v"],
        L1_PARAMS["gap"],
        L1_PARAMS["min_rally"],
        L1_PARAMS["smooth_k"],
    )
    return rallies_f, n_zero, n_tot


def home_centers(times, tracks, rallies):
    """Estimate the two court-side home centers via 2-means on in-rally positions."""
    pres = tracks[:, :, 3] > 0
    mask = np.zeros(len(times), bool)
    for a, b in rallies:
        mask |= (times >= a) & (times <= b)
    pts = np.concatenate([tracks[k, mask & pres[k], :2] for k in range(tracks.shape[0])])
    centers = np.array([np.percentile(pts, 25, axis=0), np.percentile(pts, 75, axis=0)])
    for _ in range(100):
        dd = ((pts[:, None, :] - centers[None]) ** 2).sum(axis=2)
        lab = dd.argmin(axis=1)
        new_c = np.array(
            [pts[lab == s].mean(axis=0) if (lab == s).any() else centers[s] for s in range(2)]
        )
        if np.allclose(new_c, centers):
            break
        centers = new_c
    return centers


def _winmax(x, wf):
    if wf <= 1:
        return x
    pad = wf // 2
    xp = np.pad(x, pad, mode="edge")
    return sliding_window_view(xp, wf).max(axis=1)[: len(x)]


def joint_signal(times, tracks, centers, win=JOINT_PARAMS["win"]):
    """Compute bilateral joint-activity signal: min of windowed max speeds across both sides."""
    spd = speed_series_k(times, tracks)
    pres = tracks[:, :, 3] > 0
    pos = tracks[:, :, :2]
    dist = ((pos[:, :, None, :] - centers[None, None]) ** 2).sum(axis=3)
    side_of = dist.argmin(axis=2)
    side_spd = np.zeros((2, len(times)))
    for s in range(2):
        m = pres & (side_of == s)
        side_spd[s] = np.where(m, spd, -1.0).max(axis=0)
    side_spd[side_spd < 0] = 0.0
    dt = float(np.median(np.diff(times)))
    wf = int(round(win / dt)) | 1
    joint = np.minimum(_winmax(side_spd[0], wf), _winmax(side_spd[1], wf))
    return joint, side_spd, spd


def union_rallies(rallies_a, rallies_b):
    """Merge overlapping rally intervals from two L1 passes."""
    intervals = sorted([tuple(map(float, r)) for r in rallies_a] + [tuple(map(float, r)) for r in rallies_b])
    out = []
    for a, b in intervals:
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out

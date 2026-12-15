"""Detect recurring wide shots when the camera actually changes.

The input is a list of tiny RGB thumbnails from the same frames as pose
inference. No score overlay, court colour or video-specific timing is used.
"""

import numpy as np

from .boundary import _groups, trim_spans
from .pose import FPS


def _prep_thumbs(thumbnails):
    arr = np.asarray(thumbnails, dtype=np.float32)
    if arr.ndim == 4:
        return arr.reshape(len(arr), -1, arr.shape[-1])
    return arr.reshape(len(arr), -1)


def _pixel_diff(x, ref):
    """80th-percentile per-pixel RGB L1 diff: resilient to LED ad boards and score banners."""
    if x.ndim == 3:
        return np.percentile(np.abs(x - ref).mean(axis=-1), 80, axis=1)
    return np.abs(x - ref).mean(axis=1)


def camera_clusters(thumbnails, max_clusters=4):
    """Return recurring static-camera shot lists separated by hard cuts."""
    if thumbnails is None or len(thumbnails) < FPS * 10:
        return []
    x = _prep_thumbs(thumbnails)
    n = len(x)
    x_flat = x.reshape(n, -1)
    change = np.abs(np.diff(x_flat, axis=0)).mean(axis=1)
    # Bounded uniform sample across the entire recording (covers long broadcasts with breaks).
    sample = x[np.linspace(0, n - 1, min(n, 220), dtype=int)]
    remaining = np.ones(len(sample), dtype=bool)
    clusters = []
    for _ in range(max_clusters):
        idxs = np.flatnonzero(remaining)
        if len(idxs) < 4:
            break
        sub = sample[idxs]
        neighbors = np.array([np.sum(_pixel_diff(sub, row) < 7) for row in sub])
        if neighbors.max() < max(4, 0.08 * len(sample)):
            break
        reference = sub[neighbors.argmax()]
        remaining[_pixel_diff(sample, reference) < 11] = False
        same = _pixel_diff(x, reference) < 7
        if same.mean() > 0.93:
            return []
        bounds = np.flatnonzero(np.diff(np.r_[0, same, 0])).reshape(-1, 2)
        shots = []
        switches = 0
        for start, stop in bounds:
            if stop - start < 2 * FPS:
                continue
            if start:
                lo = max(0, start - 4)
                step_in = max(
                    float(change[start - 1]),
                    float(np.abs(x_flat[start] - x_flat[lo]).mean()),
                )
                if step_in < 11:
                    continue
            if stop < n:
                hi = min(n - 1, stop + 3)
                step_out = max(
                    float(change[stop - 1]),
                    float(np.abs(x_flat[hi] - x_flat[stop - 1]).mean()),
                )
                if step_out < 11:
                    continue
            switches += int(start > 0) + int(stop < n)
            shots.append((int(start), int(stop)))
        min_cov = 0.08 if len(shots) >= 2 else 0.25
        if switches >= 2 and sum(j - i for i, j in shots) >= min_cov * n:
            clusters.append(shots)
    return clusters


def wide_shots(thumbnails):
    clusters = camera_clusters(thumbnails, max_clusters=1)
    return clusters[0] if clusters else []


def select_shots(thumbnails, score, *, clusters=None):
    """Pick the static camera cluster with the strongest on-court play evidence."""
    if clusters is None:
        clusters = camera_clusters(thumbnails)
    if not clusters:
        return []
    best, best_key = [], (-1.0, -1)
    for shots in clusters:
        energy = sum(
            float(np.maximum(0.0, score[l:r] - 0.45).sum()) for l, r in shots
        )
        cov = sum(r - l for l, r in shots)
        key = (energy, cov)
        if key > best_key:
            best, best_key = shots, key
    return best


def court_play(
    thumbnails,
    score,
    spans,
    duration,
    before,
    after,
    cut_before=-0.1,
    cut_after=-0.1,
    *,
    shots=None,
    boundary=None,
):
    """Reject off-angle replays and trim in-shot broadcast waiting/walking."""
    if shots is None:
        shots = select_shots(thumbnails, score)
    if not shots:
        return spans
    n = len(thumbnails)
    result = []
    total_active = 0
    for left, right in shots:
        active = np.flatnonzero(score[left:right] > 0.18)
        peak = float(np.max(score[left:right])) if right > left else 0.0
        min_active = 3 if peak >= 0.50 else FPS
        if len(active) < min_active or peak < 0.42:
            continue
        total_active += len(active)
        # Split on sustained inactivity instead of isolated misses such as clears.
        for run in np.split(active, np.flatnonzero(np.diff(active) > FPS * 5) + 1):
            rpeak = float(score[left + run].max())
            rmin = 3 if rpeak >= 0.50 else FPS
            if len(run) < rmin or rpeak < 0.42:
                continue
            a = (left + int(run[0])) / FPS
            b = (left + int(run[-1]) + 1) / FPS
            start = left / FPS if a - left / FPS < 5.5 else a
            end = right / FPS if right / FPS - b < 3 else b
            lo = max(0.0, left / FPS - cut_before) if left > 0 else 0.0
            hi = min(duration, right / FPS + cut_after) if right < n else duration
            start = max(lo, start - before)
            end = min(hi, end + after)
            if boundary is not None:
                p_start, p_end, all_frozen, all_walk, max_arms, pickup_bow, all_still = (
                    boundary
                )
                # Snip leading hip-stillness waiting (e.g. doubles pre-serve formation)
                # even when static wide receiving stance elevates p_end >= 0.55.
                i0 = max(0, int(round(start * FPS)))
                j0 = min(n, int(round(end * FPS)))
                # Reject brief pure walking / court-mopping or motionless waiting wide shots with dropped arms.
                if (
                    j0 - i0 >= 8
                    and (end - start) <= 5.5
                    and (
                        float(all_walk[i0:j0].mean()) >= 0.65
                        or float(all_still[i0:j0].mean()) >= 0.85
                    )
                    and float(max_arms[i0:j0].max(initial=-0.3)) < -0.05
                ):
                    continue
                for sg in _groups(np.flatnonzero(all_still[i0:j0] > 0.5), 1):
                    if len(sg) < 5:
                        continue
                    s_st, s_en = int(sg[0]), int(sg[-1]) + 1
                    if (
                        s_st <= 15
                        and s_en <= 50
                        and (j0 - i0) - s_en >= 8
                        and float(p_start[i0 + s_en : j0].max(initial=0.0)) > 0.80
                    ):
                        start = max(lo, (i0 + s_en) / FPS - 1.05)
                        break
                ps_eff = p_start * (1.0 - 0.65 * all_still)
                pe_eff = np.where(score < 0.35, p_end * 0.55, p_end)
                frozen_eff = np.maximum(all_frozen, all_still)
                trimmed = trim_spans(
                    [(round(start, 3), round(end, 3))],
                    [0.0],
                    ps_eff,
                    pe_eff,
                    frozen_eff,
                    all_walk,
                    duration,
                    max_arms=max_arms,
                    pickup_bow=pickup_bow,
                    th_s=0.55,
                    th_e=0.55,
                    pad_l=1.05,
                    pad_r=0.80,
                )
                start = max(lo, trimmed[0][0])
                end = min(hi, trimmed[0][1])
                ti0 = max(0, int(round(start * FPS)))
                tj0 = min(n, int(round(end * FPS)))
                if (
                    tj0 - ti0 >= 6
                    and (end - start) <= 4.5
                    and float(all_still[ti0:tj0].mean()) >= 0.85
                    and float(max_arms[ti0:tj0].max(initial=-0.3)) < -0.05
                ):
                    continue
            if result and start <= result[-1][1] + 1.0:
                start = result.pop()[0]
            result.append((round(start, 3), round(end, 3)))
    if total_active < 0.15 * sum(j - i for i, j in shots) or not result:
        return spans
    return result

"""Detect recurring wide shots when the camera actually changes.

The input is a list of tiny RGB thumbnails from the same frames as pose
inference. No score overlay, court colour or video-specific timing is used.
"""

import numpy as np

from .pose import FPS


def wide_shots(thumbnails):
    if thumbnails is None or len(thumbnails) < FPS * 10:
        return []
    x = np.asarray(thumbnails, dtype=np.float32).reshape(len(thumbnails), -1)
    # Use a bounded sample for the most frequent background, not a time average
    # that could mix completely different cameras.
    step = max(1, len(x) // 90)
    sample = x[::step][:100]
    neighbors = np.array(
        [np.sum(np.abs(sample - row).mean(axis=1) < 7) for row in sample]
    )
    if neighbors.max() < 0.25 * len(sample):
        return []
    reference = sample[neighbors.argmax()]
    same = np.abs(x - reference).mean(axis=1) < 7
    if same.mean() > 0.93:
        return []
    change = np.abs(np.diff(x, axis=0)).mean(axis=1)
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
                float(np.abs(x[start] - x[lo]).mean()),
            )
            if step_in < 11:
                continue
        if stop < len(x):
            hi = min(len(x) - 1, stop + 3)
            step_out = max(
                float(change[stop - 1]),
                float(np.abs(x[hi] - x[stop - 1]).mean()),
            )
            if step_out < 11:
                continue
        switches += int(start > 0) + int(stop < len(x))
        shots.append((int(start), int(stop)))
    if switches < 2 or sum(j - i for i, j in shots) < 0.25 * len(x):
        return []
    return shots


def court_play(
    thumbnails, score, spans, duration, before, after, cut_before=0.7, cut_after=0.0
):
    """Reject off-angle replays only with corroborating on-court play."""
    shots = wide_shots(thumbnails)
    if not shots:
        return spans
    n = len(thumbnails)
    result = []
    total_active = 0
    for left, right in shots:
        active = np.flatnonzero(score[left:right] > 0.18)
        if len(active) < FPS or np.max(score[left:right]) < 0.42:
            continue
        total_active += len(active)
        # A camera switch often cuts precisely to a serve or away at the point.
        # Split on sustained inactivity instead of isolated misses such as clears.
        for run in np.split(active, np.flatnonzero(np.diff(active) > FPS * 5) + 1):
            if len(run) < FPS or score[left + run].max() < 0.42:
                continue
            a = (left + int(run[0])) / FPS
            b = (left + int(run[-1]) + 1) / FPS
            start = left / FPS if a - left / FPS < 5.5 else a
            end = right / FPS if right / FPS - b < 3 else b
            lo = max(0.0, left / FPS - cut_before) if left > 0 else 0.0
            hi = min(duration, right / FPS + cut_after) if right < n else duration
            start = max(lo, start - before)
            end = min(hi, end + after)
            if result and start <= result[-1][1] + 0.5:
                start = result.pop()[0]
            result.append((round(start, 3), round(end, 3)))
    if total_active < 0.15 * sum(j - i for i, j in shots) or not result:
        return spans
    return result

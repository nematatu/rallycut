"""Estimate play from body-relative movements. All coordinates are letterboxed."""

import numpy as np

from .pose import FPS
from .scenes import court_play


def athletes(frame):
    for row in frame:
        x, y, _w, h, _conf = row[:5]
        if not (32 < h < 340 and 85 < x < 555 and 170 < y < 480):
            continue
        p = row[5:].reshape(17, 3)
        if min(p[11:13, 2].mean(), p[15:, 2].mean()) < 0.42:
            continue
        shoulder, hip, _knee, foot = (p[j : j + 2, :2].mean(0) for j in (5, 11, 13, 15))
        torso = hip[1] - shoulder[1]
        if torso < 0.10 * h or foot[1] < hip[1] + 0.2 * h:
            continue
        size = max(0.82 * h, 1.17 * (foot[1] - shoulder[1]))
        yield size, hip, p


def movements(frames):
    previous = []
    for frame in frames:
        players = sorted(athletes(frame), key=lambda a: -a[0])[:4]
        features = []
        for h, pos, p in players:
            if h < 0.36 * players[0][0]:
                continue
            wide = np.linalg.norm(p[15, :2] - p[16, :2]) / h
            knees = abs(p[13, 0] - p[14, 0]) / h
            arms = max(
                [(p[i - 4, 1] - p[i, 1]) / h for i in (9, 10) if p[i, 2] > 0.4],
                default=-0.3,
            )
            speed = 0
            if previous:
                distance = min(
                    np.linalg.norm(old - pos) / h + 0.18 * abs(H / h - 1)
                    for H, old, _ in previous
                )
                if distance < 0.48:
                    speed = distance * FPS
            features.append((wide, knees, arms, speed))
        previous = players
        yield np.array(features).reshape(-1, 4)


def signals(frames):
    result = []
    wrists = []
    for features in movements(frames):
        wide, knees, arms, speed = features.T
        stance = np.clip((wide + 0.65 * knees - 0.38) * 3, 0, 1)
        burst = np.clip((speed - 0.55) * 1.6, 0, 1)
        swing = np.clip((arms + 0.1) * 3, 0, 1)
        score = 0.65 * stance + 0.22 * swing + 0.42 * burst
        wrists.append(arms.max(initial=-0.3))
        best = sorted(score, reverse=True)
        result.append(sum(best[:2]))
    return np.array(result), np.array(wrists)


def groups(indices, gap):
    if len(indices):
        yield from np.split(indices, np.flatnonzero(np.diff(indices) > gap) + 1)


def detect(frames, impacts, duration, before=1.0, after=0.7, *, thumbnails=None):
    if not frames:
        return []
    raw, wrists = signals(frames)
    if np.ptp(raw) < 1e-5:  # static image, including a frozen active pose
        return []
    support = np.convolve(impacts, [0.5, 1, 0.5], mode="full")[1:-1].clip(0, 1)
    score = raw + 0.23 * support * (raw > 0.1)
    smooth = np.convolve(score, np.ones(5) / 5, mode="full")[2:-2]
    threshold = np.clip(0.4 * np.percentile(smooth, 95), 0.28, 0.55)
    # Trust isolated attacks only if this recording has a clear association
    # between impact sounds and fast movements (no music / crowded gym).
    moving = impacts[raw > 0.45]
    idle = impacts[raw < 0.1]
    clear = (
        len(moving) >= 30
        and len(idle) >= 50
        and np.mean(moving > 0.8) > max(0.12, 3 * np.mean(idle > 0.8))
    )
    instant = (raw > 0.4) & (impacts > 0.8) & clear
    # A quiet, stationary setup followed by a raised racket and sudden
    # footwork can identify a short point even without a usable microphone.
    quiet = not np.any(impacts)
    if quiet:
        for i in np.flatnonzero(raw > 0.46).tolist():
            if (
                i >= 10
                and raw[i - 10 : i].mean() < 0.05
                and wrists[i - 2 : i + 2].max() > -0.06
                and sum(next(athletes(f), None) is not None for f in frames[i - 10 : i])
                >= 8
            ):
                instant[i] = True
    spans = []
    for group in groups(
        np.flatnonzero((smooth > threshold) | instant), 6 if clear else 10
    ):
        left, right = int(group[0]), int(group[-1]) + 1
        peak = smooth[group].max()
        start, end = left / FPS, right / FPS
        if clear:
            strong = np.flatnonzero(impacts[left:right] > 0.65)
            if peak < 0.46 or len(group) < 4:
                # Brief return after a visible setup, independent of loud handling
                # noise during camera placement or a pickup after the last rally.
                setup = frames[max(0, left - 10) : left]
                if (
                    not instant[group].any()
                    or sum(next(athletes(f), None) is not None for f in setup) < 6
                    or (spans and start - spans[-1][1] < 3)
                ):
                    continue
            if not len(strong) and peak < 0.65:
                continue
            # The receiver often reacts later than the serve. Look back for a
            # pair of attacks and allow extra reaction time for a quiet serve.
            prior = np.flatnonzero(impacts[max(0, left - 11) : left] > 0.65)
            if len(prior) >= 2:
                start = min(start, (max(0, left - 11) + int(prior[0])) / FPS + 0.5)
            elif strong.size and strong[0] <= 1:
                start -= 0.6
            else:
                start -= 0.25
            # Allow the shuttle to land after a late smash or a quieter
            # return. Sustained low movement alone need not extend the tail.
            if strong.size:
                last = (left + int(strong[-1])) / FPS
                if end - last <= 0.6:
                    end += 0.3
                elif end - last >= 1.0:
                    end = max(end, min(end + 0.65, last + 2.2))
        else:
            if not instant[group].any() and (
                peak < max(0.46, threshold + 0.15) or len(group) < 4
            ):
                continue
            if (
                not instant[group].any()
                and len(group) < 9
                and peak < 0.6
                and raw[group].max() < 0.8
                and (
                    len(group) < 5 or wrists[max(0, left - 2) : right + 1].max() < -0.12
                )
            ):
                continue
            # Sparse movement offers fewer reliable start and end cues.
            if quiet or len(moving) < 0.18 * len(raw):
                start -= 0.65
                end += 0.6
                # A quiet final return may follow the last sustained exchange.
                tail = np.flatnonzero(raw[right : right + 8] > 0.5)
                if tail.size:
                    end = max(end, (right + int(tail[-1]) + 1) / FPS)
                # Recover subtle footwork preceding the first obvious burst.
                while left > 1 and left / FPS > start - 0.8 and smooth[left - 1] > 0.12:
                    left -= 1
                start = min(start, left / FPS)
        a, b = max(0.0, start - before), min(duration, end + after)
        if spans and a <= spans[-1][1] + 1.25:
            a = spans.pop()[0]
        spans.append((round(a, 3), round(b, 3)))
    if not clear:
        spans = refine(spans, smooth, wrists, impacts, duration, before, after)
        if len(moving) < 0.2 * len(raw) and np.mean(impacts > 0.55) < 0.2:
            extra = short_returns(smooth, raw, wrists, impacts, spans)
            for start, end in extra:
                spans.append((max(0.0, start - before), min(duration, end + after)))
            if extra:
                merged = []
                for a, b in sorted(spans):
                    if merged and a <= merged[-1][1]:
                        x, y = merged.pop()
                        a, b = x, max(b, y)
                    merged.append((round(a, 3), round(b, 3)))
                spans = merged
    return court_play(thumbnails, smooth, spans, duration, before, after)


def short_returns(smooth, raw, wrists, impacts, spans):
    """Recover a low-energy exchange supported by separate impact sounds."""
    recovered = []
    for group in groups(np.flatnonzero(smooth > 0.18), FPS + 1):
        i, j = int(group[0]), int(group[-1]) + 1
        if len(group) < FPS or raw[group].max() < 0.5 or wrists[group].max() < -0.08:
            continue
        if any(x < j / FPS and y > i / FPS for x, y in spans):
            continue
        start = max(0, i - 2 * FPS)
        hits = np.flatnonzero(impacts[start:j] > 0.55) + start
        if len(hits) < 2 or hits[-1] - hits[0] < FPS / 2 or hits[-1] < i:
            continue
        if not np.any(wrists[start : i + 1] > -0.1):
            continue
        recovered.append((min(i, int(hits[0])) / FPS, j / FPS))
    return recovered


def refine(spans, smooth, wrists, impacts, duration, before, after):
    """Revisit short gaps without erasing the pause before a new serve."""
    adjusted = []
    for a, b in spans:
        left = round(a * FPS)
        if adjusted and a <= adjusted[-1][1]:
            adjusted[-1] = (adjusted[-1][0], max(adjusted[-1][1], b))
            continue
        if adjusted and a - adjusted[-1][1] <= 3:
            last = adjusted[-1][1]
            i = round(last * FPS)
            # When the players stay in a ready stance throughout the gap,
            # a temporarily weak motion score is insufficient to split play.
            if (
                np.min(smooth[i:left], initial=1.0) > 0.11
                and np.mean(wrists[i:left] > -0.1) > 0.35
                and np.any(wrists[i : i + 3] > -0.1)
            ):
                adjusted[-1] = (adjusted[-1][0], b)
                continue
            # Both rackets dropped: bound the pause by the previous stroke
            # and the next rising movement rather than the highest peaks.
            reset = np.flatnonzero(wrists[max(0, i - 2 * FPS) : left] < -0.15) + max(
                0, i - 2 * FPS
            )
            rests = [g for g in groups(reset, 1) if len(g) >= FPS]
            if rests:
                rest = max(rests, key=len)
                restart = int(rest[-1]) + 1
                if restart < left and np.any(wrists[restart:left] > 0.0):
                    stop = max(adjusted[-1][0] + 1.0, int(rest[0]) / FPS + after)
                    new_start = max(stop, (restart - 1) / FPS - before)
                    if stop + 0.3 < new_start:
                        adjusted[-1] = (adjusted[-1][0], min(last, stop))
                        a = min(a, new_start)
        adjusted.append((a, b))
    # In moderate gym noise, include isolated attacks just outside the
    # movement window, with room for the player's follow-through.
    if np.mean(impacts > 0.55) < 0.2:
        for k, (a, b) in enumerate(adjusted):
            i, j = round(a * FPS), round(b * FPS)
            if a >= 1 and (not k or a - adjusted[k - 1][1] > 1.5):
                prior = np.flatnonzero(impacts[i - 4 : i] > 0.8)
                if prior.size:
                    a = (i - 4 + int(prior[-1])) / FPS
            if (k + 1 == len(adjusted) or adjusted[k + 1][0] - b > 1.5) and np.any(
                impacts[j : j + 2] > 0.5
            ):
                b += 0.6
            adjusted[k] = (a, b)
    return [(round(max(0.0, a), 3), round(min(duration, b), 3)) for a, b in adjusted]

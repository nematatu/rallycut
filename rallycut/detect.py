"""Estimate play from body-relative movements. All coordinates are letterboxed."""

import numpy as np

from .boundary import analyze_boundaries, trim_spans
from .pose import FPS
from .scenes import camera_clusters, court_play, select_shots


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


def _court_signals(frames, *, is_fixed_cam=True):
    """Compute core play signals plus fixed-cam bystander cap, edge-chase, and far-singles cues."""
    n = len(frames)
    top_hs = []
    parsed = []
    edge_present = np.zeros(n, dtype=bool)
    n_core = np.zeros(n, dtype=int)
    far_boost = np.zeros(n)

    for fi, frame in enumerate(frames):
        cands = []
        for row in frame:
            x, y, _w, h, _conf = row[:5]
            if not (32 < h < 340 and 170 < y < 480):
                continue
            if not (85 < x < 555):
                if (15 < x <= 85 or 555 <= x < 625) and h > 80:
                    edge_present[fi] = True
                continue
            p = row[5:].reshape(17, 3)
            if min(p[11:13, 2].mean(), p[15:, 2].mean()) < 0.42:
                continue
            shoulder, hip, _knee, foot = (
                p[j : j + 2, :2].mean(0) for j in (5, 11, 13, 15)
            )
            if hip[1] - shoulder[1] < 0.10 * h or foot[1] < hip[1] + 0.2 * h:
                continue
            size = max(0.82 * h, 1.17 * (foot[1] - shoulder[1]))
            cands.append((size, hip, p))
        cands.sort(key=lambda a: -a[0])
        if cands:
            top_hs.append(cands[0][0])
        parsed.append(cands)

    med_h = float(np.median(top_hs)) if top_hs else 100.0
    h_cap = 1.55 * med_h if (is_fixed_cam and len(top_hs) >= 50) else 1e9

    previous = []
    raw = []
    wrists = []
    for fi, cands in enumerate(parsed):
        players = [c for c in cands if c[0] <= h_cap][:4]
        n_core[fi] = len(players)
        features = []
        for h, pos, p in players:
            wide = float(np.linalg.norm(p[15, :2] - p[16, :2]) / h)
            knees = float(abs(p[13, 0] - p[14, 0]) / h)
            arms = max(
                [(p[i - 4, 1] - p[i, 1]) / h for i in (9, 10) if p[i, 2] > 0.4],
                default=-0.3,
            )
            speed = 0.0
            speed_wide = 0.0
            if previous:
                distance = min(
                    float(np.linalg.norm(old - pos) / h + 0.18 * abs(H / h - 1))
                    for H, old, _ in previous
                )
                if distance < 0.48:
                    speed = distance * FPS
                if distance < 0.85:
                    speed_wide = distance * FPS
            if h >= 0.36 * players[0][0]:
                features.append((wide, knees, arms, speed))
            elif len(players) == 2 and h >= 0.22 * players[0][0]:
                # Far singles player temporarily below 0.36 * near_h near baseline.
                st = float(np.clip((wide + 0.65 * knees - 0.38) * 3, 0, 1))
                bu = float(np.clip((speed_wide - 0.55) * 1.6, 0, 1))
                sw = float(np.clip((arms + 0.1) * 3, 0, 1))
                far_boost[fi] = max(far_boost[fi], 0.65 * st + 0.22 * sw + 0.42 * bu)
        previous = players
        arr = np.array(features).reshape(-1, 4)
        wide, knees, arms, speed = arr.T
        stance = np.clip((wide + 0.65 * knees - 0.38) * 3, 0, 1)
        burst = np.clip((speed - 0.55) * 1.6, 0, 1)
        swing = np.clip((arms + 0.1) * 3, 0, 1)
        score = 0.65 * stance + 0.22 * swing + 0.42 * burst
        wrists.append(float(arms.max(initial=-0.3)))
        best = sorted(score, reverse=True)
        raw.append(float(sum(best[:2])))
    return np.array(raw), np.array(wrists), edge_present, n_core, far_boost


def groups(indices, gap):
    if len(indices):
        yield from np.split(indices, np.flatnonzero(np.diff(indices) > gap) + 1)


def detect(frames, impacts, duration, before=1.0, after=0.7, *, thumbnails=None):
    if not frames:
        return []
    clusters = camera_clusters(thumbnails)
    is_fixed_cam = not clusters
    raw, wrists, edge, n_core, far_boost = _court_signals(
        frames, is_fixed_cam=is_fixed_cam
    )
    if np.ptp(raw) < 1e-5:  # static image, including a frozen active pose
        return []

    # Partial-court / net-side fixed camera: players are outside the frame >= 45% of
    # the recording, so rhythmic shuttle-impact trains recover off-screen exchanges.
    empty_ratio = float(np.mean(n_core == 0))
    imp_rate = float(np.mean(impacts > 0.65)) if np.any(impacts) else 0.0
    if (
        is_fixed_cam
        and 0.45 <= empty_ratio < 0.96
        and float(np.max(raw)) > 0.50
        and 0.02 < imp_rate < 0.25
    ):
        hits = np.flatnonzero(impacts > 0.65)
        audio_spans = []
        for g in groups(hits, int(2.4 * FPS)):
            if len(g) >= 4 and (int(g[-1]) - int(g[0])) >= int(1.6 * FPS):
                a = max(0.0, int(g[0]) / FPS - min(before, 0.7))
                b = min(duration, (int(g[-1]) + 1) / FPS + min(after, 0.7))
                audio_spans.append((round(a, 3), round(b, 3)))
        if audio_spans:
            return _merge_sorted(audio_spans)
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

    p_start = p_end = all_frozen = all_walk = max_arms = pickup_bow = None
    if is_fixed_cam:
        p_start, p_end, all_frozen, all_walk, max_arms, pickup_bow = analyze_boundaries(
            frames, impacts, is_fixed_cam=True
        )

    raw_groups = []
    spans_clear = []
    for group in groups(
        np.flatnonzero((smooth > threshold) | instant), 8 if clear else 10
    ):
        left, right = int(group[0]), int(group[-1]) + 1
        peak = smooth[group].max()
        start, end = left / FPS, right / FPS
        if clear:
            strong = np.flatnonzero(impacts[left:right] > 0.65)
            strong_pad = np.flatnonzero(impacts[max(0, left - 2) : right + 2] > 0.65)
            if peak < 0.46 or len(group) < 4:
                # Brief return after a visible setup, independent of loud handling
                # noise during camera placement or a pickup after the last rally.
                setup = frames[max(0, left - 10) : left]
                if (
                    not instant[group].any()
                    or sum(next(athletes(f), None) is not None for f in setup) < 6
                    or (spans_clear and start - spans_clear[-1][1] < 3)
                ):
                    continue
                if p_start is not None:
                    lo_c, hi_c = max(0, left - 2), min(len(p_start), right + 2)
                    if (
                        float(p_start[lo_c:hi_c].max(initial=0)) < 0.62
                        and float(p_end[lo_c:hi_c].max(initial=0)) < 0.60
                    ):
                        continue
            if not len(strong) and peak < 0.65:
                continue
            if (
                len(strong_pad) < 2
                and len(group) <= 5
                and float(raw[group].max()) < 0.75
                and float(wrists[group].max()) < 0.0
            ):
                continue
            spans_clear.append((start - before, end + after))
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
        raw_groups.append([left, right])

    # Mid-rally split repair before padding (high clears & off-edge corner chases).
    if is_fixed_cam and len(raw_groups) > 1 and p_end is not None:
        merged = [raw_groups[0]]
        for left, right in raw_groups[1:]:
            pl, pr = merged[-1]
            gf = left - pr
            if gf <= 28:
                g_raw = raw[pr:left]
                g_wr = wrists[pr:left]
                g_imp = impacts[pr:left]
                g_edge = edge[pr:left]
                g_nc = n_core[pr:left]
                high_clear = (
                    gf <= 20
                    and np.max(g_raw, initial=0) > 0.70
                    and np.max(g_wr, initial=-0.3) > -0.12
                    and np.any(g_imp > 0.80)
                    and float(np.mean(p_end[pr:left])) > 0.25
                )
                edge_chase = (
                    np.sum(g_edge & (g_nc <= 1)) >= max(4, int(0.35 * gf))
                    and np.sum(g_imp > 0.75) >= 3
                )
                if high_clear or edge_chase:
                    merged[-1][1] = right
                    continue
            merged.append([left, right])
        raw_groups = merged

    spans = []
    far_protected = []
    for left, right in raw_groups:
        far_end_t = 0.0
        if not clear and is_fixed_cam:
            ext = right
            while ext < min(len(raw), right + 25):
                win = slice(ext, min(len(raw), ext + 12))
                idx = np.flatnonzero(far_boost[win] > 0.55)
                if idx.size and impacts[win].max(initial=0) > 0.75:
                    ext = ext + int(idx[-1]) + 1
                else:
                    break
            if ext > right:
                win2 = slice(ext, min(len(raw), ext + 10))
                idx2 = np.flatnonzero((raw[win2] > 0.35) & (impacts[win2] > 0.80))
                if idx2.size:
                    ext = ext + int(idx2[-1]) + 1
                right = ext
                far_end_t = right / FPS + after

        start, end = left / FPS, right / FPS
        if clear:
            # Walk back across preceding clear shuttle impacts supported by play movement.
            cur_l = left
            while cur_l > 0:
                win_lo = max(0, cur_l - 14)
                prior_hits = np.flatnonzero(impacts[win_lo:cur_l] > 0.65)
                if not prior_hits.size:
                    break
                cand = win_lo + int(prior_hits[0])
                seg_sm = smooth[cand:cur_l]
                seg_ps = p_start[cand:cur_l] if p_start is not None else np.ones(1)
                if (
                    seg_sm.size
                    and float(seg_sm.max()) > 0.30
                    and float(seg_ps.max()) > 0.70
                    and float(seg_sm.mean()) > 0.10
                ):
                    cur_l = cand
                else:
                    break
            left = cur_l
            start = left / FPS
            strong = np.flatnonzero(impacts[left:right] > 0.65)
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
            far_end_t = max(far_end_t, far_protected.pop())
        spans.append((round(a, 3), round(b, 3)))
        far_protected.append(far_end_t)

    short_extra = []
    if clear:
        for start, end in short_returns(
            smooth, raw, wrists, impacts, spans, min_raw=0.45, min_wrist=0.0
        ):
            lo_c = max(0, int(start * FPS) - 2)
            hi_c = min(len(p_start), int(end * FPS) + 2) if p_start is not None else 0
            if p_start is None or float(p_start[lo_c:hi_c].max(initial=0)) >= 0.65:
                short_extra.append(
                    (
                        round(max(0.0, start - min(before, 0.9)), 3),
                        round(min(duration, end + min(after, 0.7)), 3),
                    )
                )
    else:
        spans, far_protected = _refine_with_far(
            spans, far_protected, smooth, wrists, impacts, duration, before, after, p_end
        )
        if len(moving) < 0.2 * len(raw) and np.mean(impacts > 0.55) < 0.2:
            for start, end in short_returns(smooth, raw, wrists, impacts, spans):
                short_extra.append(
                    (
                        round(max(0.0, start - min(before, 0.5)), 3),
                        round(min(duration, end + min(after, 0.4)), 3),
                    )
                )

    if clusters:
        if short_extra:
            spans = _merge_sorted(spans + short_extra)
        shots = select_shots(thumbnails, smooth, clusters=clusters)
        if shots:
            cuts = {l for l, _ in shots} | {r for _, r in shots}
            boundary = analyze_boundaries(
                frames, impacts, is_fixed_cam=False, cut_frames=cuts, return_still=True
            )
            return court_play(
                thumbnails,
                smooth,
                spans,
                duration,
                before,
                after,
                shots=shots,
                boundary=boundary,
            )

    if spans and p_start is not None:
        trim_kw = (
            dict(th_s=0.56, th_e=0.54, pad_l=1.35, pad_r=1.10) if clear else {}
        )
        spans = trim_spans(
            spans,
            far_protected,
            p_start,
            p_end,
            all_frozen,
            all_walk,
            duration,
            max_arms=max_arms,
            pickup_bow=pickup_bow,
            **trim_kw,
        )

    if short_extra:
        spans = _merge_sorted(spans + short_extra, gap=1.5 if clear else 0.0)

    return spans


def _merge_sorted(spans, gap=0.0):
    merged = []
    for a, b in sorted(spans):
        if merged and a <= merged[-1][1] + gap:
            x, y = merged.pop()
            a, b = x, max(b, y)
        merged.append((round(a, 3), round(b, 3)))
    return merged


def short_returns(
    smooth, raw, wrists, impacts, spans, *, min_raw=0.5, min_wrist=-0.08
):
    """Recover a low-energy exchange supported by separate impact sounds."""
    recovered = []
    for group in groups(np.flatnonzero(smooth > 0.18), FPS + 1):
        i, j = int(group[0]), int(group[-1]) + 1
        if (
            len(group) < FPS
            or raw[group].max() < min_raw
            or wrists[group].max() < min_wrist
        ):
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
    adjusted, _ = _refine_with_far(
        spans, [0.0] * len(spans), smooth, wrists, impacts, duration, before, after, None
    )
    return adjusted


def _refine_with_far(
    spans, far_protected, smooth, wrists, impacts, duration, before, after, p_end
):
    adjusted = []
    adj_far = []
    for (a, b), fe in zip(spans, far_protected):
        left = round(a * FPS)
        if adjusted and a <= adjusted[-1][1]:
            adjusted[-1] = (adjusted[-1][0], max(adjusted[-1][1], b))
            adj_far[-1] = max(adj_far[-1], fe)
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
                adj_far[-1] = max(adj_far[-1], fe)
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
        adj_far.append(fe)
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
                if p_end is None or p_end[max(0, j - 1) : j + 2].max(initial=0) > 0.50:
                    b += 0.6
            adjusted[k] = (a, b)
    return (
        [(round(max(0.0, a), 3), round(min(duration, b), 3)) for a, b in adjusted],
        adj_far,
    )

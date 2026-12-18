"""Estimate play from body-relative movements. All coordinates are letterboxed."""

import numpy as np

from .boundary import _on_seat, analyze_boundaries, static_seats, trim_spans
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
        shoulder, hip, knee, foot = (p[j : j + 2, :2].mean(0) for j in (5, 11, 13, 15))
        torso = hip[1] - shoulder[1]
        if torso < 0.10 * h or foot[1] < hip[1] + 0.2 * h:
            continue
        if (
            torso > 0.41 * h
            and (knee[1] - hip[1]) < 0.08 * h
            and (foot[1] - hip[1]) < 0.68 * torso
        ):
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

    # First pass: collect valid candidates (including close-range baseline side margins).
    pre_hs = []
    for frame in frames:
        best_h = 0.0
        for row in frame:
            x, y, _w, h, _conf = row[:5]
            if 32 < h < 390 and 85 < x < 555 and 170 < y < 480 and h > best_h:
                best_h = h
        if best_h > 0:
            pre_hs.append(best_h)
    close_baseline = is_fixed_cam and len(pre_hs) >= 50 and float(np.median(pre_hs)) >= 225.0
    pre_med_h = float(np.median(pre_hs)) if pre_hs else 100.0

    seats = static_seats(frames) if is_fixed_cam else []
    for fi, frame in enumerate(frames):
        cands = []
        for row in frame:
            x, y, _w, h, _conf = row[:5]
            if not (32 < h < 390 and 170 < y < 480):
                continue
            in_x = 85 < x < 555 or (
                close_baseline and 20 < x < 620 and h >= 0.65 * pre_med_h
            )
            if not in_x:
                if (15 < x <= 85 or 555 <= x < 625) and h > 80:
                    edge_present[fi] = True
                continue
            if seats and _on_seat(x, y, seats):
                continue
            p = row[5:].reshape(17, 3)
            if min(p[11:13, 2].mean(), p[15:, 2].mean()) < 0.42:
                continue
            shoulder, hip, knee, foot = (
                p[j : j + 2, :2].mean(0) for j in (5, 11, 13, 15)
            )
            torso = hip[1] - shoulder[1]
            if torso < 0.10 * h or foot[1] < hip[1] + 0.2 * h:
                continue
            if (
                torso > 0.41 * h
                and (knee[1] - hip[1]) < 0.08 * h
                and (foot[1] - hip[1]) < 0.68 * torso
            ):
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


def detect(
    frames, impacts, duration, before=1.0, after=0.7, *, thumbnails=None, clusters=None
):
    if not frames:
        return []
    if clusters is None:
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
    # Trust isolated attacks only if this recording has a clear association
    # between impact sounds and fast movements (no music / crowded gym).
    moving = impacts[raw > 0.45]
    idle = impacts[raw < 0.1]
    clear = (
        len(moving) >= 30
        and len(idle) >= 50
        and np.mean(moving > 0.8) > max(0.12, 3 * np.mean(idle > 0.8))
    )
    noisy_audio = (not clear) and imp_rate > 0.25
    audio_w = 0.06 if noisy_audio else 0.23
    score = raw + audio_w * support * (raw > 0.1)
    smooth = np.convolve(score, np.ones(5) / 5, mode="full")[2:-2]
    threshold = np.clip(0.4 * np.percentile(smooth, 95), 0.28, 0.55)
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

    p_start = p_end = all_frozen = all_walk = max_arms = pickup_bow = all_still = None
    if is_fixed_cam:
        p_start, p_end, all_frozen, all_walk, max_arms, pickup_bow, all_still = (
            analyze_boundaries(frames, impacts, is_fixed_cam=True, return_still=True)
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
            confirmed_burst = False
            if (
                is_fixed_cam
                and not noisy_audio
                and p_start is not None
                and all_walk is not None
            ):
                lo_b = max(0, left - 4)
                hi_b = min(len(raw), right + 4)
                confirmed_burst = (
                    (
                        float(raw[lo_b:hi_b].max(initial=0.0)) >= 0.68
                        or (
                            float(raw[lo_b:hi_b].max(initial=0.0)) >= 0.64
                            and float(p_start[lo_b:hi_b].max(initial=0.0)) >= 0.85
                            and float(p_end[lo_b:hi_b].max(initial=0.0)) >= 0.80
                        )
                    )
                    and float(impacts[lo_b:hi_b].max(initial=0.0)) >= 0.80
                    and float(wrists[lo_b:hi_b].max(initial=-0.3)) >= 0.05
                    and float(p_start[lo_b:hi_b].max(initial=0.0)) >= 0.78
                    and float(p_end[lo_b:hi_b].max(initial=0.0)) >= 0.66
                    and float(all_walk[lo_b:hi_b].mean()) < 0.25
                )
            sustained_rally = (
                is_fixed_cam
                and p_start is not None
                and all_walk is not None
                and len(group) >= 9
                and peak >= 0.48
                and float(wrists[left:right].max(initial=-0.3)) >= 0.10
                and float(p_start[left:right].max(initial=0.0)) >= 0.80
                and float(p_end[left:right].max(initial=0.0)) >= 0.80
                and float(all_walk[left:right].mean()) < 0.15
            )
            peak_th = (
                max(0.46, threshold + 0.12)
                if float(raw[group].max()) >= 0.80
                else max(0.46, threshold + 0.15)
            )
            if (
                not instant[group].any()
                and not confirmed_burst
                and not sustained_rally
                and (peak < peak_th or len(group) < 4)
            ):
                continue
            if (
                not instant[group].any()
                and not confirmed_burst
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
                dead_gap = (
                    all_still is not None
                    and gf >= 8
                    and int(
                        np.sum(
                            (all_still[pr:left] > 0.5)
                            & (raw[pr:left] < 0.15)
                            & (smooth[pr:left] < 0.08)
                            & (p_start[pr:left] < 0.35)
                        )
                    )
                    >= 7
                )
                high_clear = (
                    not dead_gap
                    and gf <= 20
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
    span_raw_bounds = []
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
            elif (
                is_fixed_cam
                and p_start is not None
                and all_still is not None
                and all_walk is not None
            ):
                # Walk back across continuous non-still, non-walking opening exchanges
                # (e.g. soft lifts before a smash) so boundary trimming sees the true serve.
                min_t = (spans[-1][1] + 1.25 + before) if spans else 0.0
                cur_l = left
                while (
                    cur_l > 0
                    and (left - cur_l) < int(3.0 * FPS)
                    and (cur_l - 1) / FPS > min_t
                    and smooth[cur_l - 1] > 0.18
                    and all_still[cur_l - 1] < 0.5
                    and all_walk[cur_l - 1] < 0.5
                ):
                    cur_l -= 1
                if cur_l < left:
                    left = cur_l
                    start = min(start, left / FPS)

        a, b = max(0.0, start - before), min(duration, end + after)
        if spans and a <= spans[-1][1] + 1.25:
            prev_l, prev_r = span_raw_bounds[-1]
            dead_valley = False
            if (
                is_fixed_cam
                and p_start is not None
                and all_still is not None
                and left - prev_r >= 8
            ):
                dead_frames = int(
                    np.sum(
                        (all_still[prev_r:left] > 0.5)
                        & (raw[prev_r:left] < 0.15)
                        & (smooth[prev_r:left] < 0.08)
                        & (p_start[prev_r:left] < 0.35)
                    )
                )
                brief_still = (
                    prev_r - prev_l <= 3
                    and float(all_still[prev_r:left].mean()) >= 0.80
                    and float(smooth[prev_r:left].min(initial=1.0)) < 0.08
                    and int(
                        np.sum(
                            (all_still[prev_r:left] > 0.5)
                            & (p_start[prev_r:left] < 0.35)
                            & (p_end[prev_r:left] < 0.35)
                        )
                    )
                    >= 5
                )
                if dead_frames >= 7 or brief_still:
                    dead_valley = True
            if dead_valley:
                mid = (prev_r + left) / (2.0 * FPS)
                pa, pb = spans[-1]
                spans[-1] = (pa, round(min(pb, mid - 0.05), 3))
                a = max(a, mid + 0.05)
            else:
                a = spans.pop()[0]
                far_end_t = max(far_end_t, far_protected.pop())
                prev_l, _ = span_raw_bounds.pop()
                left = prev_l
        spans.append((round(a, 3), round(b, 3)))
        far_protected.append(far_end_t)
        span_raw_bounds.append((left, right))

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
        pre_trim_spans = list(spans)
        if clear:
            trim_kw = dict(th_s=0.56, th_e=0.54, pad_l=1.35, pad_r=1.10)
        elif noisy_audio:
            trim_kw = dict(th_s=0.60, pad_l=1.15)
        else:
            trim_kw = {}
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
            all_still=all_still,
            impacts=impacts,
            noisy_audio=noisy_audio,
            **trim_kw,
        )
        if is_fixed_cam and spans:
            spans = _drop_court_entries(spans, frames, raw, n_core)
        if is_fixed_cam and not clear and all_still is not None and all_walk is not None:
            depth_extra = _post_still_depth_bursts(
                frames,
                raw,
                p_start,
                all_walk,
                all_still,
                pre_trim_spans,
                duration,
                before,
                after,
            )
            if depth_extra:
                short_extra.extend(depth_extra)

    if short_extra:
        spans = _merge_sorted(spans + short_extra, gap=1.5 if clear else 0.0)

    if is_fixed_cam and spans and p_start is not None:
        spans = _refine_fixed_cam(
            spans,
            frames,
            impacts,
            raw,
            smooth,
            wrists,
            n_core,
            p_start,
            p_end,
            all_walk,
            max_arms,
            pickup_bow,
            all_still,
            duration,
            before,
            after,
            noisy_audio=noisy_audio,
            imp_rate=imp_rate,
        )

    if is_fixed_cam and 0 < imp_rate < 0.25:
        extra = _short_exchanges(
            spans,
            smooth,
            wrists,
            impacts,
            n_core,
            p_start,
            p_end,
            all_still,
            all_walk,
            pickup_bow,
            duration,
            before,
            after,
        )
        if extra:
            spans = _merge_sorted(spans + extra)

    return spans


def _short_exchanges(
    spans,
    smooth,
    wrists,
    impacts,
    n_core,
    p_start,
    p_end,
    all_still,
    all_walk,
    pickup_bow,
    duration,
    before,
    after,
):
    """Look for isolated serve/return sequences missed by the motion gates."""
    # A stationary partner can hide the receiver's movement in the stillness
    # mask. A lunge followed by a pickup can also look like sideline stretching.
    # Check the exchange itself, independently of the trailing pickup.
    context = 2 * FPS
    occupied = np.zeros(len(smooth), dtype=bool)
    for a, b in spans:
        occupied[round(a * FPS) : round(b * FPS)] = True

    extra = []
    for hits in groups(np.flatnonzero(impacts > 0.65), FPS):
        i, j = int(hits[0]), int(hits[-1]) + 1
        # A single impact can straddle adjacent 200 ms audio bins.
        if len(hits) < 3 or j - i > 3 * FPS or not np.any(np.diff(hits) > 1):
            continue
        if i < context or j + context > len(smooth):
            continue
        a, b = max(0.0, i / FPS - before), min(duration, j / FPS + after)
        lo = min(i - context, round(a * FPS))
        hi = max(j + context, round(b * FPS))
        if occupied[lo:hi].any():
            continue

        setup = slice(i - context, i)
        play = slice(i - 1, j + 1)
        reset = slice(j, j + context)
        if (
            np.mean(n_core[setup] >= 2) < 0.6
            or all_still[setup].mean() < 0.5
            or all_still[reset].mean() >= 0.8
            or all_walk[play].mean() > 0.2
            or pickup_bow[play].any()
        ):
            continue
        # Require stronger footwork if the foreground stayed still throughout.
        peak_min = 0.65 if all_still[play].mean() > 0.8 else 0.30
        if (
            smooth[play].max() < peak_min
            or wrists[play].max() < -0.10
            or p_start[play].max() < 0.50
            or p_end[play].max() < 0.50
        ):
            continue
        extra.append((a, b))
    return extra


def _refine_fixed_cam(
    spans,
    frames,
    impacts,
    raw,
    smooth,
    wrists,
    n_core,
    p_start,
    p_end,
    all_walk,
    max_arms,
    pickup_bow,
    all_still,
    duration,
    before,
    after,
    *,
    noisy_audio=False,
    imp_rate=0.0,
):
    """Bridge back-court camera-excursion splits, recover soft singles, and drop non-play FPs."""
    n = len(frames)
    top_hs = []
    for frame in frames:
        best_h = 0.0
        for row in frame:
            x, y, _w, h, _conf = row[:5]
            if 32 < h < 390 and 85 < x < 555 and 170 < y < 480 and h > best_h:
                best_h = h
        if best_h > 0:
            top_hs.append(best_h)
    med_h = float(np.median(top_hs)) if len(top_hs) >= 50 else 100.0
    h_cap = 1.55 * med_h if len(top_hs) >= 50 else 1e9
    near_big = np.array(
        [
            any(
                h_cap < row[3] < 390 and 20 < row[0] < 620 and 170 < row[1] < 480
                for row in frame
            )
            for frame in frames
        ],
        dtype=bool,
    )

    # 1) Repair splits where a back-court smash/clear momentarily grows past h_cap.
    merged = [spans[0]]
    for a, b in spans[1:]:
        pa, pb = merged[-1]
        gap = a - pb
        i_g = max(0, int(round(pb * FPS)))
        j_g = min(n, int(round(a * FPS)))
        if gap <= 2.4:
            lo_g, hi_g = max(0, i_g - 4), min(n, j_g + 4)
            big_in_gap = int(near_big[lo_g:hi_g].sum())
            imp_in_gap = int((impacts[lo_g:hi_g] > 0.60).sum())
            still_in_gap = (
                float(all_still[i_g:j_g].mean())
                if all_still is not None and j_g > i_g
                else 0.0
            )
            if (big_in_gap >= 3 and imp_in_gap >= 1) or (
                gap <= 0.8 and still_in_gap < 0.5 and imp_in_gap >= 1
            ):
                merged[-1] = (pa, max(pb, b))
                continue
        merged.append((a, b))
    spans = merged

    # 2) Snip off-screen shuttle-pickup return tails after a >= 2.0s dead valley.
    snipped = []
    for a, b in spans:
        i, j = max(0, int(round(a * FPS))), min(n, int(round(b * FPS)))
        if j - i >= 45 and all_walk is not None and max_arms is not None:
            seg_e = p_end[i:j]
            low_runs = [g for g in groups(np.flatnonzero(seg_e < 0.35), 1) if len(g) >= 10]
            for lg in reversed(low_runs):
                g0, g1 = int(lg[0]), int(lg[-1]) + 1
                if g0 >= 15 and 5 <= (j - i) - g1 <= 30:
                    t_i, t_j = i + g1, j
                    t_imp = int((impacts[t_i:t_j] > 0.65).sum())
                    t_wk = float(all_walk[t_i:t_j].mean())
                    t_bow = (
                        int((pickup_bow[t_i:t_j] > 0.5).sum())
                        if pickup_bow is not None
                        else 0
                    )
                    t_arm = float(
                        max_arms[t_i : max(t_i + 1, t_j - 4)].max(initial=-0.3)
                    )
                    if t_imp == 0 and (t_wk >= 0.30 or t_bow >= 1) and t_arm < -0.05:
                        b = round((i + g0) / FPS + 0.5, 3)
                        break
        snipped.append((a, b))
    spans = snipped

    # 3) Recover clean-audio low-energy singles rallies (tiny far opponent behind net).
    if not noisy_audio and 0.01 < imp_rate < 0.16 and all_walk is not None and all_still is not None:
        extra = []
        for g in groups(np.flatnonzero(smooth > 0.14), FPS + 1):
            gi, gj = int(g[0]), int(g[-1]) + 1
            if any(x < gj / FPS + 0.5 and y > gi / FPS - 0.5 for x, y in spans):
                continue
            r_max = float(raw[gi:gj].max())
            w_max = float(wrists[max(0, gi - 2) : min(n, gj + 2)].max(initial=-0.3))
            ps_max = float(p_start[gi:gj].max(initial=0.0))
            pe_max = float(p_end[gi:gj].max(initial=0.0))
            wk_m = float(all_walk[gi:gj].mean())
            imp_hi = int((impacts[max(0, gi - 4) : min(n, gj + 8)] > 0.65).sum())
            imp_str = float(impacts[max(0, gi - 4) : min(n, gj + 4)].max(initial=0.0))
            sust_singles = (
                len(g) >= 12
                and r_max >= 0.42
                and w_max >= 0.10
                and ps_max >= 0.80
                and pe_max >= 0.80
                and wk_m < 0.15
                and imp_hi >= 3
            )
            pre_st = (
                float(all_still[max(0, gi - 16) : max(1, gi - 2)].mean())
                if gi >= 16
                else 0.0
            )
            pre_imp = (
                int((impacts[max(0, gi - 16) : max(1, gi - 2)] > 0.65).sum())
                if gi >= 16
                else 9
            )
            short_singles = (
                len(g) >= 6
                and 0.40 <= r_max < 0.70
                and w_max >= 0.10
                and imp_str >= 0.90
                and pre_st >= 0.90
                and pre_imp == 0
                and ps_max >= 0.65
            )
            if sust_singles or short_singles:
                a_r = max(0.0, gi / FPS - min(before, 1.0))
                b_r = min(duration, gj / FPS + min(after, 1.0))
                extra.append((round(a_r, 3), round(b_r, 3)))
        if extra:
            spans = _merge_sorted(spans + extra, gap=0.5)

    # 4) Reject silent court moppers, camera walk-bys, straight walk-ins, and sideline stretching.
    imp_spans = [
        float(impacts[max(0, int(a * FPS)) : min(n, int(b * FPS))].max(initial=0.0))
        for a, b in spans
    ]
    ps_spans = [
        float(p_start[max(0, int(a * FPS)) : min(n, int(b * FPS))].max(initial=0.0))
        for a, b in spans
    ]
    frac_imp50 = float(np.mean([x > 0.50 for x in imp_spans])) if imp_spans else 0.0
    med_ps = float(np.median(ps_spans)) if ps_spans else 0.0

    filtered = []
    for a, b in spans:
        i, j = max(0, int(round(a * FPS))), min(n, int(round(b * FPS)))
        if j <= i:
            continue
        dur_s = b - a
        r_max = float(raw[i:j].max())
        sm_max = float(smooth[i:j].max())
        ps_m = float(p_start[i:j].max())
        pe_m = float(p_end[i:j].max())
        wk_m = float(all_walk[i:j].mean()) if all_walk is not None else 0.0
        arm_m = float(max_arms[i:j].max(initial=-0.3)) if max_arms is not None else 0.0
        imp_m = float(impacts[i:j].max(initial=0.0))

        # 4a) Silent mopper / court-entry walk in an audio-active match
        if (
            frac_imp50 >= 0.70
            and med_ps >= 0.90
            and dur_s <= 3.5
            and imp_m < 0.20
            and r_max <= 1.15
            and ps_m <= 0.78
            and pe_m <= 0.70
            and wk_m >= 0.12
        ):
            continue
        # 4b) Low-energy camera walk-by disappearing off-screen
        post_empty = (
            float(np.mean(n_core[j : min(n, j + 15)] == 0)) if j < n else 0.0
        )
        if dur_s <= 3.5 and sm_max < 0.28 and int(near_big[i:j].sum()) >= 3 and post_empty >= 0.50:
            continue
        # 4c) Brief monotonic straight-line walk-in / shuttle-return walk
        if dur_s <= 3.5 and wk_m >= 0.32 and _is_straight_walk_span(frames[i:j]):
            continue
        # 4d) Sideline stretching / bowing with dropped arms away from center court
        top_xs = []
        for frame in frames[i:j]:
            cands = [
                row
                for row in frame
                if 32 < row[3] < 340 and 85 < row[0] < 555 and 170 < row[1] < 480
            ]
            if cands:
                top_xs.append(max(cands, key=lambda row: row[3])[0])
        in_mid = float(np.mean([180 < x < 460 for x in top_xs])) if top_xs else 1.0
        bow_n = (
            int((pickup_bow[i:j] > 0.5).sum()) if pickup_bow is not None else 0
        )
        if in_mid < 0.18 and arm_m < 0.0 and bow_n >= 2:
            continue
        filtered.append((a, b))
    return _extend_rear_view_tails(
        filtered,
        frames,
        impacts,
        raw,
        pickup_bow,
        duration,
        imp_rate=imp_rate,
    )


def _center_player_facing_and_h(frames, seats=()):
    """Per-frame (facing_net: +1/0/-1, height) for the main center-court player."""
    n = len(frames)
    fdir = np.zeros(n, dtype=np.int8)
    h_main = np.zeros(n, dtype=np.float32)
    for fi, frame in enumerate(frames):
        cands = [
            row
            for row in frame
            if 32 < row[3] < 390
            and 170 < row[1] < 480
            and 200 < row[0] < 460
            and not (seats and _on_seat(row[0], row[1], seats))
        ]
        if not cands:
            cands = [
                row
                for row in frame
                if 150 < row[3] < 390 and 40 < row[0] < 600 and 170 < row[1] < 480
            ]
        if not cands:
            continue
        row = max(cands, key=lambda q: q[3])
        h = float(row[3])
        h_main[fi] = h
        p = row[5:].reshape(17, 3)
        if p[5, 2] > 0.4 and p[6, 2] > 0.4:
            dx = float(p[6, 0] - p[5, 0]) / (h + 1e-6)
            if dx > 0.05:
                fdir[fi] = 1
            elif dx < -0.05:
                fdir[fi] = -1
    return fdir, h_main


def _extend_rear_view_tails(
    spans, frames, impacts, raw, pickup_bow, duration, *, imp_rate
):
    """Extend rear-view rally tails across back-court h_cap shots and facing-net exchanges."""
    if not spans or not (0.01 < imp_rate < 0.16):
        return spans
    n = len(frames)
    seats = static_seats(frames)
    fdir, h_main = _center_player_facing_and_h(frames, seats)
    valid_h = h_main[h_main > 0]
    if len(valid_h) < 50:
        return spans
    in_rally_f = []
    for a, b in spans:
        i, j = max(0, int(round(a * FPS))), min(n, int(round(b * FPS)))
        in_rally_f.extend(fdir[i:j][fdir[i:j] != 0].tolist())
    if len(in_rally_f) < 20 or float(np.mean([x > 0 for x in in_rally_f])) < 0.65:
        return spans

    med_h = float(np.median(valid_h))
    h_cap = 1.55 * med_h
    strong_persp = (
        float(np.percentile(valid_h, 95)) / max(float(np.percentile(valid_h, 15)), 1.0)
    ) >= 1.65

    out = []
    for idx, (a, b) in enumerate(spans):
        next_a = spans[idx + 1][0] if idx + 1 < len(spans) else duration
        cur_j = min(n, int(round(b * FPS)))
        max_j = min(
            n, int(round(min(duration, next_a - 0.4) * FPS)), cur_j + int(5.5 * FPS)
        )
        used_big = False
        while cur_j < max_j:
            if h_main[cur_j] == 0:
                prev_h = h_main[max(0, cur_j - 3) : cur_j]
                prev_pos = prev_h[prev_h > 0]
                at_far_net = bool(prev_pos.size and float(prev_pos[-1]) <= 85.0)
                if not at_far_net or (
                    cur_j + 4 <= n and not np.any(h_main[cur_j : cur_j + 4] > 0)
                ):
                    break
            if cur_j + 1 < n and fdir[cur_j] < 0 and fdir[cur_j + 1] < 0:
                break
            if pickup_bow is not None and pickup_bow[cur_j] > 0.5:
                break

            # 1) Back-court near_big jump-smash / deep clear right at tail
            win_big = slice(cur_j, min(max_j, cur_j + 5))
            h_win = h_main[win_big]
            imp_win = impacts[win_big]
            if (
                not used_big
                and len(h_win) >= 2
                and float(h_win.max()) > h_cap
                and float(imp_win.max()) > 0.65
                and not (cur_j > 0 and fdir[cur_j - 1] < 0 and fdir[cur_j] < 0)
                and float(h_main[cur_j]) <= h_cap * 1.65
            ):
                imp_pos = np.flatnonzero(imp_win > 0.65)
                adv = min(max_j, cur_j + int(imp_pos[-1]) + 4)
                used_big = True
                if adv > cur_j:
                    cur_j = adv
                    continue

            # 2) Strong-perspective rear-view net-zone / depth-sprint continuation while facing net
            if strong_persp:
                win = slice(cur_j, min(max_j, cur_j + 9))
                imp_pos = np.flatnonzero(impacts[win] > 0.65)
                if imp_pos.size:
                    k_hit = cur_j + int(imp_pos[0])
                    seg_f = fdir[cur_j : k_hit + 1]
                    seg_h = h_main[cur_j : k_hit + 1]
                    seg_bow = (
                        pickup_bow[cur_j : k_hit + 1]
                        if pickup_bow is not None
                        else np.zeros(1)
                    )
                    h_pos = seg_h[seg_h > 0]
                    at_tiny_net = bool(h_pos.size and float(np.median(h_pos)) <= 85.0)
                    left_court = (
                        len(h_pos) == 0
                        or (bool(np.any(seg_h == 0)) and not at_tiny_net)
                        or (len(seg_h) >= 4 and float(np.mean(seg_h == 0)) > 0.65)
                    )
                    turned_cam = int(np.sum(seg_f < 0)) >= 2
                    in_net = bool(
                        h_pos.size and float(np.median(h_pos)) <= 0.92 * med_h
                    )
                    depth_move = bool(
                        h_pos.size >= 2
                        and abs(np.log(float(h_pos[-1]) / float(h_pos[0]))) >= 0.15
                    )
                    if (
                        not left_court
                        and not turned_cam
                        and not np.any(seg_bow > 0.5)
                        and bool(np.any(seg_f > 0))
                        and (in_net or depth_move)
                    ):
                        cur_j = min(max_j, k_hit + 3)
                        continue
                if (
                    cur_j + 4 <= max_j
                    and fdir[cur_j] > 0
                    and 0 < h_main[cur_j] <= 0.92 * med_h
                ):
                    w_r = raw[cur_j : min(max_j, cur_j + 8)]
                    r_pos = np.flatnonzero(w_r >= 0.55)
                    if r_pos.size:
                        k_r = cur_j + int(r_pos[-1])
                        if not np.any(fdir[cur_j : k_r + 1] < 0) and not np.any(
                            h_main[cur_j : k_r + 1] == 0
                        ):
                            cur_j = min(max_j, k_r + 3)
                            continue
            break
        out.append((a, round(min(duration, max(b, cur_j / FPS)), 3)))
    return out


def _post_still_depth_bursts(
    frames, raw, p_start, all_walk, all_still, spans, duration, before, after
):
    """Recover brief post-stillness radial/depth sprints foreshortened in 2D rear views."""
    n = len(frames)
    if n < 20:
        return []
    seats = static_seats(frames)
    prev, nid, tracks = [], 0, {}
    for fi, frame in enumerate(frames):
        cands = []
        for row in frame:
            x, y, _w, h, _c = row[:5]
            if not (32 < h < 390 and 85 < x < 555 and 170 < y < 480):
                continue
            if seats and _on_seat(x, y, seats):
                continue
            pt = row[5:].reshape(17, 3)
            if min(pt[11:13, 2].mean(), pt[15:, 2].mean()) < 0.42:
                continue
            sh, hp, kn, ft = (pt[j : j + 2, :2].mean(0) for j in (5, 11, 13, 15))
            torso = hp[1] - sh[1]
            if torso < 0.10 * h or ft[1] < hp[1] + 0.2 * h:
                continue
            if (
                torso > 0.41 * h
                and (kn[1] - hp[1]) < 0.08 * h
                and (ft[1] - hp[1]) < 0.68 * torso
            ):
                continue
            sz = max(0.82 * h, 1.17 * (ft[1] - sh[1]))
            cands.append((sz, hp))
        cands.sort(key=lambda a: -a[0])
        valid = cands[:4]
        pairs = []
        for ci, c in enumerate(valid):
            for pi, pr in enumerate(prev):
                dist = float(
                    np.linalg.norm(pr[2] - c[1]) / c[0] + 0.18 * abs(pr[1] / c[0] - 1)
                )
                if dist < 0.9:
                    pairs.append((dist, ci, pi))
        pairs.sort()
        uc, up, matched = set(), set(), {}
        for _d, ci, pi in pairs:
            if ci not in uc and pi not in up:
                uc.add(ci)
                up.add(pi)
                matched[ci] = pi
        cur = []
        for ci, (sz, hp) in enumerate(valid):
            if ci in matched:
                tid = prev[matched[ci]][0]
            else:
                tid = nid
                nid += 1
            cur.append((tid, sz, hp))
            tracks.setdefault(tid, []).append((fi, sz, hp))
        prev = cur

    recovered = []
    for g in groups(np.flatnonzero(all_still > 0.5), 1):
        if len(g) < 12:
            continue
        t_end = int(g[-1]) + 1
        if t_end + 4 >= n:
            continue
        w0, w1 = t_end, min(n, t_end + 8)
        if any(a < (w1 / FPS + 1.0) and b > (w0 / FPS - 1.0) for a, b in spans):
            continue
        if float(all_walk[w0:w1].mean()) >= 0.25 or float(all_still[w0:w1].mean()) >= 0.25:
            continue
        if float(p_start[w0:w1].max()) < 0.35:
            continue
        max_disp = max_dh = max_dsp = 0.0
        for pts in tracks.values():
            sub = [(fi, h, hp) for fi, h, hp in pts if t_end - 1 <= fi <= w1]
            if len(sub) < 4:
                continue
            hs = np.array([q[1] for q in sub])
            hps = np.array([q[2] for q in sub])
            h0 = float(hs[0])
            pre = [(fi, h, hp) for fi, h, hp in pts if t_end - 6 <= fi <= t_end - 1]
            if len(pre) >= 3:
                pre_hps = np.array([q[2] for q in pre])
                rad = float(np.linalg.norm(pre_hps - pre_hps.mean(0), axis=1).max())
                if rad / (h0 + 1e-6) < 0.14:
                    max_disp = max(
                        max_disp, float(np.linalg.norm(hps[-1] - hps[0])) / (h0 + 1e-6)
                    )
                    max_dh = max(
                        max_dh, float(abs(np.log(float(hs.max()) / (float(hs.min()) + 1e-6))))
                    )
            for k in range(1, len(sub) - 1):
                f0, h_0, _ = sub[k - 1]
                f1, h_1, _ = sub[k]
                f2, h_2, _ = sub[k + 1]
                if f2 - f0 <= 3 and (h_1 - h_0) * (h_2 - h_1) > 0:
                    dsp = abs(np.log(h_2 / (h_0 + 1e-6))) / ((f2 - f0) / FPS)
                    if dsp > max_dsp:
                        max_dsp = float(dsp)
        radial_sprint = max_dh >= 0.32 and max_dsp >= 0.42 and max_disp >= 0.45
        lunge_burst = (
            max_dsp >= 0.60
            and float(raw[w0:w1].max()) >= 0.70
            and float(p_start[w0:w1].max()) >= 0.65
        )
        if radial_sprint or lunge_burst:
            end_f = w1
            while (
                end_f > w0 + 4
                and raw[end_f - 1] < 0.25
                and p_start[end_f - 1] < 0.45
            ):
                end_f -= 1
            a = max(0.0, w0 / FPS - min(before, 0.8))
            b = min(duration, end_f / FPS + min(after, 0.35))
            recovered.append((round(a, 3), round(b, 3)))
    return recovered


def _drop_court_entries(spans, frames, raw, n_core):
    """Reject brief straight-line walks onto a recently empty court (e.g. side changes)."""
    med_nc = float(np.median(n_core)) if len(n_core) else 0.0
    if med_nc < 3.0:
        return spans
    kept = []
    for a, b in spans:
        if b - a >= 5.0:
            kept.append((a, b))
            continue
        i0 = max(0, int(round(a * FPS)))
        i1 = min(len(raw), int(round(b * FPS)))
        if i1 - i0 < 5:
            kept.append((a, b))
            continue
        pre = n_core[max(0, i0 - 25) : i0]
        if (
            len(pre) >= 10
            and float(pre.mean()) < 0.55 * med_nc
            and float(np.percentile(raw[i0:i1], 80)) < 0.60
            and _is_straight_walk_span(frames[i0:i1])
        ):
            continue
        kept.append((a, b))
    return kept


def _is_straight_walk_span(sub_frames):
    """Return True when all moving players travel monotonically straight across the court."""
    prev, nid, tracks = [], 0, {}
    for fi, frame in enumerate(sub_frames):
        cands = sorted(athletes(frame), key=lambda c: -c[0])[:4]
        pairs = []
        for ci, c in enumerate(cands):
            for pi, pr in enumerate(prev):
                dist = float(
                    np.linalg.norm(pr[2] - c[1]) / c[0] + 0.18 * abs(pr[1] / c[0] - 1)
                )
                if dist < 0.9:
                    pairs.append((dist, ci, pi))
        pairs.sort()
        uc, up, matched = set(), set(), {}
        for _d, ci, pi in pairs:
            if ci not in uc and pi not in up:
                uc.add(ci)
                up.add(pi)
                matched[ci] = pi
        cur = []
        for ci, (sz, hip, _p) in enumerate(cands):
            if ci in matched:
                tid = prev[matched[ci]][0]
            else:
                tid = nid
                nid += 1
            cur.append((tid, sz, hip))
            tracks.setdefault(tid, []).append((sz, hip))
        prev = cur
    movers = []
    for pts in tracks.values():
        if len(pts) < 4:
            continue
        hips = np.array([q[1] for q in pts])
        hmed = float(np.median([q[0] for q in pts]))
        plen = float(np.linalg.norm(np.diff(hips, axis=0), axis=1).sum())
        disp = float(np.linalg.norm(hips[-1] - hips[0]))
        if plen / (hmed + 1e-6) > 0.30:
            movers.append((disp / (plen + 1e-6), disp / (hmed + 1e-6)))
    if not movers:
        return False
    min_eff = min(m[0] for m in movers)
    max_ndisp = max(m[1] for m in movers)
    w_eff = sum(m[0] * m[1] for m in movers) / (sum(m[1] for m in movers) + 1e-6)
    return min_eff >= 0.70 and w_eff >= 0.85 and max_ndisp >= 1.20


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

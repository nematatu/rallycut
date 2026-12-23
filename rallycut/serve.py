"""Experimental server-side inference for fixed, oblique singles views."""

from math import ceil, hypot
from statistics import median

from .pose import FPS
from .tracking import _dimensions, _link, _players, zoom_crop


def _movement(track, anchor):
    """Compare the stationary setup with the first recovery/return step."""
    setup = [p for p in track if -1 <= p.frame / FPS - anchor <= -0.35]
    response = [p for p in track if 0.35 <= p.frame / FPS - anchor <= 0.9]
    if len(setup) < 3 or len(response) < 2:
        return None
    size = median(p.height for p in track)
    x, y = median(p.x for p in setup), median(p.y for p in setup)
    if max(hypot(p.x - x, p.y - y) for p in setup) > 0.15 * size:
        return None
    dx = (median(p.x for p in response) - x) / size
    # A fast exchange can already reverse direction by the response window.
    first = [p.x for p in track if -0.2 <= p.frame / FPS - anchor <= 0.4]
    initial = (median(first) - x) / size if len(first) >= 2 else 0.0
    return x, size, dx, any(p.overhead for p in response), initial


def _window(start, end, before):
    anchor = start + before
    if start <= 0 or anchor + 0.6 >= end:
        return range(0)
    first = ceil(max(start, anchor - 1) * FPS)
    stop = ceil(min(anchor + 0.91, end) * FPS)
    return range(first, stop)


def serve_frames(spans, before):
    return {i for start, end in spans for i in _window(start, end, before)}


def auto_crop(poses, spans, meta, court, before):
    """Center between the net and the closest visible player during setup."""
    width, height = _dimensions(meta)
    if not court or min(width, height) < 4:
        return None
    left, right = court["net_base"]
    mid = (left[0] + right[0]) / 2
    bottom = (left[1] + right[1]) / 2
    top = sum(y for _, y in court["net_top"]) / 2
    scale = 640 / max(width, height)
    positions = []
    for start, end in spans:
        for i in _window(start, end, before):
            if i >= len(poses) or i / FPS > start + before:
                break
            visible = []
            for row in poses[i]:
                x = 0.5 + (float(row[0]) - 320) / (width * scale)
                y = 0.5 + (float(row[1]) - 320) / (height * scale)
                if abs(x - mid) < right[0] - left[0] and top - 0.1 < y < bottom + 0.1:
                    visible.append((float(row[3]), x, y))
            if visible:
                positions.append(max(visible))
    cx, cy = mid, (top + bottom) / 2
    if positions:
        cx = (mid + median(p[1] for p in positions)) / 2
        cy = median(p[2] for p in positions)
    return zoom_crop(meta, [min(0.75, max(0.25, c)) for c in (cx, cy)])


def _entering(track):
    """A player walking in from the image edge has no stationary setup."""
    if len(track) < 8:
        return False
    x = [p.x for p in track]
    if x[0] > 320:
        x = [640 - v for v in x]
    size = median(p.height for p in track)
    return (x[0] < 0.08 * size and x[-1] - x[0] > 0.6 * size
            and all(b > a for a, b in zip(x, x[1:])))


def reference_sizes(windows):
    """Use only well-separated two-player windows in the same camera view."""
    sizes = []
    for tracks in windows:
        if len(tracks) == 2:
            far, near = sorted(median(p.height for p in t) for t in tracks)
            if near >= 1.3 * far:
                sizes.append((far, near))
    if len(sizes) >= 2:
        return tuple(map(median, zip(*sizes)))


def select_pair(tracks, sizes):
    if not sizes or len(tracks) <= 2:
        return None
    heights = [median(p.height for p in t) for t in tracks]
    matches = [[i for i, h in enumerate(heights) if abs(h / ref - 1) <= .2]
               for ref in sizes]
    if any(len(m) != 1 for m in matches):
        return None
    (far,), (near,) = matches
    # Only ignore smaller background tracks, never an unmatched foreground player.
    if far == near or any(h >= heights[far] for i, h in enumerate(heights)
                          if i not in (far, near)):
        return None
    return tracks[far], tracks[near]


def _candidates(poses, start, end, before):
    window = _window(start, end, before)
    if not window:
        return None
    frames = range(window.start, min(len(poses), window.stop))
    tracks = _link((i, list(_players(poses[i], i))) for i in frames)
    return [t for t in tracks if len(t) >= FPS]


def _predict(candidates, start, end, before, posts, evidence, full_frame):
    anchor = start + before
    if candidates is None:
        return None, "truncated"
    if len(candidates) != 2:
        return None, "player_count"
    if full_frame and end - start < 3 and any(_entering(t) for t in candidates):
        return None, "court_entry"
    moves = [_movement(t, anchor) for t in candidates]
    if any(move is None for move in moves):
        return None, "unstable_setup"
    # Perspective makes the near player larger. Reject similar scales and
    # frontal views where moving toward the net has little horizontal motion.
    far_move, near_move = sorted(moves, key=lambda m: m[1])
    fx, fh, fd, far_high, fi = far_move
    nx, nh, nd, near_high, ni = near_move
    if nh < 1.3 * fh or abs(fx - nx) < 0.60 * nh:
        return None, "ambiguous_view"
    left, right = posts
    center = (left + right) / 2
    # The players can serve diagonally. Their setup should straddle the
    # central region of the net, not necessarily its exact midpoint.
    span = right - left
    if abs((nx + fx) / 2 - center) > span / 2 or abs(fx - nx) < 0.25 * span:
        return None, "ambiguous_position"
    # In a short serve the receiver steps in, while the server recovers
    # backwards. Both move in the same image direction in an oblique view.
    direction = 1 if fx > nx else -1
    near, far = nd * direction, fd * direction
    early_near, early_far = ni * direction, fi * direction
    evidence["spacing"] = round(abs(fx - nx) / span, 4)
    if max(near, far) < 0.04 and near + far < -0.1:
        evidence["motion_hint"] = "near"
    elif min(near, far) > -0.04 and near + far > 0.1:
        evidence["motion_hint"] = "far"
    # On a fast return both players can already be moving back. A shared
    # reversal corroborates a shorter first step.
    if min(early_near, early_far) > 0.05 and (
        early_near + early_far > 0.18 or max(near, far) < -0.1
    ):
        return "far", "first_step"
    if max(early_near, early_far) < -0.05 and (
        early_near + early_far < -0.18 or min(near, far) > 0.1
    ):
        return "near", "first_step"
    # A flick serve can send the receiver backwards for an overhead return.
    if near_high and not far_high and near < -0.18:
        return "far", "overhead_return"
    if far_high and not near_high and far > 0.18:
        return "near", "overhead_return"
    if near > 0.08 and far > -0.04 and near + far > 0.22:
        return "far", "return_step"
    if far < -0.08 and near < 0.04 and near + far < -0.22:
        return "near", "return_step"
    # When one player barely moves, require the retreat to be visible in
    # both windows and the opponent to have started in the same direction.
    if near < -0.18 and early_near < -0.05 and early_far < 0 and abs(far) < 0.1 and not near_high:
        return "near", "recovery_step"
    if far > 0.18 and early_far > 0.05 and early_near > 0 and abs(near) < 0.1 and not far_high:
        return "far", "recovery_step"
    return None, "unclear_motion"


def serve_report(poses, spans, meta, court, before, crop=None, *, serve_ml=False):
    full_width, full_height = _dimensions(meta)
    width, height, left, _ = crop or (full_width, full_height, 0, 0)
    scale = 640 / max(width, height)
    if court:
        posts = [320 + (x * full_width - left - width / 2) * scale for x, _ in court["net_base"]]
        spans = list(spans)
        windows = [_candidates(poses, a, b, before) for a, b in spans]
        sizes = reference_sizes(t for t in windows if t) if any(
            t and len(t) > 2 for t in windows
        ) else None
    rallies = []
    for index, (start, end) in enumerate(spans):
        evidence = {}
        if court:
            candidates = windows[index]
            pair = select_pair(candidates, sizes) if candidates and sizes else None
            if pair:
                # A bystander between the two players may be the actual opponent.
                left, right = sorted(median(p.x for p in t) for t in pair)
                if all(t is pair[0] or t is pair[1] or not left <= median(p.x for p in t) <= right
                       for t in candidates):
                    candidates = pair
                    evidence["background_filtered"] = True
            server, reason = _predict(candidates, start, end, before, posts, evidence, crop is None)
            if evidence.get("background_filtered") and server is None:
                # A tentative pair must not create a skipped rally or a parity hint.
                reason, evidence = "player_count", {}
            if serve_ml and reason == "unclear_motion":
                from .serve_model import supplement

                server = supplement(poses, start, end, before, evidence.get("motion_hint"))
                if server:
                    reason = "pose_model"
        else:
            server, reason = None, "no_net"
        rallies.append(dict(start=start, end=end, server=server, reason=reason, **evidence))
    return dict(version=1, court=court, rallies=rallies)


def analyze_serves(poses, spans, meta, court, before, crop, no_auto_zoom, extract_zoom, *, serve_ml=False):
    """Keep full-frame decisions and retry only unresolved setups in auto mode."""
    if not court or not spans or no_auto_zoom:
        return serve_report(poses, spans, meta, court, before, serve_ml=serve_ml)
    if crop:
        selected = serve_frames(spans, before)
        zoomed = extract_zoom(crop, selected) if selected else []
        return serve_report(zoomed, spans, meta, court, before, crop, serve_ml=serve_ml)

    result = serve_report(poses, spans, meta, court, before, serve_ml=serve_ml)
    # Keep the original retry set and crop. A clean zoom decision takes
    # priority over a pair inferred from the full-frame size distribution.
    pending = [r for r in result["rallies"]
               if r["reason"] in ("player_count", "unstable_setup") or r.get("background_filtered")]
    if not pending:
        return result
    retry = [(r["start"], r["end"]) for r in pending]
    region = auto_crop(poses, retry, meta, court, before)
    if not region:
        return result
    zoomed = extract_zoom(region, serve_frames(retry, before))
    refined = serve_report(zoomed, retry, meta, court, before, region, serve_ml=serve_ml)
    for original, updated in zip(pending, refined["rallies"]):
        if original.get("background_filtered"):
            if original["server"] and not updated["server"]:
                continue
            original.clear()
        original.update(updated)
    result["auto_crop"] = region
    return result

"""Experimental server-side inference for fixed, oblique singles views."""

from math import ceil, hypot
from statistics import median

from .pose import FPS
from .tracking import _dimensions, _link, _players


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
    return x, size, dx, any(p.overhead for p in response)


def _window(start, end, before):
    anchor = start + before
    if start <= 0 or anchor + 0.6 >= end:
        return range(0)
    first = ceil(max(start, anchor - 1) * FPS)
    stop = ceil(min(anchor + 0.91, end) * FPS)
    return range(first, stop)


def serve_frames(spans, before):
    return {i for start, end in spans for i in _window(start, end, before)}


def _predict(poses, start, end, before, posts):
    anchor = start + before
    window = _window(start, end, before)
    if not window:
        return None, "truncated"
    frames = range(window.start, min(len(poses), window.stop))
    tracks = _link((i, list(_players(poses[i], i))) for i in frames)
    candidates = [t for t in tracks if len(t) >= FPS]
    if len(candidates) != 2:
        return None, "player_count"
    moves = [_movement(t, anchor) for t in candidates]
    if any(move is None for move in moves):
        return None, "unstable_setup"
    # Perspective makes the near player larger. Reject similar scales and
    # frontal views where moving toward the net has little horizontal motion.
    (fx, fh, fd, far_high), (nx, nh, nd, near_high) = sorted(moves, key=lambda m: m[1])
    if nh < 1.3 * fh or abs(fx - nx) < 0.65 * nh:
        return None, "ambiguous_view"
    left, right = posts
    center = (left + right) / 2
    # The players can serve diagonally. Their setup should straddle the
    # central region of the net, not necessarily its exact midpoint.
    span = right - left
    if abs((nx + fx) / 2 - center) > span / 2 or abs(fx - nx) < 0.30 * span:
        return None, "ambiguous_position"
    # In a short serve the receiver steps in, while the server recovers
    # backwards. Both move in the same image direction in an oblique view.
    direction = 1 if fx > nx else -1
    near, far = nd * direction, fd * direction
    # A flick serve can send the receiver backwards for an overhead return.
    if near_high and not far_high and near < -0.18:
        return "far", "overhead_return"
    if far_high and not near_high and far > 0.18:
        return "near", "overhead_return"
    if near > 0.08 and far > -0.04 and near + far > 0.22:
        return "far", "return_step"
    if far < -0.08 and near < 0.04 and near + far < -0.22:
        return "near", "return_step"
    return None, "unclear_motion"


def serve_report(poses, spans, meta, court, before, crop=None):
    full_width, full_height = _dimensions(meta)
    width, height, left, _ = crop or (full_width, full_height, 0, 0)
    scale = 640 / max(width, height)
    if court:
        posts = [320 + (x * full_width - left - width / 2) * scale for x, _ in court["net_base"]]
    rallies = []
    for start, end in spans:
        if court:
            server, reason = _predict(poses, start, end, before, posts)
        else:
            server, reason = None, "no_net"
        rallies.append(dict(start=start, end=end, server=server, reason=reason))
    return dict(version=1, court=court, rallies=rallies)

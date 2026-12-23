"""Locate the court divider in a fixed view from dark posts and bright net tape."""

import subprocess
from itertools import combinations

import numpy as np

from .tracking import _dimensions

_WIDTH, _HEIGHT = 960, 540


def _posts(image, *, one_sided=False, mixed=False):
    # Vote for narrow dark uprights at a range of camera roll angles.
    combine = np.maximum if one_sided else np.minimum
    left, right = np.roll(image, 6, 1), np.roll(image, -6, 1)
    sides = combine(left, right)
    dark = np.clip((sides - image - 12) / 70, 0, 1)
    if mixed:
        dark = np.maximum(dark, np.clip((image - np.maximum(left, right) - 5) / 30, 0, 1))
    dark[:, :6] = dark[:, -6:] = 0
    y = np.arange(100, 430)
    x = np.arange(8, _WIDTH - 8)
    slopes = np.arange(-12, 13) / 60
    shifts = np.rint(slopes[:, None] * (y - _HEIGHT / 2)).astype(int)
    # Gather contiguous rows instead of indexing every pixel separately.
    pad = int(abs(shifts).max())
    padded = np.pad(dark, ((0, 0), (pad, pad)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, len(x), axis=1)
    votes = np.array([
        windows[y, pad + x[0] + shift].sum(axis=0)
        for shift in shifts
    ])
    for _ in range(32):
        i, j = np.unravel_index(votes.argmax(), votes.shape)
        if votes[i, j] < 12:
            break
        votes[:, max(0, j - 14):j + 15] = 0
        centers = x[j] + shifts[i]
        cols = np.clip(centers[:, None] + np.arange(-2, 3), 0, _WIDTH - 1)
        strength = dark[y[:, None], cols].max(axis=1)
        support = np.flatnonzero(np.convolve(strength, np.ones(13), "same") >= (3 if mixed else 5))
        if not len(support):
            continue
        run = max(np.split(support, np.where(np.diff(support) > (22 if mixed else 9))[0] + 1), key=len)
        top, bottom = run[0], run[-1]
        if bottom - top < 28 or not 115 <= y[top] <= 315 or y[bottom] < 225:
            continue
        # Reflections continue below a post on a polished floor. Look for
        # the sustained change in brightness at the foot of the post.
        if not mixed:
            shade = image[y[:, None], cols].min(axis=1)
            level = np.percentile(shade[top:bottom], 25) + 38
            light = np.convolve((shade > level).astype(int), np.ones(14), "valid")
            ends = np.flatnonzero(light[top + 32:] >= 13)
            if len(ends):
                bottom = top + 32 + ends[0]
        if 0 <= centers[top] < _WIDTH and 0 <= centers[bottom] < _WIDTH:
            yield (int(centers[top]), int(y[top]), int(centers[bottom]), int(y[bottom]))


def locate(image):
    """Return normalized post endpoints, or None without supporting net tape."""
    image = np.asarray(image, dtype=np.float32)
    bright = image - np.maximum(np.roll(image, 7, 0), np.roll(image, -7, 0))
    t = np.linspace(0, 1, 180)
    left, right = np.meshgrid(np.arange(-5, 8, 2), np.arange(-5, 8, 2))
    shifts = left[..., None] * (1 - t) + right[..., None] * t
    posts = sorted(_posts(image))
    if not posts:
        return _portable_net(image)
    result = _pair(bright, shifts, t, combinations(posts, 2), 10)
    if result:
        result["estimated_corners"] = _outline(image, result)
        return result
    # A dark background can hide one edge of a post. Require one clear
    # upright and a stronger tape signal. Do not extrapolate floor corners.
    candidates = _posts(image, one_sided=True)
    pairs = (sorted((a, b)) for b in candidates for a in posts)
    return _pair(bright, shifts, t, pairs, 22) or _portable_net(image)


def _portable_posts(image):
    """Find mixed light/dark uprights with a visible cap and floor stand."""
    for x, y, u, v in _posts(image, mixed=True):
        # This fallback assumes a nearly level camera and a close net.
        if v - y < 90 or abs(u - x) > .12 * (v - y) or not 10 <= u < _WIDTH - 10:
            continue
        rows = np.arange(v - 40, v + 21)[:, None]
        cols = u + np.arange(-9, 10)
        dark = np.minimum(image[rows - 6, cols], image[rows + 6, cols]) - image[rows, cols]
        foot = np.clip(dark, 0, 80).mean(axis=1)
        if foot.max() > 36:
            v = int(rows[foot.argmax(), 0])
        cap = image[y-10:y+20, max(x-4, 0):x+5]
        anchored = foot.max() > 36 and cap[:5].mean() - cap.min() > 80
        yield x, y, u, v, anchored


def _portable_net(image):
    """Recover the net only when a post, tape and opposite stand agree."""
    posts = sorted(_portable_posts(image))
    if not any(post[4] for post in posts):
        return None
    best, result = 0, None
    t = np.linspace(.04, .96, 100)
    dy = np.arange(-20, 81, 3)
    dl, dr = (a.ravel() for a in np.meshgrid(dy, dy))
    for a, b in combinations(posts, 2):
        width = b[0] - a[0]
        if not 350 <= width <= 780 or abs(a[3] - b[3]) > .08 * width:
            continue
        # An obscured tip can be displaced. Keep at least one end near
        # a visible cap and require plausible post heights at both ends.
        left, right = dl + a[1], dr + b[1]
        anchored = (a[4] & (abs(dl) < 22)) | (b[4] & (abs(dr) < 22))
        valid = (anchored & (abs(left - right) < width * .18)
                 & (left < a[3] - .16 * width) & (right < b[3] - .16 * width))
        if not valid.any():
            continue
        left, right = left[valid], right[valid]
        x = np.rint(a[0] + t * width).astype(int)
        y = np.rint(left[:, None] * (1 - t) + right[:, None] * t).astype(int)
        # White tape against a bright wall may contrast only with the mesh
        # below it. Require that transition across all five sections.
        edge = np.clip(image[y-3, x] - image[y+4, x], 0, 60)
        stripe = np.clip(image[y-3, x] - image[y-10, x], 0, 50).mean(axis=1)
        score = edge.mean(axis=1) + .4 * stripe
        score[(edge.reshape(-1, 5, 20).mean(axis=2).min(axis=1) < 30) | (stripe < 8)] = 0
        j = score.argmax()
        if score[j] < 45 or score[j] * width <= best:
            continue

        # Distinguish the opposite horizontal foot from its reflection.
        first = a[4] and abs(left[j] - a[1]) < 22
        anchor, other = (a, b) if first else (b, a)
        radius = int(width * .04)
        offset = np.arange(-radius, radius + 1)
        rows = anchor[3] + offset[:, None]
        cols = other[2] + np.arange(-10, 11)
        bar = image[rows, cols] - np.maximum(image[rows-6, cols], image[rows+4, cols])
        strength = np.clip(bar, 0, 70).mean(axis=1)
        if strength.max() < 12:
            continue
        k = (strength - abs(offset) * .5).argmax()
        if strength[k] < 10:
            continue
        foot = int(rows[k, 0])
        bases = (a[3], foot) if first else (foot, b[3])
        best = score[j] * width
        result = {
            "net_top": [[a[0] / _WIDTH, int(left[j] - 3) / _HEIGHT],
                        [b[0] / _WIDTH, int(right[j] - 3) / _HEIGHT]],
            "net_base": [[a[2] / _WIDTH, bases[0] / _HEIGHT],
                         [b[2] / _WIDTH, bases[1] / _HEIGHT]],
            "estimated_corners": None,
        }
    return result


def _pair(bright, shifts, t, pairs, threshold):
    best, result = 0, None
    for a, b in pairs:
        width = b[0] - a[0]
        if not 190 <= width <= 780 or abs(a[1] - b[1]) > 0.3 * width:
            continue
        # Search around the post tips: partial occlusions move the apparent tip.
        x = np.linspace(a[0], b[0], len(t)).astype(int)
        y = np.rint(a[1] * (1 - t) + b[1] * t + shifts).astype(int)
        samples = np.clip(bright[y, x], 0, 45)
        stripe = samples.mean(axis=2)
        # The net is about four post heights wide when viewed head-on.
        # Limit the bonus for an extra span across an adjacent court.
        span = (a[3] - a[1] + b[3] - b[1]) * 6.1 / (2 * 1.55)
        # Short posts can be foreshortened in overhead views.
        if min(a[3] - a[1], b[3] - b[1]) >= 90:
            width = min(width, span)
        score = stripe.max() * width
        if stripe.max() < threshold or score <= best:
            continue
        # A wall edge beyond the actual post can win on length alone.
        # Prefer tape supported near both ends, even when partly obscured.
        line = samples.reshape(-1, len(x))[stripe.argmax()]
        edge = min(line[:30].mean(), line[-30:].mean())
        score *= max(0.25, min(1.0, edge / max(5, stripe.max() * 0.5)))
        if score <= best:
            continue
        best = score
        result = {
            "estimated_corners": None,
            "net_top": [[p[0] / _WIDTH, p[1] / _HEIGHT] for p in (a, b)],
            "net_base": [[p[2] / _WIDTH, p[3] / _HEIGHT] for p in (a, b)],
        }
    return result


def detect_court(video, meta):
    """Use a bounded sample of keyframes to suppress players crossing the net."""
    result = _sample(video, 0)
    duration = meta.get("duration", 0)
    retries = (10, duration / 4) if duration > 60 else (10,)
    for offset in retries:
        if result is not None or duration <= offset:
            break
        # Players can obscure a post throughout the opening keyframes.
        try:
            result = _sample(video, offset)
        except subprocess.CalledProcessError:
            return None
    width, height = _dimensions(meta)
    # Do not interpret a stretched image as a camera with square pixels.
    if result and abs(width / height - _WIDTH / _HEIGHT) > 0.03:
        result["estimated_corners"] = None
    return result


def _sample(video, offset):
    seek = ["-ss", str(offset)] if offset else []
    data = subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", *seek, "-skip_frame", "nokey", "-i", str(video),
        "-map", "0:V:0", "-vf", f"scale={_WIDTH}:{_HEIGHT}:flags=fast_bilinear",
        "-frames:v", "7", "-fps_mode", "passthrough", "-pix_fmt", "gray",
        "-f", "rawvideo", "-",
    ])
    if not data:
        return None
    images = np.frombuffer(data, np.uint8).reshape(-1, _HEIGHT, _WIDTH)
    return locate(np.median(images, axis=0))


def _oblique_outline(image, top, base):
    """Fit the visible near corner and court markings in a low, oblique view."""
    heights = base[:, 1] - top[:, 1]
    if min(heights) <= 0 or max(heights) < 1.15 * min(heights):
        return None
    # Work with the closer post on the right. The near sideline runs down-left.
    flip = heights[0] > heights[1]
    if flip:
        image = image[:, ::-1]
        base = base[::-1].copy()
        base[:, 0] = _WIDTH - 1 - base[:, 0]
    (lx, ly), (rx, ry) = base
    if ry <= ly or rx < 180:
        return None

    # A stripe can be lighter or darker than the floor on both sides.
    mid = image[5:-5]
    a, b = image[:-10] - mid, image[10:] - mid
    contrast = np.maximum(np.minimum(a, b), np.minimum(-a, -b))
    stripe = np.pad(np.clip(contrast - 8, 0, 36), ((5, 5), (0, 0)))

    def support(x, y):
        valid = (x >= 0) & (x < _WIDTH - 1) & (y > 0) & (y < _HEIGHT - 1)
        ix = np.rint(x * valid).astype(int)
        iy = np.rint(y * valid).astype(int)
        return stripe[iy, ix].sum(axis=1) / np.maximum(40, valid.sum(axis=1))

    # Allow a small error in the post foot due to its reflection.
    slopes, dy = np.meshgrid(np.arange(.10, 1.30, .005), np.arange(-6, 7))
    t = np.linspace(16, 360, 96)
    side = support(rx - t, ry + dy.reshape(-1, 1) + slopes.reshape(-1, 1) * t)
    i = side.argmax()
    if side[i] < 14:
        return None
    slope, ry = slopes.flat[i], ry + dy.flat[i]

    # Search along the sideline for a cross-line that ends at the corner.
    distances = np.arange(40, min(rx, (_HEIGHT - ry) / slope), 2)
    if not len(distances):
        return None
    x, y = rx - distances[:, None], ry + distances[:, None] * slope
    t = np.linspace(10, 540, 80)
    best = 14.0
    corner = None
    for m in np.arange(.02, .40, .005):
        evidence = support(x - t, y - m * t) - support(x + t[:20], y + m * t[:20])
        j = evidence.argmax()
        if evidence[j] > best:
            best = evidence[j]
            corner = x[j, 0], y[j, 0], m
    if corner is None:
        return None
    cx, cy, m = corner

    # Homogeneous coordinates have unknown depth scales. Fix the closer post
    # at depth 1. The baseline slope constrains the opposite post's depth.
    denom = ly - cy - m * (lx - cx)
    if abs(denom) < 1:
        return None
    ratio = (ry - cy - m * (rx - cx)) / denom
    if not 1.1 < ratio < 2.5 or abs(ratio - max(heights) / min(heights)) > .2:
        return None
    depth, opposite = np.meshgrid(np.arange(.23, .85, .005), ratio + np.arange(-8, 9) * .01)
    right = np.array([rx, ry, 1])
    across = right - opposite.reshape(-1, 1) * [lx, ly, 1]
    along = depth.reshape(-1, 1) * [cx, cy, 1] - right

    def project(width, length):
        point = right - across * (width / 6.1) + along * (length / 6.7)
        return point[:, :2] / point[:, 2:]

    def segment(u, v):
        t = np.linspace(.01, .99, 72)
        return support(*(u.T[:, :, None] * (1 - t) + v.T[:, :, None] * t))

    # Both markings must agree with the end line. Other sports often
    # share the same floor, so a single strong stripe is insufficient.
    end = segment(project(6.1, 6.7), project(0, 6.7))
    service = segment(project(6.1, 5.94), project(0, 5.94))
    singles = segment(project(.46, 0), project(.46, 6.7))
    j = (end + service + singles).argmax()
    if min(end[j], service[j], singles[j]) < 10:
        return None
    corners = ((6.1, 6.7), (0, 6.7), (0, -6.7), (6.1, -6.7))
    xy = np.array([project(w, length)[j] for w, length in corners])
    if flip:
        xy = xy[[1, 0, 3, 2]]
        xy[:, 0] = _WIDTH - 1 - xy[:, 0]
    return np.round(xy / [_WIDTH, _HEIGHT], 5).tolist()


def _outline(image, net):
    """Fit an approximate doubles rectangle, allowing for uncertain post feet.

    Approximate the two post depths by inverse apparent height, using a
    centered pinhole camera. Rank plausible projections by visible floor lines.
    """
    top, base = np.asarray([net["net_top"], net["net_base"]]) * [_WIDTH, _HEIGHT]
    refined = _oblique_outline(image, top, base)
    if refined is not None:
        return refined
    center = np.array([_WIDTH, _HEIGHT]) / 2
    # A reflection or obstacle can shift the detected post foot. Test small
    # vertical corrections and a range of focal lengths (pixels at 960 wide).
    delta = np.arange(-16, 17, 4)
    dl, dr, focal = (a.ravel() for a in np.meshgrid(delta, delta, np.arange(440, 1321, 80)))
    offsets = np.stack([dl, dr], axis=1)
    pixels = base - center + offsets[:, :, None] * [0, 1]
    heights = base[:, 1] - top[:, 1] + offsets
    depth = 1.55 / np.maximum(heights, 1)
    z = np.broadcast_to(focal[:, None, None], pixels[:, :, :1].shape)
    ground = np.concatenate([pixels, z], axis=2)
    ground *= depth[:, :, None]
    across = ground[:, 1] - ground[:, 0]
    width = np.linalg.norm(across, axis=1)
    down = np.array([np.mean((base[:, 0] - top[:, 0]) / (base[:, 1] - top[:, 1])), 1, 0])
    along = np.cross(across, down)
    along *= 6.7 / np.maximum(np.linalg.norm(along, axis=1)[:, None], 1e-9)
    corners = np.concatenate([ground - along[:, None], ground[:, ::-1] + along[:, None]], axis=1)
    valid = (abs(width - 6.1) < 0.45) & (corners[:, :, 2].min(axis=1) > 0.5)
    if not valid.any():
        return None
    points = corners[valid]
    xy = center + points[:, :, :2] * focal[valid, None, None] / points[:, :, 2:]
    scores = -4 * abs(width[valid] - 6.1) - abs(offsets[valid]).sum(axis=1) / 6
    # A painted line differs from the floor on both sides of its center.
    t = np.linspace(0.05, 0.95, 96)[None, :, None]
    support = np.zeros_like(scores)
    for a, b in ((1, 2), (3, 0)):
        scores[np.linalg.norm(xy[:, a] - xy[:, b], axis=1) < 80] = -np.inf
    for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
        start = xy[:, a, None]
        vector = xy[:, b, None] - start
        sample = start + vector * t
        length = np.linalg.norm(vector, axis=2, keepdims=True)
        normal = vector[:, :, ::-1] * [-1, 1] * 5 / np.maximum(length, 1e-9)
        inside = ((sample >= 6) & (sample < [_WIDTH - 6, _HEIGHT - 6])).all(axis=2)
        x, y = np.rint(np.where(inside[..., None], sample, 8)).astype(int).transpose(2, 0, 1)
        dx, dy = np.rint(normal).astype(int).transpose(2, 0, 1)
        high = image[y, x] - image[y + dy, x + dx]
        low = image[y, x] - image[y - dy, x - dx]
        strength = np.where(high * low > 0, np.minimum(abs(high), abs(low)), 0)
        support += (np.minimum(strength, 50) * inside).mean(axis=1)
    best = np.argmax(scores + support)
    if not np.isfinite(scores[best]) or support[best] < 8:
        return None
    return np.round(xy[best] / [_WIDTH, _HEIGHT], 5).tolist()

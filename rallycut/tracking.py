"""Short player tracks in fixed-camera rallies. Never used by cut detection."""

from dataclasses import dataclass
from math import ceil, hypot, log, sqrt
from statistics import median

from .pose import FPS


@dataclass
class Observation:
    frame: int
    x: float
    y: float
    height: float
    feet: tuple
    overhead: bool


def _players(frame, index):
    for row in frame:
        h = float(row[3])
        if row[4] < 0.3 or h < 28:
            continue
        p = row[5:].reshape(17, 3)
        if p[11:13, 2].mean() < 0.42 or p[15:, 2].mean() < 0.4:
            continue
        hip = p[11:13, :2].mean(axis=0)
        feet = p[15:, :2].mean(axis=0)
        if feet[1] - hip[1] < h * 0.2:
            continue
        overhead = any(w[2] > 0.45 and hip[1] - w[1] > 0.46 * h for w in p[9:11])
        yield Observation(index, float(hip[0]), float(hip[1]), h, tuple(map(float, feet)), overhead)


def _cost(track, obs):
    last = track[-1]
    gap = obs.frame - last.frame
    x, y = last.x, last.y
    if len(track) > 1:
        prev = track[-2]
        dt = last.frame - prev.frame
        x += (last.x - prev.x) * gap / dt * 0.7
        y += (last.y - prev.y) * gap / dt * 0.7
    scale = abs(log(obs.height / last.height))
    distance = hypot(x - obs.x, y - obs.y) / max(obs.height, last.height)
    return distance / sqrt(gap) + scale + 0.1 * (gap - 1)


def _link(frames):
    tracks = []
    active = []
    for index, players in frames:
        # Allow a short occlusion, but never fill in unobserved positions.
        active = [t for t in active if index - t[-1].frame <= 3]
        pairs = sorted(
            (_cost(track, obs), i, j)
            for i, track in enumerate(active) for j, obs in enumerate(players)
        )
        used, assigned = set(), set()
        for cost, i, j in pairs:
            if cost > 0.85:
                break
            if i not in used and j not in assigned:
                active[i].append(players[j])
                used.add(i)
                assigned.add(j)
        for j, obs in enumerate(players):
            if j not in assigned:
                track = [obs]
                tracks.append(track)
                active.append(track)
    return [track for track in tracks if len(track) >= 3]


def _calibrate(frames):
    # Estimate depth from apparent size only when two distinct scales coexist.
    pairs = []
    for _, players in frames:
        if len(players) >= 2:
            heights = sorted(p.height for p in players)
            if heights[-1] >= 1.35 * heights[0]:
                pairs.append((heights[0], heights[-1]))
    if len(pairs) < FPS:
        return None
    return median(a for a, _ in pairs), median(b for _, b in pairs)


def _side(track, scales):
    if not scales:
        return None
    far, near = scales
    size = median(p.height for p in track)
    cutoff = sqrt(far * near)
    if far * 0.65 <= size < cutoff * 0.94:
        return "far"
    if cutoff * 1.06 < size <= near * 1.6:
        return "near"
    return None


def _dimensions(meta):
    width, height = meta["width"], meta["height"]
    if abs(meta.get("rotation", 0)) % 180 == 90:
        width, height = height, width
    return width, height


def zoom_crop(meta, center):
    """Return an even-aligned 2x crop in displayed source pixels."""
    width, height = _dimensions(meta)
    if min(width, height) < 4 or any(not 0.25 <= x <= 0.75 for x in center):
        raise ValueError("Zoom center X and Y must each be between 0.25 and 0.75")
    w, h = width // 4 * 2, height // 4 * 2
    x, y = (2 * round((c - 0.25) * n / 2) for c, n in zip(center, (width, height)))
    return w, h, x, y


def player_tracks(poses, spans, meta, crop=None):
    """Return image-relative ankle midpoints at source timestamps."""
    full_w, full_h = _dimensions(meta)
    width, height, left, top = crop or (full_w, full_h, 0, 0)
    scale = 640 / max(width, height)

    def normalize(value, extent, offset, full):
        fraction = (offset + extent / 2 + (value - 320) / scale) / full
        return round(min(1.0, max(0.0, fraction)), 5)

    def observations(start, end):
        for i in range(ceil(start * FPS), min(len(poses), ceil(end * FPS))):
            yield i, list(_players(poses[i], i))

    groups = [list(observations(a, b)) for a, b in spans]
    scales = _calibrate(frame for group in groups for frame in group)
    rallies = []
    for (a, b), group in zip(spans, groups):
        tracks = []
        for tid, track in enumerate(_link(group), 1):
            samples = [
                [
                    p.frame / FPS,
                    normalize(p.feet[0], width, left, full_w),
                    normalize(p.feet[1], height, top, full_h),
                ]
                for p in track
            ]
            tracks.append(dict(id=tid, side=_side(track, scales), samples=samples))
        rallies.append(dict(start=a, end=b, tracks=tracks))
    return dict(version=1, fps=FPS, rallies=rallies)

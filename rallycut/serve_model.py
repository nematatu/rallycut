"""Optional singles classifier using already extracted pose windows."""

from math import log
from statistics import median

import numpy as np

from .pose import FPS
from .serve import _window
from .tracking import _link, _players

# L2 logistic fit on 28 labeled setups in five fixed-camera singles clips.
# Same feature order and normalization as tools.bench_serve.fit with zoom + wrists.
_WEIGHTS = np.array([
    -8.0619114567, -5.4107825818, -0.7943478138, 1.8971064105,
    -3.1513239672, 5.4099979398, -1.4941463585, -1.0759344312,
    -8.5254671594, 0.0, 0.3039403093, -1.4931534813,
])


def motion(track, anchor, direction, arms):
    """Normalize motion by height, with positive x pointing at the opponent."""
    before = [p for p in track if p.frame / FPS < anchor - .3]
    after = [p for p in track if p.frame / FPS > anchor + .25]
    if len(before) < 2 or len(after) < 2:
        return None
    height = median(p.height for p in track)
    x = median(p.x for p in before)
    y = median(p.y for p in before)
    arm_features = []
    if arms is not None:
        for period in (before, [p for p in track if abs(p.frame / FPS - anchor) <= .3], after):
            observed = [arms[id(p)] for p in period if id(p) in arms]
            if not observed:
                return None
            arm_features.extend(np.median(observed, axis=0))
    return np.array([
        *arm_features,
        direction * (after[0].x - x) / height,
        direction * (median(p.x for p in after) - x) / height,
        (median(p.y for p in after) - y) / height,
        max(p.overhead for p in after),
        max(abs(p.x - x) for p in before) / height,
        direction * (median(p.feet[0] for p in after) - median(p.feet[0] for p in before)) / height,
    ], dtype=float)


def track_window(poses, start, end, wrists, cache=None, *, before=1):
    window = _window(start, end, before)
    frames, arms = cache if cache is not None else ({}, {} if wrists else None)

    def observations(i):
        for row in poses[i]:
            for player in _players([row], i):
                if wrists:
                    hands = row[5:].reshape(17, 3)[9:11]
                    hands = hands[hands[:, 2] >= .35]
                    if len(hands):
                        arms[id(player)] = ((player.y - min(hands[:, 1])) / player.height,
                                            max(abs(hands[:, 0] - player.x)) / player.height)
                yield player

    for i in window:
        if i < len(poses) and i not in frames:
            frames[i] = list(observations(i))
    tracks = _link((i, frames[i]) for i in window if i in frames)
    return [track for track in tracks if len(track) >= FPS], arms


def features(poses, start, end, wrists=False):
    tracks, arms = track_window(poses, start, end, wrists)
    return pair_vector(tracks, start + 1, arms)


def pair_vector(tracks, anchor, arms):
    if len(tracks) != 2:
        return None
    far, near = sorted(tracks, key=lambda t: median(p.height for p in t))
    if median(p.height for p in near) < 1.15 * median(p.height for p in far):
        return None
    direction = 1 if far[0].x > near[0].x else -1
    a = motion(near, anchor, direction, arms)
    b = motion(far, anchor, -direction, arms)
    if a is None or b is None:
        return None
    return a - b


def supplement(poses, start, end, before, hint):
    """Require at least 4:1 model odds and veto contradictory motion."""
    tracks, arms = track_window(poses, start, end, True, before=before)
    x = pair_vector(tracks, start + before, arms)
    if x is None:
        return None
    value = float(x @ _WEIGHTS)
    if not np.isfinite(value) or abs(value) < log(4):
        return None
    side = "near" if value > 0 else "far"
    return side if hint in (None, side) else None

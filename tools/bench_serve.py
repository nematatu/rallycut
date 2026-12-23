"""Offline singles benchmark on labeled, local RallyCut pose windows."""

import argparse
import json
from math import hypot
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from rallycut.pose import FPS
from rallycut.score import score_report
from rallycut.serve import _movement, _window, analyze_serves, reference_sizes, select_pair
from rallycut.tracking import _link, _players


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


def track_window(poses, start, end, wrists, cache=None):
    window = _window(start, end, 1)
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
    return pair_vector(tracks, start, arms)


def pair_vector(tracks, start, arms):
    if len(tracks) != 2:
        return None
    far, near = sorted(tracks, key=lambda t: median(p.height for p in t))
    if median(p.height for p in near) < 1.15 * median(p.height for p in far):
        return None
    direction = 1 if far[0].x > near[0].x else -1
    a = motion(near, start + 1, direction, arms)
    b = motion(far, start + 1, -direction, arms)
    if a is None or b is None:
        return None
    return a - b


def recover(data, missing, cache):
    """Retry unresolved predictions without changing training or earlier decisions."""
    for key, windows in cache.items():
        crowded = [span for span in missing if len(windows[span][0]) > 2]
        if not crowded:
            continue
        # Some rallies were resolved before zooming. Use their cached poses
        # for scale only, without computing wrist features a second time.
        for span in data["spans"]:
            span = tuple(span)
            if span not in windows:
                windows[span] = track_window(data[key], *span, False)
        sizes = reference_sizes(tracks for tracks, _ in windows.values())
        for span in crowded:
            tracks, arms = windows[span]
            pair = select_pair(tracks, sizes)
            if pair:
                x = pair_vector(pair, span[0], arms)
                if x is not None:
                    yield missing.pop(span), x


def setup_motion(track, anchor):
    before = [p for p in track if p.frame / FPS < anchor - .3]
    after = [p for p in track if p.frame / FPS > anchor + .25]
    h = median(p.height for p in track)
    x, y = median(p.x for p in before), median(p.y for p in before)

    def distance(p):
        return hypot(p.x - x, p.y - y) / h

    return max(map(distance, before)), median(map(distance, after))


def search_setup(poses, start, end, previous_end, wrists):
    """Find the first still-to-moving transition, without crossing a rally boundary."""
    if not _window(start, end, 1):
        return None
    cache = {}, {} if wrists else None
    for offset in range(-2 * FPS, 2 * FPS + 1):
        candidate = start + offset / FPS
        if candidate < previous_end or candidate <= 0:
            continue
        window = _window(candidate, end, 1)
        if sum(i < len(poses) and len(poses[i]) >= 2 for i in window) < FPS:
            continue
        tracks, arms = track_window(poses, candidate, end, wrists, cache)
        anchor = candidate + 1
        if len(tracks) != 2 or not all(_movement(t, anchor) for t in tracks):
            continue
        x = pair_vector(tracks, candidate, arms)
        if x is None:
            continue
        setup, response = zip(*(setup_motion(t, anchor) for t in tracks))
        if max(setup) < .08 and max(response) > .2:
            return anchor, x


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -40, 40)))


def fit(samples):
    """L2-regularized logistic regression. Scale from training observations only."""
    pairs = [(x, label == "N") for x, label in samples if x is not None and label in ("N", "F")]
    if len({y for _, y in pairs}) < 2:
        raise ValueError("Training requires both serve sides")
    x, y = map(np.asarray, zip(*pairs))
    scale = np.maximum(np.sqrt(np.mean(x*x, axis=0)), .05)
    x = x / scale
    w = np.zeros(x.shape[1])
    penalty = 2 * np.eye(len(w))
    for _ in range(12):
        p = sigmoid(x @ w)
        h = x.T @ ((p * (1 - p))[:, None] * x) + penalty
        step = np.linalg.solve(h, x.T @ (p - y) + penalty @ w)
        w -= step
        if np.linalg.norm(step) < 1e-7:
            break
    return w / scale, len(pairs)


def load(path):
    data = json.loads(path.read_text())
    if len(data["spans"]) != len(data["labels"]) or set(data["labels"]) - set("NF?-"):
        raise ValueError(f"Invalid labels for {path}")
    if not data["id"] or not data["group"]:
        raise ValueError("Missing recording or group ID")
    for key, name in (("poses", path.stem), ("zoomed", path.stem + "z")):
        if key == "zoomed" and not data["zoom"]:
            continue
        with np.load(path.with_name(name + ".npz")) as f:
            data[key] = np.split(f["poses"], f["offsets"])
    return data


def vector(data, span, zoom, wrists, cache=None):
    for key in (("poses", "zoomed") if zoom else ("poses",)):
        if key not in data:
            continue
        tracks, arms = track_window(data[key], *span, wrists)
        if cache is not None:
            cache.setdefault(key, {})[tuple(span)] = tracks, arms
        x = pair_vector(tracks, span[0], arms)
        if x is not None:
            return x


def predict(data, weights, mode, zoom, wrists, recover_pairs=False, retime=False):
    spans, poses = data["spans"], data["poses"]
    def zoom_cache(crop, frames):
        if not data["zoom"] or tuple(data["zoom"]["crop"]) != tuple(crop):
            raise ValueError("Stale zoom cache")
        return data["zoomed"]

    if mode == "ml":
        report = dict(version=1, court=None, rallies=[
            dict(start=a, end=b, server=None, reason="unknown") for a, b in spans
        ])
    else:
        report = analyze_serves(poses, spans, data["meta"], data["court"], 1,
                                None, False, zoom_cache)
    if mode != "rule":
        # Keep existing decisions, including parity recovery, in hybrid mode.
        recovered = score_report(report)["rallies"] if mode == "hybrid" else []
        fixed = {r.get("detection_index", i): r["server"]
                 for i, r in enumerate(recovered, 1) if r["server"]}
        cache = {} if recover_pairs else None
        missing = {}
        for i, row in enumerate(report["rallies"], 1):
            if i in fixed:
                row["server"] = fixed[i]
                continue
            if row["reason"] == "court_entry":
                continue
            span = row["start"], row["end"]
            x = vector(data, span, zoom, wrists, cache)
            if x is None:
                missing[span] = row
                continue
            p = sigmoid(x @ weights)
            if mode == "ml" or max(p, 1-p) >= .8:
                row.update(server="near" if p >= .5 else "far", reason="model")
        if recover_pairs:
            for row, x in recover(data, missing, cache):
                p = sigmoid(x @ weights)
                if max(p, 1-p) >= .8:
                    row.update(server="near" if p >= .5 else "far", reason="recovered_pair")
        if retime:
            for i, row in enumerate(report["rallies"]):
                if (row["start"], row["end"]) not in missing:
                    continue
                previous = spans[i-1][1] if i else 0
                result = search_setup(poses, row["start"], row["end"], previous, wrists)
                if result is not None:
                    anchor, x = result
                    p = sigmoid(x @ weights)
                    if max(p, 1-p) >= .8:
                        row.update(server="near" if p >= .5 else "far",
                                   reason="setup_motion", anchor=anchor)
    return score_report(report)


def metrics(report, labels):
    rows = {r.get("detection_index", i): r for i, r in enumerate(report["rallies"], 1)}
    guesses = "".join({"near": "N", "far": "F", None: "?"}[rows[i]["server"]]
                      if i in rows else "-" for i in range(1, len(labels)+1))
    valid = [(a, b) for a, b in zip(labels, guesses) if a in "NF"]
    ref = [0, 0]
    scores = []
    active = [i for i, label in enumerate(labels, 1) if label != "-"]
    for i, j in zip(active, active[1:]):
        if labels[j-1] == "?":
            break
        ref[int(labels[j-1] == "F")] += 1
        scores.append(rows.get(i, {}).get("score_after") == ref)
    return dict(predictions=guesses, total=len(valid), decided=sum(b in "NF" for a, b in valid),
                correct=sum(a == b for a, b in valid), cumulative=sum(scores),
                checkpoints=len(scores), final=scores[-1] if scores and len(scores) == len(active) - 1 else None)


def benchmark(train, test, zoom=False, wrists=False, recover_pairs=False, retime=False):
    ids = [d["id"] for d in train + test]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate recording")
    if {d["group"] for d in train} & {d["group"] for d in test}:
        raise ValueError("Train and test groups overlap")
    samples = [(vector(d, span, zoom, wrists), label) for d in train
               for span, label in zip(d["spans"], d["labels"])]
    weights, count = fit(samples)
    result = {}
    for d in test:
        modes = {}
        for mode in ("rule", "ml", "hybrid"):
            times = []
            for _ in range(11):
                start = perf_counter()
                report = predict(d, weights, mode, zoom, wrists, recover_pairs, retime)
                times.append((perf_counter() - start) * 1000)
            modes[mode] = dict(metrics(report, d["labels"]), ms=median(times[1:]))
        result[d["id"]] = dict(labels=d["labels"], training=count, modes=modes)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", nargs="+", required=True, type=Path)
    parser.add_argument("--test", nargs="+", required=True, type=Path)
    parser.add_argument("--zoom", action="store_true", help="Reuse the baseline zoom cache")
    parser.add_argument("--wrists", action="store_true", help="Require hand measurements")
    parser.add_argument("--recover-pairs", action="store_true",
                        help="Retry crowded singles windows using same-view player heights")
    parser.add_argument("--retime", action="store_true",
                        help="Search full-frame poses for a nearby setup on abstentions")
    args = parser.parse_args()
    results = benchmark(list(map(load, args.train)), list(map(load, args.test)),
                        args.zoom, args.wrists, args.recover_pairs, args.retime)
    print(json.dumps(results, indent=2))

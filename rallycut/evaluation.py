"""One-to-one interval metrics for a fully reviewed recording."""

import json
from statistics import median


def reviewed_spans(path, duration):
    data = json.loads(path.read_text(encoding="utf8"))
    if not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("rallies"), list):
        raise ValueError("Expected a version 1 labels.json file")
    spans = []
    for i, item in enumerate(data["rallies"], 1):
        if not isinstance(item, dict) or item.get("reviewed") is not True:
            raise ValueError(f"Review all rallies before evaluation (unreviewed rally #{i})")
        a, b = item.get("start"), item.get("end")
        if not (
            type(a) in (int, float) and type(b) in (int, float)
            and 0 <= a < b <= duration + 0.0005
            and (not spans or spans[-1][1] <= a)
        ):
            raise ValueError(f"Invalid, overlapping or unsorted interval at rally #{i}")
        spans.append((a, b))
    if not spans and data.get("reviewed_empty") is not True:
        raise ValueError("Confirm an empty recording with reviewed_empty=true in labels.json")
    return spans


def evaluate(expected, detected):
    # Both sequences are sorted and internally disjoint. At IoU >= 1/2,
    # eligible pairs cannot cross. Advance both cursors on a match.
    i = j = 0
    misses, extras = [], []
    starts, ends = [], []
    while i < len(expected) and j < len(detected):
        a, b = expected[i]
        c, d = detected[j]
        overlap = min(b, d) - max(a, c)
        union = max(b, d) - min(a, c)
        if 2 * overlap >= union - 1e-9:
            starts.append(abs(a - c))
            ends.append(abs(b - d))
            i += 1
            j += 1
        elif b <= d:
            misses.append(expected[i])
            i += 1
        else:
            extras.append(detected[j])
            j += 1
    misses.extend(expected[i:])
    extras.extend(detected[j:])
    n, m, matched = len(expected), len(detected), len(starts)
    return {
        "iou_threshold": 0.5,
        "reference": n, "detected": m, "matched": matched,
        "precision": matched / m if m else None,
        "recall": matched / n if n else None,
        "f1": 2 * matched / (n + m) if n + m else None,
        "median_start_error_sec": round(median(starts), 6) if matched else None,
        "median_end_error_sec": round(median(ends), 6) if matched else None,
        "missed": misses, "false_positives": extras,
    }

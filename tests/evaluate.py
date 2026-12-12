"""Compare sorted disjoint intervals (seconds), allowing no tolerance."""

import json
import sys
from pathlib import Path


def evaluate(truth, spans, duration):
    def overlap(x, y):
        return max(0, min(x[1], y[1]) - max(x[0], y[0]))

    play = sum(b - a for a, b in truth)
    kept = sum(b - a for a, b in spans)
    covered = sum(overlap(x, y) for x in truth for y in spans)
    complete = [any(a <= x and y <= b for a, b in spans) for x, y in truth]
    extra = kept - covered
    return {
        "rallies": len(truth),
        "clips": len(spans),
        "incomplete": [i + 1 for i, ok in enumerate(complete) if not ok],
        "unrelated": sum(not any(overlap(s, t) for t in truth) for s in spans),
        "split": sum(sum(overlap(s, t) > 0 for s in spans) > 1 for t in truth),
        "joined": sum(sum(overlap(s, t) > 0 for t in truth) > 1 for s in spans),
        "play": round(play, 2),
        "kept": round(kept, 2),
        "missing": round(play - covered, 2),
        "extra": round(extra, 2),
        "rest_removed": round(1 - extra / (duration - play), 4)
        if duration > play
        else None,
    }


if __name__ == "__main__":
    gt, report = [json.loads(Path(p).read_text()) for p in sys.argv[1:]]
    print(json.dumps(evaluate(gt, report["intervals"], report["duration"]), indent=2))

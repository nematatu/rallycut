"""Compare moving singles pairs in full and square portrait pose windows."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from rallycut.court import detect_court
from rallycut.media import probe_meta
from rallycut.pose import extract
from rallycut.serve import _candidates, serve_frames
from rallycut.tracking import _dimensions


def portrait_crop(meta, court=None):
    width, height = _dimensions(meta)
    if width >= height or width < 4:
        raise ValueError("Expected portrait footage")
    side = width // 2 * 2
    if court:
        center = median(y for _, y in court["net_top"]) * height
        top = min((height-side)//2, max(0, round((center-side/2)/2))) * 2
    else:
        top = (height - side) // 6 * 2
    return side, side, 0, top


def moving_pair(tracks):
    active = []
    for track in tracks or ():
        height = median(p.height for p in track)
        x = [p.x for p in track]
        if max(x) - min(x) > .12 * height:
            active.append((median(p.y for p in track), height, median(x)))
    if len(active) != 2:
        return None
    far, near = sorted(active)
    if near[1] < 1.15 * far[1] or near[0] - far[0] < .5 * near[1]:
        return None
    return far, near


def evaluate(poses, spans, meta, crop=None):
    width, height = _dimensions(meta)
    w, h, left, top = crop or (width, height, 0, 0)
    scale = max(w, h) / 640
    rows = []
    for a, b in spans:
        tracks = _candidates(poses, a, b, 1)
        if tracks is None:
            continue
        pair = moving_pair(tracks)
        hips = []
        for y, _, x in pair or ():
            hips.append([round((left+w/2+(x-320)*scale)/width, 4),
                         round((top+h/2+(y-320)*scale)/height, 4)])
        rows.append(dict(start=a, tracks=len(tracks), far_near=hips))
    return dict(pairs=sum(bool(r["far_near"]) for r in rows), windows=len(rows), rows=rows)


def compare(video, spans):
    meta = probe_meta(video)
    crop = portrait_crop(meta)
    selected = serve_frames(spans, 1)
    if not selected:
        raise ValueError("No complete setup windows")
    regions = {"full": None, "square": crop}
    aligned = portrait_crop(meta, detect_court(video, meta))
    if aligned != crop:
        regions["net"] = aligned
    results = {}
    for name, region in regions.items():
        start = perf_counter()
        poses = extract(video, crop=region, inference_frames=selected)
        results[name] = evaluate(poses, spans, meta, region)
        results[name]["seconds"] = perf_counter() - start
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("spans", type=Path, help="JSON array of [start, end] with one second pre-roll")
    args = parser.parse_args()
    print(json.dumps(compare(args.video, json.loads(args.spans.read_text())), indent=2))

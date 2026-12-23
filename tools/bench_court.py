"""Compare two trusted court.py files on frozen, local 960x540 samples."""

import argparse
import hashlib
import importlib.util
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np

SIZE = np.array([960, 540])
COURT = np.array([[0, 0], [6.1, 0], [6.1, 13.4], [0, 13.4]])


def sample(path):
    if "edited" in (part.casefold() for part in path.resolve().parts):
        raise ValueError(f"Excluded edited directory: {path}")
    if path.suffix == ".npy":
        image = np.load(path, allow_pickle=False)
    else:
        raw = subprocess.check_output([
            "ffmpeg", "-nostdin", "-v", "error", "-skip_frame", "nokey", "-i", str(path),
            "-map", "0:V:0", "-vf", "scale=960:540:flags=fast_bilinear", "-frames:v", "7",
            "-fps_mode", "passthrough", "-pix_fmt", "gray", "-f", "rawvideo", "-",
        ])
        if not raw:
            raise ValueError(f"No keyframes: {path}")
        image = np.median(np.frombuffer(raw, np.uint8).reshape(-1, 540, 960), axis=0)
    if image.shape != (540, 960) or not np.isfinite(image).all():
        raise ValueError(f"Invalid image: {path}")
    return np.ascontiguousarray(image, dtype=np.float32)


def validate(rows):
    splits, ids, hashes = {}, set(), set()
    for row in rows:
        for key in ("id", "venue", "view", "angle", "source", "split", "file", "reference"):
            if not isinstance(row[key], str) or not row[key].strip():
                raise ValueError(key)
        if row["id"] in ids or row["sha256"] in hashes:
            raise ValueError(f"Duplicate sample {row['id']}")
        ids.add(row["id"])
        hashes.add(row["sha256"])
        for key in ("venue", "source", "view"):
            if splits.setdefault((key, row[key]), row["split"]) != row["split"]:
                raise ValueError(f"Split overlap: {row[key]}")
        for key, width in (("points", 4), ("feet", 2)):
            if key not in row:
                continue
            a = np.asarray(row[key], dtype=float)
            if (a.ndim != 2 or a.shape[1] != width or len(a) < 2 or not np.isfinite(a).all()
                    or (a < 0).any() or (a[:, -2:] >= SIZE).any()
                    or len(np.unique(a[:, :2], axis=0)) != len(a)
                    or (key == "feet" and len(a) != 2)
                    or (key == "points" and (a[:, :2] > [6.1, 13.4]).any())):
                raise ValueError(f"Invalid {key}: {row['id']}")
    if not rows:
        raise ValueError("No samples")


def project(corners, points):
    """Map court metres to image pixels via the predicted doubles rectangle."""
    xy = np.asarray(corners) * SIZE
    matrix = []
    for (x, y), (u, v) in zip(COURT, xy, strict=True):
        matrix.extend([[x, y, 1, 0, 0, 0, -u*x, -u*y],
                       [0, 0, 0, x, y, 1, -v*x, -v*y]])
    h = np.r_[np.linalg.solve(matrix, xy.ravel()), 1].reshape(3, 3)
    if not np.all(np.c_[COURT, np.ones(4)] @ h[2] > 0):
        raise ValueError("Invalid projection")
    p = np.c_[points, np.ones(len(points))] @ h.T
    return p[:, :2] / p[:, 2:]


def errors(row, result, key):
    if key not in row or not result:
        return None
    refs = np.asarray(row[key])
    if key == "feet":
        predicted = np.asarray(result["net_base"]) * SIZE
    else:
        if result["estimated_corners"] is None:
            return None
        try:
            predicted = project(result["estimated_corners"], refs[:, :2])
        except (ValueError, np.linalg.LinAlgError):
            return None
    return np.linalg.norm(predicted - refs[:, -2:], axis=1).tolist()


def measure(image, models, repeats):
    times = [[], []]
    results = [None, None]
    for i in range(repeats):
        for j in ((0, 1) if i % 2 == 0 else (1, 0)):
            frame = image.copy()
            start = time.perf_counter_ns()
            prediction = models[j].locate(frame)
            times[j].append((time.perf_counter_ns() - start) / 1e6)
            if i and results[j] != prediction:
                raise ValueError("Non-deterministic output")
            results[j] = prediction
    return [dict(prediction=p, ms=t) for p, t in zip(results, times)]


def summary(rows, key, threshold):
    labeled = [r for r in rows if key in r]
    stats = {"samples": len(rows), "labeled": len(labeled)}
    for name in ("before", "after"):
        ms = [np.median(r[name]["ms"]) for r in rows]
        errs = [r[name][key] for r in labeled]
        hits = [e is not None and max(e) <= threshold for e in errs]
        views = {r["view"] for r in labeled}
        rates = [np.mean([hit for r, hit in zip(labeled, hits) if r["view"] == view])
                 for view in sorted(views)]
        stats[name] = dict(valid=sum(e is not None for e in errs), hits=sum(hits),
                           view_rate=float(np.mean(rates)) if rates else None,
                           p50_ms=float(np.median(ms)), p95_ms=float(np.percentile(ms, 95)))
    paired = [r for r in labeled if all(r[n][key] is not None for n in ("before", "after"))]
    stats["paired"] = len(paired)
    for name in ("before", "after"):
        stats[name]["paired_px"] = (float(np.median([np.mean(r[name][key]) for r in paired]))
                                    if paired else None)
    return stats


def load(path):
    spec = importlib.util.spec_from_file_location("rallycut._benchmark", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("manifest", "before", "after", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=20)
    parser.add_argument("--split", required=True)
    args = parser.parse_args()
    if args.repeats < 2 or args.repeats % 2 or not 0 < args.threshold < float("inf"):
        parser.error("Use a positive even repeat count and a positive finite threshold")
    raw = args.manifest.read_bytes()
    rows = json.loads(raw)
    validate(rows)
    rows = [r for r in rows if r["split"] == args.split]
    if not rows:
        parser.error("Empty split")
    paths = (args.before, args.after)
    models = [load(p) for p in paths]
    for index, row in enumerate(rows):
        image = sample(args.manifest.parent / row["file"])
        if hashlib.sha256(image.tobytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Input changed: {row['id']}")
        if index == 0:
            for model in models:
                model.locate(image.copy())
        for name, data in zip(("before", "after"), measure(image, models, args.repeats)):
            for key in ("points", "feet"):
                data[key] = errors(row, data["prediction"], key)
            row[name] = data
    groups = {"all": rows}
    for field in ("angle", "venue", "reference"):
        for value in sorted({r[field] for r in rows}):
            groups[field + "/" + value] = [r for r in rows if r[field] == value]
    report = {label: {key: summary(group, key, args.threshold) for key in ("points", "feet")}
              for label, group in groups.items()}
    result = dict(manifest=hashlib.sha256(raw).hexdigest(), split=args.split,
                  models=[hashlib.sha256(p.read_bytes()).hexdigest() for p in paths],
                  system=platform.platform(), python=platform.python_version(), numpy=np.__version__,
                  threshold=args.threshold, repeats=args.repeats, summary=report, rows=rows)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["all"], indent=2))


if __name__ == "__main__":
    main()

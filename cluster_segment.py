#!/usr/bin/env python3
"""detections.json -> 人物クラスタリング(v2) -> 人物セット時系列 -> 試合分割 -> 切り出し.

auto_split.py の検出段階 (YOLO) は重いので、検出結果を detections.json に
保存しておき、このスクリプトでクラスタリング/分割だけを何度でも試す。

v2 クラスタリング方針 (v1 の失敗: 色ヒストグラム貪欲割当で 172 クラスタに爆発):
 1. 各検出を「シャツ色カテゴリ」(上半身中心の平均HSVから規則ベース分類) に落とす。
 2. クラスタ = 色カテゴリ内で、ヒストグラム類似度が高いものを束ねる。
    同一フレームに同時出現した検出同士は絶対に同一人物にしない (cannot-link)。
 3. 生成後に、centroid 類似度が高く・同時出現したことがないクラスタ同士を統合。

使い方:
  python3 cluster_segment.py RUN_DIR VIDEO [--sim 0.80] [--no-cut]
RUN_DIR には detections.json と meta.json (duration, fps) が必要。
"""
import argparse, json, subprocess
from pathlib import Path
import numpy as np

def fmt(t):
    t = max(0, int(round(t)))
    return f"{t//3600:02d}:{(t//60)%60:02d}:{t%60:02d}"

# HSV (OpenCV: H 0-179, S 0-255, V 0-255) -> shirt color category
def color_category(h, s, v):
    if v < 60: return "black"
    if s < 45:
        return "white" if v > 170 else "gray"
    if h < 10 or h >= 170: return "red"
    if h < 22: return "orange"
    if h < 33: return "yellow"
    if h < 50: return "olive"   # yellow-green khaki range in gym light
    if h < 85: return "green"
    if h < 100: return "teal"
    if h < 130: return "blue" if s > 90 else "navy"
    if h < 155: return "purple"
    return "pink"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("video")
    ap.add_argument("--sim", type=float, default=0.80)
    ap.add_argument("--bin", type=int, default=30)
    ap.add_argument("--min-match", type=int, default=180)
    ap.add_argument("--no-cut", action="store_true")
    ap.add_argument("--tag", default="v2")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    meta = json.loads((run_dir / "meta.json").read_text())
    duration, fps = meta["duration"], meta["fps"]
    step = 1.0 / fps
    dets = json.loads((run_dir / "detections.json").read_text())
    n_frames = meta["n_frames"]
    print(f"frames={n_frames} detections={len(dets)}")

    # --- per detection: color category from mean rgb -> approx hsv via simple conversion
    import colorsys
    for d in dets:
        r, g, b = [x / 255.0 for x in d["rgb"]]
        h, s, v = colorsys.rgb_to_hsv(r, g, b)
        d["cat"] = color_category(h * 179, s * 255, v * 255)
        d["hist"] = np.array(d["hist"], dtype=np.float64)

    # --- clustering within category, cannot-link = same frame
    clusters = []  # {cat, centroid, frames:set, count, rgb_sum}
    for d in sorted(dets, key=lambda x: x["frame"]):
        best, best_sim = -1, args.sim
        for ci, c in enumerate(clusters):
            if c["cat"] != d["cat"] or d["frame"] in c["frames"]:
                continue
            sim = float(np.dot(c["centroid"], d["hist"]))
            if sim > best_sim:
                best, best_sim = ci, sim
        if best < 0:
            clusters.append({"cat": d["cat"], "centroid": d["hist"].copy(),
                             "frames": {d["frame"]}, "count": 1,
                             "rgb_sum": np.array(d["rgb"], dtype=float)})
            d["cluster"] = len(clusters) - 1
        else:
            c = clusters[best]
            c["centroid"] = (c["centroid"] * c["count"] + d["hist"]) / (c["count"] + 1)
            c["centroid"] /= max(1e-9, np.linalg.norm(c["centroid"]))
            c["frames"].add(d["frame"]); c["count"] += 1
            c["rgb_sum"] += np.array(d["rgb"], dtype=float)
            d["cluster"] = best
    print(f"clusters before merge: {len(clusters)}")

    # --- post-merge: same cat, centroid sim high, never co-occur
    changed = True
    while changed:
        changed = False
        for i in range(len(clusters)):
            if clusters[i] is None: continue
            for j in range(i + 1, len(clusters)):
                if clusters[j] is None or clusters[i]["cat"] != clusters[j]["cat"]:
                    continue
                if clusters[i]["frames"] & clusters[j]["frames"]:
                    continue
                if float(np.dot(clusters[i]["centroid"], clusters[j]["centroid"])) >= 0.88:
                    a, b = clusters[i], clusters[j]
                    a["centroid"] = (a["centroid"] * a["count"] + b["centroid"] * b["count"]) / (a["count"] + b["count"])
                    a["centroid"] /= max(1e-9, np.linalg.norm(a["centroid"]))
                    a["frames"] |= b["frames"]; a["count"] += b["count"]; a["rgb_sum"] += b["rgb_sum"]
                    for d in dets:
                        if d["cluster"] == j: d["cluster"] = i
                    clusters[j] = None; changed = True
    remap = {}
    live = []
    for i, c in enumerate(clusters):
        if c is not None:
            remap[i] = len(live); live.append(c)
    for d in dets:
        d["cluster"] = remap[d["cluster"]]
    clusters = live
    print(f"clusters after merge: {len(clusters)}")
    labels = {i: f"P{i+1}-{c['cat']}" for i, c in enumerate(clusters)}
    for i, c in enumerate(clusters):
        print(f"  {labels[i]}: {c['count']} detections, {len(c['frames'])} frames")

    # --- per-frame sets -> bins
    per_frame = {}
    for d in dets:
        per_frame.setdefault(d["frame"], []).append(d)
    bin_frames = max(1, int(args.bin * fps))
    bins = []
    for b0 in range(0, n_frames, bin_frames):
        cnt = {}
        npers = []
        sides = {}
        for fi in range(b0, min(b0 + bin_frames, n_frames)):
            ds = per_frame.get(fi, [])
            npers.append(len(ds))
            for d in ds:
                cnt[d["cluster"]] = cnt.get(d["cluster"], 0) + 1
                sides.setdefault(d["cluster"], []).append(d["cx"])
        active = {cid for cid, c in cnt.items() if c >= max(2, bin_frames * 0.15)}
        bins.append({"start": b0 * step, "set": active, "counts": cnt,
                     "persons_med": float(np.median(npers)) if npers else 0.0,
                     "sides": {k: float(np.mean(v)) for k, v in sides.items()}})

    def jaccard(a, b):
        return len(a & b) / max(1, len(a | b)) if (a or b) else 1.0

    segments = []
    cur = None; pending = 0
    for i, bn in enumerate(bins):
        play = bn["persons_med"] >= 2 and bn["set"]
        if cur is None:
            if play:
                cur = {"start_bin": i, "counts": dict(bn["counts"]), "bins": [i]}
                pending = 0
            continue
        modal = set(sorted(cur["counts"], key=lambda c: -cur["counts"][c])[:6])
        if not play:
            pending += 1
            if pending >= 2:
                segments.append((cur["start_bin"], cur["bins"][-1], cur["counts"])); cur = None; pending = 0
            continue
        if jaccard(bn["set"], modal) < 0.5:
            pending += 1
            if pending >= 2:
                segments.append((cur["start_bin"], cur["bins"][-1], cur["counts"]))
                cur = {"start_bin": i - 1, "counts": dict(bins[i - 1]["counts"]), "bins": [i - 1, i]}
                pending = 0
            continue
        pending = 0; cur["bins"].append(i)
        for cid, c in bn["counts"].items():
            cur["counts"][cid] = cur["counts"].get(cid, 0) + c
    if cur is not None:
        segments.append((cur["start_bin"], cur["bins"][-1], cur["counts"]))

    matches = []
    for sb, eb, counts in segments:
        start, end = bins[sb]["start"], bins[eb]["start"] + args.bin
        if end - start < args.min_match: continue
        top = sorted(counts, key=lambda c: -counts[c])[:4]
        # side split by mean cx across segment bins
        cxmean = {}
        for bn in bins[sb:eb + 1]:
            for cid in top:
                if cid in bn["sides"]:
                    cxmean.setdefault(cid, []).append(bn["sides"][cid])
        cxmean = {k: float(np.mean(v)) for k, v in cxmean.items()}
        left = [c for c in top if cxmean.get(c, 0) < 0.52]
        right = [c for c in top if c not in left]
        lab = lambda cs: "+".join(labels[c] for c in cs) if cs else "?"
        title = f"{lab(left)}_vs_{lab(right)}"
        matches.append({"start": start, "end": end, "title": title})
        print(f"MATCH {fmt(start)}-{fmt(end)} ({int(end-start)//60}min) {title}")

    out = run_dir / f"result_{args.tag}"
    out.mkdir(exist_ok=True)
    clips = out / "clips"; clips.mkdir(exist_ok=True)
    ext = Path(args.video).suffix or ".webm"
    for i, m in enumerate(matches, 1):
        m["file"] = f"{i:02d}_{m['title']}{ext}"
        if not args.no_cut:
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", str(m["start"]), "-to", str(m["end"]),
                            "-i", str(args.video), "-c", "copy", "-avoid_negative_ts", "make_zero",
                            str(clips / m["file"])], check=False)
    (out / "segments.json").write_text(json.dumps(
        [{"id": i, "start": fmt(m["start"]), "end": fmt(m["end"]), "start_sec": m["start"],
          "end_sec": m["end"], "title": m["title"], "file": m["file"]} for i, m in enumerate(matches, 1)],
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {out}/segments.json  matches={len(matches)}")

if __name__ == "__main__":
    main()

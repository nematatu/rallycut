#!/usr/bin/env python3
"""全自動: 長尺固定カメラ動画 -> 試合ごと分割 + 対戦者ラベル付け.

前提を人間の確認に置かない。人手は一切入らない。

パイプライン:
 1. ffmpeg で低fpsプロキシフレーム抽出 (既定 0.5fps, 幅640)
 2. YOLOv8n (ONNX) で人物検出 (class=person のみ)
 3. 検出ごとに上半身の色ヒストグラムを特徴にし、全検出を貪欲に
    人物クラスタへ束ねる (同一人物 = 同じクラスタID)。
    ※顔/実名は映像から得られないので、タイトルは
      「P3-olive + P1-black vs P2-white + P4-gray」形式の
      クラスタID + 服装色ラベルになる (限界は report.md に明記)。
 4. 30秒ビンごとに「その時間帯にコート上にいたクラスタ集合」を作り、
    集合の持続的変化 (Jaccard) を試合境界の主信号にする。
    補助: 人数、動き量、音量 (ffmpeg で抽出した 1秒RMS)。
 5. 区間ごとに代表クラスタ (在席率上位) をネット左右で組分けし、
    ファイル名に付けて ffmpeg stream copy で切り出す。

依存: numpy, opencv, onnxruntime (venv内)。モデル: models/yolov8n.onnx
使い方:
  python3 auto_split.py VIDEO --out RUN_DIR [--fps 0.5] [--no-cut]
出力:
  RUN_DIR/report.md, segments.json, timeline.csv, clips/*.webm
"""
import argparse, csv, json, math, subprocess, sys
from pathlib import Path

import numpy as np

# ---------------- YOLOv8 ONNX ----------------

def letterbox(img, size=640):
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    import cv2
    resized = cv2.resize(img, (nw, nh))
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    return canvas, r, left, top

class YoloOnnx:
    def __init__(self, model_path):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        self.sess = ort.InferenceSession(str(model_path), sess_options=opts,
                                         providers=["CPUExecutionProvider"])
        self.in_name = self.sess.get_inputs()[0].name

    def detect_persons(self, img, conf_thr=0.35):
        """returns list of (x1,y1,x2,y2,conf) in original image coords."""
        canvas, r, dx, dy = letterbox(img)
        blob = canvas[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        out = self.sess.run(None, {self.in_name: blob[None]})[0]  # (1,84,8400)
        pred = out[0].T  # (8400, 84)
        scores = pred[:, 4]  # class 0 = person
        mask = scores > conf_thr
        if not mask.any():
            return []
        boxes = pred[mask][:, :4]
        sc = scores[mask]
        # cx,cy,w,h -> xyxy in 640 space
        xyxy = np.stack([boxes[:, 0] - boxes[:, 2] / 2, boxes[:, 1] - boxes[:, 3] / 2,
                         boxes[:, 0] + boxes[:, 2] / 2, boxes[:, 1] + boxes[:, 3] / 2], axis=1)
        keep = nms(xyxy, sc, 0.45)
        res = []
        H, W = img.shape[:2]
        for i in keep:
            x1, y1, x2, y2 = xyxy[i]
            x1 = int(max(0, (x1 - dx) / r)); y1 = int(max(0, (y1 - dy) / r))
            x2 = int(min(W, (x2 - dx) / r)); y2 = int(min(H, (y2 - dy) / r))
            if x2 - x1 >= 12 and y2 - y1 >= 24:
                res.append((x1, y1, x2, y2, float(sc[i])))
        return res

def nms(boxes, scores, iou_thr):
    idx = np.argsort(-scores)
    keep = []
    while len(idx):
        i = idx[0]; keep.append(i)
        if len(idx) == 1: break
        rest = idx[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0]); yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2]); yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_r = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        iou = inter / np.maximum(1e-6, area_i + area_r - inter)
        idx = rest[iou < iou_thr]
    return keep

# ---------------- appearance ----------------

COLOR_NAMES = [
    ("black", (0, 0, 0)), ("white", (240, 240, 240)), ("gray", (128, 128, 128)),
    ("red", (200, 40, 40)), ("blue", (40, 80, 200)), ("navy", (25, 35, 80)),
    ("green", (50, 160, 60)), ("olive", (130, 125, 70)), ("khaki", (165, 150, 105)),
    ("yellow", (230, 200, 40)), ("orange", (235, 130, 30)), ("pink", (235, 150, 180)),
    ("purple", (130, 60, 180)), ("brown", (110, 70, 40)), ("teal", (30, 160, 160)),
]

def color_name(rgb):
    d = min(COLOR_NAMES, key=lambda kv: sum((int(rgb[i]) - kv[1][i]) ** 2 for i in range(3)))
    return d[0]

def appearance(img, box):
    """Torso (upper-middle of box) HSV histogram + mean RGB."""
    import cv2
    x1, y1, x2, y2 = [int(v) for v in box[:4]]
    h = y2 - y1
    ty1, ty2 = y1 + int(h * 0.15), y1 + int(h * 0.55)
    crop = img[max(0, ty1):ty2, max(0, x1):x2]
    if crop.size == 0:
        return None, (0, 0, 0)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [12, 8], [0, 180, 0, 256]).flatten()
    hist = hist / max(1e-6, np.linalg.norm(hist))
    mean_rgb = crop.reshape(-1, 3).mean(axis=0)[::-1]  # BGR->RGB
    return hist.astype(np.float64), tuple(int(v) for v in mean_rgb)

class Clusterer:
    """Greedy leader clustering on torso color histograms."""
    def __init__(self, sim_thr=0.86):
        self.centroids = []   # list of hist vectors
        self.counts = []
        self.rgb_sum = []
        self.sim_thr = sim_thr

    def assign(self, hist):
        if hist is None:
            return -1
        if self.centroids:
            sims = np.array([float(np.dot(c, hist)) for c in self.centroids])
            j = int(np.argmax(sims))
            if sims[j] >= self.sim_thr:
                n = self.counts[j]
                self.centroids[j] = (self.centroids[j] * n + hist) / (n + 1)
                self.centroids[j] /= max(1e-9, np.linalg.norm(self.centroids[j]))
                self.counts[j] += 1
                return j
        self.centroids.append(hist.copy())
        self.counts.append(1)
        self.rgb_sum.append(np.zeros(3))
        return len(self.centroids) - 1

# ---------------- signals ----------------

def run(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, **kw)

def probe_duration(path):
    out = run(["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
               "-of", "csv=p=0", str(path)]).stdout.decode().strip()
    return float(out)

def fmt(t):
    t = max(0, int(round(t)))
    return f"{t//3600:02d}:{(t//60)%60:02d}:{t%60:02d}"

def audio_rms_per_sec(path, duration):
    n = int(math.ceil(duration))
    try:
        raw = run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1",
                   "-ar", "16000", "-f", "s16le", "-"]).stdout
    except subprocess.CalledProcessError:
        return np.zeros(n)
    a = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    rms = np.zeros(n)
    for s in range(n):
        seg = a[s * 16000:(s + 1) * 16000]
        if len(seg): rms[s] = float(np.sqrt(np.mean(seg ** 2)))
    return rms

# ---------------- main pipeline ----------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=str(Path(__file__).parent / "models" / "yolov8n.onnx"))
    ap.add_argument("--fps", type=float, default=0.5, help="解析サンプリングfps")
    ap.add_argument("--bin", type=int, default=30, help="人物セットの集計ビン秒")
    ap.add_argument("--min-match", type=int, default=180, help="試合とみなす最小秒")
    ap.add_argument("--no-cut", action="store_true")
    args = ap.parse_args()

    import cv2
    video = Path(args.video); out = Path(args.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    duration = probe_duration(video)
    print(f"[1/5] duration {fmt(duration)}; extracting frames @ {args.fps}fps", flush=True)
    run(["ffmpeg", "-y", "-v", "error", "-i", str(video),
         "-vf", f"fps={args.fps},scale=640:-1", "-q:v", "4",
         str(out / "frames" / "f-%05d.jpg")])
    frames = sorted((out / "frames").glob("f-*.jpg"))
    print(f"      frames: {len(frames)}", flush=True)

    print("[2/5] YOLO person detection + appearance clustering", flush=True)
    yolo = YoloOnnx(args.model)
    clusterer = Clusterer()
    detections_all = []  # reusable dump for cluster_segment.py
    # per sampled frame: list of (cluster, cx_norm, cy_norm)
    per_frame = []
    prev_gray = None
    motion_per_frame = []
    for i, fp in enumerate(frames):
        img = cv2.imread(str(fp))
        if img is None:
            per_frame.append([]); motion_per_frame.append(0.0); continue
        gray = cv2.cvtColor(cv2.resize(img, (160, 90)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        motion_per_frame.append(0.0 if prev_gray is None else float(np.mean(np.abs(gray - prev_gray))))
        prev_gray = gray
        dets = []
        for box in yolo.detect_persons(img):
            hist, rgb = appearance(img, box)
            if hist is not None:
                detections_all.append({
                    "frame": i, "box": [int(v) for v in box[:4]],
                    "cx": round(float(((box[0] + box[2]) / 2) / img.shape[1]), 3),
                    "cy": round(float(((box[1] + box[3]) / 2) / img.shape[0]), 3),
                    "hist": [round(float(x), 4) for x in hist],
                    "rgb": [int(v) for v in rgb]})
            cid = clusterer.assign(hist)
            if cid >= 0:
                clusterer.rgb_sum[cid] += np.array(rgb)
            cx = ((box[0] + box[2]) / 2) / img.shape[1]
            cy = ((box[1] + box[3]) / 2) / img.shape[0]
            dets.append((cid, round(float(cx), 3), round(float(cy), 3)))
        per_frame.append(dets)
        if (i + 1) % 200 == 0:
            print(f"      {i+1}/{len(frames)} frames, clusters so far: {len(clusterer.centroids)}", flush=True)
    (out / "detections.json").write_text(json.dumps(detections_all), encoding="utf-8")
    (out / "meta.json").write_text(json.dumps(
        {"duration": duration, "fps": args.fps, "n_frames": len(frames)}), encoding="utf-8")
    print(f"      detections dumped: {len(detections_all)}", flush=True)
    n_clusters = len(clusterer.centroids)
    cluster_label = {}
    for cid in range(n_clusters):
        mean_rgb = clusterer.rgb_sum[cid] / max(1, clusterer.counts[cid])
        cluster_label[cid] = f"P{cid+1}-{color_name(mean_rgb)}"
    print(f"      clusters: {n_clusters} -> {cluster_label}", flush=True)

    print("[3/5] audio + timeline bins", flush=True)
    audio = audio_rms_per_sec(video, duration)
    step = 1.0 / args.fps
    bin_frames = max(1, int(args.bin * args.fps))
    bins = []  # {start, set, counts, persons_med, motion, audio}
    for b in range(0, len(per_frame), bin_frames):
        chunk = per_frame[b:b + bin_frames]
        cnt = {}
        npers = []
        for dets in chunk:
            npers.append(len(dets))
            for cid, _, _ in dets:
                cnt[cid] = cnt.get(cid, 0) + 1
        active = {cid for cid, c in cnt.items() if c >= max(2, len(chunk) * 0.15)}
        t0 = b * step
        bins.append({
            "start": t0,
            "set": active,
            "counts": cnt,
            "persons_med": float(np.median(npers)) if npers else 0.0,
            "motion": float(np.mean(motion_per_frame[b:b + bin_frames])) if chunk else 0.0,
            "audio": float(np.mean(audio[int(t0):int(t0) + args.bin])) if int(t0) < len(audio) else 0.0,
        })
    with open(out / "timeline.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["bin_start", "time", "persons_med", "active_clusters", "motion", "audio_rms"])
        for bn in bins:
            w.writerow([int(bn["start"]), fmt(bn["start"]), bn["persons_med"],
                        " ".join(cluster_label[c] for c in sorted(bn["set"])),
                        round(bn["motion"], 2), round(bn["audio"], 4)])

    print("[4/5] segmentation by sustained person-set change", flush=True)
    # A bin is "play" if it sees >=2 persons. Segments = maximal runs of play bins
    # whose modal active set stays stable; a new segment starts when the active
    # set changes (Jaccard < 0.5 vs running segment modal set) for 2 bins in a row.
    def jaccard(a, b):
        if not a and not b: return 1.0
        return len(a & b) / max(1, len(a | b))

    segments = []
    cur = None  # {start_bin, modal_counts, last_bin}
    pending = 0
    for i, bn in enumerate(bins):
        play = bn["persons_med"] >= 2 and bn["set"]
        if cur is None:
            if play:
                cur = {"start_bin": i, "counts": dict(bn["counts"]), "bins": [i]}
                pending = 0
            continue
        modal = {cid for cid, c in cur["counts"].items()
                 if c >= 0.15 * sum(cur["counts"].values()) / max(1, len(cur["counts"]))}
        modal = set(sorted(cur["counts"], key=lambda c: -cur["counts"][c])[:6])
        if not play:
            pending += 1
            if pending >= 2:  # >=60s of no-play ends the match
                segments.append((cur["start_bin"], cur["bins"][-1], cur["counts"]))
                cur = None; pending = 0
            continue
        if jaccard(bn["set"], modal) < 0.5:
            pending += 1
            if pending >= 2:
                segments.append((cur["start_bin"], cur["bins"][-1], cur["counts"]))
                cur = {"start_bin": i - 1, "counts": dict(bins[i - 1]["counts"]), "bins": [i - 1, i]}
                pending = 0
            continue
        pending = 0
        cur["bins"].append(i)
        for cid, c in bn["counts"].items():
            cur["counts"][cid] = cur["counts"].get(cid, 0) + c
    if cur is not None:
        segments.append((cur["start_bin"], cur["bins"][-1], cur["counts"]))

    # build match list, filter short, assign title from top clusters grouped by side
    matches = []
    for (sb, eb, counts) in segments:
        start = bins[sb]["start"]; end = bins[eb]["start"] + args.bin
        if end - start < args.min_match:
            continue
        top = sorted(counts, key=lambda c: -counts[c])[:4]
        # side grouping: mean cx of cluster detections within segment frames
        f0, f1 = int(start * args.fps), int(end * args.fps)
        side = {}
        for dets in per_frame[f0:f1]:
            for cid, cx, _ in dets:
                if cid in top:
                    side.setdefault(cid, []).append(cx)
        left = [c for c in top if side.get(c) and np.mean(side[c]) < 0.52]
        right = [c for c in top if c not in left]
        def lab(cs): return "+".join(cluster_label[c] for c in cs) if cs else "?"
        title = f"{lab(left)}_vs_{lab(right)}"
        matches.append({"start": start, "end": end, "title": title,
                        "clusters_left": [cluster_label[c] for c in left],
                        "clusters_right": [cluster_label[c] for c in right]})
    print(f"      matches: {len(matches)}", flush=True)
    for m in matches:
        print(f"        {fmt(m['start'])}-{fmt(m['end'])}  {m['title']}", flush=True)

    print("[5/5] cutting + report", flush=True)
    clips_dir = out / "clips"; clips_dir.mkdir(exist_ok=True)
    ext = video.suffix or ".webm"
    for i, m in enumerate(matches, 1):
        m["file"] = f"{i:02d}_{m['title']}{ext}"
        if not args.no_cut:
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", str(m["start"]),
                            "-to", str(m["end"]), "-i", str(video), "-c", "copy",
                            "-avoid_negative_ts", "make_zero",
                            str(clips_dir / m["file"])], check=False)
    (out / "segments.json").write_text(json.dumps(
        [{"id": i, "start": fmt(m["start"]), "end": fmt(m["end"]),
          "start_sec": m["start"], "end_sec": m["end"], "title": m["title"],
          "file": m["file"]} for i, m in enumerate(matches, 1)],
        ensure_ascii=False, indent=2), encoding="utf-8")
    with open(out / "report.md", "w", encoding="utf-8") as f:
        f.write(f"# 自動分割レポート\n\n動画: {video.name} / 長さ {fmt(duration)}\n\n")
        f.write(f"検出人物クラスタ数: {n_clusters} / 試合区間数: {len(matches)}\n\n")
        f.write("## 区間一覧\n\n| # | 開始 | 終了 | 長さ | タイトル (クラスタ+服装色) |\n|---|---|---|---|---|\n")
        for i, m in enumerate(matches, 1):
            f.write(f"| {i} | {fmt(m['start'])} | {fmt(m['end'])} | {int(m['end']-m['start'])//60}分 | {m['title']} |\n")
        f.write("\n## 限界\n\n- 実名は映像だけからは得られない。タイトルは人物クラスタID+上半身の色ラベルで代替。\n")
        f.write("- 同じ色の服の別人は同一クラスタに混ざる／同じ人でも照明・角度で別クラスタに割れることがある。\n")
        f.write("- 境界は30秒ビン単位 (±30秒程度の誤差がありうる)。\n")
    print("done:", out)

if __name__ == "__main__":
    main()

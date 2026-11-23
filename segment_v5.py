#!/usr/bin/env python3
"""v5 = v4 + 長区間の見逃し対策 (2fps再検出による第2パス).

v4の失敗: 27分・20分の長区間に試合境界の見逃しが疑われた。
v5の第2パス (区間長 >= 900秒の区間だけ):
 1. その区間だけ 2fps で YOLO 再検出 (runs/raw2/v5_hifps/hifps.json に
    キャッシュがあれば再利用、なければその場で検出)
 2. spread 平滑化系列で episode (sm < 0.26 が 6秒以上) を列挙
 3. 受理条件 (代理動画の目視ラベル13件で較正、全件一致):
    (i)  ±45秒で ndet<=3 の割合 >= 0.20  (選手がコートを出る=交代/ローテーション)
    (ii) episode内 min_spread < 0.20     (全員が深く集合)
    どちらかを満たす episode の中点を新しい境界にする。
    区間端から90秒以内の episode は対象外 (既知境界の裾)。
 4. <180秒の区間は v4 同様、弱い側 (min_spread が高い側) の境界を落として統合。

音声 (打球ピーク/無音) は検証の結果この動画では使えなかった:
 打球らしいピークが 1.5回/秒と密すぎ、>=20秒の無打球区間が全編で 0 件。
 spread との突合でも新規境界は得られなかった (analyze_v5.py 参照)。

タイトル付けは v4 と同一 (中心クロップRGB k-means, 服装色ラベル)。
使い方: python3 segment_v5.py RUN_DIR VIDEO
"""
import argparse, json, subprocess, sys
from pathlib import Path
import numpy as np
import colorsys

sys.path.insert(0, str(Path(__file__).parent))

def fmt(t):
    t = max(0, int(round(t)))
    return f"{t//3600:02d}:{(t//60)%60:02d}:{t%60:02d}"

def cat_name(rgb):
    r, g, b = [x / 255.0 for x in rgb]
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    h *= 179; s *= 255; v *= 255
    if v < 55: return "black"
    if s < 40: return "white" if v > 175 else "gray"
    if h < 10 or h >= 170: return "red"
    if h < 22: return "orange"
    if h < 33: return "yellow"
    if h < 48: return "olive"
    if h < 85: return "green"
    if h < 100: return "teal"
    if h < 130: return "blue"
    if h < 155: return "purple"
    return "pink"

def spread_series(dets, nf):
    per = {}
    for d in dets: per.setdefault(d["frame"], []).append(d)
    spread = np.full(nf, np.nan)
    for fi, ds in per.items():
        if len(ds) >= 2:
            pts = np.array([[d["cx"], d["cy"]] for d in ds])
            spread[fi] = np.mean([np.linalg.norm(pts[i]-pts[j])
                                  for i in range(len(pts)) for j in range(i+1, len(pts))])
    idx = np.arange(nf); good = ~np.isnan(spread)
    return np.interp(idx, idx[good], spread[good])

def episodes(sm, fps, thr, min_samp):
    raw, s = [], None
    for i, v in enumerate(sm):
        if v < thr and s is None: s = i
        elif v >= thr and s is not None:
            if i - s >= min_samp: raw.append([s, i])
            s = None
    if s is not None and len(sm) - s >= min_samp: raw.append([s, len(sm)])
    eps = []
    for e in raw:
        if eps and (e[0] - eps[-1][1]) / fps < 60: eps[-1][1] = e[1]
        else: eps.append(list(e))
    return [{"start": a/fps, "end": b/fps, "mid": (a+b)/2/fps,
             "min_spread": float(np.min(sm[a:b]))} for a, b in eps]

def hifps_for_segment(run_dir, video, a, b):
    """2fps spread/ndet for [a,b]: cache (v5_hifps/hifps.json) or detect now."""
    cache = run_dir / "v5_hifps" / "hifps.json"
    if cache.exists():
        H = json.loads(cache.read_text())
        for name, d in H.items():
            if abs(d["start"] - a) < 1 and abs(d["end"] - b) < 1:
                return d
    # detect on the fly (slow: ~7 min per 15 min of video on this VM)
    from auto_split import YoloOnnx
    import cv2
    fdir = run_dir / "v5_hifps" / f"seg_{int(a)}_{int(b)}"
    fdir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg","-y","-v","error","-ss",str(a),"-to",str(b),"-i",str(video),
                    "-vf","fps=2,scale=640:-1","-q:v","4",str(fdir/"f-%05d.jpg")], check=True)
    yolo = YoloOnnx(str(Path(__file__).parent / "models/yolov8n.onnx"))
    spreads, ndets = [], []
    for fp in sorted(fdir.glob("f-*.jpg")):
        img = cv2.imread(str(fp))
        dets = yolo.detect_persons(img) if img is not None else []
        Hh, Ww = img.shape[:2]
        pts = [(((x1+x2)/2)/Ww, ((y1+y2)/2)/Hh) for x1, y1, x2, y2, _ in dets]
        ndets.append(len(pts))
        spreads.append(float(np.mean([np.hypot(pts[i][0]-pts[j][0], pts[i][1]-pts[j][1])
                                      for i in range(len(pts)) for j in range(i+1, len(pts))])) if len(pts) >= 2 else None)
    return {"start": a, "end": b, "fps": 2.0, "spread": spreads, "ndet": ndets}

def second_pass(run_dir, video, a, b):
    """Returns list of accepted new cut times inside (a,b)."""
    d = hifps_for_segment(run_dir, video, a, b)
    fps = d["fps"]; a0 = d["start"]
    sp = np.array([np.nan if v is None else v for v in d["spread"]], float)
    idx = np.arange(len(sp)); good = ~np.isnan(sp)
    sp = np.interp(idx, idx[good], sp[good])
    sm = np.convolve(sp, np.ones(9)/9, mode="same")
    ndet = np.array(d["ndet"], float)
    cuts = []
    s = None
    raw = []
    for i, v in enumerate(sm):
        if v < 0.26 and s is None: s = i
        elif v >= 0.26 and s is not None:
            if (i - s) / fps >= 6: raw.append((s, i))
            s = None
    for s, e in raw:
        mid = a0 + (s + e) / 2 / fps
        if mid - a < 90 or b - mid < 90: continue
        w = slice(max(0, int((mid - a0 - 45) * fps)), int((mid - a0 + 45) * fps))
        frac3 = float((ndet[w] <= 3).mean()) if w.stop > w.start else 0.0
        mn = float(np.min(sm[s:e]))
        if frac3 >= 0.20 or mn < 0.20:
            cuts.append({"mid": mid, "min_spread": mn, "ndet_le3": frac3})
            print(f"    2nd-pass ACCEPT {fmt(mid)} min={mn:.3f} ndet<=3:{frac3:.2f}")
        else:
            print(f"    2nd-pass reject {fmt(mid)} min={mn:.3f} ndet<=3:{frac3:.2f}")
    return cuts

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir"); ap.add_argument("video")
    ap.add_argument("--thr", type=float, default=0.24)
    ap.add_argument("--min-match", type=int, default=180)
    ap.add_argument("--long-seg", type=int, default=900)
    ap.add_argument("--no-cut", action="store_true")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    meta = json.loads((run_dir / "meta.json").read_text())
    dets = json.loads((run_dir / "detections.json").read_text())
    fps, duration, nf = meta["fps"], meta["duration"], meta["n_frames"]
    for d in dets: d["hist"] = np.array(d["hist"], dtype=np.float64)

    spread = spread_series(dets, nf)
    sm = np.convolve(spread, np.ones(5)/5, mode="same")
    ep_info = episodes(sm, fps, args.thr, 3)
    print(f"v4 boundary episodes: {len(ep_info)}")

    cuts = [0.0] + [e["mid"] for e in ep_info] + [duration]
    strengths = [None] + [e["min_spread"] for e in ep_info] + [None]
    segs = [[cuts[i], cuts[i+1]] for i in range(len(cuts)-1)]

    # --- second pass on long segments ---
    new_bounds = []  # (time, min_spread)
    for (a, b) in list(segs):
        if b - a >= args.long_seg:
            print(f"  long segment {fmt(a)}-{fmt(b)} ({int(b-a)//60}min): 2fps second pass")
            for c in second_pass(run_dir, args.video, a, b):
                new_bounds.append((c["mid"], c["min_spread"]))
    for (t, s_) in new_bounds:
        # insert cut
        for i, (a, b) in enumerate(segs):
            if a < t < b:
                segs[i:i+1] = [[a, t], [t, b]]
                strengths[i:i+1] = [strengths[i], s_, strengths[i+1]]
                break
    print(f"after 2nd pass: {len(segs)} segments")

    # merge short segments (drop weaker adjacent boundary)
    changed = True
    while changed and len(segs) > 1:
        changed = False
        for i, (a, b) in enumerate(segs):
            if b - a < args.min_match:
                left_s = strengths[i] if strengths[i] is not None else -1
                right_s = strengths[i+1] if strengths[i+1] is not None else -1
                if left_s < 0 and right_s < 0: break
                if right_s > left_s and i + 1 < len(segs):
                    print(f"  merge: drop boundary at {fmt(segs[i+1][0])} (short seg {fmt(a)}-{fmt(b)})")
                    segs[i+1][0] = a; del segs[i]; del strengths[i+1]
                elif i > 0:
                    print(f"  merge: drop boundary at {fmt(a)} (short seg {fmt(a)}-{fmt(b)})")
                    segs[i-1][1] = b; del segs[i]; del strengths[i]
                changed = True
                break

    # --- titling (same as v4) ---
    import cv2
    frame_cache = {}
    def center_rgb(d):
        fi = d["frame"]
        if fi not in frame_cache:
            frame_cache.clear()
            frame_cache[fi] = cv2.imread(str(run_dir / "frames" / f"f-{fi+1:05d}.jpg"))
        img = frame_cache[fi]
        if img is None: return None
        x1, y1, x2, y2 = d["box"]; w, h = x2 - x1, y2 - y1
        cx1, cy1 = int(x1 + w*0.32), int(y1 + h*0.18)
        cx2, cy2 = int(x1 + w*0.68), int(y1 + h*0.52)
        crop = img[max(0, cy1):cy2, max(0, cx1):cx2]
        if crop.size == 0: return None
        return crop.reshape(-1, 3).mean(axis=0)[::-1]

    matches = []
    for (a, b) in segs:
        f0, f1 = int(a*fps), int(b*fps)
        seg_dets = [d for d in dets if f0 <= d["frame"] < f1]
        X, used = [], []
        for d in seg_dets:
            rgb = center_rgb(d)
            if rgb is not None: X.append(rgb); used.append(d)
        X = np.array(X, float)
        title, detail = "unknown_vs_unknown", {}
        if len(X) >= 40:
            k = 4
            rng = np.random.default_rng(0)
            C = X[rng.choice(len(X), k, replace=False)]
            for _ in range(60):
                lab = np.argmin(((X[:, None, :] - C[None])**2).sum(-1), axis=1)
                newC = np.array([X[lab == j].mean(axis=0) if (lab == j).any() else C[j] for j in range(k)])
                if np.allclose(newC, C): break
                C = newC
            infos = []
            for j in range(k):
                sel = np.where(lab == j)[0]
                if len(sel) < len(X) * 0.05: continue
                infos.append({"label": cat_name(C[j]), "share": round(float(len(sel)/len(X)), 2),
                              "mean_cx": float(np.mean([used[i]["cx"] for i in sel]))})
            left = [i for i in infos if i["mean_cx"] < 0.55]
            right = [i for i in infos if i not in left]
            lab2 = lambda cs: "+".join(i["label"] for i in cs) if cs else "?"
            title = f"{lab2(left)}_vs_{lab2(right)}"
            detail = {"clusters": infos}
        matches.append({"start": a, "end": b, "title": title, "detail": detail})
        print(f"MATCH {fmt(a)}-{fmt(b)} ({int(b-a)//60}min) {title}")

    out = run_dir / "result_v5"
    out.mkdir(exist_ok=True)
    clips = out / "clips"; clips.mkdir(exist_ok=True)
    ext = Path(args.video).suffix or ".webm"
    for i, m in enumerate(matches, 1):
        m["file"] = f"{i:02d}_{m['title']}{ext}"
        if not args.no_cut:
            subprocess.run(["ffmpeg","-y","-v","error","-ss",str(m["start"]),"-to",str(m["end"]),
                            "-i",str(args.video),"-c","copy","-avoid_negative_ts","make_zero",
                            str(clips / m["file"])], check=False)
    (out / "segments.json").write_text(json.dumps(
        [{"id": i, "start": fmt(m["start"]), "end": fmt(m["end"]), "start_sec": m["start"],
          "end_sec": m["end"], "title": m["title"], "file": m["file"]} for i, m in enumerate(matches, 1)],
        ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "new_boundaries.json").write_text(json.dumps(
        [{"time": fmt(t), "sec": t, "min_spread_2fps": s} for t, s in new_bounds], indent=2), encoding="utf-8")
    print(f"saved {out}/  matches={len(matches)}")

if __name__ == "__main__":
    main()

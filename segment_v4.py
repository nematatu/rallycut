#!/usr/bin/env python3
"""v4 (=v3 segmentation + center-crop k-means titling): 試合境界 = 「spread(コート上の広がり) の低下 episodes」方式.

検証で分かったこと (runs/raw2, 代理動画103分):
 - 人物セット/色カテゴリ方式 (v1/v2) は失敗。色分類は gray/green に潰れ、
   クラスタは 134-220 個に爆発した。
 - 一方、検出中心の平均 pairwise 距離 = spread は、試合中ほぼ 0.28-0.35 で
   安定し、試合間のターンアラウンド (全員がネット際/コート外に集まる)
   でのみ 0.24 未満に落ちる。候補 11 件を目視検証し、強い候補は
   全て本物の区切りだった (33:10 はコートが完全に空、55:40 は全員集合)。

処理:
 1. detections.json からフレーム毎 spread を計算し平滑化
 2. spread < thr が 6 秒以上続く episode を境界とし、その中点を区切り点にする
 3. 短すぎる区間 (<min-match) は弱い境界 (episode 内 spread が高い方) を消して統合
 4. タイトル: 区間内だけで人物クラスタリング (同一フレーム同時出現は別人制約)
    し、在席数上位 4 クラスタをネット左右で組分け、色カテゴリ名でラベル。
    ※区間ローカルIDなので、同じ人が別区間で同じIDになるとは限らない (限界として明記)。

使い方:
  python3 segment_v3.py RUN_DIR VIDEO [--thr 0.24] [--no-cut]
"""
import argparse, json, subprocess
from pathlib import Path
import numpy as np
import colorsys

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

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir"); ap.add_argument("video")
    ap.add_argument("--thr", type=float, default=0.24)
    ap.add_argument("--min-episode", type=int, default=3, help="episode最小サンプル数(0.5fpsで3=6秒)")
    ap.add_argument("--min-match", type=int, default=180)
    ap.add_argument("--no-cut", action="store_true")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    meta = json.loads((run_dir / "meta.json").read_text())
    dets = json.loads((run_dir / "detections.json").read_text())
    fps, duration, nf = meta["fps"], meta["duration"], meta["n_frames"]

    per = {}
    for d in dets:
        d["hist"] = np.array(d["hist"], dtype=np.float64)
        per.setdefault(d["frame"], []).append(d)

    spread = np.full(nf, np.nan)
    for fi, ds in per.items():
        if len(ds) >= 2:
            pts = np.array([[d["cx"], d["cy"]] for d in ds])
            spread[fi] = np.mean([np.linalg.norm(pts[i] - pts[j])
                                  for i in range(len(pts)) for j in range(i + 1, len(pts))])
    idx = np.arange(nf); good = ~np.isnan(spread)
    spread = np.interp(idx, idx[good], spread[good])
    sm = np.convolve(spread, np.ones(5) / 5, mode="same")

    # episodes: sm < thr for >= min_episode samples; merge gaps < 60s (120 samples)
    raw_eps = []
    s = None
    for i, v in enumerate(sm):
        if v < args.thr and s is None: s = i
        elif v >= args.thr and s is not None:
            if i - s >= args.min_episode: raw_eps.append([s, i])
            s = None
    if s is not None and nf - s >= args.min_episode: raw_eps.append([s, nf])
    eps = []
    for e in raw_eps:
        if eps and (e[0] - eps[-1][1]) / fps < 60:
            eps[-1][1] = e[1]
        else:
            eps.append(list(e))
    # episode strength: min smoothed spread inside (lower = stronger boundary)
    ep_info = []
    for a, b in eps:
        ep_info.append({"start": a / fps, "end": b / fps,
                        "mid": (a + b) / 2 / fps, "min_spread": float(np.min(sm[a:b]))})
    print(f"boundary episodes: {len(ep_info)}")
    for e in ep_info:
        print(f"  {fmt(e['start'])}-{fmt(e['end'])}  min_spread={e['min_spread']:.3f}")

    # segments between episode mids
    cuts = [0.0] + [e["mid"] for e in ep_info] + [duration]
    strengths = [None] + [e["min_spread"] for e in ep_info] + [None]
    segs = [[cuts[i], cuts[i + 1]] for i in range(len(cuts) - 1)]
    # merge short segments by removing the weaker adjacent boundary (higher min_spread)
    changed = True
    while changed and len(segs) > 1:
        changed = False
        for i, (a, b) in enumerate(segs):
            if b - a < args.min_match:
                # boundaries: left = strengths[i] (cut before), right = strengths[i+1]
                left_s = strengths[i] if strengths[i] is not None else -1
                right_s = strengths[i + 1] if strengths[i + 1] is not None else -1
                if left_s < 0 and right_s < 0:
                    break
                if right_s > left_s and i + 1 < len(segs):
                    segs[i + 1][0] = a; del segs[i]; del strengths[i + 1]
                elif i > 0:
                    segs[i - 1][1] = b; del segs[i]; del strengths[i]
                changed = True
                break

    # per-segment titling v4: center-crop mean RGB -> k-means(k=4)
    # (frames are kept in RUN_DIR/frames; boxes come from detections.json)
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
        cx1, cy1 = int(x1 + w * 0.32), int(y1 + h * 0.18)
        cx2, cy2 = int(x1 + w * 0.68), int(y1 + h * 0.52)
        crop = img[max(0, cy1):cy2, max(0, cx1):cx2]
        if crop.size == 0: return None
        return crop.reshape(-1, 3).mean(axis=0)[::-1]

    matches = []
    for (a, b) in segs:
        f0, f1 = int(a * fps), int(b * fps)
        seg_dets = [d for d in dets if f0 <= d["frame"] < f1]
        X, used = [], []
        for d in seg_dets:
            rgb = center_rgb(d)
            if rgb is not None:
                X.append(rgb); used.append(d)
        X = np.array(X, float)
        title = "unknown_vs_unknown"
        detail = {}
        if len(X) >= 40:
            k = 4
            rng = np.random.default_rng(0)
            C = X[rng.choice(len(X), k, replace=False)]
            for _ in range(60):
                lab = np.argmin(((X[:, None, :] - C[None]) ** 2).sum(-1), axis=1)
                newC = np.array([X[lab == j].mean(axis=0) if (lab == j).any() else C[j] for j in range(k)])
                if np.allclose(newC, C): break
                C = newC
            infos = []
            for j in range(k):
                sel = np.where(lab == j)[0]
                if len(sel) < len(X) * 0.05: continue
                infos.append({"label": cat_name(C[j]), "share": round(float(len(sel) / len(X)), 2),
                              "mean_cx": float(np.mean([used[i]["cx"] for i in sel]))})
            left = [i for i in infos if i["mean_cx"] < 0.55]
            right = [i for i in infos if i not in left]
            lab2 = lambda cs: "+".join(i["label"] for i in cs) if cs else "?"
            title = f"{lab2(left)}_vs_{lab2(right)}"
            detail = {"clusters": infos}
        matches.append({"start": a, "end": b, "title": title, "detail": detail})
        print(f"MATCH {fmt(a)}-{fmt(b)} ({int(b-a)//60}min) {title}  {detail.get('clusters')}")

    out = run_dir / "result_v4"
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
    (out / "episodes.json").write_text(json.dumps(ep_info, indent=2), encoding="utf-8")
    print(f"saved {out}/  matches={len(matches)}")

if __name__ == "__main__":
    main()

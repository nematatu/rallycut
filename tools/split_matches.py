#!/usr/bin/env python3
"""Badminton practice video -> match segments (MVP, no ML, no VLM).

Idea (from the research note 2026-11-23):
  * A fixed iPad camera has NO scene cuts, so PySceneDetect/TransNetV2
    cannot split it. Instead, detect *activity*: motion in the frame
    + audio level, sampled cheaply, then group active time into matches
    separated by long idle gaps (court empty / players chatting).
  * A 90-min video is NEVER sent to a VLM. Only 3 thumbnails per
    candidate match are extracted, for a human to name the players.
  * Cutting is done with ffmpeg stream-copy (lossless, fast).

Usage (on the Mac, with ffmpeg installed: `brew install ffmpeg`):
  python3 tools/split_matches.py analyze practice.mp4 --out out/
      -> out/segments.csv, out/segments.json, out/review.html,
         out/thumbs/segment-01-a.jpg ...
  # Edit titles in out/segments.csv (columns: start,end,title,keep),
  # then:
  python3 tools/split_matches.py cut practice.mp4 --segments out/segments.csv --out out/clips/

Only dependencies: Python 3.10+, ffmpeg/ffprobe, numpy.
No OpenCV, no ML model, no network, no audio in any output HTML.
"""
import argparse, csv, json, math, os, subprocess, sys
from pathlib import Path

import numpy as np

SAMPLE_FPS = 2.0          # motion sampling rate (frames/sec analysed)
MOTION_W, MOTION_H = 160, 90   # downscaled frame size for motion
AUDIO_SR = 16000


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw)


def probe_duration(path):
    out = run(["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
               "-of", "csv=p=0", str(path)]).stdout.strip()
    return float(out)


def fmt(t):
    t = max(0, int(round(t)))
    return f"{t//3600:02d}:{(t//60)%60:02d}:{t%60:02d}"


def audio_rms_per_sec(path, duration):
    """RMS loudness per 1s, via ffmpeg -> 16kHz mono raw s16le on stdout."""
    n = int(math.ceil(duration))
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1",
           "-ar", str(AUDIO_SR), "-f", "s16le", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    a = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    rms = np.zeros(n)
    for s in range(n):
        seg = a[s*AUDIO_SR:(s+1)*AUDIO_SR]
        if len(seg):
            rms[s] = float(np.sqrt(np.mean(seg**2)))
    return rms


def motion_per_sample(path, duration):
    """Mean abs frame-difference per sampled frame, via ffmpeg rawvideo."""
    n = int(math.ceil(duration * SAMPLE_FPS))
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-vf",
           f"fps={SAMPLE_FPS},scale={MOTION_W}:{MOTION_H},format=gray",
           "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    frame_bytes = MOTION_W * MOTION_H
    total = len(raw) // frame_bytes
    motion = np.zeros(max(total, 1))
    prev = None
    for i in range(total):
        f = np.frombuffer(raw, dtype=np.uint8,
                          count=frame_bytes, offset=i*frame_bytes).astype(np.float32)
        if prev is not None:
            motion[i] = float(np.mean(np.abs(f - prev)))
        prev = f
    return motion


def smooth(x, w=5):
    if len(x) < w:
        return x
    k = np.ones(w) / w
    return np.convolve(x, k, mode="same")


def find_segments(motion, audio, duration, min_idle, min_match, pad):
    """Active = motion high OR audio loud. Idle gaps >= min_idle split matches."""
    m = smooth(motion, 5)
    # Adaptive thresholds: robust to gym noise / camera gain.
    m_thr = max(np.percentile(m, 60), 1.5)
    a_thr = max(np.percentile(audio, 60), 0.008)
    # Per-second activity: any motion sample or audio second in that second.
    nsec = int(math.ceil(duration))
    active = np.zeros(nsec, dtype=bool)
    for s in range(nsec):
        ms = m[int(s*SAMPLE_FPS):int((s+1)*SAMPLE_FPS)]
        active[s] = (len(ms) and np.max(ms) > m_thr) or audio[s] > a_thr
    # Fill short idle holes inside a match (< 30 s: water, shuttle change).
    active = fill_gaps(active, 30)
    # Split on idle runs >= min_idle, drop pieces < min_match.
    segs, start = [], None
    for s, a in enumerate(list(active) + [False]):
        if a and start is None:
            start = s
        elif not a and start is not None:
            if s - start >= min_match:
                segs.append((max(0, start - pad), min(duration, s + pad)))
            start = None
    return segs, {"motion_threshold": round(float(m_thr), 3),
                  "audio_threshold": round(float(a_thr), 4)}


def fill_gaps(active, max_gap):
    out = active.copy()
    i = 0
    while i < len(out):
        if not out[i]:
            j = i
            while j < len(out) and not out[j]:
                j += 1
            if 0 < i and j < len(out) and j - i <= max_gap:
                out[i:j] = True
            i = j
        else:
            i += 1
    return out


def thumbnails(video, segs, thumb_dir):
    thumb_dir.mkdir(parents=True, exist_ok=True)
    for idx, (s, e) in enumerate(segs, 1):
        for k, frac in enumerate((0.08, 0.5, 0.92)):
            t = s + (e - s) * frac
            out = thumb_dir / f"segment-{idx:02d}-{chr(97+k)}.jpg"
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", str(t),
                            "-i", str(video), "-frames:v", "1",
                            "-vf", "scale=640:-1", str(out)], check=True)


def write_review(out_dir, video_name, segs):
    rows = []
    for i, (s, e) in enumerate(segs, 1):
        rows.append(f"""<tr><td>{i:02d}</td><td>{fmt(s)} – {fmt(e)}</td>
<td>{int(e-s)//60}分{int(e-s)%60:02d}秒</td>
<td><img src="thumbs/segment-{i:02d}-a.jpg"><img src="thumbs/segment-{i:02d}-b.jpg"><img src="thumbs/segment-{i:02d}-c.jpg"></td>
<td><input value="試合{i:02d}　Ａ・Ｂ vs Ｃ・Ｄ" size="28"></td></tr>""")
    html = f"""<!doctype html><html lang="ja"><head><meta charset="utf-8">
<title>{video_name} — 試合候補の確認</title>
<style>body{{font-family:sans-serif;max-width:1000px;margin:24px auto;padding:0 16px}}
table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ccc;padding:8px;vertical-align:top}}
img{{width:180px;margin-right:6px}}input{{font-size:15px}}</style></head><body>
<h1>{video_name} — 試合候補 {len(segs)}本</h1>
<p>サムネイルを見てタイトル欄を直し、segments.csv の title / keep 列に反映してから cut してください。音声はありません。</p>
<table><tr><th>#</th><th>時間</th><th>長さ</th><th>開始・中盤・終了</th><th>タイトル案</th></tr>
{''.join(rows)}</table></body></html>"""
    (out_dir / "review.html").write_text(html, encoding="utf-8")


def cmd_analyze(args):
    video = Path(args.video)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    duration = probe_duration(video)
    print(f"duration {fmt(duration)}  motion+audio を解析中… (ffmpeg のみ)")
    audio = audio_rms_per_sec(video, duration)
    motion = motion_per_sample(video, duration)
    segs, info = find_segments(motion, audio, duration,
                                args.min_idle, args.min_match, args.pad)
    print(f"候補: {len(segs)}本  {info}")
    for i, (s, e) in enumerate(segs, 1):
        print(f"  {i:02d}  {fmt(s)} – {fmt(e)}  ({int(e-s)//60}分)")
    thumbnails(video, segs, out / "thumbs")
    with open(out / "segments.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "start", "end", "start_sec", "end_sec", "title", "keep"])
        for i, (s, e) in enumerate(segs, 1):
            w.writerow([i, fmt(s), fmt(e), round(s, 1), round(e, 1),
                        f"試合{i:02d}", 1])
    (out / "segments.json").write_text(json.dumps(
        [{"id": i, "start": round(s, 1), "end": round(e, 1)} for i, (s, e) in enumerate(segs, 1)],
        ensure_ascii=False, indent=2), encoding="utf-8")
    write_review(out, video.name, segs)
    print(f"保存: {out}/segments.csv, segments.json, review.html, thumbs/")


def cmd_cut(args):
    video = Path(args.video)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(args.segments, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("keep", "1").strip() not in ("0", "false", "")]
    for r in rows:
        title = "".join(c for c in r["title"] if c not in '/\\:*?"<>|').strip() or f"match-{r['id']}"
        dest = out / f"{int(r['id']):02d}_{title}.mp4"
        # Stream copy: lossless, fast. Starts snap to the previous keyframe.
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", r["start_sec"],
                        "-to", r["end_sec"], "-i", str(video),
                        "-c", "copy", "-avoid_negative_ts", "make_zero",
                        str(dest)], check=True)
        print(f"  {dest.name}")
    print(f"{len(rows)}本を {out}/ に切り出しました")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze", help="試合候補を検出して review.html を作る")
    a.add_argument("video"); a.add_argument("--out", required=True)
    a.add_argument("--min-idle", type=float, default=60,
                   help="この秒数以上 idle なら試合の区切り (既定 60)")
    a.add_argument("--min-match", type=float, default=120,
                   help="これより短い候補は捨てる (既定 120)")
    a.add_argument("--pad", type=float, default=5, help="前後の余白秒 (既定 5)")
    a.set_defaults(func=cmd_analyze)
    c = sub.add_parser("cut", help="segments.csv に従って無劣化で切り出す")
    c.add_argument("video"); c.add_argument("--segments", required=True)
    c.add_argument("--out", required=True)
    c.set_defaults(func=cmd_cut)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

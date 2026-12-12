#!/usr/bin/env python3
"""Muse(目視レビュー)用にフレーム一覧を作る.

信号検出で試合境界を確定させるのは画質的に無理筋なので、
一定間隔でフレームを抜き、時刻ラベルを焼いた一覧画像(montage)にして
Muse が目で見て境界とメンバーを拾う。その後 refine で境界付近だけ
細かい間隔で抜き直し、segments.csv を作って tools/split_matches.py cut へ。

使い方:
  python3 tools/extract_review.py practice.mp4 --out frames/            # 30秒ごと + 一覧
  python3 tools/extract_review.py practice.mp4 --out frames2/ --step 10 \
      --start 00:12:00 --end 00:14:00                              # 境界の詰め
依存: ffmpeg のみ。
"""
import argparse, subprocess
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--out", required=True)
    ap.add_argument("--step", type=int, default=30, help="フレーム間隔秒 (既定30)")
    ap.add_argument("--start", default=None, help="開始 hh:mm:ss (詰め用)")
    ap.add_argument("--end", default=None, help="終了 hh:mm:ss (詰め用)")
    ap.add_argument("--per-sheet", type=int, default=20, help="一覧1枚あたりの枚数")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    vf = (f"fps=1/{args.step},scale=480:-1,"
          "drawtext=text='%{pts\\:hms}':x=8:y=8:fontsize=28:fontcolor=white:"
          "box=1:boxcolor=black@0.6")
    cmd = ["ffmpeg", "-y", "-v", "error"]
    if args.start: cmd += ["-ss", args.start]
    cmd += ["-i", str(args.video)]
    if args.end and args.start:
        from datetime import datetime
        f = "%H:%M:%S"
        dur = (datetime.strptime(args.end, f) - datetime.strptime(args.start, f)).total_seconds()
        cmd += ["-t", str(dur)]
    cmd += ["-vf", vf, str(out / "f-%04d.jpg")]
    subprocess.run(cmd, check=True)
    frames = sorted(out.glob("f-*.jpg"))
    print(f"フレーム {len(frames)}枚 ({args.step}秒間隔)")
    # montage sheets
    for i in range(0, len(frames), args.per_sheet):
        batch = frames[i:i+args.per_sheet]
        sheet = out / f"sheet-{i//args.per_sheet+1:02d}.jpg"
        cols = 5
        rows = (len(batch) + cols - 1) // cols
        tmp = out / "_tmp.mp4"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-framerate", "1",
                        "-start_number", str(i+1), "-i", str(out / "f-%04d.jpg"),
                        "-frames:v", str(len(batch)), "-c:v", "libx264", str(tmp)], check=True)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(tmp),
                        "-vf", f"tile={cols}x{rows}:margin=4:padding=4,scale=1400:-1",
                        "-frames:v", "1", str(sheet)], check=True)
        tmp.unlink(missing_ok=True)
        print(f"  {sheet.name}: フレーム {i+1}–{i+len(batch)}")
    print(f"保存: {out}/")

if __name__ == "__main__":
    main()

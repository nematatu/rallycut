import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from .audio import attacks
from .detect import detect
from .media import probe, render
from .pose import extract


def main():
    parser = argparse.ArgumentParser(
        description="バドミントンのラリーを検出し、1本のMP4に結合"
    )
    parser.add_argument("video", type=Path)
    parser.add_argument("-o", "--output", type=Path, help="出力先 (.mp4)")
    parser.add_argument("--model", type=Path, help="保存済みのYOLOv8n-pose ONNX")
    parser.add_argument(
        "--before", type=float, default=1.0, help="検出開始前に残す秒数"
    )
    parser.add_argument("--after", type=float, default=0.7, help="検出終了後に残す秒数")
    parser.add_argument("--analyze-only", action="store_true", help="JSONのみ書き出す")
    parser.add_argument(
        "-i",
        "--in-place",
        action="store_true",
        help="入力ファイル自体を上書きする（.mp4 のみ）",
    )
    parser.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="出力ファイルの上書きを許可（既定で有効・互換用）",
    )
    parser.add_argument(
        "--no-overwrite",
        action="store_true",
        help="既存ファイルがある場合は上書きせず終了する",
    )
    args = parser.parse_args()
    video = args.video.resolve()
    if args.in_place and args.output:
        parser.error("--in-place と -o/--output は同時に指定できません")
    if args.in_place:
        output = video
    else:
        output = (args.output or video.with_name(video.stem + ".rallies.mp4")).absolute()
    report = output.with_suffix(".json")
    if not video.is_file() or output.suffix.lower() != ".mp4":
        parser.error("入力ファイルと出力の拡張子 (.mp4) を確認してください")
    if not all(0 <= x < 3600 for x in [args.before, args.after]):
        parser.error("前後の余白は0秒以上3600秒未満で指定してください")
    if report.exists() and report.samefile(video):
        parser.error(f"入力ファイルにJSONを上書きできません: {report}")
    if args.no_overwrite and not args.force:
        for target in [report] if args.analyze_only else [output, report]:
            if target.exists():
                parser.error(f"上書きできません: {target}")
    if not all(shutil.which(name) for name in ("ffprobe", "ffmpeg")):
        parser.error("FFmpeg と ffprobe が必要です")
    output.parent.mkdir(exist_ok=True, parents=True)
    duration, fps, audio = probe(video)
    print(f"解析中 {video.name} ({duration:.1f} 秒)", file=sys.stderr)
    thumbnails = []
    poses = extract(
        video,
        args.model,
        lambda t: print(f"\r{t:.0f} / {duration:.1f} 秒", end="", file=sys.stderr),
        thumbnails=thumbnails,
    )
    print(file=sys.stderr)
    hits = attacks(video, len(poses)) if audio else np.zeros(len(poses))
    spans = detect(
        poses, hits, duration, args.before, args.after, thumbnails=thumbnails
    )
    if not spans:
        print("ラリーを検出できませんでした。出力は変更していません。", file=sys.stderr)
        return 2
    seconds = round(sum(b - a for a, b in spans), 3)
    data = {"duration": duration, "kept_seconds": seconds, "intervals": spans}
    print(f"{len(spans)} 区間 / {seconds} 秒", file=sys.stderr)
    if not args.analyze_only:
        render(video, output, spans, fps, audio)
        print(output)
    report.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
    print(report)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, subprocess.CalledProcessError, KeyError) as exc:
        sys.exit(f"処理に失敗しました: {exc}")

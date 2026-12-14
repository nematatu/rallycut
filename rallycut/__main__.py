import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from . import __version__
from .audio import attacks
from .detect import detect
from .media import probe_meta, render
from .pose import FPS, extract
from .scenes import camera_clusters


def _fmt_time(seconds):
    seconds = max(0.0, float(seconds))
    total = int(round(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h:d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def _fmt_stamp(seconds):
    seconds = round(max(0.0, float(seconds)), 1)
    m, s = divmod(seconds, 60.0)
    h, m = divmod(int(m), 60)
    if h:
        return f"{h:d}:{m:02d}:{s:04.1f}"
    return f"{m:02d}:{s:04.1f}"


def _fmt_size(num_bytes):
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024


def _bar(ratio, width=24):
    ratio = max(0.0, min(1.0, float(ratio)))
    filled = int(round(ratio * width))
    return "#" * filled + "-" * (width - filled)


def _provider_label(provider):
    mapping = {
        "CoreMLExecutionProvider": "CoreML (Apple Silicon)",
        "CUDAExecutionProvider": "CUDA GPU",
        "CPUExecutionProvider": "CPU",
    }
    return mapping.get(provider, provider)


class _Reporter:
    """Step-by-step live progress reporter writing strictly to stderr."""

    def __init__(self, quiet=False):
        self.quiet = quiet
        self.tty = sys.stderr.isatty()
        self._last_draw = 0.0
        self._last_bucket = -1
        self._active_line = False

    def log(self, text=""):
        if self.quiet:
            return
        if self._active_line:
            sys.stderr.write("\n")
            self._active_line = False
        sys.stderr.write(text + "\n")
        sys.stderr.flush()

    def step(self, index, total, title):
        self.log(f"[{index}/{total}] {title}")
        self._last_draw = 0.0
        self._last_bucket = -1

    def progress(self, current, total, started_at, *, force=False):
        if self.quiet or total <= 0:
            return
        now = time.perf_counter()
        ratio = max(0.0, min(1.0, current / total))
        if not force:
            if self.tty:
                if now - self._last_draw < 0.12:
                    return
            else:
                bucket = int(ratio * 5)  # 0%, 20%, 40%, 60%, 80%, 100%
                if bucket <= self._last_bucket:
                    return
                self._last_bucket = bucket
        self._last_draw = now
        elapsed = max(now - started_at, 1e-6)
        speed = current / elapsed if current > 0 else 0.0
        eta = (total - current) / speed if speed > 1e-6 and current < total else 0.0
        line = (
            f"      [{_bar(ratio)}] {ratio * 100:5.1f}%  "
            f"{_fmt_time(current)} / {_fmt_time(total)}  "
            f"| {speed:4.1f}x | 経過 {_fmt_time(elapsed)} | 残り {_fmt_time(eta)}"
        )
        if self.tty:
            sys.stderr.write("\r" + line + "\033[K")
            if force:
                sys.stderr.write("\n")
                self._active_line = False
            else:
                self._active_line = True
        else:
            sys.stderr.write(line + "\n")
        sys.stderr.flush()

    def download(self, received, total):
        if self.quiet:
            return
        now = time.perf_counter()
        if total > 0 and received < total and now - self._last_draw < 0.15:
            return
        self._last_draw = now
        if total > 0:
            ratio = max(0.0, min(1.0, received / total))
            line = (
                f"      モデル取得中 [{_bar(ratio, 18)}] {ratio * 100:5.1f}% "
                f"({_fmt_size(received)} / {_fmt_size(total)})"
            )
        else:
            line = f"      モデル取得中 ({_fmt_size(received)})"
        if self.tty:
            sys.stderr.write("\r" + line + "\033[K")
            self._active_line = True
            if total > 0 and received >= total:
                sys.stderr.write("\n")
                self._active_line = False
        else:
            sys.stderr.write(line + "\n")
        sys.stderr.flush()


def main():
    parser = argparse.ArgumentParser(
        prog="rallycut",
        description="バドミントンのラリーを自動検出し、休憩をカットして1本のMP4に結合します",
    )
    parser.add_argument("video", type=Path, help="入力動画ファイル (.mp4, .mov 等)")
    parser.add_argument("-o", "--output", type=Path, help="出力先 (.mp4)")
    parser.add_argument("--model", type=Path, help="保存済みのYOLOv8n-pose ONNX")
    parser.add_argument(
        "--before", type=float, default=1.0, help="検出開始前に残す秒数 (既定: 1.0)"
    )
    parser.add_argument(
        "--after", type=float, default=0.7, help="検出終了後に残す秒数 (既定: 0.7)"
    )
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
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="進行状況の表示を抑制する",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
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
    ui = _Reporter(quiet=args.quiet)
    total_steps = 4 if args.analyze_only else 5
    run_started = time.perf_counter()

    meta = probe_meta(video)
    duration = meta["duration"]
    fps = meta["fps"]
    audio = meta["audio"]
    res = f"{meta['width']}x{meta['height']}, " if meta["width"] and meta["height"] else ""
    audio_str = "音声あり" if audio else "音声なし"
    ui.log(f"RallyCut {__version__}")
    ui.log(
        f"入力: {video.name} ({res}{float(fps):.2f} fps, {_fmt_time(duration)}, "
        f"{audio_str}, {_fmt_size(meta['size_bytes'])})"
    )
    ui.log()

    # Step 1 & 2: Model setup + Pose extraction
    ui.step(1, total_steps, f"姿勢モデルを準備し、映像を解析中 ({FPS} fps)...")
    thumbnails = []
    pose_started = [time.perf_counter()]

    def _on_session(provider):
        ui.log(f"      推論バックエンド: {_provider_label(provider)}")
        pose_started[0] = time.perf_counter()

    poses = extract(
        video,
        args.model,
        lambda t: ui.progress(t, duration, pose_started[0]),
        thumbnails=thumbnails,
        on_session=_on_session,
        download_progress=ui.download,
    )
    ui.progress(duration, duration, pose_started[0], force=True)

    # Step 2: Audio onset extraction
    ui.step(2, total_steps, "音声の打球音を解析中...")
    if audio:
        audio_started = time.perf_counter()
        hits = attacks(
            video,
            len(poses),
            progress=lambda t: ui.progress(t, duration, audio_started),
        )
        ui.progress(duration, duration, audio_started, force=True)
    else:
        hits = np.zeros(len(poses))
        ui.log("      音声トラックなし（姿勢特徴のみで判定します）")

    # Step 3: Rally detection
    ui.step(3, total_steps, "ラリー区間を検出・境界トリミング中...")
    det_started = time.perf_counter()
    cam_mode = "マルチカメラ放送" if camera_clusters(thumbnails) else "固定カメラ"
    spans = detect(
        poses, hits, duration, args.before, args.after, thumbnails=thumbnails
    )
    det_elapsed = time.perf_counter() - det_started
    if not spans:
        print(
            "ラリーを検出できませんでした。出力は変更していません。",
            file=sys.stderr,
        )
        return 2

    seconds = round(sum(b - a for a, b in spans), 3)
    cut_pct = max(0.0, (1.0 - seconds / duration) * 100.0) if duration > 0 else 0.0
    ui.log(
        f"      モード: {cam_mode} | 検出: {len(spans)} 区間 / {_fmt_time(seconds)} "
        f"(元動画の {cut_pct:.1f}% をカット, {det_elapsed:.2f} 秒)"
    )
    max_preview = 10
    for idx, (a, b) in enumerate(spans[:max_preview], 1):
        ui.log(f"        #{idx:02d}  {_fmt_stamp(a)} - {_fmt_stamp(b)}  ({b - a:.1f}秒)")
    if len(spans) > max_preview:
        ui.log(f"        ... ほか {len(spans) - max_preview} 区間")

    data = {"duration": duration, "kept_seconds": seconds, "intervals": spans}
    if not args.analyze_only:
        codec_label = "H.264 / AAC" if audio else "H.264"
        ui.step(4, total_steps, f"動画を結合エンコード中 ({codec_label})...")
        ren_started = time.perf_counter()
        render(
            video,
            output,
            spans,
            fps,
            audio,
            progress=lambda cur, tot: ui.progress(cur, tot, ren_started),
        )
        ui.progress(seconds, seconds, ren_started, force=True)
        ui.step(5, total_steps, "メタデータ JSON を書き出し中...")
    else:
        ui.step(4, total_steps, "メタデータ JSON を書き出し中...")

    report.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")

    total_elapsed = time.perf_counter() - run_started
    overall_speed = duration / total_elapsed if total_elapsed > 0 else 0.0
    ui.log()
    ui.log(
        f"完了! 合計処理時間 {_fmt_time(total_elapsed)} (全体 {overall_speed:.2f}x)"
    )
    if not args.analyze_only:
        out_size = _fmt_size(output.stat().st_size) if output.is_file() else ""
        ui.log(f"  動画: {output} ({out_size})")
        print(output)
    ui.log(f"  JSON: {report}")
    print(report)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, subprocess.CalledProcessError, KeyError) as exc:
        sys.exit(f"処理に失敗しました: {exc}")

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
from .evaluation import evaluate, reviewed_spans
from .media import auto_decode_format, can_encode, probe_meta, render, use_seek_video
from .pose import FPS, extract, weights
from .project import Project
from .scenes import camera_clusters

_TEXT = {
    "en": {
        "err_inplace_output": "--in-place cannot be combined with -o/--output",
        "err_input_ext": "Check that input file exists and output ends with .mp4",
        "err_margin": "Padding (--before / --after) must be >= 0 and < 3600 seconds",
        "err_json_overwrite_input": "Cannot overwrite input video with JSON: {report}",
        "err_no_overwrite": "File already exists (remove --no-overwrite to replace): {target}",
        "err_ffmpeg": "FFmpeg and ffprobe are required on PATH",
        "err_encoder": "VideoToolbox could not encode this input. Retry without --encoder.",
        "audio_yes": "audio",
        "audio_no": "no audio",
        "input": "Input: {name} ({res}{fps:.2f} fps, {dur}, {audio}, {size})",
        "reuse": "Reusing pose and audio features from {folder}",
        "step_pose": "Preparing pose model & analyzing video ({fps} fps)...",
        "backend": "      Backend: {label}",
        "downloading": "      Downloading model",
        "progress": (
            "      [{bar}] {pct:5.1f}%  {cur} / {tot}  "
            "| {speed:4.1f}x | elapsed {elapsed} | ETA {eta}"
        ),
        "step_audio": "Analyzing audio onsets...",
        "no_audio_skip": "      No audio stream (using pose features only)",
        "step_detect": "Detecting rallies & trimming boundaries...",
        "cam_multi": "Multi-camera broadcast",
        "cam_fixed": "Fixed camera",
        "no_rallies": "No rallies detected. Existing outputs were left unchanged.",
        "detected": (
            "      Mode: {mode} | Found: {count} rallies / {kept} "
            "({cut:.1f}% trimmed, {sec:.2f}s)"
        ),
        "interval_item": "        #{idx:02d}  {a} - {b}  ({dur:.1f}s)",
        "more_intervals": "        ... and {n} more rallies",
        "step_render": "Encoding & joining video ({codec})...",
        "step_json": "Writing metadata JSON...",
        "done": "Done! Total time {elapsed} (overall {speed:.2f}x)",
        "out_video": "  Video: {path} ({size})",
        "out_json": "  JSON:  {path}",
        "failed": "Processing failed: {exc}",
    },
    "ja": {
        "err_inplace_output": "--in-place と -o/--output は同時に指定できません",
        "err_input_ext": "入力ファイルと出力の拡張子 (.mp4) を確認してください",
        "err_margin": "前後の余白は0秒以上3600秒未満で指定してください",
        "err_json_overwrite_input": "入力ファイルにJSONを上書きできません: {report}",
        "err_no_overwrite": "上書きできません: {target}",
        "err_ffmpeg": "FFmpeg と ffprobe が必要です",
        "err_encoder": "この入力では VideoToolbox を使えません。--encoder を外して再実行してください。",
        "audio_yes": "音声あり",
        "audio_no": "音声なし",
        "input": "入力: {name} ({res}{fps:.2f} fps, {dur}, {audio}, {size})",
        "reuse": "保存済みの姿勢・音声解析を再利用します（{folder}）",
        "step_pose": "姿勢モデルを準備し、映像を解析中 ({fps} fps)...",
        "backend": "      推論バックエンド: {label}",
        "downloading": "      モデル取得中",
        "progress": (
            "      [{bar}] {pct:5.1f}%  {cur} / {tot}  "
            "| {speed:4.1f}x | 経過 {elapsed} | 残り {eta}"
        ),
        "step_audio": "音声の打球音を解析中...",
        "no_audio_skip": "      音声トラックなし（姿勢特徴のみで判定します）",
        "step_detect": "ラリー区間を検出・境界トリミング中...",
        "cam_multi": "マルチカメラ放送",
        "cam_fixed": "固定カメラ",
        "no_rallies": "ラリーを検出できませんでした。出力は変更していません。",
        "detected": (
            "      モード: {mode} | 検出: {count} 区間 / {kept} "
            "(元動画の {cut:.1f}% をカット, {sec:.2f} 秒)"
        ),
        "interval_item": "        #{idx:02d}  {a} - {b}  ({dur:.1f}秒)",
        "more_intervals": "        ... ほか {n} 区間",
        "step_render": "動画を結合エンコード中 ({codec})...",
        "step_json": "メタデータ JSON を書き出し中...",
        "done": "完了! 合計処理時間 {elapsed} (全体 {speed:.2f}x)",
        "out_video": "  動画: {path} ({size})",
        "out_json": "  JSON: {path}",
        "failed": "処理に失敗しました: {exc}",
    },
}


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

    def __init__(self, msg, quiet=False):
        self.msg = msg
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
        line = self.msg["progress"].format(
            bar=_bar(ratio),
            pct=ratio * 100.0,
            cur=_fmt_time(current),
            tot=_fmt_time(total),
            speed=speed,
            elapsed=_fmt_time(elapsed),
            eta=_fmt_time(eta),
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
        prefix = self.msg["downloading"]
        if total > 0:
            ratio = max(0.0, min(1.0, received / total))
            line = (
                f"{prefix} [{_bar(ratio, 18)}] {ratio * 100:5.1f}% "
                f"({_fmt_size(received)} / {_fmt_size(total)})"
            )
        else:
            line = f"{prefix} ({_fmt_size(received)})"
        if self.tty:
            sys.stderr.write("\r" + line + "\033[K")
            self._active_line = True
            if total > 0 and received >= total:
                sys.stderr.write("\n")
                self._active_line = False
        else:
            sys.stderr.write(line + "\n")
        sys.stderr.flush()


def _analyze(video, args, ui, meta, decode_format):
    msg = _TEXT[args.lang]
    total_steps = 4 if args.analyze_only else 5
    duration = meta["duration"]
    # Step 1: Model setup + Pose extraction
    ui.step(1, total_steps, msg["step_pose"].format(fps=FPS))
    thumbnails = []
    pose_started = [time.perf_counter()]

    def _on_session(provider):
        ui.log(msg["backend"].format(label=_provider_label(provider)))
        pose_started[0] = time.perf_counter()

    poses = extract(
        video,
        args.model,
        lambda t: ui.progress(t, duration, pose_started[0]),
        thumbnails=thumbnails,
        on_session=_on_session,
        download_progress=ui.download,
        decode_format=decode_format,
    )
    ui.progress(duration, duration, pose_started[0], force=True)

    # Step 2: Audio onset extraction
    ui.step(2, total_steps, msg["step_audio"])
    if meta["audio"]:
        audio_started = time.perf_counter()
        hits = attacks(
            video,
            len(poses),
            progress=lambda t: ui.progress(t, duration, audio_started),
        )
        ui.progress(duration, duration, audio_started, force=True)
    else:
        hits = np.zeros(len(poses))
        ui.log(msg["no_audio_skip"])
    return poses, thumbnails, hits


def main():
    parser = argparse.ArgumentParser(
        prog="rallycut",
        description="Automatically detect badminton rallies, cut dead rest time, and join into one MP4.",
    )
    parser.add_argument("video", type=Path, help="Input video file, or a --serves JSON file for --score")
    parser.add_argument("-o", "--output", type=Path, help="Output MP4 path")
    parser.add_argument("--project", type=Path, help="Store and reuse analysis in a local directory")
    reports = parser.add_mutually_exclusive_group()
    reports.add_argument(
        "--court", action="store_true",
        help="Estimate the net and doubles court outline from keyframes and print JSON",
    )
    reports.add_argument(
        "--serves", action="store_true",
        help="Estimate the serving side for oblique fixed-camera singles rallies as JSON",
    )
    reports.add_argument(
        "--score", action="store_true",
        help="Estimate rally points for one singles game from video or --serves JSON",
    )
    parser.add_argument(
        "--serve-ml", action="store_true",
        help="Try the experimental pose classifier for uncertain singles serves (video only)",
    )
    parser.add_argument(
        "--initial-score", nargs=2, type=int, metavar=("NEAR", "FAR"),
        help="Score before the first rally for --score (default 0 0)",
    )
    parser.add_argument(
        "--change-ends-after", type=int, metavar="N",
        help="Players switch ends after rally N (one-based) in --score",
    )
    parser.add_argument(
        "--score-at", nargs=3, type=int, action="append", default=[], metavar=("N", "NEAR", "FAR"),
        help="Correct the score after detected rally N, before changing ends (repeatable)",
    )
    parser.add_argument(
        "--skip-rally", type=int, action="append", default=[], metavar="N",
        help="Exclude false detection N from scoring (one-based, repeatable)",
    )
    parser.add_argument(
        "--last-winner", choices=("near", "far"),
        help="Supply the last rally winner for --score (default unknown)",
    )
    reports.add_argument(
        "--tracks", action="store_true",
        help="Print experimental fixed-camera player tracks as JSON without rendering",
    )
    zoom = parser.add_mutually_exclusive_group()
    zoom.add_argument(
        "--no-auto-zoom", action="store_true",
        help="Use only full-frame poses for --serves or --score",
    )
    zoom.add_argument(
        "--track-zoom", nargs=2, type=float, metavar=("X", "Y"),
        help="Re-run pose inference for tracks or serves at 2x around a normalized center (0.25 to 0.75)",
    )
    reports.add_argument(
        "--evaluate", action="store_true",
        help="Compare detection with reviewed --project labels and print JSON without rendering",
    )
    parser.add_argument("--refresh", action="store_true", help="Rebuild --project features, keeping labels")
    parser.add_argument("--model", type=Path, help="Path to local YOLOv8n-pose ONNX model")
    parser.add_argument(
        "--software-decode",
        action="store_true",
        help="Disable automatic HEVC hardware decoding on Apple Silicon",
    )
    parser.add_argument(
        "--encoder",
        choices=("libx264", "h264_videotoolbox"),
        default="libx264",
        help="H.264 encoder (default: libx264). VideoToolbox on macOS may produce larger files.",
    )
    parser.add_argument(
        "--before",
        type=float,
        default=1.0,
        help="Seconds to keep before each rally start (default: 1.0)",
    )
    parser.add_argument(
        "--after",
        type=float,
        default=0.7,
        help="Seconds to keep after each rally end (default: 0.7)",
    )
    parser.add_argument(
        "--analyze-only",
        action="store_true",
        help="Write detected intervals JSON only without rendering video",
    )
    parser.add_argument(
        "-i",
        "--in-place",
        action="store_true",
        help="Overwrite the input file safely via a temporary file (.mp4 only)",
    )
    parser.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="Allow overwriting existing output files (enabled by default)",
    )
    parser.add_argument(
        "--no-overwrite",
        action="store_true",
        help="Refuse to overwrite existing output files",
    )
    parser.add_argument(
        "--lang",
        choices=("en", "ja"),
        default="en",
        help="CLI progress/status language (default: en)",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress progress bars and status messages",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    args = parser.parse_args()
    msg = _TEXT[args.lang]

    video = args.video.resolve()
    if args.evaluate and (not args.project or not (args.project / "labels.json").is_file()):
        parser.error("--evaluate requires --project with reviewed labels.json")
    use_serves = args.serves or args.score
    if args.score:
        from .score import score_report

        initial = args.initial_score or [0, 0]
        if min(initial) < 0:
            parser.error("--initial-score needs non-negative scores")
        if args.change_ends_after is not None and args.change_ends_after < 1:
            parser.error("--change-ends-after must be positive")

        def count_points(data):
            return score_report(
                data, initial, args.last_winner, args.change_ends_after,
                checkpoints=args.score_at, skip=args.skip_rally,
            )

    elif (args.initial_score or args.last_winner or args.change_ends_after is not None
          or args.score_at or args.skip_rally):
        parser.error("Scoring options require --score")
    if args.serve_ml and not use_serves:
        parser.error("--serve-ml requires --serves or --score")
    if args.no_auto_zoom and not use_serves:
        parser.error("--no-auto-zoom requires --serves or --score")
    if args.track_zoom and not (args.tracks or use_serves):
        parser.error("--track-zoom requires --tracks, --serves or --score")
    json_mode = args.tracks or args.evaluate or args.court or use_serves
    if json_mode:
        if args.output or args.in_place:
            parser.error("JSON goes to stdout. Omit -o and --in-place.")
        args.analyze_only = True
    if args.score and video.suffix.lower() == ".json":
        if args.project or args.refresh or args.track_zoom or args.no_auto_zoom or args.serve_ml:
            parser.error("Video analysis options do not apply to saved serves")
        data = json.loads(video.read_text(encoding="utf8"))
        print(json.dumps(count_points(data), separators=(",", ":"), allow_nan=False))
        return 0
    if args.court and args.refresh:
        parser.error("--court does not use cached pose features")
    if args.refresh and not args.project:
        parser.error("--refresh requires --project")
    if args.in_place and args.output:
        parser.error(msg["err_inplace_output"])
    if args.in_place:
        output = video
    else:
        output = (args.output or video.with_name(video.stem + ".rallies.mp4")).absolute()
    report = output.with_suffix(".json")
    if not video.is_file() or output.suffix.lower() != ".mp4":
        parser.error(msg["err_input_ext"])
    if args.project:
        if output.exists() and output.samefile(video) and not args.analyze_only:
            parser.error("--project needs an unchanged input video. Choose a separate output.")
        for name in ("project.json", "labels.json", "features.npz"):
            target = args.project / name
            if report.resolve() == target.resolve() or (
                target.exists() and report.exists() and report.samefile(target)
            ):
                parser.error(f"Output conflicts with project data: {target}")
    if not all(0 <= x < 3600 for x in [args.before, args.after]):
        parser.error(msg["err_margin"])
    if report.exists() and report.samefile(video):
        parser.error(msg["err_json_overwrite_input"].format(report=report))
    if args.no_overwrite and not args.force and not json_mode:
        for target in [report] if args.analyze_only else [output, report]:
            if target.exists():
                parser.error(msg["err_no_overwrite"].format(target=target))
    if not all(shutil.which(name) for name in ("ffprobe", "ffmpeg")):
        parser.error(msg["err_ffmpeg"])
    output.parent.mkdir(exist_ok=True, parents=True)
    ui = _Reporter(msg, quiet=args.quiet)
    total_steps = 4 if args.analyze_only else 5
    run_started = time.perf_counter()

    meta = probe_meta(video)
    court = None
    if args.court or use_serves:
        from .court import detect_court

        court = detect_court(video, meta)
        if args.court:
            print(json.dumps({"version": 1, "court": court}))
            return 0
    if args.tracks or use_serves:
        from .tracking import player_tracks, zoom_crop

        try:
            crop = zoom_crop(meta, args.track_zoom) if args.track_zoom else None
        except ValueError as exc:
            parser.error(str(exc))
    if not args.analyze_only and args.encoder != "libx264":
        if not can_encode(video, args.encoder):
            parser.error(msg["err_encoder"])
    decode_format = None if args.software_decode else auto_decode_format(meta)
    duration = meta["duration"]
    fps = meta["fps"]
    audio = meta["audio"]
    res = f"{meta['width']}x{meta['height']}, " if meta["width"] and meta["height"] else ""
    audio_str = msg["audio_yes"] if audio else msg["audio_no"]
    ui.log(f"RallyCut {__version__}")
    ui.log(
        msg["input"].format(
            name=video.name,
            res=res,
            fps=float(fps),
            dur=_fmt_time(duration),
            audio=audio_str,
            size=_fmt_size(meta["size_bytes"]),
        )
    )
    ui.log()

    project = None
    features = None
    if args.project:
        project = Project(args.project, video, meta, decode_format)
        if args.evaluate:
            reference = reviewed_spans(project.labels, duration)
        if not args.refresh:
            if args.model:
                weights(args.model)
            features = project.load()
    if features is None:
        features = _analyze(video, args, ui, meta, decode_format)
        if project:
            project.save(*features)
    else:
        ui.log(msg["reuse"].format(folder=project.folder))
    poses, thumbnails, hits = features

    # Step 3: Rally detection
    ui.step(3, total_steps, msg["step_detect"])
    det_started = time.perf_counter()
    clusters = camera_clusters(thumbnails)
    cam_mode = msg["cam_multi"] if clusters else msg["cam_fixed"]
    spans = detect(
        poses,
        hits,
        duration,
        args.before,
        args.after,
        thumbnails=thumbnails,
        clusters=clusters,
    )
    det_elapsed = time.perf_counter() - det_started
    if args.tracks or use_serves:
        if clusters:
            parser.error("--tracks, --serves and --score require a fixed camera")

        def zoom_poses(region, selected):
            ui.log(msg["step_pose"].format(fps=FPS))
            started = time.perf_counter()
            return extract(
                video, args.model, lambda t: ui.progress(t, duration, started),
                decode_format=decode_format, crop=region, inference_frames=selected,
            )

        if use_serves:
            from .serve import analyze_serves

            result = analyze_serves(
                poses, spans, meta, court, args.before, crop, args.no_auto_zoom, zoom_poses,
                serve_ml=args.serve_ml,
            )
            if args.score:
                result = count_points(result)
        else:
            if crop and spans:
                poses = zoom_poses(crop, None)
            result = player_tracks(poses, spans, meta, crop)
        print(json.dumps(result, separators=(",", ":")))
        return 0
    if args.evaluate:
        print(json.dumps(evaluate(reference, spans), indent=2))
        return 0
    if project:
        project.seed_labels(spans)
    if not spans:
        print(msg["no_rallies"], file=sys.stderr)
        return 2

    seconds = round(sum(b - a for a, b in spans), 3)
    cut_pct = max(0.0, (1.0 - seconds / duration) * 100.0) if duration > 0 else 0.0
    ui.log(
        msg["detected"].format(
            mode=cam_mode,
            count=len(spans),
            kept=_fmt_time(seconds),
            cut=cut_pct,
            sec=det_elapsed,
        )
    )
    max_preview = 10
    for idx, (a, b) in enumerate(spans[:max_preview], 1):
        ui.log(
            msg["interval_item"].format(
                idx=idx, a=_fmt_stamp(a), b=_fmt_stamp(b), dur=b - a
            )
        )
    if len(spans) > max_preview:
        ui.log(msg["more_intervals"].format(n=len(spans) - max_preview))

    data = {"duration": duration, "kept_seconds": seconds, "intervals": spans}
    if not args.analyze_only:
        codec_label = "H.264 / AAC" if audio else "H.264"
        if args.encoder == "h264_videotoolbox":
            codec_label += " · VideoToolbox"
        ui.step(4, total_steps, msg["step_render"].format(codec=codec_label))
        ren_started = time.perf_counter()
        render(
            video,
            output,
            spans,
            fps,
            audio,
            progress=lambda cur, tot: ui.progress(cur, tot, ren_started),
            encoder=args.encoder,
            seek_video=use_seek_video(meta, spans),
            decode_format=decode_format,
        )
        ui.progress(seconds, seconds, ren_started, force=True)
        ui.step(5, total_steps, msg["step_json"])
    else:
        ui.step(4, total_steps, msg["step_json"])

    report.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")

    total_elapsed = time.perf_counter() - run_started
    overall_speed = duration / total_elapsed if total_elapsed > 0 else 0.0
    ui.log()
    ui.log(msg["done"].format(elapsed=_fmt_time(total_elapsed), speed=overall_speed))
    if not args.analyze_only:
        out_size = _fmt_size(output.stat().st_size) if output.is_file() else ""
        ui.log(msg["out_video"].format(path=output, size=out_size))
        print(output)
    ui.log(msg["out_json"].format(path=report))
    print(report)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, subprocess.CalledProcessError, KeyError) as exc:
        lang = "ja" if "--lang=ja" in sys.argv or ("--lang" in sys.argv and sys.argv[sys.argv.index("--lang") + 1 : sys.argv.index("--lang") + 2] == ["ja"]) else "en"
        sys.exit(_TEXT[lang]["failed"].format(exc=exc))

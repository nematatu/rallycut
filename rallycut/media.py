"""Render frame-accurate video and audio selections with one encoder."""

import json
import os
import platform
import re
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

_PAD_EVEN = "pad=ceil(iw/2)*2:ceil(ih/2)*2"


def _filter_complex_file_flag():
    """Return the FFmpeg flag to load -filter_complex from a file.

    FFmpeg 8.0+ removed -filter_complex_script in favor of -/filter_complex
    (introduced in FFmpeg 7.0).
    """
    out = subprocess.check_output(["ffmpeg", "-version"], text=True)
    first = out.splitlines()[0] if out else ""
    m = re.search(r"ffmpeg version (\d+)\.", first)
    if m and int(m.group(1)) < 7:
        return "-filter_complex_script"
    return "-/filter_complex"


def probe_meta(video):
    video = Path(video)
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_streams",
        "-show_format",
        "-of",
        "json",
        str(video),
    ]
    info = json.loads(subprocess.check_output(cmd))
    streams = info["streams"]
    v = next(
        (
            s
            for s in streams
            if s["codec_type"] == "video" and not s["disposition"]["attached_pic"]
        ),
        None,
    )
    if v is None:
        raise ValueError("No video stream")
    rate = (
        Fraction(v["avg_frame_rate"]) if v["avg_frame_rate"] != "0/0" else Fraction(30)
    )
    # Restore the common nominal rate for variable-frame-rate phone footage.
    rates = [24, 25, 30, 48, 50, 60, 120, 240] + [
        Fraction(i * 1000, 1001) for i in (24, 30, 60, 120)
    ]
    fps = min(rates, key=lambda x: abs(x - rate)) if 23 < rate <= 245 else max(1, rate)
    duration = float(v.get("duration") or info["format"]["duration"])
    audio = any(s["codec_type"] == "audio" for s in streams)
    width = int(v.get("width") or 0)
    height = int(v.get("height") or 0)
    size_bytes = video.stat().st_size if video.is_file() else 0
    return {
        "duration": duration,
        "seek_video": _can_seek_video(v, info["format"], fps),
        "fps": Fraction(fps),
        "codec": v.get("codec_name"),
        "pix_fmt": v.get("pix_fmt"),
        "audio": audio,
        "rotation": next((s["rotation"] for s in v.get("side_data_list", []) if "rotation" in s), 0),
        "width": width,
        "height": height,
        "size_bytes": size_bytes,
    }


def probe(video):
    meta = probe_meta(video)
    return meta["duration"], meta["fps"], meta["audio"]


def auto_decode_format(meta):
    """Use the Apple Silicon HEVC decoder only for known planar input formats."""
    # For 8-bit HD footage, transferring frames can cost more than CPU decode.
    long_edge = max(meta["width"], meta["height"])
    min_edge = 1920 if meta["pix_fmt"] == "yuv420p10le" else 3840
    if (
        platform.system() == "Darwin"
        and platform.machine() == "arm64"
        and meta["codec"] == "hevc"
        and meta["pix_fmt"] in ("yuv420p", "yuv420p10le", "yuvj420p")
        and long_edge >= min_edge
    ):
        return meta["pix_fmt"]
    return None


def expression(ranges):
    """Select sorted, non-overlapping half-open frame ranges."""

    # A long sum of between() terms can exceed FFmpeg's expression depth
    # limit. Split at the first frame of the right half to keep depth logarithmic.
    def build(lo, hi):
        if hi - lo == 1:
            a, b = ranges[lo]
            return f"between(n,{a},{b - 1})"
        mid = (lo + hi) // 2
        return f"if(lt(n,{ranges[mid][0]}),{build(lo, mid)},{build(mid, hi)})"

    return build(0, len(ranges)) if ranges else ""


def _encoder_args(encoder):
    if encoder == "h264_videotoolbox":
        return [
            "-c:v",
            encoder,
            "-profile:v",
            "high",
            "-q:v",
            "68",
            "-pix_fmt",
            "nv12",
        ]
    if encoder != "libx264":
        raise ValueError(f"Unknown encoder: {encoder}")
    return [
        "-c:v",
        encoder,
        "-preset",
        "veryfast",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-threads",
        str(min(6, max(3, os.cpu_count() or 3))),
    ]


def can_encode(video, encoder):
    """Check hardware availability with a real frame before pose inference."""
    result = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(video),
            "-map",
            "0:V:0",
            "-frames:v",
            "1",
            "-vf",
            _PAD_EVEN,
            *_encoder_args(encoder),
            "-f",
            "null",
            "-",
        ]
    )
    return result.returncode == 0


def _can_seek_video(stream, container, fps):
    """Only pipe frames whose layout and color metadata we can reproduce."""
    return (
        "mov" in container.get("format_name", "").split(",")
        and container.get("start_time") == stream.get("start_time") == "0.000000"
        and stream.get("codec_name") == "hevc"
        and stream.get("codec_tag_string") == "hvc1"
        and (stream.get("width"), stream.get("height")) == (1920, 1080)
        and fps in (60, Fraction(60000, 1001))
        and stream.get("pix_fmt") == "yuv420p"
        and stream.get("sample_aspect_ratio") in (None, "N/A")
        and stream.get("color_range") == "tv"
        and stream.get("chroma_location") == "left"
        and all(
            stream.get(k) == "bt709"
            for k in ("color_space", "color_transfer", "color_primaries")
        )
        and all(s.get("rotation") in (0, 180, -180) for s in stream.get("side_data_list", []))
    )


def _worth_seeking(frames, fps):
    # Budget one second per decoder start and keyframe pre-roll. The regular
    # renderer already stops at the last rally, so don't count trailing rest.
    # Leave a margin for moving 1080p raw frames through the pipe at 60 fps.
    kept = sum(b - a for a, b in frames)
    end = frames[-1][1]
    return (
        end - kept >= 10 * fps
        and kept + len(frames) * fps <= 0.45 * end
        and all(0 <= a < b for a, b in frames)
    )


def use_seek_video(meta, spans):
    # A recording cut off during play can end a frame before its reported
    # duration. Avoid retrying the entire export for an incomplete final GOP.
    return meta.get("seek_video", False) and spans[-1][1] + 0.25 < meta["duration"]


def _pipe_span(video, sink, fps, start, end, progress):
    # Seek slightly early. Keep the original time grid even on VFR inputs:
    # rebasing before fps can change which frame is selected at every tick.
    vf = f"fps={fps},trim=start_pts={start}:end_pts={end},setpts=PTS-STARTPTS"
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-copyts",
        "-ss", f"{max(0, float(start / fps) - 0.2):.6f}",
        "-to", f"{float(end / fps) + 0.25:.6f}", "-i", str(video),
        "-map", "0:V:0", "-vf", vf, "-fps_mode", "passthrough", "-threads:v", "1",
        "-pix_fmt", "yuv420p", "-progress", "pipe:2", "-nostats",
        "-f", "rawvideo", "pipe:1",
    ]
    count = 0
    with subprocess.Popen(
        cmd, stdout=sink, stderr=subprocess.PIPE, text=True, errors="replace"
    ) as proc:
        for line in proc.stderr:
            if line.startswith("frame=") and line[6:].strip().isdigit():
                count = int(line[6:])
                if progress:
                    progress(count)
        return proc.wait() == 0 and count == end - start


def _render_by_seek(video, frames, fps, audio_input, output_args, progress):
    # Only one decoder at a time, independent of the number of rallies. Pipe
    # directly to one encoder so x264 retains its state across every cut.
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "yuv420p", "-video_size", "1920x1080",
        "-framerate", str(fps), "-colorspace", "bt709", "-color_trc", "bt709",
        "-color_primaries", "bt709", "-color_range", "tv",
        "-chroma_sample_location", "left", "-i", "pipe:0",
        *audio_input, *output_args,
    ]
    done = 0
    total = sum(b - a for a, b in frames) / float(fps)

    def report(n):
        progress((done + n) / float(fps), total)

    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
        for start, end in frames:
            if not _pipe_span(video, enc.stdin, fps, start, end, report if progress else None):
                return False
            done += end - start
        enc.stdin.close()
        return enc.wait() == 0


def render(
    video, output, spans, fps, audio, progress=None, *, encoder="libx264",
    decode_format=None, seek_video=False,
):
    output = Path(output)
    # Use integer frame indices on both paths. Carry fractional milliseconds
    # across cuts so AAC rounding cannot accumulate over a long match.
    frames, millis = [], []
    total = 0
    for start, end in spans:
        a, b = round(start * fps), round(end * fps)
        frames.append((a, b))
        lo = round(a * 1000 / fps)
        length = round((total + b - a) * 1000 / fps) - round(total * 1000 / fps)
        millis.append((lo, lo + length))
        total += b - a
    target_seconds = total / float(fps) if total > 0 else 0.0
    restore = f"format={decode_format}," if decode_format else ""
    vf = (
        f"[0:V:0]fps={fps}:start_time=0,select='{expression(frames)}',"
        f"setpts=N,{restore}{_PAD_EVEN}[v]"
    )
    af = ""
    if audio:
        base_audio = (
            f"[0:a:0]aresample=48000:async=1:first_pts=0,"
            f"apad=whole_len={millis[-1][1] * 48}"
        )
        if len(millis) == 1:
            lo, hi = millis[0]
            af += (
                f";{base_audio},atrim=start_sample={lo * 48}:end_sample={hi * 48},"
                "asetpts=PTS-STARTPTS[a]"
            )
        else:
            # Use asplit + atrim + concat instead of aselect to avoid FFmpeg 8.0/8.0.1
            # upstream bug #20949 where aselect passes through unselected audio frames.
            # Feed the split in 250 ms blocks at 48 kHz to reduce per-branch
            # overhead on long matches. Keep the final partial block unpadded.
            base_audio += ",asetnsamples=n=12000:p=0"
            splits = "".join(f"[asrc{i}]" for i in range(len(millis)))
            trims = [
                f"[asrc{i}]atrim=start_sample={lo * 48}:end_sample={hi * 48},"
                f"asetpts=PTS-STARTPTS[aseg{i}]"
                for i, (lo, hi) in enumerate(millis)
            ]
            segs = "".join(f"[aseg{i}]" for i in range(len(millis)))
            af += (
                f";{base_audio},asplit={len(millis)}{splits};"
                + ";".join(trims)
                + f";{segs}concat=n={len(millis)}:v=0:a=1[a]"
            )
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        script = Path(folder) / "cuts.txt"
        temp = Path(folder) / "joined.mp4"
        source = ["-to", str(spans[-1][1] + 0.1), "-i", str(video)]
        output_args = [
            _filter_complex_file_flag(),
            str(script),
            "-map",
            "[v]",
            "-r",
            str(fps),
            *_encoder_args(encoder),
        ]
        if audio:
            output_args += ["-map", "[a]", "-c:a", "aac", "-b:a", "160k"]
        finish = ["-movflags", "+faststart", str(temp)]
        if (
            seek_video
            and not decode_format
            and encoder == "libx264"
            and _worth_seeking(frames, fps)
        ):
            # Keep the original continuous audio timeline, including resampling.
            script.write_text(
                "[0:V:0]setpts=N[v]" + af.replace("[0:a:0]", "[1:a:0]"),
                encoding="utf8",
            )
            if _render_by_seek(
                video, frames, fps, ["-vn", *source] if audio else [],
                output_args + finish, progress,
            ):
                os.replace(temp, output)
                return
            # Unsupported seeks, decode errors or a frame count mismatch.
            temp.unlink(missing_ok=True)

        script.write_text(vf + af, encoding="utf8")
        cmd = [
            "ffmpeg", "-nostdin", "-v", "error", "-threads:v", "0",
            *(["-hwaccel", "auto"] if decode_format else []),
            *source, *output_args,
        ]
        if progress is None:
            subprocess.run(cmd + finish, check=True)
        else:
            full_cmd = cmd + [
                "-progress",
                "pipe:1",
                "-stats_period",
                "0.25",
                *finish,
            ]
            with subprocess.Popen(full_cmd, stdout=subprocess.PIPE, text=True) as proc:
                try:
                    for raw_line in proc.stdout:
                        line = raw_line.strip()
                        if line.startswith("out_time_us="):
                            val = line.split("=", 1)[1]
                            try:
                                sec = max(0.0, int(val) / 1_000_000.0)
                                progress(min(sec, target_seconds), target_seconds)
                            except ValueError:
                                pass
                        elif line == "progress=end":
                            progress(target_seconds, target_seconds)
                finally:
                    proc.stdout.close()
                rc = proc.wait()
                if rc != 0:
                    raise subprocess.CalledProcessError(rc, full_cmd)
        os.replace(temp, output)

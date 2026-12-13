"""Stream a single decode through frame-accurate video and audio selections."""

import json
import os
import re
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path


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


def probe(video):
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
    return duration, Fraction(fps), any(s["codec_type"] == "audio" for s in streams)


def expression(ranges):
    return "+".join(f"between(n,{a},{b - 1})" for a, b in ranges)


def render(video, output, spans, fps, audio):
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
    vf = (
        f"[0:V:0]fps={fps}:start_time=0,select='{expression(frames)}',"
        f"setpts=N,pad=ceil(iw/2)*2:ceil(ih/2)*2[v]"
    )
    if audio:
        vf += (
            f";[0:a:0]aresample=48000:async=1:first_pts=0,apad=whole_len={millis[-1][1] * 48},"
            f"asetnsamples=n=48:p=0,aselect='{expression(millis)}',asetpts=N/SR/TB[a]"
        )
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        script = Path(folder) / "cuts.txt"
        script.write_text(vf, encoding="utf8")
        temp = Path(folder) / "joined.mp4"
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-threads",
            "2",
            "-to",
            str(spans[-1][1] + 0.1),
            "-i",
            str(video),
            _filter_complex_file_flag(),
            str(script),
            "-map",
            "[v]",
            "-r",
            str(fps),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "19",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            str(min(6, max(3, os.cpu_count() or 3))),
        ]
        if audio:
            cmd += ["-map", "[a]", "-c:a", "aac", "-b:a", "160k"]
        subprocess.run(cmd + ["-movflags", "+faststart", str(temp)], check=True)
        os.replace(temp, output)

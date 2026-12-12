"""Video metadata probing and ffmpeg clip cutting."""

import json
import subprocess
from pathlib import Path


def format_timestamp(seconds):
    """Format seconds as MM:SS."""
    total = int(round(seconds))
    return f"{total // 60:02d}:{total % 60:02d}"


def probe_video(video):
    """Return ``(duration_sec, width, height)`` using ffprobe."""
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(video),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    data = json.loads(out)
    stream = data["streams"][0]
    return float(data["format"]["duration"]), int(stream["width"]), int(stream["height"])


def cut_clips(video, segments, clips_dir, reencode=False):
    """Slice ``video`` into per-game clips and return the output filenames."""
    clips_dir = Path(clips_dir)
    clips_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for i, (start, end) in enumerate(segments, 1):
        out = clips_dir / f"game{i:02d}_{format_timestamp(start)}-{format_timestamp(end)}.mp4"
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-ss",
            f"{start:.2f}",
            "-i",
            str(video),
            "-t",
            f"{end - start:.2f}",
        ]
        if reencode:
            cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-c:a", "aac"]
        else:
            cmd += ["-c", "copy"]
        cmd.append(str(out))
        subprocess.run(cmd, check=True)
        files.append(out.name)
        print(f"clip {i}: {out.name} ({end - start:.0f}s)", flush=True)
    return files

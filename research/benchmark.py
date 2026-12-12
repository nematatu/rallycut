"""Run the unmodified CLI in a fresh process per recording, sequentially."""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import tempfile
import time
import urllib.request
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def probe(path):
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=width,height,codec_type,codec_name,duration,avg_frame_rate:format=duration",
            "-of",
            "json",
            str(path),
        ]
    )
    streams = json.loads(raw)
    video = next(x for x in streams["streams"] if x["codec_type"] == "video")
    return {
        "duration": float(video.get("duration", streams["format"]["duration"])),
        "size": [video["width"], video["height"]],
        "fps": video["avg_frame_rate"],
        "codec": video["codec_name"],
        "audio": any(x["codec_type"] == "audio" for x in streams["streams"]),
    }


def run(src, model):
    meta = probe(src)
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "test.mp4"
        cmd = [
            sys.executable,
            "-m",
            "rallycut",
            str(src),
            "-o",
            str(out),
            "--model",
            str(model),
        ]
        start = time.perf_counter()
        result = subprocess.run(cmd, cwd=ROOT, check=False)
        elapsed = time.perf_counter() - start
        if result.returncode not in (0, 2):
            result.check_returncode()
        spans = []
        length = 0
        if not result.returncode:
            spans = json.loads(out.with_suffix(".json").read_text())["intervals"]
            dest = probe(out)
            length = dest["duration"]
            if (
                dest["audio"] != meta["audio"]
                or abs(length - sum(b - a for a, b in spans)) > 0.1 + len(spans) * 0.04
            ):
                raise ValueError(f"Output mismatch: {src}")
        elif out.exists():
            raise ValueError("Unexpected output")
        return dict(
            file=src.name,
            **meta,
            elapsed=round(elapsed, 4),
            exit_code=result.returncode,
            output_seconds=length,
            intervals=spans,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("results", type=Path)
    p.add_argument(
        "--model", type=Path, default=Path.home() / ".cache/rallycut/pose.onnx"
    )
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--repeat", type=int, default=1)
    args = p.parse_args()
    if args.repeat < 1:
        p.error("--repeat must be positive")
    samples = json.loads(args.manifest.read_text())
    directory = args.directory.resolve()
    directory.mkdir(exist_ok=True, parents=True)
    for case in samples:
        src = directory / case["file"]
        if src.resolve().parent != directory:
            raise ValueError("Expected a filename in the data directory")
        if args.fetch and not src.exists():
            if not case["url"].startswith("https://raw.githubusercontent.com/"):
                raise ValueError("Expected a raw GitHub file URL")
            urllib.request.urlretrieve(case["url"], src)
        with src.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != case["sha256"]:
                raise ValueError(f"Source mismatch: {src}")
    model = args.model.resolve(strict=True)
    data = {
        "python": platform.python_version(),
        "onnxruntime": version("onnxruntime"),
        "numpy": version("numpy"),
        "ffmpeg": subprocess.check_output(
            ["ffmpeg", "-version"], text=True
        ).splitlines()[0],
        "runs": [],
    }
    with args.results.open("x") as f:
        for _ in range(args.repeat):
            for case in samples:
                data["runs"].append(run(directory / case["file"], model))
                f.seek(0)
                json.dump(data, f, indent=2)
                f.truncate()
                f.flush()


if __name__ == "__main__":
    main()

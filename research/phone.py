"""Recreate local controls using the original development singles recording."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from benchmark import run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("results", type=Path)
    p.add_argument(
        "--model", type=Path, default=Path.home() / ".cache/rallycut/pose.onnx"
    )
    args = p.parse_args()
    model = args.model.resolve(strict=True)
    data = {"runs": []}
    with tempfile.TemporaryDirectory() as td, args.results.open("x") as f:
        for start, length, repeats, name in [
            (175, 50, 3, "play.mov"),
            (530, 30, 1, "empty.mov"),
        ]:
            dest = Path(td) / name
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-ss",
                    str(start),
                    "-i",
                    str(args.input),
                    "-t",
                    str(length),
                    "-vf",
                    "scale=960:-2",
                    "-r",
                    "30",
                    "-preset",
                    "ultrafast",
                    "-c:a",
                    "aac",
                    str(dest),
                ],
                check=True,
            )
            for _ in range(repeats):
                data["runs"].append(run(dest, model))
                f.seek(0)
                json.dump(data, f, indent=2)
                f.truncate()
                f.flush()


if __name__ == "__main__":
    main()

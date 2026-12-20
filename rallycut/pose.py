"""Fixed-rate sampling and COCO keypoint inference."""

import hashlib
import os
import subprocess
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime as ort

FPS = 5
URL = "https://huggingface.co/Xenova/yolov8n-pose/resolve/main/onnx/model.onnx"
SHA = "04f6d2416266f2aba6c5ba8b26de33ed9eba3279f972ac02e33f9f1366547586"


def weights(path=None, progress=None):
    if path is None:
        path = Path.home() / ".cache/rallycut/pose.onnx"
        if not path.exists():
            path.parent.mkdir(exist_ok=True, parents=True)
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                file = Path(tmp) / "pose.onnx"
                hook = (
                    (lambda blocks, bsize, total: progress(blocks * bsize, total))
                    if progress is not None
                    else None
                )
                urllib.request.urlretrieve(URL, file, reporthook=hook)
                weights(file).replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError(f"Unexpected pose model SHA256: {path}")
    return path


def people(output):
    rows = output[0].T
    rows = rows[rows[:, 4] > 0.28]
    keep = []
    for row in rows[np.argsort(-rows[:, 4])]:
        x, y, w, h = row[:4]
        for other in keep:
            X, Y, W, H = other[:4]
            overlap = max(0, min(w, W, (w + W) / 2 - abs(x - X))) * max(
                0, min(h, H, (h + H) / 2 - abs(y - Y))
            )
            if overlap > 0.32 * (w * h + W * H):
                break
        else:
            keep.append(row)
    return np.array(keep, dtype=np.float32).reshape(-1, 56)


def _session_options(available):
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    # With CoreML doing the inference, extra ORT workers compete with FFmpeg
    # for CPU time while it decodes the frames between samples.
    if "CoreMLExecutionProvider" in available:
        opts.intra_op_num_threads = 1
    else:
        opts.intra_op_num_threads = min(4, max(2, (os.cpu_count() or 2) // 2))
    return opts


def _windows(indices):
    """Merge close ranges to avoid seeking again within a short gap."""
    start = last = None
    for index in sorted(indices):
        if last is None or index - last > FPS:
            if last is not None:
                yield start, last + 1
            start = index
        last = index
    if last is not None:
        yield start, last + 1


def _sparse_frames(cmd, indices):
    """Seek on the 5 Hz time grid. Stop on a short or failed seek."""
    pos = cmd.index("-i")
    for start, stop in _windows(indices):
        # Bound temporary RGB storage even when many windows overlap.
        for first in range(start, stop, 3 * FPS):
            count = min(stop - first, 3 * FPS)
            seek = cmd[:pos] + ["-ss", str(first / FPS)] + cmd[pos:-1]
            seek += ["-frames:v", str(count), "-"]
            result = subprocess.run(seek, stdout=subprocess.PIPE)
            if result.returncode or len(result.stdout) != count * 640 * 640 * 3:
                return
            batch = np.frombuffer(result.stdout, np.uint8).reshape(count, 640, 640, 3)
            for i, rgb in enumerate(batch, first):
                if i in indices:
                    yield i, rgb


def extract(
    video,
    model=None,
    progress=None,
    *,
    thumbnails=None,
    on_session=None,
    download_progress=None,
    decode_format=None,
    crop=None,
    inference_frames=None,
):
    available = ort.get_available_providers()
    opts = _session_options(available)
    providers = [
        p
        for p in ("CoreMLExecutionProvider", "CPUExecutionProvider")
        if p in available
    ] or ["CPUExecutionProvider"]
    session = ort.InferenceSession(
        str(weights(model, progress=download_progress)), opts, providers=providers
    )
    if on_session is not None:
        active = session.get_providers()
        on_session(active[0] if active else "CPUExecutionProvider")
    key = session.get_inputs()[0].name
    # Normalize NV12/P010 to the original planar layout before RGB scaling.
    # Doing this after fps avoids converting the frames discarded by sampling.
    restore = f"format={decode_format}," if decode_format else ""
    region = "crop=" + ":".join(map(str, crop)) + "," if crop else ""
    filt = (
        f"fps={FPS}:start_time=0,{restore}{region}scale=640:640:force_original_aspect_ratio=decrease:"
        "flags=fast_bilinear,pad=640:640:(ow-iw)/2:(oh-ih)/2:color=0x727272"
    )
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-threads:v",
        "0",
        *(["-hwaccel", "auto"] if decode_format else []),
        "-i",
        str(video),
        "-map",
        "0:V:0",
        "-vf",
        filt,
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "-",
    ]
    poses = []
    tensor = np.empty((1, 3, 640, 640), dtype=np.float32)

    def infer(rgb):
        tensor[0] = rgb.transpose(2, 0, 1)
        np.divide(tensor, 255, out=tensor)
        return people(session.run(None, {key: tensor})[0])

    if inference_frames and thumbnails is None:
        sparse = [()] * (max(inference_frames) + 1)
        seen = 0
        for index, rgb in _sparse_frames(cmd, inference_frames):
            sparse[index] = infer(rgb)
            seen += 1
            if progress and seen % FPS == 0:
                progress((index + 1) / FPS)
        if seen == len(inference_frames):
            if progress:
                progress(len(sparse) / FPS)
            return sparse
        # Some inputs cannot be sought accurately or end before the last
        # requested sample. Discard partial results and decode sequentially.

    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        try:
            while data := proc.stdout.read(640 * 640 * 3):
                rgb = np.frombuffer(data, np.uint8).reshape(640, 640, 3)
                if thumbnails is not None:
                    # Sample 1/16 of the pixels and pool to 20x20, including
                    # letterboxing. No second video decode is needed.
                    tiles = rgb[::4, ::4].reshape(20, 8, 20, 8, 3)
                    # Group each channel's 64 samples for contiguous reduction.
                    samples = tiles.transpose(0, 2, 4, 1, 3).reshape(20, 20, 3, 64)
                    thumbnails.append(
                        samples.mean(axis=-1, dtype=np.float32).astype(np.uint8)
                    )
                if inference_frames is None or len(poses) in inference_frames:
                    poses.append(infer(rgb))
                else:
                    # Keep the original frame indices for sparse serve analysis.
                    poses.append(())
                if progress and len(poses) % FPS == 0:
                    progress(len(poses) / FPS)
        finally:
            proc.stdout.close()
        if proc.wait() or not poses:
            raise ValueError("Video decode failed")
    if progress:
        progress(len(poses) / FPS)
    return poses

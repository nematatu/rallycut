"""Short broadband attacks, used only as support for pose evidence."""

import subprocess

import numpy as np

from .pose import FPS


def attacks(video, length, progress=None):
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(video),
        "-map",
        "0:a:0",
        "-af",
        "aresample=16000:async=1:first_pts=0",
        "-ac",
        "1",
        "-f",
        "s16le",
        "-",
    ]
    window = np.hanning(160)
    chunks = []
    frames_read = 0
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        while data := proc.stdout.read(320 * 2000):
            samples = np.frombuffer(data, dtype="<i2", count=len(data) // 320 * 160)
            n_frames = len(samples) // 160
            frames_read += n_frames
            spectrum = np.abs(np.fft.rfft(samples.reshape(-1, 160) * window)) ** 2
            chunks.append(
                np.mean(
                    [
                        10 * np.log10(1 + spectrum[:, a:b].mean(axis=1))
                        for a, b in [(2, 10), (10, 30), (30, 55), (55, 80)]
                    ],
                    axis=0,
                )
            )
            if progress is not None:
                progress(frames_read / 100.0)
        if proc.wait() or not chunks:
            return np.zeros(length)
    energy = np.concatenate(chunks)
    if len(energy) < 12:
        return np.zeros(length)
    background = np.convolve(
        np.pad(energy, (11, 0), mode="edge"), np.ones(10) / 10, mode="valid"
    )[:-2]
    delta = energy - 0.7 * background - 0.3 * np.median(energy)
    group = 100 // FPS
    out = np.zeros(length * group)
    out[: len(delta)] = delta[: len(out)]
    return np.clip((out.reshape(length, group).max(axis=1) - 8) / 7, 0, 1)

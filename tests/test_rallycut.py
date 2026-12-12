import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from rallycut.detect import detect
from rallycut.media import probe, render


class TestRallyCut(unittest.TestCase):
    def test_audio_alone(self):
        self.assertEqual(detect([[]] * 50, np.ones(50), 10), [])

    @staticmethod
    def player(width):
        row = np.zeros(56)
        row[:5] = [320, 320, 80, 100, 0.9]
        points = row[5:].reshape(17, 3)
        points[:, 2] = 1
        points[:, 0] = 320
        points[5:7, 1] = 290
        points[9:11, 1] = 320 if width < 30 else 280
        points[11:13, 1] = 320
        points[13:15, 1] = 340
        points[15:, 1] = 360
        points[15:, 0] = [320 - width / 2, 320 + width / 2]
        return [row]

    def test_frozen_pose(self):
        self.assertEqual(detect([self.player(80)] * 100, np.zeros(100), 20), [])

    def test_dropouts_and_break(self):
        play = [self.player(80)] * 15
        rest = [self.player(10)] * 40
        frames = rest + play + [[]] * 5 + play + rest + play + rest
        spans = detect(frames, np.zeros(len(frames)), len(frames) / 5)
        self.assertEqual(len(spans), 2)
        self.assertLessEqual(spans[0][0], 8)
        self.assertGreaterEqual(spans[0][1], 15)
        self.assertLess(spans[0][1], 19)
        self.assertGreater(spans[1][0], 19)

    def test_brief_return_after_setup(self):
        rest = [self.player(10)] * 30
        frames = rest + [self.player(80)] + rest
        spans = detect(frames, np.zeros(len(frames)), len(frames) / 5)
        self.assertEqual(len(spans), 1)
        self.assertLess(spans[0][0], 6)
        self.assertGreater(spans[0][1], 6)

    def test_join(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "試合 1.mp4"
            dest = src.with_name("joined.mp4")
            # Keep black and blue, drop the red interval. Check color and duration.
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    (
                        "color=black:s=160x90:r=30000/1001:d=1[b];"
                        "color=red:s=160x90:r=30000/1001:d=1[r];"
                        "color=blue:s=160x90:r=30000/1001:d=1[u];"
                        "[b][r][u]concat=n=3:v=1:a=0"
                    ),
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=duration=3",
                    "-c:v",
                    "libx264",
                    "-r",
                    "30000/1001",
                    str(src),
                ],
                check=True,
            )
            _, fps, audio = probe(src)
            render(src, dest, [(0, 0.9), (2.1, 3)], fps, audio)
            info = json.loads(
                subprocess.check_output(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-show_streams",
                        "-of",
                        "json",
                        str(dest),
                    ]
                )
            )
            for stream in info["streams"]:
                self.assertAlmostEqual(float(stream["duration"]), 1.8, delta=0.01)
            pixels = subprocess.check_output(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-i",
                    str(dest),
                    "-vf",
                    "scale=1:1",
                    "-pix_fmt",
                    "rgb24",
                    "-f",
                    "rawvideo",
                    "-",
                ]
            )
            a = np.frombuffer(pixels, np.uint8).reshape(-1, 3)
            self.assertEqual(len(a), 54)
            self.assertTrue(a[:27].max() < 20)
            self.assertTrue(a[27:, 2].min() > 230)
            self.assertTrue(a[:, 0].max() < 20)

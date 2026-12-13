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

    def test_bystander_walking_past_camera_ignored(self):
        # Court players at height=100; a foreground bystander at height=220 walks across during rest.
        play = [self.player(80)] * 25
        rest = [self.player(10)] * 40
        walk = []
        for k in range(15):
            row = self.player(80)[0].copy()
            x = 120 + k * 25
            row[:5] = [x, 320, 120, 220, 0.95]
            pts = row[5:].reshape(17, 3)
            pts[:, 0] = x
            pts[5:7, 1] = 240
            pts[9:11, 1] = 310  # arms down
            pts[11:13, 1] = 320
            pts[13:15, 1] = 370
            pts[15:, 1] = 420
            pts[15:, 0] = [x - 55, x + 55]
            walk.append([row])
        frames = rest + play + rest + walk + rest
        spans = detect(frames, np.zeros(len(frames)), len(frames) / 5)
        self.assertEqual(len(spans), 1)
        self.assertLess(spans[0][1], 20)

    def test_post_rally_walking_tail_trimmed(self):
        # Active oscillating rally followed by 4s of straight-line dropped-arm walking across court.
        rest = [self.player(10)] * 30
        rally = []
        for k in range(25):
            row = self.player(80)[0].copy()
            x = 320 + (35 if k % 2 == 0 else -35)
            row[0] = x
            pts = row[5:].reshape(17, 3)
            pts[:, 0] = x
            pts[9:11, 1] = 265 if k % 3 == 0 else 285
            pts[15:, 0] = [x - 40, x + 40]
            rally.append([row])
        walk_tail = []
        for k in range(20):
            row = self.player(50)[0].copy()
            x = 150 + k * 18
            row[0] = x
            pts = row[5:].reshape(17, 3)
            pts[:, 0] = x
            pts[9:11, 1] = 325  # wrists dropped
            pts[15:, 0] = [x - 25, x + 25]
            walk_tail.append([row])
        frames = rest + rally + walk_tail + rest
        spans = detect(frames, np.zeros(len(frames)), len(frames) / 5)
        self.assertEqual(len(spans), 1)
        # Rally ends at 11.0s; walking continues until 15.0s -> end should trim well before 14.5s
        self.assertGreaterEqual(spans[0][1], 10.8)
        self.assertLess(spans[0][1], 13.5)

    def test_empty_frames_not_marked_frozen(self):
        from rallycut.boundary import analyze_boundaries

        play = [self.player(80)] * 15
        empty = [[]] * 15
        frames = play + empty + play
        _, _, all_frozen, _, _, _ = analyze_boundaries(
            frames, np.zeros(len(frames)), is_fixed_cam=True
        )
        self.assertEqual(all_frozen[15:30].sum(), 0.0)

    def test_pre_serve_walk_gap_and_post_valley_pickup_bow(self):
        from rallycut.boundary import trim_spans

        # Mid-video span [10.0, 17.6]: 10.4..10.8s pre-serve blip, 10.8..12.2s walk with dropped rackets,
        # 12.2..15.2s rally, 15.2..16.4s low valley, 16.4..17.2s shuttle-pickup bow tail.
        n = 100
        off = 50  # 10.0s
        p_start = np.full(n, 0.20)
        p_end = np.full(n, 0.20)
        all_frozen = np.zeros(n)
        all_walk = np.zeros(n)
        max_arms = np.full(n, -0.25)
        pickup_bow = np.zeros(n)
        p_start[off + 2 : off + 4] = 0.74
        p_start[off + 4 : off + 11] = 0.62
        all_walk[off + 7 : off + 9] = 1.0
        p_start[off + 11 : off + 26] = 0.94
        p_end[off + 11 : off + 25] = 0.90
        p_end[off + 25 : off + 32] = 0.30
        p_end[off + 32 : off + 36] = 0.76
        pickup_bow[off + 34] = 1.0
        trimmed = trim_spans(
            [(10.0, 17.6)],
            [0.0],
            p_start,
            p_end,
            all_frozen,
            all_walk,
            20.0,
            max_arms=max_arms,
            pickup_bow=pickup_bow,
        )
        # Start should skip the 10.4s blip (near 10.95s instead of 10.0s), end should snip the pickup bow (<= 16.0s)
        self.assertGreaterEqual(trimmed[0][0], 10.8)
        self.assertLessEqual(trimmed[0][1], 16.0)

    def test_net_side_partial_court_audio_recovery(self):
        # Side-on net camera: players visible only briefly (< 55% of frames), while rhythmic
        # shuttle impacts reveal an off-screen back-court rally.
        n = 200  # 40s at 5fps
        frames = [[] for _ in range(n)]
        for k in range(20, 35):
            frames[k] = self.player(80)  # net lunge confirms real badminton players exist
        impacts = np.zeros(n)
        for k in (100, 105, 110, 115, 120, 125):  # 20.0..25.0s rhythmic rally
            impacts[k] = 0.9
        spans = detect(frames, impacts, n / 5)
        self.assertEqual(len(spans), 1)
        self.assertLessEqual(spans[0][0], 20.0)
        self.assertGreaterEqual(spans[0][1], 25.0)

    def test_leading_frozen_blip_snipped(self):
        from rallycut.boundary import trim_spans

        # 0..1.4s brief shuttle-pass blip, 1.4..3.4s court-wide stillness, 3.4..10.0s rally.
        n = 60
        p_start = np.full(n, 0.15)
        p_end = np.full(n, 0.15)
        all_frozen = np.zeros(n)
        all_walk = np.zeros(n)
        p_start[2:7] = 0.85
        p_end[2:7] = 0.80
        all_frozen[7:18] = 1.0
        p_start[18:50] = 0.92
        p_end[18:50] = 0.92
        trimmed = trim_spans(
            [(0.0, 11.0)], [0.0], p_start, p_end, all_frozen, all_walk, 12.0
        )
        self.assertGreaterEqual(trimmed[0][0], 2.5)
        self.assertLessEqual(trimmed[0][0], 3.6)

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

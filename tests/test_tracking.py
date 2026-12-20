import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from rallycut import __main__ as cli
from rallycut.tracking import player_tracks, zoom_crop


META = dict(width=1920, height=1080)


def person(x, h=100):
    row = np.zeros(56, dtype=np.float32)
    row[:5] = x, 320, h / 3, h, 0.95
    points = row[5:].reshape(17, 3)
    points[11:13] = x, 320 - h * 0.4, 1
    points[15:] = x, 320, 1
    return row


class TrackingTests(unittest.TestCase):
    def test_crossing_at_same_depth_keeps_motion_and_skips_missing_samples(self):
        frames = [[person(200 + 20*i), person(310 - 20*i)] for i in range(7)]
        frames[2].pop(0)
        tracks = player_tracks(frames, [(0, 1.4)], META)["rallies"][0]["tracks"]
        self.assertEqual(len(tracks), 2)
        self.assertIsNone(tracks[0]["side"])
        self.assertEqual([t for t, _, _ in tracks[0]["samples"]], [0, .2, .6, .8, 1, 1.2])
        self.assertEqual(tracks[0]["samples"][-1][1], 0.5)

    def test_side_and_time_bounds_ignore_detection_order(self):
        frames = [[person(220, 60), person(400, 140)][::(-1)**i] for i in range(10)]
        result = player_tracks(frames, [(0.19, 1.2), (1.2, 2)], META)
        for rally in result["rallies"]:
            self.assertEqual({t["side"] for t in rally["tracks"]}, {"near", "far"})
            self.assertEqual([t["id"] for t in rally["tracks"]], [1, 2])
            for track in rally["tracks"]:
                for t, x, y in track["samples"]:
                    self.assertTrue(rally["start"] <= t < rally["end"])
                    self.assertEqual(y, 0.5)
                    self.assertEqual(x > 0.5, track["side"] == "near")

    def test_long_gap_splits_tracks_and_short_blip_is_ignored(self):
        frames = [[person(200)]] * 3 + [[], [person(500)], []] + [[person(200)]] * 3
        result = player_tracks(frames, [(0, 2)], META)
        self.assertEqual([len(t["samples"]) for t in result["rallies"][0]["tracks"]], [3, 3])

    def test_zoom_coordinates_are_relative_to_displayed_image(self):
        meta = dict(META, rotation=-90)
        crop = zoom_crop(meta, (.625, .25))
        self.assertEqual(crop, (540, 960, 404, 0))
        result = player_tracks([[person(320)]] * 5, [(0, 1)], meta, crop)
        x, y = result["rallies"][0]["tracks"][0]["samples"][0][1:]
        self.assertAlmostEqual(x, .625, delta=.001)
        self.assertEqual(y, .25)
        with self.assertRaises(ValueError):
            zoom_crop(meta, (.1, .3))

    def test_cli_uses_cached_features_and_leaves_outputs_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "in.mov"
            video.touch()
            report = video.with_suffix(".rallies.json")
            report.write_text("existing")
            meta = dict(META, audio=False, duration=1, fps=60, codec="hevc",
                        pix_fmt="yuv420p", size_bytes=0)
            stdout = io.StringIO()
            with (
                patch.object(sys, "argv", ["rallycut", str(video), "--tracks", "-q",
                                           "--project", str(video.with_suffix(".rallycut"))]),
                patch.object(cli, "probe_meta", return_value=meta),
                patch.object(cli.Project, "load", return_value=([[person(200)]] * 5, [], [])),
                patch.object(cli, "detect", return_value=[(0, 1)]),
                patch.object(cli, "extract") as extract,
                patch.object(cli, "render") as render,
                contextlib.redirect_stdout(stdout),
            ):
                self.assertEqual(cli.main(), 0)
            extract.assert_not_called()
            render.assert_not_called()
            self.assertEqual(report.read_text(), "existing")
            self.assertEqual(len(json.loads(stdout.getvalue())["rallies"][0]["tracks"]), 1)

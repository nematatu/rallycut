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
from rallycut.project import Project


class ProjectTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.video = root / "試合 1.mov"
        self.video.write_bytes(b"source")
        self.folder = root / "match.rallycut"
        self.meta = dict(duration=3, audio=True, fps=60, width=1920, height=1080,
                         size_bytes=6, codec="hevc", pix_fmt="yuv420p")
        self.features = (
            [np.ones((n, 56), np.float32) for n in (0, 2, 1, 0)],
            list(np.arange(4800).reshape(4, 20, 20, 3).astype(np.uint8)),
            np.linspace(0, 1, 4),
        )

    def project(self, decode=None):
        return Project(self.folder, self.video, self.meta, decode)

    def test_roundtrip_and_invalid_cache(self):
        project = self.project()
        project.save(*self.features)
        poses, thumbs, hits = self.project().load()
        self.assertEqual(len(poses), 4)
        for a, b in zip(poses, self.features[0]):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(thumbs, self.features[1])
        np.testing.assert_array_equal(hits, self.features[2])
        self.assertIsNone(self.project("yuv420p").load())
        project.cache.write_bytes(b"truncated")
        self.assertIsNone(project.load())
        np.savez(project.cache, key=project.key, poses=np.array([{}], dtype=object))
        self.assertIsNone(project.load())

    def test_unrelated_files_and_modified_video_are_protected(self):
        self.folder.mkdir()
        unrelated = self.folder / "labels.json"
        unrelated.write_text("mine")
        with self.assertRaises(ValueError):
            self.project()
        self.assertEqual(unrelated.read_text(), "mine")
        self.folder = self.folder.parent / "another.rallycut"
        project = self.project()
        self.video.write_bytes(b"replacement")
        with self.assertRaises(ValueError):
            project.save(*self.features)
        with self.assertRaises(ValueError):
            self.project()

    def run_cli(self, *options):
        argv = ["rallycut", str(self.video), "--project", str(self.folder),
                "--analyze-only", "-q", *options]
        with (
            patch.object(sys, "argv", argv),
            patch.object(cli, "probe_meta", return_value=self.meta),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            return cli.main()

    def test_reuse_detects_again_and_refresh_preserves_labels(self):
        with (
            patch.object(cli, "_analyze", return_value=self.features) as analyze,
            patch.object(cli, "detect", return_value=[(0, 2)]) as detect,
        ):
            self.assertEqual(self.run_cli(), 0)
            labels = self.folder / "labels.json"
            data = json.loads(labels.read_text())
            self.assertFalse(data["rallies"][0]["reviewed"])
            data["rallies"][0].update(winner="near", reviewed=True)
            labels.write_text(json.dumps(data))
            detect.return_value = [(0.5, 2)]
            self.assertEqual(self.run_cli("--before", "0.5"), 0)
            self.assertEqual(detect.call_args.args[3], 0.5)
            self.assertEqual(analyze.call_count, 1)
            self.assertEqual(self.run_cli("--refresh"), 0)
            self.assertEqual(analyze.call_count, 2)
            self.assertEqual(detect.call_count, 3)
            with self.assertRaises(SystemExit):
                self.run_cli("-o", str(self.folder / "labels.mp4"))
            self.assertEqual(json.loads(labels.read_text()), data)

    def test_no_rallies_keeps_features_for_another_attempt(self):
        with (
            patch.object(cli, "_analyze", return_value=self.features) as analyze,
            patch.object(cli, "detect", return_value=[]),
        ):
            self.assertEqual(self.run_cli(), 2)
            self.assertEqual(self.run_cli(), 2)
            analyze.assert_called_once()
            self.assertEqual(json.loads(self.project().labels.read_text())["rallies"], [])

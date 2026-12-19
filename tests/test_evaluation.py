import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rallycut import __main__ as cli
from rallycut.evaluation import evaluate, reviewed_spans


class EvaluationTests(unittest.TestCase):
    def test_split_and_join_at_threshold_count_once(self):
        result = evaluate([(0, 4), (5, 7), (7, 9)], [(0, 2), (2, 4), (5, 9)])
        self.assertEqual(result["matched"], 2)
        self.assertEqual(result["false_positives"], [(2, 4)])
        self.assertEqual(result["missed"], [(7, 9)])
        self.assertEqual(result["f1"], 2 / 3)

    def test_missing_extra_and_boundary_errors(self):
        result = evaluate([(1, 4), (7, 12)], [(0, 0.5), (1.2, 4.1), (11, 12)])
        self.assertEqual(result["precision"], 1 / 3)
        self.assertEqual(result["recall"], 0.5)
        self.assertEqual(result["median_start_error_sec"], 0.2)
        self.assertEqual(result["median_end_error_sec"], 0.1)
        self.assertEqual(result["missed"], [(7, 12)])
        self.assertEqual(result["false_positives"], [(0, 0.5), (11, 12)])

    def test_empty_inputs(self):
        self.assertIsNone(evaluate([], [])["f1"])
        self.assertEqual(evaluate([], [(0, 1)])["precision"], 0)
        self.assertEqual(evaluate([(0, 1)], [])["recall"], 0)

    def test_incomplete_or_invalid_labels(self):
        item = dict(start=0, end=2, reviewed=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.json"
            for rallies in ([], [dict(item, reviewed=False)], [item, item],
                            [dict(item, start=True)], [dict(item, end=4)]):
                path.write_text(json.dumps(dict(version=1, rallies=rallies)))
                with self.assertRaises(ValueError):
                    reviewed_spans(path, 3)
            path.write_text('{"version":1,"reviewed_empty":true,"rallies":[]}')
            self.assertEqual(reviewed_spans(path, 3), [])

    def test_cli_evaluates_zero_detections_without_replacing_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "test.mov"
            video.touch()
            folder = video.with_suffix(".rallycut")
            report = video.with_suffix(".rallies.json")
            report.write_text("existing")
            meta = dict(duration=3, fps=30, audio=False, width=1920, height=1080,
                        size_bytes=0, pix_fmt="yuv420p", codec="hevc")
            project = cli.Project(folder, video, meta, None)
            project.labels.write_text(json.dumps(dict(
                version=1, rallies=[dict(start=1, end=2, reviewed=True)]
            )))
            stdout = io.StringIO()
            with (
                patch.object(sys, "argv", ["rallycut", str(video), "--project", str(folder), "--evaluate", "-q"]),
                patch.object(cli, "probe_meta", return_value=meta),
                patch.object(cli.Project, "load", return_value=([[]], [], [0])),
                patch.object(cli, "detect", return_value=[]),
                patch.object(cli, "render") as render,
                contextlib.redirect_stdout(stdout),
            ):
                self.assertEqual(cli.main(), 0)
            render.assert_not_called()
            self.assertEqual(json.loads(stdout.getvalue())["missed"], [[1, 2]])
            self.assertEqual(report.read_text(), "existing")

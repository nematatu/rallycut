import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rallycut import __main__ as cli
from rallycut.score import score_report


def report(*servers):
    return dict(version=1, court=None, rallies=[
        dict(start=i * 10, end=i * 10 + 5, server=side)
        for i, side in enumerate(servers)
    ])


class ScoreTests(unittest.TestCase):
    def test_retained_and_transferred_serve(self):
        original = report("near", "near", "far", "far")
        result = score_report(original)
        self.assertEqual([r["winner"] for r in result["rallies"]], ["near", "far", "far", None])
        self.assertEqual([r["score_after"] for r in result["rallies"]], [[1, 0], [1, 1], [1, 2], None])
        self.assertEqual(result["known_score"], [1, 2])
        self.assertEqual(result["unresolved"], 1)
        self.assertIsNone(result["score"])
        self.assertNotIn("winner", original["rallies"][0])

    def test_missing_serve_does_not_shift_points(self):
        result = score_report(report(None, "near", None, "far"), (4, 3), "near")
        first, gap, third, last = result["rallies"]
        self.assertEqual(first["score_after"], [5, 3])
        self.assertEqual(gap["winner_reason"], "unknown_server")
        self.assertIsNone(gap["winner"])
        self.assertIsNone(third["score_before"])
        self.assertEqual(third["winner"], "far")
        self.assertEqual(last["winner_reason"], "manual")
        self.assertEqual(result["known_score"], [6, 4])
        self.assertEqual(result["unresolved"], 1)
        self.assertIsNone(result["score"])

    def test_change_ends_maps_next_server_back_before_swapping(self):
        result = score_report(report("near", "far", "near"), (10, 7), "far", 1)
        first, second, last = result["rallies"]
        self.assertTrue(first["change_ends"])
        self.assertEqual(first["score_after"], [11, 7])
        self.assertEqual(second["score_before"], [7, 11])
        self.assertEqual(last["score_after"], [8, 12])
        self.assertEqual(result["score"], [8, 12])

    def test_empty_and_single_rally(self):
        self.assertIsNone(score_report(report())["score"])
        self.assertEqual(score_report(report("near"))["unresolved"], 1)
        self.assertEqual(score_report(report(None), last_winner="far")["score"], [0, 1])
        with self.assertRaises(ValueError):
            score_report(report(), last_winner="near")
        with self.assertRaises(ValueError):
            score_report(report("far"), change_after=1)

    def test_bad_report_fails_before_counting(self):
        for invalid in ({}, report("left"), report(1), [], {"version": 1, "rallies": []}):
            with self.assertRaises(ValueError):
                score_report(invalid)
        for start in [2, True, float("nan"), "10"]:
            invalid = report("near", "far")
            invalid["rallies"][1]["start"] = start
            with self.assertRaises(ValueError):
                score_report(invalid)

    def test_saved_serves_skip_video_and_preserve_input(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "serves.json"
            original = json.dumps(report("near", "near", "far"))
            path.write_text(original)
            stdout = io.StringIO()
            with (
                patch.object(sys, "argv", ["rallycut", str(path), "--score",
                                          "--initial-score", "2", "1", "--last-winner", "near"]),
                patch.object(cli, "probe_meta") as probe,
                patch.object(cli, "extract") as extract,
                contextlib.redirect_stdout(stdout),
            ):
                self.assertEqual(cli.main(), 0)
            probe.assert_not_called()
            extract.assert_not_called()
            self.assertEqual(json.loads(stdout.getvalue())["score"], [4, 2])
            self.assertEqual(path.read_text(), original)

    def test_cli_rejects_conflicting_options(self):
        for flags in (["--last-winner", "near"], ["--score", "--initial-score", "-1", "0"],
                      ["--score", "--serves"], ["--score", "--in-place"],
                      ["--score", "--track-zoom", "0.5", "0.5"]):
            with (
                patch.object(sys, "argv", ["rallycut", "test.json", *flags]),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as error,
            ):
                cli.main()
            self.assertEqual(error.exception.code, 2)

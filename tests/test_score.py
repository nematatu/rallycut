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
    def test_alternating_diagonal_with_walk_and_weak_motion(self):
        original = report("near", None, None, "near")
        left, walk, mid, right = original["rallies"]
        walk.update(reason="court_entry")
        left.update(spacing=.36)
        mid.update(reason="unclear_motion", spacing=.64, motion_hint="near")
        right.update(spacing=.38)
        result = score_report(original, initial=(5, 3))
        self.assertEqual(result["auto_skipped_rallies"], [2])
        self.assertEqual(result["skipped_rallies"], [2])
        self.assertEqual(result["rallies"][1]["detection_index"], 3)
        self.assertEqual(result["rallies"][1]["reason"], "service_parity")
        self.assertEqual(result["known_score"], [7, 3])
        self.assertIsNone(mid["server"])
        for kwargs in (dict(checkpoints=[(2, 1, 0)]), dict(change_after=2)):
            self.assertEqual(len(score_report(original, **kwargs)["rallies"]), 4)
        walk["server"] = "far"
        self.assertEqual(score_report(original)["rallies"][0]["winner"], "far")

    def test_model_guess_cannot_propagate_to_neighbor(self):
        original = report("near", None, "near")
        left, mid, right = original["rallies"]
        left.update(spacing=.36, reason="pose_model")
        mid.update(reason="unclear_motion", spacing=.64, motion_hint="near")
        right.update(spacing=.38)
        self.assertIsNone(score_report(original)["rallies"][1]["server"])

    def test_transfer_in_same_diagonal_requires_agreement(self):
        original = report("far", None, "near")
        left, mid, right = original["rallies"]
        left.update(spacing=.70)
        mid.update(reason="unclear_motion", spacing=.66, motion_hint="near")
        right.update(spacing=.35)
        self.assertEqual(score_report(original)["rallies"][0]["winner"], "near")
        for kwargs in (dict(change_after=1), dict(checkpoints=[(2, 1, 1)])):
            self.assertIsNone(score_report(original, **kwargs)["rallies"][1]["server"])
        for changes in (dict(spacing=None), dict(spacing=.5), dict(spacing="x"),
                        dict(motion_hint="far"), dict(reason="player_count")):
            with self.subTest(changes=changes):
                original["rallies"][1] = dict(mid, **changes)
                self.assertIsNone(score_report(original)["rallies"][0]["winner"])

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

    def test_checkpoint_preserves_history_and_resumes_after_unknown(self):
        data = report("far", "near", None, "far", "near")
        result = score_report(data, checkpoints=[(2, 1, 1), (4, 2, 2)])
        first, gap, third, fourth, last = result["rallies"]
        self.assertEqual(first["score_after"], [1, 0])
        self.assertEqual(gap["checkpoint"], dict(estimated=[1, 0], unresolved=1, delta=[0, 1]))
        self.assertEqual(third["score_before"], [1, 1])
        self.assertEqual(third["score_after"], [1, 2])
        self.assertEqual(fourth["checkpoint"]["delta"], [0, 0])
        self.assertEqual(last["score_before"], [2, 2])
        self.assertEqual(result["unresolved"], 1)
        self.assertNotIn("checkpoint", data["rallies"][1])

    def test_correction_before_change_of_ends(self):
        result = score_report(report("near", "near", "near"), (5, 3), "far", 1,
                              checkpoints=[(1, 6, 3)])
        first, second, _ = result["rallies"]
        self.assertEqual(first["checkpoint"]["delta"], [1, -1])
        self.assertIsNone(first["winner"])
        self.assertEqual(second["score_before"], [3, 6])
        self.assertEqual(result["score"], [4, 7])

    def test_skip_false_detections_then_apply_original_indices(self):
        result = score_report(report("near", "far", "far", "near", "far"),
                              skip=[2, 3], checkpoints=[(4, 1, 1)])
        first, fourth, last = result["rallies"]
        self.assertEqual([x["detection_index"] for x in result["rallies"]], [1, 4, 5])
        self.assertEqual(first["winner"], "near")
        self.assertEqual(fourth["score_after"], [1, 1])
        self.assertEqual(last["winner_reason"], "no_next_rally")
        self.assertEqual(result["skipped_rallies"], [2, 3])

    def test_apply_edits_to_original_report_only(self):
        source = report("near", "far", "far")
        for data in [score_report(source, skip=[1]), score_report(source, checkpoints=[(1, 0, 1)])]:
            with self.assertRaises(ValueError):
                score_report(data, skip=[2])
        self.assertNotIn("detection_index", source["rallies"][1])

    def test_reject_conflicting_corrections(self):
        for options in [
            dict(skip=[0]), dict(skip=[4]), dict(skip=[2], change_after=2),
            dict(skip=[2], checkpoints=[(2, 1, 1)]),
            dict(checkpoints=[(1, 0, -1)]), dict(checkpoints=[(0, 0, 1)]),
            dict(checkpoints=[(2, 1, 1), (2, 2, 0)]),
            dict(checkpoints=[(1, 1, 0), (2, 0, 2)]),
            dict(checkpoints=[(3, 2, 1)], last_winner="near"),
        ]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                score_report(report("near", "near", "far"), **options)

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

    def test_cli_correct_after_false_detection(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "serves.json"
            path.write_text(json.dumps(report("near", "far", None, "near")))
            stdout = io.StringIO()
            with (
                patch.object(sys, "argv", ["rallycut", str(path), "--score",
                                          "--skip-rally", "2", "--score-at", "1", "1", "0"]),
                contextlib.redirect_stdout(stdout),
            ):
                self.assertEqual(cli.main(), 0)
            result = json.loads(stdout.getvalue())
            self.assertEqual(result["skipped_rallies"], [2])
            self.assertEqual(result["rallies"][1]["score_after"], [2, 0])

    def test_cli_rejects_conflicting_options(self):
        for flags in (["--serve-ml"], ["--score", "--serve-ml"],
                      ["--last-winner", "near"], ["--score", "--initial-score", "-1", "0"],
                      ["--score", "--serves"], ["--score", "--in-place"],
                      ["--score", "--track-zoom", "0.5", "0.5"]):
            with (
                patch.object(sys, "argv", ["rallycut", "test.json", *flags]),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as error,
            ):
                cli.main()
            self.assertEqual(error.exception.code, 2)

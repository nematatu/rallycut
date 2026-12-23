import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from rallycut import __main__ as cli
from rallycut.court import _oblique_outline, detect_court, locate
from rallycut.serve import analyze_serves, auto_crop, serve_frames, serve_report

META = dict(width=1920, height=1080)
COURT = {"net_base": [[0.25, 0.62], [0.75, 0.62]]}


def player(x, height, high=False):
    row = np.zeros(56, dtype=np.float32)
    row[:5] = x, 320, height / 3, height, 0.95
    points = row[5:].reshape(17, 3)
    points[11:13] = x, 320, 1
    points[15:] = x, 320 + height * 0.4, 1
    points[9] = x, 320 - height * (0.6 if high else 0.1), 1
    return row


def predict(move, *, flip=False, extra=False, high=False, court=COURT):
    frames = []
    for i in range(20):
        step = move if i >= 12 else 0
        x = 210 + step
        y = 430 + step * 0.5
        frame = [player(640 - x if flip else x, 160, high and i >= 12),
                 player(640 - y if flip else y, 90)]
        if extra:
            frame.append(player(300, 100))
        frames.append(frame)
    return serve_report(frames, [(1, 4)], META, court, 1)["rallies"][0]


class CourtTests(unittest.TestCase):
    def test_posts_require_tape_and_no_floor_lines_means_unknown_outline(self):
        image = np.full((540, 960), 150, dtype=np.uint8)
        image[200:330, 215:219] = 30
        image[200:330, 741:745] = 30
        self.assertIsNone(locate(image))
        image[201:204, 217:744] = 245
        result = locate(image)
        self.assertIsNone(result["estimated_corners"])
        np.testing.assert_allclose(result["net_top"], [[217/960, 202/540], [743/960, 202/540]], atol=.01)
        np.testing.assert_allclose(result["net_base"], [[217/960, 330/540], [743/960, 330/540]], atol=.01)

    def test_white_posts_need_tape_and_floor_stands(self):
        image = np.full((540, 960), 150, dtype=np.uint8)
        for x in (200, 760):
            image[158:312, x-2:x+3] = 220
            image[155:164, x-2:x+3] = 30
        image[310:314, 185:216] = 40
        image[310:314, 745:776] = 240
        self.assertIsNone(locate(image))
        image[162:240, 205:756] = 80
        image[160:165, 205:756] = 220
        result = locate(image)
        self.assertIsNone(result["estimated_corners"])
        np.testing.assert_allclose(np.array(result["net_base"]) * [960, 540],
                                   [[200, 312], [760, 312]], atol=4)
        image[310:314, 745:776] = 150
        self.assertIsNone(locate(image))

    def test_long_recording_with_camera_setup(self):
        with patch("rallycut.court._sample", side_effect=[None, None, COURT]) as sample:
            self.assertEqual(detect_court("video", dict(META, duration=600)), COURT)
            self.assertEqual([call.args[1] for call in sample.call_args_list], [0, 10, 150])

    def test_wall_line_does_not_extend_net(self):
        image = np.full((540, 960), 150, dtype=np.uint8)
        for x in (80, 300, 740):
            image[200:330, x:x+4] = 30
        image[201:204, 302:744] = 245
        image[201:204, 100:125] = 245
        self.assertAlmostEqual(locate(image)["net_top"][0][0], 302/960, delta=.01)

    def test_oblique_floor_fit_requires_both_interior_lines(self):
        # Known projective grid, including a near corner outside the frame.
        def project(width, length):
            point = (np.array([800, 355, 1.0])
                     - width / 6.1 * np.array([410, -74, -.30])
                     + length / 6.7 * np.array([-640, -199, -.68]))
            return point[:2] / point[2]

        image = np.full((540, 960), 160, dtype=np.float32)

        def stripe(a, b):
            for x, y in np.rint(np.linspace(a, b, 1600)).astype(int):
                if 2 <= x < 958 and 2 <= y < 538:
                    image[y-2:y+3, x-2:x+3] = 35

        base = np.array([project(6.1, 0), project(0, 0)])
        top = base - [[0, 120], [0, 156]]
        corner = project(0, 6.7)
        stripe(base[1], corner)
        stripe(project(6.1, 6.7), corner)
        self.assertIsNone(_oblique_outline(image, top, base))
        stripe(project(6.1, 5.94), project(0, 5.94))
        self.assertIsNone(_oblique_outline(image, top, base))
        stripe(project(.46, 0), project(.46, 6.7))
        expected = np.array([project(w, l) for w, l in
                             ((6.1, 6.7), (0, 6.7), (0, -6.7), (6.1, -6.7))])
        for mirrored in (False, True):
            if mirrored:
                image = image[:, ::-1]
                top, base = top[::-1].copy(), base[::-1].copy()
                expected = expected[[1, 0, 3, 2]]
                for points in (top, base, expected):
                    points[:, 0] = 959 - points[:, 0]
            outline = _oblique_outline(image, top, base)
            self.assertIsNotNone(outline)
            actual = np.array(outline) * [960, 540]
            visible = (expected[:, 0] >= 0) & (expected[:, 0] < 960)
            np.testing.assert_allclose(actual[visible], expected[visible], atol=9)

    def test_projected_court_with_visible_markings(self):
        image = np.full((540, 960), 145, dtype=np.uint8)
        image[210:330, 242:246] = 30
        image[210:330, 714:718] = 30
        image[210:213, 244:716] = 255
        # Front-on pinhole projection, 1080 px focal length, net at 13.95 m.
        corners = np.array([[26, 385], [934, 385], [639, 311], [321, 311]])
        for a, b in zip(corners, np.roll(corners, -1, axis=0)):
            for x, y in np.linspace(a, b, 1000).astype(int):
                image[y-2:y+3, x-2:x+3] = 235
        estimate = locate(image)["estimated_corners"]
        np.testing.assert_allclose(estimate, corners / [960, 540], atol=0.035)

    def test_one_post_against_dark_wall_requires_strong_tape(self):
        image = np.full((540, 960), 150, dtype=np.uint8)
        image[200:330, 215:219] = 30
        image[200:330, 741:] = 30
        self.assertIsNone(locate(image))
        image[201:204, 217:744] = 245
        result = locate(image)
        self.assertIsNone(result["estimated_corners"])
        np.testing.assert_allclose(result["net_top"], [[217/960, 202/540], [743/960, 202/540]], atol=.015)

    def test_retry_when_opening_posts_are_obscured(self):
        with patch("rallycut.court._sample", side_effect=[None, COURT]) as sample:
            self.assertEqual(detect_court("video", dict(META, duration=60)), COURT)
            self.assertEqual([call.args[1] for call in sample.call_args_list], [0, 10])
        with patch("rallycut.court._sample", return_value=None) as sample:
            self.assertIsNone(detect_court("video", dict(META, duration=5)))
            sample.assert_called_once()

    def test_court_cli_skips_inference_and_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "test.mov"
            source.touch()
            stdout = io.StringIO()
            with (
                patch.object(sys, "argv", ["rallycut", str(source), "--court"]),
                patch.object(cli, "probe_meta", return_value=META),
                patch("rallycut.court.detect_court", return_value=COURT),
                patch.object(cli, "_analyze") as analyze,
                contextlib.redirect_stdout(stdout),
            ):
                self.assertEqual(cli.main(), 0)
            self.assertEqual(json.loads(stdout.getvalue())["court"], COURT)
            self.assertEqual(list(Path(tmp).iterdir()), [source])
            analyze.assert_not_called()


class ServeTests(unittest.TestCase):
    def test_background_player_must_be_smaller_and_outside_the_pair(self):
        spans = [(1, 4), (5, 8), (9, 12)]
        for x, height, expected in ((50, 50, "far"), (300, 50, None), (50, 85, None)):
            poses = []
            for i in range(60):
                step = 40 if i % 20 >= 12 else 0
                frame = [player(210 + step, 160), player(430 + step / 2, 90)]
                if i >= 40:
                    frame.append(player(x, height))
                poses.append(frame)
            rows = serve_report(poses, spans, META, COURT, 1)["rallies"]
            self.assertEqual(rows[-1]["server"], expected)
            self.assertEqual(bool(rows[-1].get("background_filtered")), bool(expected))
            short = serve_report(poses, spans[1:], META, COURT, 1)
            self.assertIsNone(short["rallies"][-1]["server"])

    def test_clean_zoom_takes_priority_over_inferred_pair(self):
        spans = [(1, 4), (5, 8), (9, 12)]
        court = dict(COURT, net_top=[[0.25, 0.4], [0.75, 0.4]])
        poses, zoomed = [], []
        for i in range(60):
            step = 40 if i % 20 >= 12 else 0
            poses.append([player(210 + step, 160), player(430 + step / 2, 90)])
            if i >= 40:
                poses[-1].append(player(50, 50))
            zoomed.append([player(190 - step, 160), player(450 - step / 2, 90)])
        for retry, expected in ((zoomed, "near"), ([], "far")):
            extract = Mock(return_value=retry)
            report = analyze_serves(poses, spans, META, court, 1, None, False, extract)
            self.assertEqual(report["rallies"][-1]["server"], expected)
            extract.assert_called_once_with(report["auto_crop"], set(range(45, 55)))

    def test_model_is_opt_in_and_reuses_the_correct_setup(self):
        for side in ("near", "far"):
            poses = []
            for i in range(25):
                frame = [player(210, 160), player(430, 90)]
                # Vary wrist height only during setup. Hips remain stationary.
                if i < 9:
                    row = frame[int(side == "near")]
                    row[5:].reshape(17, 3)[9, 1] -= .4 * row[3]
                poses.append(frame)
            args = poses, [(1, 4)], META, COURT, 1
            self.assertIsNone(serve_report(*args)["rallies"][0]["server"])
            for a, before in [(1, 1), (.5, 1.5)]:
                result = serve_report(poses, [(a, 4)], META, COURT, before, serve_ml=True)
                row = result["rallies"][0]
                self.assertEqual((row["server"], row["reason"]), (side, "pose_model"))
            from rallycut.serve_model import supplement
            opposite = "near" if side == "far" else "far"
            self.assertIsNone(supplement(poses, 1, 4, 1, opposite))
            for frame in poses:
                frame[0][5:].reshape(17, 3)[9, 2] = 0
            self.assertIsNone(supplement(poses, 1, 4, 1, None))

    def test_model_does_not_replace_clear_decisions_or_missing_court(self):
        poses = [[player(210 + 40 * (i >= 12), 160), player(430 + 20 * (i >= 12), 90)]
                 for i in range(20)]
        with patch("rallycut.serve_model.supplement") as model:
            for court in (COURT, None):
                args = poses, [(1, 4)], META, court, 1
                self.assertEqual(serve_report(*args), serve_report(*args, serve_ml=True))
            model.assert_not_called()

    def test_return_direction_is_relative_to_players(self):
        for flip in (False, True):
            self.assertEqual(predict(40, flip=flip)["server"], "far")
            self.assertEqual(predict(-40, flip=flip)["server"], "near")

    def test_entry_only_on_original_edges_during_short_detection(self):
        poses = [[player(8 + (i - 5) * 14, 160), player(430, 90)] for i in range(20)]
        for end, crop, expected in ((3.5, None, True), (5, None, False),
                                    (3.5, (960, 540, 240, 100), False)):
            row = serve_report(poses, [(1, end)], META, COURT, 1, crop)["rallies"][0]
            self.assertEqual(row["reason"] == "court_entry", expected)

    def test_overhead_after_retreat(self):
        self.assertEqual(predict(-40, high=True)["server"], "far")

    def test_sparse_windows_skip_truncated_and_idle_frames(self):
        frames = serve_frames([(0, 4), (5, 9), (10, 11), (12, 17)], 1)
        self.assertEqual(frames, set(range(25, 35)) | set(range(60, 70)))

    def test_auto_zoom_preserves_decisions_and_only_retries_missing_players(self):
        court = dict(COURT, net_top=[[0.25, 0.4], [0.75, 0.4]])
        poses = [[player(210 + 40 * (i >= 12), 160), player(430 + 20 * (i >= 12), 90)]
                 for i in range(20)] + [[] for _ in range(30)]
        spans = [(1, 4), (6, 9)]
        extract = Mock(return_value=[])
        result = analyze_serves(poses, spans, META, court, 1, None, False, extract)
        extract.assert_called_once_with(result["auto_crop"], set(range(30, 40)))
        self.assertEqual([r["server"] for r in result["rallies"]], ["far", None])
        extract.reset_mock()
        for net, disabled in ((None, False), (court, True)):
            analyze_serves(poses, spans, META, net, 1, None, disabled, extract)
        analyze_serves(poses, spans[:1], META, court, 1, None, False, extract)
        extract.assert_not_called()

    def test_crop_follows_near_player_and_clamps_to_rotated_frame(self):
        court = dict(net_top=[[0.6, 0.4], [1, 0.4]], net_base=[[0.6, 0.6], [1, 0.6]])
        meta = dict(width=1080, height=1920, rotation=90)
        self.assertEqual(auto_crop([], [], meta, court, 1), (960, 540, 960, 270))
        frames = [[player(320, 150), player(480, 90)]] * 20
        self.assertEqual(auto_crop(frames, [(1, 4)], meta, court, 1), (960, 540, 768, 270))

    def test_first_step_precedes_a_later_overhead(self):
        frames = []
        for i in range(20):
            dx = 0 if i < 9 else 20 if i < 12 else -24
            frames.append([player(210 + dx, 160), player(430 + 20 * (i >= 9), 90, i >= 12)])
        row = serve_report(frames, [(1, 4)], META, COURT, 1)["rallies"][0]
        self.assertEqual((row["server"], row["reason"]), ("far", "first_step"))

    def test_short_step_followed_by_both_players_reversing_direction(self):
        for sign, expected in [(1, "far"), (-1, "near")]:
            frames = []
            for i in range(20):
                dx = 0 if i < 9 else 11 if i < 12 else -32
                frames.append([player(210 + sign * dx, 160), player(430 + sign * dx * 0.5, 90)])
            row = serve_report(frames, [(1, 4)], META, COURT, 1)["rallies"][0]
            self.assertEqual(row["server"], expected)

    def test_unknown_cases(self):
        for result in (predict(0), predict(40, extra=True), predict(40, court=None)):
            self.assertIsNone(result["server"])
        rows = serve_report([], [(0, 2), (5, 5.4)], META, COURT, 1)["rallies"]
        self.assertEqual([r["reason"] for r in rows], ["truncated", "truncated"])

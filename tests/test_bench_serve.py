import unittest

import numpy as np

from rallycut.score import score_report
from tools.bench_serve import benchmark, features, fit, metrics


def scored(servers):
    rows = [dict(start=i*3, end=i*3+2, server=s) for i, s in enumerate(servers)]
    return score_report(dict(version=1, court=None, rallies=rows))


class ServeBenchmarkTests(unittest.TestCase):
    def test_disjoint_recordings_and_groups(self):
        with self.assertRaisesRegex(ValueError, "overlap"):
            benchmark([dict(id="a", group="same")], [dict(id="b", group="same")])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            benchmark([dict(id="a", group="one")], [dict(id="a", group="two")])

    def test_missing_detections_are_not_correct(self):
        result = metrics(scored(["near", None, "far"]), "NNF")
        self.assertEqual((result["total"], result["decided"], result["correct"]), (3, 2, 2))
        self.assertEqual(result["cumulative"], 0)
        self.assertFalse(result["final"])
        self.assertIsNone(features([], 3, 6, True))

    def test_unknown_label_truncates_only_score_evaluation(self):
        result = metrics(scored(["near", "far", "near", "near"]), "NF?N")
        self.assertEqual(result["correct"], 3)
        self.assertEqual(result["checkpoints"], 1)
        self.assertIsNone(result["final"])

    def test_false_rally_can_corrupt_total(self):
        result = metrics(scored(["near", "far", "near"]), "N-N")
        self.assertEqual(result["correct"], 2)
        self.assertFalse(result["final"])

    def test_exclude_unlabeled_training_samples(self):
        x = np.array([2., 1.])
        w, n = fit([(x, "N"), (-x, "F"), (x, "?"), (x, "-"), (None, "F")])
        self.assertEqual(n, 2)
        self.assertGreater(x @ w, 0)
        with self.assertRaises(ValueError):
            fit([(x, "F")])


class PairRecoveryTests(unittest.TestCase):
    def test_unique_pair_requires_two_reference_windows(self):
        from rallycut.tracking import Observation
        from rallycut.serve import reference_sizes, select_pair

        def track(h):
            return [Observation(i, 0, 0, h, (0, 0), False) for i in range(5)]

        near, far, other = track(200), track(110), track(60)
        clean = [near, far]
        crowded = [other, near, far]
        self.assertIsNone(reference_sizes([clean, crowded]))
        sizes = reference_sizes([clean, crowded, [track(120), track(210)]])
        self.assertEqual(sizes, (115, 205))
        self.assertEqual(select_pair(crowded, sizes), (far, near))
        for extra in (track(115), track(205), track(300), track(150)):
            self.assertIsNone(select_pair([near, far, extra], sizes))
        self.assertIsNone(select_pair([near, other, track(50)], sizes))

    def test_recovery_is_optional_and_requires_strong_evidence(self):
        from tools.bench_serve import predict

        poses = [[] for _ in range(60)]
        spans = [(1, 4), (5, 8), (9, 12)]
        for a, _ in spans:
            for i in range(a*5, a*5+10):
                for x, h in [(100, 200), (400, 110), (500, 60)]:
                    if h == 60 and a != 9:
                        continue
                    row = np.zeros(56)
                    row[3:5] = h, 1
                    joints = row[5:].reshape(17, 3)
                    dx = 50 if h == 200 and i >= a*5+6 else 0
                    joints[11:13] = x+dx, 300, 1
                    joints[15:] = x+dx, 300+h/2, 1
                    poses[i].append(row)
        data = dict(poses=poses, spans=spans)
        def servers(strength, retry):
            weights = np.array([strength, 0, 0, 0, 0, 0])
            result = predict(data, weights, "ml", False, False, retry)
            return [r["server"] for r in result["rallies"]]

        self.assertEqual(servers(10, False), ["near", "near", None])
        self.assertEqual(servers(1, True), ["near", "near", None])
        self.assertEqual(servers(10, True), ["near"] * 3)


class SetupSearchTests(unittest.TestCase):
    def test_early_setup_does_not_cross_previous_rally_or_change_cut(self):
        from tools.bench_serve import predict, search_setup

        poses = [[] for _ in range(45)]
        for i in range(10, 20):
            for x, height in [(100, 160), (400, 90)]:
                row = np.zeros(56)
                row[3:5] = height, 1
                joints = row[5:].reshape(17, 3)
                dx = 50 if i >= 17 and height == 160 else 0
                joints[11:13] = x+dx, 300, 1
                joints[15:] = x+dx, 300+height/2, 1
                poses[i].append(row)
        self.assertIsNone(search_setup(poses, 4, 8, 3.9, False))
        self.assertIsNone(search_setup(poses, 0, 8, 0, False))
        data = dict(poses=poses, spans=[(4, 8)])
        weights = np.array([10, 0, 0, 0, 0, 0])
        baseline = predict(data, weights, "ml", False, False)
        self.assertIsNone(baseline["rallies"][0]["server"])
        report = predict(data, weights, "ml", False, False, retime=True)
        row = report["rallies"][0]
        self.assertEqual((row["server"], row["start"], row["end"]), ("near", 4, 8))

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

import unittest
from types import SimpleNamespace

import numpy as np

from tools import bench_court as bench


class BenchmarkTests(unittest.TestCase):
    def test_projection_with_perspective(self):
        corners = [[0, 1], [1, 1], [.75, 0], [.25, 0]]
        row = {"points": [[3.05, 6.7, 480, 180], [6.1, 13.4, 720, 0]]}
        err = bench.errors(row, {"estimated_corners": corners}, "points")
        np.testing.assert_allclose(err, 0, atol=1e-8)
        invalid = {"estimated_corners": [[0, 0]] * 4}
        self.assertIsNone(bench.errors(row, invalid, "points"))

    def test_missing_predictions_and_view_weighting(self):
        rows = [dict(view=v, points=[], before=dict(ms=[1], points=None),
                     after=dict(ms=[3], points=e))
                for v, e in [("a", [0, 20]), ("a", [0, 21]), ("b", None)]]
        report = bench.summary(rows, "points", 20)
        self.assertEqual(report["labeled"], 3)
        self.assertEqual(report["after"]["hits"], 1)
        self.assertEqual(report["after"]["view_rate"], .25)
        self.assertIsNone(report["after"]["paired_px"])
        self.assertEqual(bench.summary(rows, "feet", 20)["labeled"], 0)

    def test_no_split_leaks_or_duplicates(self):
        row = dict(id="1", view="v", source="s", venue="a", split="dev", file="a",
                   reference="visual", angle="high", sha256="one")
        bench.validate([row])
        other = dict(id="2", view="v2", source="s2", venue="b", split="test", sha256="two")
        for field in ("venue", "source", "view", "sha256", "id"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                bench.validate([row, {**row, **other, field: row[field]}])

    def test_balanced_order_and_clean_frames(self):
        calls = []

        def run(image, name):
            self.assertEqual(image[0], 0)
            image[0] = 1
            calls.append(name)

        models = [SimpleNamespace(locate=lambda im, n=n: run(im, n)) for n in "ab"]
        bench.measure(np.zeros(1), models, 2)
        self.assertEqual(calls, list("abba"))

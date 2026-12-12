import unittest

from research.score import matched, measure, report


class TestScoring(unittest.TestCase):
    def test_split_and_unrelated(self):
        m = measure(
            [[1, 5]],
            {"duration": 10, "elapsed": 2, "intervals": [[1, 3], [4, 5], [6, 7]]},
        )
        self.assertEqual(m["splits"], 1)
        self.assertEqual(m["complete"], 0)
        self.assertEqual(m["covered"], 3)
        self.assertEqual(m["matched"], 1)
        self.assertEqual(m["empty"], 1)

    def test_merged_does_not_count_twice(self):
        m = measure(
            [[1, 3], [3, 5]], {"duration": 6, "elapsed": 2, "intervals": [[1, 5]]}
        )
        self.assertEqual(m["complete"], 2)
        self.assertEqual(m["joins"], 1)
        self.assertEqual(m["matched"], 1)
        self.assertEqual(matched([[1, 3]], [[1, 2], [2, 3]]), 1)

    def test_no_output(self):
        m = measure([[0, 2]], {"duration": 2, "elapsed": 1, "intervals": []})
        self.assertEqual(m["covered"], 0)
        self.assertEqual(m["n"], 1)

    def test_incomplete_run(self):
        with self.assertRaises(ValueError):
            report([{"file": "missing"}], [])

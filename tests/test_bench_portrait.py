import unittest
from unittest.mock import patch

from rallycut.tracking import Observation
from tools.bench_portrait import compare, moving_pair, portrait_crop


class PortraitTests(unittest.TestCase):
    def test_rotation_and_empty_windows(self):
        meta = dict(width=3840, height=2160, rotation=-90)
        self.assertEqual(portrait_crop(meta), (2160, 2160, 0, 560))
        court = {"net_top": [[.2, .52], [.9, .53]]}
        self.assertEqual(portrait_crop(meta, court), (2160, 2160, 0, 936))
        with patch("tools.bench_portrait.probe_meta", return_value=meta), \
                patch("tools.bench_portrait.extract") as extract:
            with self.assertRaisesRegex(ValueError, "No complete"):
                compare("sample.mp4", [(0, 10)])
            extract.assert_not_called()
        with self.assertRaisesRegex(ValueError, "portrait"):
            portrait_crop(dict(width=1920, height=1080))

    def test_excludes_stationary_spectator_but_abstains_on_third_mover(self):
        def track(y, h, dx):
            return [Observation(i, 200+i*dx, y, h, (0, 0), False) for i in range(8)]

        pair = [track(300, 180, 6), track(150, 110, 4)]
        self.assertIsNotNone(moving_pair(pair + [track(200, 80, 0)]))
        self.assertIsNone(moving_pair(pair + [track(200, 80, 4)]))
        self.assertIsNone(moving_pair([pair[0], track(290, 90, 5)]))

import unittest

import numpy as np

from rallycut.scenes import court_play, wide_shots


class TestShots(unittest.TestCase):
    @staticmethod
    def views():
        # Two wide shots of the same court separated by a different view.
        return np.repeat([30, 190, 30], [60, 30, 60]).reshape(-1, 1, 1, 1)

    def test_continuous_camera(self):
        original = [(0, 4), (5, 9)]
        frames = np.zeros((150, 3))
        self.assertEqual(
            court_play(frames, np.ones(150), original, 30, 1, 0.7), original
        )
        self.assertEqual(wide_shots(self.views()[:90]), [])

    def test_replay_and_brief_dropout(self):
        frames = self.views()
        self.assertEqual(wide_shots(frames), [(0, 60), (90, 150)])
        score = np.ones(150)
        score[20:39] = 0
        self.assertEqual(
            court_play(
                frames, score, [(0, 4), (7, 12), (13, 16), (19, 30)], 30, 1, 0.7
            ),
            [(0.0, 12.0), (17.3, 30.0)],
        )

    def test_dissolve_wide_shot(self):
        # Cross-fade (3-frame ramp) from intro into wide shot, then hard cut out.
        intro = np.full(40, 120.0)
        ramp = np.array([96.0, 72.0, 48.0])
        wide = np.full(60, 30.0)
        closeup = np.full(30, 190.0)
        frames = np.concatenate([intro, ramp, wide, closeup]).reshape(-1, 1, 1, 1)
        self.assertEqual(wide_shots(frames), [(43, 103)])

    def test_low_contrast_green_to_green_cut(self):
        # Moderate cut (change = 12) between a court-angle replay and main wide shot.
        frames = np.repeat([40, 52, 40], [50, 30, 50]).reshape(-1, 1, 1, 1)
        self.assertEqual(wide_shots(frames), [(0, 50), (80, 130)])

    def test_pause_during_wide_shot(self):
        score = np.ones(150)
        score[14:46] = 0
        spans = court_play(self.views(), score, [(0, 30)], 30, 1, 0.7)
        self.assertEqual(len(spans), 3)
        self.assertTrue(spans[0][1] < 6 < spans[1][0])

    def test_brief_overlay_flicker_does_not_split_rally(self):
        # Two halves of one wide shot separated by a 4-frame (0.8s) overlay flash.
        frames = np.repeat([30, 190, 30, 190], [40, 4, 40, 30]).reshape(-1, 1, 1, 1)
        spans = court_play(frames, np.ones(len(frames)), [(0, 16.8)], 22.8, 1, 0.7)
        self.assertEqual(spans, [(0.0, 16.8)])

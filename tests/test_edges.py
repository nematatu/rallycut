"""Local movement and audio evidence at the edges of rallies."""

import unittest
from unittest.mock import patch

import numpy as np

from rallycut.detect import _short_exchanges, detect, refine, short_returns


class Edges(unittest.TestCase):
    def setUp(self):
        self.motion = np.full(60, 0.2)
        self.wrists = np.full(60, -0.04)
        self.hits = np.zeros(60)

    def adjust(self, spans):
        return refine(spans, self.motion, self.wrists, self.hits, 12, 1, 0.7)

    def test_weak_continuous_movement(self):
        clips = [(1, 5), (7, 11)]
        self.assertEqual(self.adjust(clips), [(1, 11)])
        self.motion[28] = 0
        self.assertEqual(self.adjust(clips), clips)

    def test_reset_then_new_serve(self):
        self.wrists[18:32] = -0.2
        self.wrists[32] = 0.05
        self.assertEqual(self.adjust([(1, 5), (7, 11)]), [(1, 4.3), (5.2, 11)])

    def test_end_of_recording(self):
        self.hits[[7, 58]] = 1
        self.assertEqual(self.adjust([(2, 11.6)]), [(1.4, 12)])

    def test_quiet_swing_needs_strong_directional_evidence(self):
        raw = np.zeros(150)
        raw[29:40] = 0.34
        raw[34] = 0.85
        arms = np.full(150, -0.3)
        arms[34] = 0.2
        probability = np.zeros(150)
        zeros = np.zeros(150)
        signals = (raw, arms, zeros.astype(bool), np.ones(150), zeros)
        still = np.zeros(150)
        boundary = (probability, probability, zeros, zeros, arms, zeros, still)
        with (
            patch("rallycut.detect._court_signals", return_value=signals),
            patch("rallycut.detect.analyze_boundaries", return_value=boundary),
        ):
            probability[30:39] = 0.95
            # An entrance from outside the court has no visible setup.
            self.assertEqual(detect([[]] * 150, zeros, 30), [])
            still[20:28] = 1
            expected = detect([[]] * 150, zeros, 30)
            self.assertEqual(len(expected), 1)
            noise = zeros.copy()
            noise[-1] = 1
            self.assertEqual(detect([[]] * 150, noise, 30), expected)
            noise[60] = 1
            self.assertEqual(detect([[]] * 150, noise, 30), [])
            probability[30:39] = 0.75
            self.assertEqual(detect([[]] * 150, zeros, 30), [])

    def test_quiet_exchange_needs_two_separated_impacts(self):
        self.motion[:20] = self.motion[28:] = 0
        raw = self.motion.copy()
        raw[22] = 0.6

        def recover(spans):
            return short_returns(self.motion, raw, self.wrists, self.hits, spans)

        self.hits[18:20] = 1
        self.assertEqual(recover([]), [])
        self.hits[24] = 1
        self.assertEqual(recover([]), [(3.6, 5.6)])
        self.assertEqual(recover([(3, 7)]), [])
        self.wrists[:] = -0.3
        self.assertEqual(recover([]), [])


class ShortExchanges(unittest.TestCase):
    def setUp(self):
        self.motion = np.zeros(60)
        self.motion[20:26] = 0.42
        self.hits = np.zeros(60)
        self.hits[[20, 22, 25]] = 1
        self.still = np.zeros(60)
        self.still[10:20] = 1
        self.walk = np.zeros(60)
        self.bow = np.zeros(60)
        self.wrists = np.full(60, -0.04)
        self.players = np.full(60, 2)
        self.play = np.zeros(60)
        self.play[20:26] = 0.75

    def recover(self, spans=(), before=1.0):
        return _short_exchanges(
            spans,
            self.motion,
            self.wrists,
            self.hits,
            self.players,
            self.play,
            self.play,
            self.still,
            self.walk,
            self.bow,
            12,
            before,
            0.7,
        )

    def test_short_exchange_followed_by_pickup(self):
        self.bow[28:32] = 1
        np.testing.assert_allclose(self.recover(), [(3.0, 5.9)])
        self.bow[22] = 1
        self.assertEqual(self.recover(), [])

    def test_stationary_partner_needs_strong_motion_and_reset(self):
        self.still[20:27] = 1
        self.assertEqual(self.recover(), [])
        self.motion[22] = 0.7
        np.testing.assert_allclose(self.recover(), [(3.0, 5.9)])
        self.still[27:] = 1
        self.assertEqual(self.recover(), [])

    def test_stationary_exchange_requires_swing_then_pickup(self):
        self.motion[:] = 0
        self.still[:] = 1
        self.bow[30:33] = 1
        self.assertEqual(self.recover(), [])
        self.wrists[15] = 0.1
        np.testing.assert_allclose(self.recover(), [(3.0, 5.9)])
        self.bow[15] = 1
        self.assertEqual(self.recover(), [])
        self.bow[:] = 0
        self.assertEqual(self.recover(), [])

    def test_ignore_walks_and_empty_court(self):
        self.walk[20:26] = 1
        self.assertEqual(self.recover(), [])
        self.walk[:] = 0
        self.players[10:20] = 0
        self.assertEqual(self.recover(), [])

    def test_ignore_one_sustained_sound_or_audio_without_play(self):
        self.play[:] = 0
        self.assertEqual(self.recover(), [])
        self.play[20:26] = 0.75
        self.hits[20:26] = 1
        self.assertEqual(self.recover(), [])

    def test_preserve_other_rallies_and_custom_padding(self):
        self.assertEqual(self.recover([(3.5, 5)]), [])
        self.assertEqual(self.recover([(0, 1.5)], before=3), [])
        np.testing.assert_allclose(self.recover(before=0.4), [(3.6, 5.9)])

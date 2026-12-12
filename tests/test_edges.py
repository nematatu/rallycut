"""Local movement and audio evidence at the edges of rallies."""

import unittest

import numpy as np

from rallycut.detect import refine, short_returns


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

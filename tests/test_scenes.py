import unittest

import numpy as np

from rallycut.boundary import analyze_boundaries
from rallycut.scenes import camera_clusters, court_play, select_shots, wide_shots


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
        # Half-sample inward inset (0.1s at 5fps) keeps sub-bin closeup frames out of hard cuts.
        self.assertEqual(
            court_play(
                frames, score, [(0, 4), (7, 12), (13, 16), (19, 30)], 30, 1, 0.7
            ),
            [(0.0, 11.9), (18.1, 30.0)],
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
        self.assertEqual(spans, [(0.0, 16.7)])

    def test_led_ad_board_change_preserves_wide_shot(self):
        # 20x20 court thumbnail where top 3 rows (15% LED ad board) flip from blue to red mid-rally.
        court_blue = np.full((20, 20, 3), [30, 120, 70], dtype=np.float32)
        court_blue[:3, :, :] = [20, 40, 220]
        court_red = court_blue.copy()
        court_red[:3, :, :] = [220, 30, 30]
        closeup = np.full((20, 20, 3), [180, 160, 150], dtype=np.float32)
        frames = np.array(
            [closeup] * 25
            + [court_blue] * 30
            + [court_red] * 30
            + [closeup] * 25
            + [court_red] * 40
            + [closeup] * 25
        )
        self.assertEqual(wide_shots(frames), [(25, 85), (110, 150)])

    def test_multi_cluster_selects_active_court_over_static_graphic(self):
        # Large static graphics card (30% of clip, score=0) + low-coverage active wide court (12%, score=1).
        graphic = np.full((20, 20, 3), [210, 200, 180], dtype=np.float32)
        closeup = np.full((20, 20, 3), [25, 25, 25], dtype=np.float32)
        court = np.full((20, 20, 3), [40, 135, 80], dtype=np.float32)
        frames = np.array(
            [closeup] * 50
            + [graphic] * 80
            + [closeup] * 80
            + [graphic] * 70
            + [closeup] * 100
            + [court] * 30
            + [closeup] * 50
            + [court] * 40
        )
        score = np.zeros(len(frames))
        score[380:410] = 1.0
        score[460:500] = 1.0
        clusters = camera_clusters(frames)
        self.assertGreaterEqual(len(clusters), 2)
        self.assertEqual(select_shots(frames, score, clusters=clusters), [(380, 410), (460, 500)])

    def test_broadcast_cut_reset_and_in_shot_trim(self):
        # Wide shot [10.0, 26.0] has 4s motionless pre-serve waiting + 8s rally + 4s post-rally walk.
        n = 160
        frames = np.repeat([190, 30, 190], [50, 80, 30]).reshape(-1, 1, 1, 1)
        score = np.zeros(n)
        score[50:130] = 0.85
        p_start = np.full(n, 0.20)
        p_end = np.full(n, 0.20)
        all_frozen = np.zeros(n)
        all_walk = np.zeros(n)
        max_arms = np.full(n, -0.25)
        pickup_bow = np.zeros(n)
        all_still = np.zeros(n)
        # 10.0..14.0s motionless doubles stance
        p_start[50:70] = 0.78
        all_still[50:70] = 1.0
        # 14.0..22.0s active rally
        p_start[70:110] = 0.94
        p_end[70:110] = 0.94
        # 22.0..26.0s post-rally walk
        all_walk[110:130] = 1.0
        boundary = (p_start, p_end, all_frozen, all_walk, max_arms, pickup_bow, all_still)
        spans = court_play(
            frames, score, [(10.0, 26.0)], n / 5, 1.0, 0.7, boundary=boundary
        )
        self.assertEqual(len(spans), 1)
        self.assertGreaterEqual(spans[0][0], 12.5)
        self.assertLessEqual(spans[0][0], 14.2)
        self.assertGreaterEqual(spans[0][1], 21.8)
        self.assertLessEqual(spans[0][1], 23.2)

    def test_analyze_boundaries_resets_tracker_on_cut_frames(self):
        # Sudden jump from left to right at cut frame 10 must not create a velocity spike.
        def pose_at(x):
            row = np.zeros(56, dtype=np.float32)
            row[:5] = [x, 320, 80, 100, 0.9]
            p = row[5:].reshape(17, 3)
            p[:, 2] = 1.0
            p[:, 0] = x
            p[5:7, 1] = 290
            p[9:11, 1] = 320
            p[11:13, 1] = 320
            p[13:15, 1] = 340
            p[15:, 1] = 360
            p[15:, 0] = [x - 10, x + 10]
            return [row]

        frames = [pose_at(200)] * 10 + [pose_at(440)] * 10
        ps_no_cut, *_ = analyze_boundaries(frames, np.zeros(20), is_fixed_cam=False)
        ps_cut, *_ = analyze_boundaries(
            frames, np.zeros(20), is_fixed_cam=False, cut_frames={10}
        )
        self.assertLessEqual(ps_cut[10], ps_no_cut[10])

    def test_ultra_short_serve_error_and_leading_stillness_snip(self):
        # Shot 1 [10.0, 13.0]: brief 3-frame (0.6s) serve-error tail with peak >= 0.50 is kept.
        # Shot 2 [20.0, 36.0]: 5s leading stillness (with elevated p_end) + 8s rally + low-score tail.
        n = 200
        frames = np.repeat([190, 30, 190, 30, 190], [50, 15, 35, 80, 20]).reshape(
            -1, 1, 1, 1
        )
        score = np.zeros(n)
        score[50:53] = [0.56, 0.29, 0.20]
        score[100:165] = 0.85
        score[165:180] = 0.20
        p_start = np.full(n, 0.20)
        p_end = np.full(n, 0.20)
        all_frozen = np.zeros(n)
        all_walk = np.zeros(n)
        max_arms = np.full(n, -0.25)
        pickup_bow = np.zeros(n)
        all_still = np.zeros(n)
        # Shot 1
        p_start[50:53] = 0.65
        p_end[50:53] = 0.50
        # Shot 2: 20.0..25.0s motionless doubles stance with elevated p_start/p_end
        p_start[100:125] = 0.78
        p_end[100:125] = 0.75
        all_still[100:125] = 1.0
        # 25.0..33.0s rally, 33.0..36.0s low-motion walking tail with false p_end spike
        p_start[125:165] = 0.95
        p_end[125:165] = 0.95
        p_end[165:175] = 0.72
        boundary = (
            p_start,
            p_end,
            all_frozen,
            all_walk,
            max_arms,
            pickup_bow,
            all_still,
        )
        spans = court_play(
            frames, score, [(10.0, 13.0), (20.0, 36.0)], n / 5, 1.0, 0.7, boundary=boundary
        )
        self.assertEqual(len(spans), 2)
        self.assertAlmostEqual(spans[0][0], 10.0, delta=0.1)
        self.assertGreaterEqual(spans[1][0], 23.5)
        self.assertLessEqual(spans[1][1], 34.0)

    def test_broadcast_court_mopper_wide_shot_rejected(self):
        # Shot 1 [10.0, 14.0]: brief wide-camera court mopper walking with dropped arms -> rejected.
        # Shot 2 [20.0, 32.0]: real rally -> kept.
        n = 180
        frames = np.repeat([190, 30, 190, 30, 190], [50, 20, 30, 60, 20]).reshape(
            -1, 1, 1, 1
        )
        score = np.zeros(n)
        score[50:70] = 0.72
        score[100:160] = 0.90
        p_start = np.full(n, 0.20)
        p_end = np.full(n, 0.20)
        all_frozen = np.zeros(n)
        all_walk = np.zeros(n)
        max_arms = np.full(n, -0.20)
        pickup_bow = np.zeros(n)
        all_still = np.zeros(n)
        p_start[50:70] = 0.90
        p_end[50:70] = 0.90
        all_walk[50:66] = 1.0
        p_start[100:160] = 0.95
        p_end[100:160] = 0.95
        max_arms[110:150] = 0.15
        boundary = (
            p_start,
            p_end,
            all_frozen,
            all_walk,
            max_arms,
            pickup_bow,
            all_still,
        )
        spans = court_play(
            frames, score, [(10.0, 14.0), (20.0, 32.0)], n / 5, 1.0, 0.7, boundary=boundary
        )
        self.assertEqual(len(spans), 1)
        self.assertGreaterEqual(spans[0][0], 19.5)

    def test_broadcast_stillness_wait_shot_rejected(self):
        # Shot 1 [10.0, 13.0]: motionless waiting / service-let with dropped arms -> rejected.
        # Shot 2 [20.0, 32.0]: real rally -> kept.
        n = 180
        frames = np.repeat([190, 30, 190, 30, 190], [50, 15, 35, 60, 20]).reshape(
            -1, 1, 1, 1
        )
        score = np.zeros(n)
        score[50:65] = 0.80
        score[100:160] = 0.90
        p_start = np.full(n, 0.20)
        p_end = np.full(n, 0.20)
        all_frozen = np.zeros(n)
        all_walk = np.zeros(n)
        max_arms = np.full(n, -0.20)
        pickup_bow = np.zeros(n)
        all_still = np.zeros(n)
        p_start[50:65] = 0.90
        p_end[50:65] = 0.90
        all_still[50:65] = 1.0
        p_start[100:160] = 0.95
        p_end[100:160] = 0.95
        max_arms[110:150] = 0.12
        boundary = (
            p_start,
            p_end,
            all_frozen,
            all_walk,
            max_arms,
            pickup_bow,
            all_still,
        )
        spans = court_play(
            frames, score, [(10.0, 13.0), (20.0, 32.0)], n / 5, 1.0, 0.7, boundary=boundary
        )
        self.assertEqual(len(spans), 1)
        self.assertGreaterEqual(spans[0][0], 19.5)

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from rallycut.detect import detect
from rallycut.media import probe, render


class TestRallyCut(unittest.TestCase):
    def test_audio_alone(self):
        self.assertEqual(detect([[]] * 50, np.ones(50), 10), [])

    @staticmethod
    def player(width):
        row = np.zeros(56)
        row[:5] = [320, 320, 80, 100, 0.9]
        points = row[5:].reshape(17, 3)
        points[:, 2] = 1
        points[:, 0] = 320
        points[5:7, 1] = 290
        points[9:11, 1] = 320 if width < 30 else 280
        points[11:13, 1] = 320
        points[13:15, 1] = 340
        points[15:, 1] = 360
        points[15:, 0] = [320 - width / 2, 320 + width / 2]
        return [row]

    def test_frozen_pose(self):
        self.assertEqual(detect([self.player(80)] * 100, np.zeros(100), 20), [])

    def test_shared_court_preserves_edge_thresholds_and_tracking(self):
        from rallycut.boundary import analyze_boundaries, parse_court
        from rallycut.detect import _court_signals

        frames = []
        for height in (75, 78, 80, 81):
            edge = self.player(30)[0]
            edge[0], edge[3] = 60, height
            frames.append([self.player(50)[0], edge])
        court = parse_court(frames, is_fixed_cam=True)
        np.testing.assert_array_equal(court.edge_height > 75, [0, 1, 1, 1])
        _, _, edge, count, _ = _court_signals(court)
        np.testing.assert_array_equal(edge, [0, 0, 0, 1])
        np.testing.assert_array_equal(count, [1, 1, 1, 1])
        hits = np.zeros(len(frames))
        np.testing.assert_array_equal(
            analyze_boundaries(frames, hits, court=court),
            analyze_boundaries(frames, hits),
        )

    def test_dropouts_and_break(self):
        play = [self.player(80)] * 15
        rest = [self.player(10)] * 40
        frames = rest + play + [[]] * 5 + play + rest + play + rest
        spans = detect(frames, np.zeros(len(frames)), len(frames) / 5)
        self.assertEqual(len(spans), 2)
        self.assertLessEqual(spans[0][0], 8)
        self.assertGreaterEqual(spans[0][1], 15)
        self.assertLess(spans[0][1], 19)
        self.assertGreater(spans[1][0], 19)

    def test_brief_return_after_setup(self):
        rest = [self.player(10)] * 30
        frames = rest + [self.player(80)] + rest
        spans = detect(frames, np.zeros(len(frames)), len(frames) / 5)
        self.assertEqual(len(spans), 1)
        self.assertLess(spans[0][0], 6)
        self.assertGreater(spans[0][1], 6)

    def test_bystander_walking_past_camera_ignored(self):
        # Court players at height=100; a foreground bystander at height=220 walks across during rest.
        play = [self.player(80)] * 25
        rest = [self.player(10)] * 40
        walk = []
        for k in range(15):
            row = self.player(80)[0].copy()
            x = 120 + k * 25
            row[:5] = [x, 320, 120, 220, 0.95]
            pts = row[5:].reshape(17, 3)
            pts[:, 0] = x
            pts[5:7, 1] = 240
            pts[9:11, 1] = 310  # arms down
            pts[11:13, 1] = 320
            pts[13:15, 1] = 370
            pts[15:, 1] = 420
            pts[15:, 0] = [x - 55, x + 55]
            walk.append([row])
        frames = rest + play + rest + walk + rest
        spans = detect(frames, np.zeros(len(frames)), len(frames) / 5)
        self.assertEqual(len(spans), 1)
        self.assertLess(spans[0][1], 20)

    def test_post_rally_walking_tail_trimmed(self):
        # Active oscillating rally followed by 4s of straight-line dropped-arm walking across court.
        rest = [self.player(10)] * 30
        rally = []
        for k in range(25):
            row = self.player(80)[0].copy()
            x = 320 + (35 if k % 2 == 0 else -35)
            row[0] = x
            pts = row[5:].reshape(17, 3)
            pts[:, 0] = x
            pts[9:11, 1] = 265 if k % 3 == 0 else 285
            pts[15:, 0] = [x - 40, x + 40]
            rally.append([row])
        walk_tail = []
        for k in range(20):
            row = self.player(50)[0].copy()
            x = 150 + k * 18
            row[0] = x
            pts = row[5:].reshape(17, 3)
            pts[:, 0] = x
            pts[9:11, 1] = 325  # wrists dropped
            pts[15:, 0] = [x - 25, x + 25]
            walk_tail.append([row])
        frames = rest + rally + walk_tail + rest
        spans = detect(frames, np.zeros(len(frames)), len(frames) / 5)
        self.assertEqual(len(spans), 1)
        # Rally ends at 11.0s; walking continues until 15.0s -> end should trim well before 14.5s
        self.assertGreaterEqual(spans[0][1], 10.8)
        self.assertLess(spans[0][1], 13.5)

    def test_fast_chase_without_impact_cues(self):
        from rallycut.boundary import analyze_boundaries

        def walk_mask(step, hits, *, pair=False):
            frames = []
            for i in range(14):
                row = self.player(10)[0]
                x = 120 + i * step
                row[0] = x
                row[5:].reshape(17, 3)[:, 0] = x
                frames.append([row])
                if pair:
                    other = row.copy()
                    other[0] += 60
                    other[5:].reshape(17, 3)[:, 0] += 60
                    frames[-1].append(other)
            return analyze_boundaries(frames, hits)[3]

        silent = np.zeros(14)
        self.assertTrue(walk_mask(16, silent)[4:10].all())
        self.assertFalse(walk_mask(24, silent).any())
        self.assertTrue(walk_mask(24, silent, pair=True)[4:10].all())
        self.assertTrue(walk_mask(24, np.ones(14))[4:10].all())

    def test_empty_frames_not_marked_frozen(self):
        from rallycut.boundary import analyze_boundaries

        play = [self.player(80)] * 15
        empty = [[]] * 15
        frames = play + empty + play
        _, _, all_frozen, _, _, _ = analyze_boundaries(
            frames, np.zeros(len(frames)), is_fixed_cam=True
        )
        self.assertEqual(all_frozen[15:30].sum(), 0.0)

    def test_pre_serve_walk_gap_and_post_valley_pickup_bow(self):
        from rallycut.boundary import trim_spans

        # Mid-video span [10.0, 17.6]: 10.4..10.8s pre-serve blip, 10.8..12.2s walk with dropped rackets,
        # 12.2..15.2s rally, 15.2..16.4s low valley, 16.4..17.2s shuttle-pickup bow tail.
        n = 100
        off = 50  # 10.0s
        p_start = np.full(n, 0.20)
        p_end = np.full(n, 0.20)
        all_frozen = np.zeros(n)
        all_walk = np.zeros(n)
        max_arms = np.full(n, -0.25)
        pickup_bow = np.zeros(n)
        p_start[off + 2 : off + 4] = 0.74
        p_start[off + 4 : off + 11] = 0.62
        all_walk[off + 7 : off + 9] = 1.0
        p_start[off + 11 : off + 26] = 0.94
        p_end[off + 11 : off + 25] = 0.90
        p_end[off + 25 : off + 32] = 0.30
        p_end[off + 32 : off + 36] = 0.76
        pickup_bow[off + 34] = 1.0
        trimmed = trim_spans(
            [(10.0, 17.6)],
            [0.0],
            p_start,
            p_end,
            all_frozen,
            all_walk,
            20.0,
            max_arms=max_arms,
            pickup_bow=pickup_bow,
        )
        # Start should skip the 10.4s blip (near 10.95s instead of 10.0s), end should snip the pickup bow (<= 16.0s)
        self.assertGreaterEqual(trimmed[0][0], 10.8)
        self.assertLessEqual(trimmed[0][1], 16.0)

    def test_net_side_partial_court_audio_recovery(self):
        # Side-on net camera: players visible only briefly (< 55% of frames), while rhythmic
        # shuttle impacts reveal an off-screen back-court rally.
        n = 200  # 40s at 5fps
        frames = [[] for _ in range(n)]
        for k in range(20, 35):
            frames[k] = self.player(80)  # net lunge confirms real badminton players exist
        impacts = np.zeros(n)
        for k in (100, 105, 110, 115, 120, 125):  # 20.0..25.0s rhythmic rally
            impacts[k] = 0.9
        spans = detect(frames, impacts, n / 5)
        self.assertEqual(len(spans), 1)
        self.assertLessEqual(spans[0][0], 20.0)
        self.assertGreaterEqual(spans[0][1], 25.0)

    def test_leading_frozen_blip_snipped(self):
        from rallycut.boundary import trim_spans

        # 0..1.4s brief shuttle-pass blip, 1.4..3.4s court-wide stillness, 3.4..10.0s rally.
        n = 60
        p_start = np.full(n, 0.15)
        p_end = np.full(n, 0.15)
        all_frozen = np.zeros(n)
        all_walk = np.zeros(n)
        p_start[2:7] = 0.85
        p_end[2:7] = 0.80
        all_frozen[7:18] = 1.0
        p_start[18:50] = 0.92
        p_end[18:50] = 0.92
        trimmed = trim_spans(
            [(0.0, 11.0)], [0.0], p_start, p_end, all_frozen, all_walk, 12.0
        )
        self.assertGreaterEqual(trimmed[0][0], 2.5)
        self.assertLessEqual(trimmed[0][0], 3.6)

    def render_colors(self, video_filter, seconds, spans):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "試合 1.mp4"
            dest = src.with_name("joined.mp4")
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    video_filter,
                    "-f",
                    "lavfi",
                    "-i",
                    f"sine=duration={seconds}",
                    "-c:v",
                    "libx264",
                    "-r",
                    "30000/1001",
                    str(src),
                ],
                check=True,
            )
            _, fps, audio = probe(src)
            render(src, dest, spans, fps, audio)
            info = json.loads(
                subprocess.check_output(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-show_streams",
                        "-of",
                        "json",
                        str(dest),
                    ]
                )
            )
            streams = info["streams"]
            self.assertEqual([s["codec_type"] for s in streams], ["video", "audio"])
            expected = sum(b - a for a, b in spans)
            for stream in streams:
                self.assertAlmostEqual(float(stream["duration"]), expected, delta=0.01)
            pixels = subprocess.check_output(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-i",
                    str(dest),
                    "-vf",
                    "scale=1:1",
                    "-pix_fmt",
                    "rgb24",
                    "-f",
                    "rawvideo",
                    "-",
                ]
            )
            return np.frombuffer(pixels, np.uint8).reshape(-1, 3)

    def test_join(self):
        # Keep black and blue, drop the red interval. Check color and duration.
        a = self.render_colors(
            "color=black:s=160x90:r=30000/1001:d=1[b];"
            "color=red:s=160x90:r=30000/1001:d=1[r];"
            "color=blue:s=160x90:r=30000/1001:d=1[u];"
            "[b][r][u]concat=n=3:v=1:a=0",
            3,
            [(0, 0.9), (2.1, 3)],
        )
        self.assertEqual(len(a), 54)
        self.assertTrue(a[:27].max() < 20)
        self.assertTrue(a[27:, 2].min() > 230)
        self.assertTrue(a[:, 0].max() < 20)

    def test_join_many_rallies(self):
        # A flat sum of over 100 between() terms fails to parse on FFmpeg 9.1.
        # Keep both white frames in every group of four, dropping the black ones.
        fps = 30000 / 1001
        spans = [((4 * i + 1) / fps, (4 * i + 3) / fps) for i in range(151)]
        pixels = self.render_colors(
            "color=black:s=32x32:r=30000/1001:d=21,"
            "drawbox=color=white:t=fill:enable='between(mod(n,4),1,2)'",
            21,
            spans,
        )
        self.assertEqual(len(pixels), 2 * len(spans))
        self.assertGreater(pixels.min(), 230)

    def test_static_seats_and_seated_pose_filter(self):
        from rallycut.boundary import _on_seat, static_seats
        from rallycut.detect import athletes

        # Stationary line judge at (150, 300) + balcony railing spectator at (260, 440)
        # across 220 frames, alongside a moving player traversing the court.
        frames = []
        for i in range(220):
            lj = np.zeros(56, dtype=np.float32)
            lj[:5] = [150 + (i % 3), 300, 30, 80, 0.9]
            spec = np.zeros(56, dtype=np.float32)
            spec[:5] = [260 + (i % 5), 440, 40, 90, 0.9]
            px = 200 + (i * 11) % 240
            pl = np.zeros(56, dtype=np.float32)
            pl[:5] = [px, 320, 35, 110, 0.95]
            frames.append([lj, spec, pl])
        seats = static_seats(frames)
        self.assertTrue(_on_seat(151, 300, seats))
        self.assertTrue(_on_seat(262, 440, seats))
        self.assertFalse(_on_seat(360, 320, seats))

        # Seated pose geometry (long torso > 0.41*h, horizontal thigh, short lower leg) rejected.
        seated = np.zeros(56, dtype=np.float32)
        seated[:5] = [300, 300, 40, 100, 0.95]
        p = seated[5:].reshape(17, 3)
        p[:, 2] = 0.9
        p[5:7, :2] = [[295, 250], [305, 250]]   # shoulder
        p[11:13, :2] = [[295, 295], [305, 295]]  # hip (torso = 45 = 0.45*h)
        p[13:15, :2] = [[295, 299], [305, 299]]  # knee (knee-hip = 4 < 0.08*h)
        p[15:, :2] = [[295, 322], [305, 322]]    # foot (foot-hip = 27 < 0.68*45)
        self.assertEqual(list(athletes([seated])), [])

    def test_leading_stillness_and_mopper_or_pickup_rejection(self):
        from rallycut.boundary import trim_spans

        # Span 1 [0..14s]: 3.0s motionless pre-serve waiting + 8s rally -> leading wait snipped.
        # Span 2 [16..20s]: low-prob court-mopping/walking span -> rejected.
        # Span 3 [22..25s]: brief walking + shuttle-pickup bow span -> rejected.
        n = 140
        p_start = np.full(n, 0.15)
        p_end = np.full(n, 0.15)
        all_frozen = np.zeros(n)
        all_walk = np.zeros(n)
        all_still = np.zeros(n)
        max_arms = np.full(n, -0.22)
        pickup_bow = np.zeros(n)
        impacts = np.zeros(n)
        # Span 1: 1.0..4.0s motionless doubles stance (raw=0.65 -> elevated ps/pe), 4.0..12.0s play
        p_start[5:20] = 0.85
        p_end[5:20] = 0.82
        all_still[5:20] = 1.0
        p_start[20:60] = 0.95
        p_end[20:60] = 0.94
        # Span 2: 16.0..20.0s low-prob walking mopper
        p_start[80:100] = 0.66
        p_end[80:100] = 0.62
        all_walk[80:100] = 1.0
        # Span 3: 22.0..25.0s shuttle-pickup bow + walking
        p_start[110:125] = 0.88
        p_end[110:125] = 0.85
        all_walk[110:118] = 1.0
        pickup_bow[118:122] = 1.0
        trimmed = trim_spans(
            [(0.0, 13.0), (16.0, 20.0), (22.0, 25.0)],
            [0.0, 0.0, 0.0],
            p_start,
            p_end,
            all_frozen,
            all_walk,
            28.0,
            max_arms=max_arms,
            pickup_bow=pickup_bow,
            all_still=all_still,
            impacts=impacts,
        )
        self.assertEqual(len(trimmed), 1)
        self.assertGreaterEqual(trimmed[0][0], 2.8)
        self.assertLessEqual(trimmed[0][0], 4.2)

    def test_drop_court_entries_and_post_still_depth_bursts(self):
        from rallycut.detect import _drop_court_entries, _post_still_depth_bursts

        def make_pose(x, y, h):
            row = np.zeros(56, dtype=np.float32)
            row[:5] = [x, y, 0.35 * h, h, 0.95]
            p = row[5:].reshape(17, 3)
            p[:, 2] = 0.95
            p[5:7, :2] = [[x - 0.1 * h, y - 0.35 * h], [x + 0.1 * h, y - 0.35 * h]]
            p[9:11, :2] = [[x - 0.15 * h, y - 0.1 * h], [x + 0.15 * h, y - 0.1 * h]]
            p[11:13, :2] = [[x - 0.08 * h, y], [x + 0.08 * h, y]]
            p[13:15, :2] = [[x - 0.08 * h, y + 0.22 * h], [x + 0.08 * h, y + 0.22 * h]]
            p[15:, :2] = [[x - 0.08 * h, y + 0.45 * h], [x + 0.08 * h, y + 0.45 * h]]
            return row

        # Straight-line walk onto recently empty court rejected by _drop_court_entries
        frames = [[] for _ in range(30)]
        for k in range(15):
            frames.append([make_pose(160 + k * 20, 320, 120)])
        n_core = np.array([4] * 10 + [0] * 20 + [1] * 15 + [4] * 40)
        raw = np.zeros(len(n_core))
        raw[30:45] = 0.35
        self.assertEqual(
            _drop_court_entries([(6.0, 9.0)], frames + [[] for _ in range(40)], raw, n_core),
            [],
        )

        # Post-stillness radial depth sprint recovered by _post_still_depth_bursts
        d_frames = []
        for k in range(30):
            if k < 18:
                d_frames.append([make_pose(320, 310, 150)])
            else:
                t = k - 18
                h_t = min(260, 150 + t * 14)
                d_frames.append([make_pose(320 + t * 12, 310 + t * 5, h_t)])
        n_d = len(d_frames)
        raw_d = np.full(n_d, 0.35)
        ps_d = np.full(n_d, 0.45)
        wlk_d = np.zeros(n_d)
        stl_d = np.zeros(n_d)
        stl_d[:18] = 1.0
        rec = _post_still_depth_bursts(
            d_frames, raw_d, ps_d, wlk_d, stl_d, [], n_d / 5.0, 1.0, 0.7
        )
        self.assertEqual(len(rec), 1)
        self.assertLessEqual(rec[0][0], 3.8)
        self.assertGreaterEqual(rec[0][1], 4.6)

    def test_refine_fixed_cam_bridges_backcourt_excursion_and_drops_mopper(self):
        from rallycut.detect import _refine_fixed_cam

        def pose_box(x, y, h):
            row = np.zeros(56, dtype=np.float32)
            row[:5] = [x, y, 0.35 * h, h, 0.95]
            return row

        # 180 frames (36s): median player h=100 -> h_cap=155.
        # Span 1 [2..6s] & Span 2 [7..11s] separated by 1s back-court smash (h=220 > h_cap + impact) -> merged.
        # Span 3 [14..18s] & Span 4 [21..25s]: audio-active rallies so frac_imp50=0.75 >= 0.70.
        # Span 5 [28..30.5s]: silent mopper walk (imp=0, ps=0.70, pe=0.62, wk=0.20) -> dropped.
        n = 180
        frames = [[pose_box(320, 320, 100)] for _ in range(n)]
        for k in range(30, 36):
            frames[k] = [pose_box(310, 320, 220)]
        impacts = np.zeros(n)
        impacts[15] = 0.90
        impacts[32] = 0.95
        impacts[45] = 0.85
        impacts[80] = 0.88
        impacts[115] = 0.90
        raw = np.full(n, 0.80)
        smooth = np.full(n, 0.70)
        wrists = np.full(n, 0.05)
        n_core = np.full(n, 2, dtype=int)
        p_start = np.full(n, 0.95)
        p_end = np.full(n, 0.95)
        all_walk = np.zeros(n)
        max_arms = np.full(n, 0.10)
        pickup_bow = np.zeros(n)
        all_still = np.zeros(n)
        # Span 5 mopper features
        p_start[140:153] = 0.70
        p_end[140:153] = 0.62
        all_walk[140:153] = 0.20
        out = _refine_fixed_cam(
            [(2.0, 6.0), (7.0, 11.0), (14.0, 18.0), (21.0, 25.0), (28.0, 30.5)],
            frames,
            impacts,
            raw,
            smooth,
            wrists,
            n_core,
            p_start,
            p_end,
            all_walk,
            max_arms,
            pickup_bow,
            all_still,
            n / 5.0,
            1.0,
            0.7,
        )
        self.assertEqual(out, [(2.0, 11.0), (14.0, 18.0), (21.0, 25.0)])

    def test_extend_rear_view_tails_keeps_backcourt_smash_and_stops_on_turn(self):
        from rallycut.detect import _extend_rear_view_tails

        def pose_facing(x, h, facing_net=True):
            row = np.zeros(56, dtype=np.float32)
            row[:5] = [x, 320, 0.35 * h, h, 0.95]
            p = row[5:].reshape(17, 3)
            p[:, 2] = 0.95
            dx = 0.12 * h if facing_net else -0.12 * h
            p[5, :2] = [x - dx, 280]
            p[6, :2] = [x + dx, 280]
            return row

        # 100 frames (20s): rear-view court where near player faces net (med_h ~105).
        # Rally ends tentatively at 6.0s (frame 30), but player jumps at back court (h=220)
        # with impact at 6.4s (frame 32) and continues facing net at 7.4s (frame 37),
        # then turns to face camera at 8.0s (frame 40..42) -> stops cleanly around 8.0s.
        n = 100
        frames = [
            [pose_facing(320, 75 if i % 4 == 0 else 110, True)] for i in range(n)
        ]
        frames[31] = [pose_facing(310, 190, True)]
        frames[32] = [pose_facing(300, 230, True)]
        frames[33] = [pose_facing(310, 180, True)]
        for i in range(34, 40):
            frames[i] = [pose_facing(320, 82, True)]
        for i in range(40, 50):
            frames[i] = [pose_facing(320, 130, False)]
        impacts = np.zeros(n)
        impacts[15] = 0.90
        impacts[32] = 0.95
        impacts[37] = 0.85
        impacts[44] = 0.90  # post-turn adjacent-court impact must be ignored
        raw = np.full(n, 0.20)
        pickup_bow = np.zeros(n)
        out = _extend_rear_view_tails(
            [(2.0, 6.0)],
            frames,
            impacts,
            raw,
            pickup_bow,
            n / 5.0,
            imp_rate=0.04,
        )
        self.assertEqual(len(out), 1)
        self.assertGreaterEqual(out[0][1], 7.6)
        self.assertLessEqual(out[0][1], 8.2)

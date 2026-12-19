import io
import subprocess
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

from rallycut import media


class TestSeekRender(unittest.TestCase):
    def test_only_supported_sources_are_eligible(self):
        container = dict(format_name="mov,mp4", start_time="0.000000")
        video = dict(
            codec_name="hevc", codec_tag_string="hvc1", pix_fmt="yuv420p",
            width=1920, height=1080, start_time="0.000000",
            color_range="tv", chroma_location="left", color_space="bt709",
            color_transfer="bt709", color_primaries="bt709",
            side_data_list=[{"rotation": -180}],
        )
        for fps in (60, Fraction(60000, 1001)):
            self.assertTrue(media._can_seek_video(video, container, fps))
        self.assertFalse(media._can_seek_video(video, container, 30))
        for change in (
            dict(codec_name="h264"), dict(pix_fmt="yuv420p10le"),
            dict(start_time="0.100000"), dict(color_range="pc"),
            dict(color_primaries="bt2020"), dict(side_data_list=[{"rotation": 90}]),
            dict(sample_aspect_ratio="4:3"), dict(width=3840),
        ):
            with self.subTest(change=change):
                self.assertFalse(media._can_seek_video(video | change, container, 60))

    def test_short_gaps_and_dense_footage_stay_sequential(self):
        self.assertFalse(media._worth_seeking([(0, 120), (600, 660)], 60))
        self.assertFalse(media._worth_seeking([(0, 3000), (3900, 4500)], 60))
        self.assertFalse(media._worth_seeking([(0, 780), (2820, 3600)], 60))
        self.assertFalse(media._worth_seeking([(a, a + 30) for a in range(0, 3600, 120)], 60))
        self.assertFalse(media._worth_seeking([(0, 300), (1200, 1500)], 60))
        self.assertTrue(media._worth_seeking([(0, 300), (1300, 1600)], 60))

    def test_span_at_eof_avoids_a_late_retry(self):
        meta = dict(seek_video=True, duration=80.073333)
        self.assertFalse(media.use_seek_video(meta, [(67.65, 80.073)]))
        self.assertTrue(media.use_seek_video(meta, [(67.65, 79)]))

    def test_short_decode_is_rejected_even_on_success(self):
        with patch.object(subprocess, "Popen") as popen:
            proc = popen.return_value.__enter__.return_value
            proc.stderr = io.StringIO("frame=119\nprogress=end\n")
            proc.wait.return_value = 0
            self.assertFalse(media._pipe_span("in.mov", None, 60, 720, 840, None))

    def test_incomplete_seek_retries_without_replacing_existing_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "out.mp4"
            output.write_bytes(b"existing")

            def incomplete(video, frames, fps, audio_input, args, progress):
                Path(args[-1]).write_bytes(b"partial")
                return False

            def sequential(args, check):
                self.assertEqual(output.read_bytes(), b"existing")
                self.assertFalse(Path(args[-1]).exists())
                Path(args[-1]).write_bytes(b"complete")

            with (
                patch.object(media, "_filter_complex_file_flag", return_value="-/filter_complex"),
                patch.object(media, "_render_by_seek", side_effect=incomplete) as seek,
                patch.object(subprocess, "run", side_effect=sequential),
            ):
                media.render("in.mov", output, [(12, 14)], 60, False, seek_video=True)
            seek.assert_called_once()
            self.assertEqual(output.read_bytes(), b"complete")

    def test_fractional_fps_seek_matches_continuous_mp4(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "試合 1.mp4"
            dest = source.with_name("out.mp4")
            fps = Fraction(60000, 1001)
            # Drop frames near cut points to exercise the original VFR time grid.
            # Use the same frame layout as HEVC, with a portable x264 fixture.
            colors = "range=limited:color_primaries=bt709:color_trc=bt709:colorspace=bt709"
            subprocess.run([
                "ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                f"testsrc2=size=1920x1080:rate={fps}:duration=1.5",
                "-f", "lavfi", "-i", "sine=duration=1.5",
                "-vf", f"select='not(eq(n,38)+eq(n,76))',setsar=0,setparams={colors}",
                "-fps_mode", "vfr", "-c:v", "libx264", "-preset", "ultrafast",
                "-g", "15", "-color_primaries", "bt709", "-color_trc", "bt709",
                "-colorspace", "bt709", "-color_range", "tv", str(source),
            ], check=True)
            spans = [(0, 0.117), (0.635, 0.83), (1.249, 1.411)]
            media.render(source, dest, spans, fps, True)
            expected = dest.read_bytes()
            progress = []
            seek = media._render_by_seek

            def checked_seek(*args):
                self.assertTrue(seek(*args))
                return True

            with (
                patch.object(media, "_worth_seeking", return_value=True),
                patch.object(media, "_render_by_seek", side_effect=checked_seek) as render,
            ):
                media.render(
                    source, dest, spans, fps, True,
                    lambda a, b: progress.append((a, b)), seek_video=True,
                )
            render.assert_called_once()
            self.assertEqual(progress[-1][0], progress[-1][1])
            self.assertEqual(dest.read_bytes(), expected)

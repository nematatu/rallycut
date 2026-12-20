import contextlib
import io
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from rallycut import __main__ as cli
from rallycut import media, pose
from rallycut.detect import detect


class TestProcessing(unittest.TestCase):
    def test_automatic_decode_is_limited_to_heavy_hevc_on_apple_silicon(self):
        video = dict(codec="hevc", pix_fmt="yuv420p10le", width=1920, height=1080)
        with (
            patch.object(media.platform, "system", return_value="Darwin"),
            patch.object(media.platform, "machine", return_value="arm64") as machine,
        ):
            self.assertEqual(media.auto_decode_format(video), "yuv420p10le")
            self.assertIsNone(media.auto_decode_format(dict(video, codec="h264")))
            self.assertIsNone(media.auto_decode_format(dict(video, pix_fmt="yuv444p")))
            self.assertIsNone(media.auto_decode_format(dict(video, pix_fmt="yuv420p")))
            large = dict(video, pix_fmt="yuvj420p", width=3840, height=2160)
            self.assertEqual(media.auto_decode_format(large), "yuvj420p")
            machine.return_value = "x86_64"
            self.assertIsNone(media.auto_decode_format(large))

    def test_decode_restores_input_layout_without_changing_encoder(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "joined.mp4"
            filters = []

            def export(cmd, check):
                filters.append(Path(cmd[cmd.index("-/filter_complex") + 1]).read_text())
                Path(cmd[-1]).touch()

            with (
                patch.object(media, "_filter_complex_file_flag", return_value="-/filter_complex"),
                patch.object(subprocess, "run", side_effect=export) as run,
            ):
                media.render("video.mov", dest, [(0, 1)], 30, False, decode_format="yuv420p10le")
            cmd = run.call_args.args[0]
            self.assertLess(cmd.index("-hwaccel"), cmd.index("-i"))
            self.assertEqual(cmd[cmd.index("-c:v") + 1], "libx264")
            self.assertIn("setpts=N,format=yuv420p10le,", filters[0])

    def test_pose_normalization_across_frames(self):
        frames = np.random.default_rng(1).integers(
            256, size=(2, 640, 640, 3), dtype=np.uint8
        )
        inputs = []
        thumbnails = []

        def infer(outputs, feed):
            inputs.append(feed["image"].copy())
            return [np.zeros((1, 56, 1), dtype=np.float32)]

        with (
            patch.object(pose, "weights", return_value="model.onnx"),
            patch.object(pose.ort, "InferenceSession") as session,
            patch.object(subprocess, "Popen") as popen,
        ):
            session.return_value.get_inputs.return_value[0].name = "image"
            session.return_value.run.side_effect = infer
            proc = popen.return_value.__enter__.return_value
            proc.stdout = io.BytesIO(frames.tobytes())
            proc.wait.return_value = 0
            pose.extract("test.mp4", decode_format="yuv420p10le", thumbnails=thumbnails)
            cmd = popen.call_args.args[0]
            self.assertLess(cmd.index("-hwaccel"), cmd.index("-i"))
            self.assertIn("start_time=0,format=yuv420p10le,scale=", cmd[cmd.index("-vf") + 1])

        expected = frames.transpose(0, 3, 1, 2).astype(np.float32) / 255
        np.testing.assert_array_equal(np.concatenate(inputs), expected)
        tiles = frames[:, ::4, ::4].reshape(2, 20, 8, 20, 8, 3)
        expected_thumbs = tiles.mean(axis=(2, 4), dtype=np.float32).astype(np.uint8)
        np.testing.assert_array_equal(thumbnails, expected_thumbs)

    @unittest.skipUnless(shutil.which("ffmpeg"), "requires FFmpeg")
    def test_seek_matches_full_sampling_at_fractional_fps(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.mp4"
            subprocess.run([
                "ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                "testsrc2=size=160x90:rate=60000/1001:duration=4",
                "-c:v", "libx264", "-g", "60", str(path),
            ], check=True)
            cmd = [
                "ffmpeg", "-v", "error", "-i", str(path), "-vf",
                f"fps={pose.FPS}:start_time=0,scale=640:640",
                "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
            ]
            full = np.frombuffer(subprocess.check_output(cmd), np.uint8).reshape(-1, 640, 640, 3)
            selected = {3, 4, 5, 13, 14}
            sampled = dict(pose._sparse_frames(cmd, selected))
            self.assertEqual(set(sampled), selected)
            for index in selected:
                np.testing.assert_array_equal(sampled[index], full[index])

    def test_sparse_sample_windows_are_bounded_and_indexed(self):
        def read(cmd, stdout):
            start = round(float(cmd[cmd.index("-ss") + 1]) * pose.FPS)
            self.assertLess(cmd.index("-ss"), cmd.index("-i"))
            count = int(cmd[cmd.index("-frames:v") + 1])
            self.assertLessEqual(count, 3 * pose.FPS)
            raw = b"".join(bytes([i]) * (640 * 640 * 3) for i in range(start, start + count))
            return subprocess.CompletedProcess(cmd, 0, raw)

        selected = set(range(4, 22)) | {24, 46}
        with patch.object(subprocess, "run", side_effect=read) as run:
            frames = pose._sparse_frames(["ffmpeg", "-i", "input", "-"], selected)
            self.assertEqual([(i, rgb[0, 0, 0]) for i, rgb in frames], [(i, i) for i in sorted(selected)])
            self.assertEqual(run.call_count, 3)

    def test_short_seek_falls_back_to_full_decode_and_keeps_indices(self):
        with (
            patch.object(pose, "weights", return_value="model.onnx"),
            patch.object(pose.ort, "InferenceSession") as session,
            patch.object(subprocess, "Popen") as popen,
            patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, b"")),
            patch.object(pose, "people", return_value=["player"]),
        ):
            proc = popen.return_value.__enter__.return_value
            proc.stdout = io.BytesIO(bytes(3 * 640 * 640 * 3))
            proc.wait.return_value = 0
            result = pose.extract("test.mp4", inference_frames={1})
            self.assertEqual(result, [(), ["player"], ()])
            session.return_value.run.assert_called_once()

    def test_coreml_leaves_cpu_workers_for_decoding(self):
        with patch.object(pose.os, "cpu_count", return_value=8):
            coreml = pose._session_options(["CoreMLExecutionProvider", "CPUExecutionProvider"])
            cpu = pose._session_options(["CPUExecutionProvider"])
        self.assertEqual(coreml.intra_op_num_threads, 1)
        self.assertEqual(cpu.intra_op_num_threads, 4)

    def test_software_decode_disables_acceleration_at_both_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "match.mov"
            video.touch()
            meta = dict(duration=2, fps=30, width=1920, height=1080, audio=False, size_bytes=1)
            with (
                patch.object(sys, "argv", ["rallycut", str(video), "--software-decode", "-q"]),
                patch.object(cli, "probe_meta", return_value=meta),
                patch.object(cli, "auto_decode_format") as choose,
                patch.object(cli, "extract", return_value=[[]] * 10) as extract,
                patch.object(cli, "detect", return_value=[(0, 2)]),
                patch.object(cli, "render") as render,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(cli.main(), 0)
            choose.assert_not_called()
            self.assertIsNone(extract.call_args.kwargs["decode_format"])
            self.assertIsNone(render.call_args.kwargs["decode_format"])

    def test_reuse_fixed_camera_result(self):
        with patch("rallycut.detect.camera_clusters") as classify:
            self.assertEqual(detect([[]] * 50, np.zeros(50), 10, clusters=[]), [])
            classify.assert_not_called()

    def test_unavailable_encoder_fails_before_analysis(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "match.mp4"
            video.touch()
            argv = ["rallycut", str(video), "--encoder", "h264_videotoolbox"]
            with (
                patch.object(sys, "argv", argv),
                patch.object(cli, "probe_meta", return_value={}),
                patch.object(cli, "can_encode", return_value=False) as check,
                patch.object(cli, "extract") as extract,
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as error,
            ):
                cli.main()
            self.assertEqual(error.exception.code, 2)
            check.assert_called_once_with(video.resolve(), "h264_videotoolbox")
            extract.assert_not_called()

    def test_videotoolbox_export(self):
        # Inspect the command even on CI runners without Apple's encoder.
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "joined.mp4"
            with (
                patch.object(media, "_filter_complex_file_flag", return_value="-/filter_complex"),
                patch.object(subprocess, "run") as run,
            ):
                run.side_effect = lambda cmd, check: Path(cmd[-1]).touch()
                media.render("video.mov", dest, [(0, 1)], 30, True, encoder="h264_videotoolbox")
            cmd = run.call_args.args[0]
            self.assertEqual(cmd[cmd.index("-c:v") + 1], "h264_videotoolbox")
            self.assertEqual(cmd[cmd.index("-c:a") + 1], "aac")
            self.assertNotIn("-crf", cmd)
            self.assertNotIn("-preset", cmd)

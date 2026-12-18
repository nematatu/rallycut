import contextlib
import io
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
    def test_pose_normalization_across_frames(self):
        frames = np.random.default_rng(1).integers(
            256, size=(2, 640, 640, 3), dtype=np.uint8
        )
        inputs = []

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
            pose.extract("test.mp4")

        expected = frames.transpose(0, 3, 1, 2).astype(np.float32) / 255
        np.testing.assert_array_equal(np.concatenate(inputs), expected)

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

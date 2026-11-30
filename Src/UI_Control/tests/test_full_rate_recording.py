"""Recording always keeps every camera frame; the camera asks for 180 fps."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

UI_DIR = Path(__file__).resolve().parents[1]
os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ.setdefault("CONDA_PREFIX", sys.prefix)
sys.path.insert(0, str(UI_DIR.parents[1]))

import Src.UI_Control.main  # noqa: F401  (Qt/SDK DLL order)
from Src.cameras.settings import choose_frame_rate
from Src.cameras.video_control import Camera
from Src.common.file_utils import parse_yaml_config
from Src.paths import SRC_DIR


class FrameRateChoice(unittest.TestCase):
    def test_asks_for_180_and_falls_back_to_179(self):
        self.assertEqual(choose_frame_rate(180, 181.3), 180)
        self.assertEqual(choose_frame_rate(180, 180.0), 180)
        self.assertEqual(choose_frame_rate(180, 179.6), 179)
        self.assertEqual(choose_frame_rate(180, 150.4), 150)

    def test_both_camera_configs_request_180(self):
        for name in ("GH3_camera_config.yaml", "GH3_camera_config_2.yaml"):
            config = parse_yaml_config(str(SRC_DIR / "cameras" / "config" / name))
            self.assertEqual(config["acquisition_settings"]["fps"], 180)


class FakeCapture:
    """The capture thread's raw-frame interface, without a camera."""

    def __init__(self, pre_roll=3):
        self.raw_pre_frames = [self.pair(-i) for i in range(pre_roll)]
        self.raw_record = None
        self.camera1 = SimpleNamespace(get_fps=lambda: 180)

    @staticmethod
    def pair(value):
        return np.full((2, 2), value, np.uint8), np.full((2, 2), value, np.uint8)

    def start_raw_record(self):
        self.raw_record = list(self.raw_pre_frames)
        return self.raw_record

    def stop_raw_record(self):
        record, self.raw_record = self.raw_record, None
        return record

    def capture(self, count):
        for i in range(count):
            if self.raw_record is not None:
                self.raw_record.append(self.pair(i))


class CameraRecording(unittest.TestCase):
    def setUp(self):
        self.camera = Camera()
        self.capture = FakeCapture()
        self.camera.video_thread = self.capture
        self.camera.is_opened = True

    def test_display_frames_are_not_recorded(self):
        self.assertFalse(hasattr(self.camera, "pre_frames"))
        self.assertFalse(hasattr(self.camera, "full_rate_recording"))
        frame = np.zeros((2, 2, 3), np.uint8)
        for _ in range(12):
            self.camera.buffer_frame(frame, frame)
        self.assertEqual(self.camera.frame_buffer.qsize(), 2)  # every 6th display frame
        self.assertIsNone(self.camera.record_frames)

    def test_auto_recording_keeps_every_raw_frame_after_the_pre_roll(self):
        times = iter([100.0, 102.0])
        with patch("Src.cameras.video_control.time.time", lambda: next(times)):
            self.camera.start_auto_recording()
            self.capture.capture(360)
            frames, fps = self.camera.stop_auto_recording()
        self.assertEqual(len(frames), 3 + 360)
        self.assertEqual(fps, 180)
        self.assertIsNone(self.capture.raw_record)

    def test_manual_recording_is_full_rate_and_returns_frames_on_stop(self):
        times = iter([10.0, 10.5, 11.0])
        with patch("Src.cameras.video_control.time.time", lambda: next(times)):
            self.assertTrue(self.camera.startRecording("cf.mp4", "cs.mp4"))
            self.assertTrue(self.camera.is_recording)
            self.assertFalse(self.camera.startRecording("x.mp4", "y.mp4"))
            self.capture.capture(180)
            self.assertAlmostEqual(self.camera.manual_record_seconds(), .5)
            frames, fps = self.camera.stop_recording()
        self.assertFalse(self.camera.manual_recording)
        self.assertEqual(len(frames), 3 + 180)
        self.assertEqual(fps, 180)
        self.assertEqual(self.camera.stop_recording(), ([], 0.0))

    def test_manual_recording_fps_excludes_the_pre_roll(self):
        times = iter([10.0, 11.0])
        with patch("Src.cameras.video_control.time.time", lambda: next(times)):
            self.camera.startRecording("cf.mp4", "cs.mp4")
            self.capture.capture(179)
            frames, fps = self.camera.stop_recording()
        self.assertEqual(len(frames), 3 + 179)
        self.assertEqual(fps, 179)

    def test_recording_needs_an_open_camera(self):
        self.camera.video_thread = None
        self.assertFalse(self.camera.startRecording("cf.mp4", "cs.mp4"))
        self.assertFalse(self.camera.is_recording)


if __name__ == "__main__":
    unittest.main()

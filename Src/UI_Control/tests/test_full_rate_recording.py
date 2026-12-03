"""Recording keeps every camera frame; a pitch is cut from the last 540 frames plus 60 more."""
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
from Src.cameras.video_threads import (RawFrameBuffer, PRE_TRIGGER_FRAMES, POST_TRIGGER_FRAMES,
                                       PITCH_CLIP_FRAMES, MANUAL_PRE_FRAMES)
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
    """The capture thread's raw-frame buffer, fed by hand with a fake clock."""

    def __init__(self, pre_roll=3, fps=180.):
        self.t, self.fps, self.index = 0., fps, 0
        self.raw = RawFrameBuffer(PRE_TRIGGER_FRAMES, clock=lambda: self.t)
        self.camera1 = self.camera2 = SimpleNamespace(get_fps=lambda: 180)
        self.capture(pre_roll)

    @staticmethod
    def pair(value):
        return np.full((2, 2), value, np.int32), np.full((2, 2), value, np.int32)

    def capture(self, count):
        for _ in range(count):
            self.raw.add(self.pair(self.index))
            self.index += 1
            self.t += 1 / self.fps


def numbers(frames):
    return [int(cf[0, 0]) for cf, _ in frames]


class RingBuffer(unittest.TestCase):
    def test_keeps_only_the_newest_540_frames(self):
        capture = FakeCapture(pre_roll=1000)
        self.assertEqual(len(capture.raw.recent), PRE_TRIGGER_FRAMES)
        self.assertEqual((PRE_TRIGGER_FRAMES, POST_TRIGGER_FRAMES, PITCH_CLIP_FRAMES), (540, 60, 600))
        capture.raw.start(10)
        self.assertEqual(numbers(capture.raw.stop()[0]), list(range(990, 1000)))
        self.assertEqual(capture.raw.stop(), ([], []))  # stopping twice is harmless


class CameraRecording(unittest.TestCase):
    def setUp(self):
        self.camera = Camera()
        self.capture = FakeCapture()
        self.camera.video_thread = self.capture
        self.camera.is_opened = True

    def test_display_frames_are_not_recorded(self):
        self.assertFalse(hasattr(self.camera, "pre_frames"))
        self.assertFalse(hasattr(self.camera, "full_rate_recording"))
        frames = [np.full((2, 2, 3), i, np.uint8) for i in range(12)]
        for frame in frames:
            self.camera.buffer_frame(frame, frame)
        # Every 2nd display frame (about 30 fps), and only the newest pair is kept, so a
        # slow pose model drops old frames instead of falling further behind.
        self.assertEqual(self.camera.frame_buffer.qsize(), 1)
        front, side = self.camera.take_latest_frames()
        self.assertIs(front, frames[11])
        self.assertIs(side, frames[11])
        self.assertIsNone(self.camera.take_latest_frames())  # never blocks when empty
        self.assertEqual(self.camera.recorded_frame_count(), 0)

    def test_a_pitch_is_the_last_540_frames_and_60_more(self):
        self.capture.capture(997)  # 1000 frames so far
        first = self.camera.start_auto_recording()
        # The folder is named after the clip's first frame, 3 s before the trigger.
        raw = self.capture.raw
        self.assertAlmostEqual(first, raw._wall_offset + 460 / 180)
        self.assertAlmostEqual(raw._wall_offset + self.capture.t - first, 540 / 180)
        self.capture.capture(59)
        self.assertFalse(self.camera.auto_record_complete())
        self.capture.capture(1)
        self.assertTrue(self.camera.auto_record_complete())
        self.capture.capture(30)  # the UI notices a little late; these are not kept
        frames, fps = self.camera.stop_auto_recording()
        self.assertEqual(numbers(frames), list(range(460, 1060)))
        self.assertAlmostEqual(fps, 180, places=6)
        self.assertFalse(self.camera.is_auto_recording)

    def test_fps_comes_from_frame_times(self):
        self.capture.fps = 179.
        self.capture.capture(600)
        self.camera.start_auto_recording()
        self.capture.capture(60)
        frames, fps = self.camera.stop_auto_recording()
        self.assertEqual(len(frames), 600)
        self.assertAlmostEqual(fps, 179, places=3)

    def test_soon_after_opening_the_clip_still_reaches_600(self):
        self.camera.start_auto_recording()  # only 3 frames buffered
        self.capture.capture(600)
        frames, _ = self.camera.stop_auto_recording()
        self.assertEqual(numbers(frames), list(range(0, 600)))

    def test_manual_recording_brings_0_75_s_and_returns_frames_on_stop(self):
        self.capture.capture(997)
        times = iter([10.0, 10.5])
        with patch("Src.cameras.video_control.time.time", lambda: next(times)):
            self.assertTrue(self.camera.startRecording("cf.mp4", "cs.mp4"))
            self.assertTrue(self.camera.is_recording)
            self.assertFalse(self.camera.startRecording("x.mp4", "y.mp4"))
            self.capture.capture(180)
            self.assertAlmostEqual(self.camera.manual_record_seconds(), .5)
            frames, fps = self.camera.stop_recording()
        self.assertFalse(self.camera.manual_recording)
        self.assertEqual(len(frames), MANUAL_PRE_FRAMES + 180)
        self.assertEqual(numbers(frames)[0], 1000 - MANUAL_PRE_FRAMES)
        self.assertAlmostEqual(fps, 180, places=6)
        self.assertEqual(self.camera.stop_recording(), ([], 0.0))

    def test_recording_needs_an_open_camera(self):
        self.camera.video_thread = None
        self.assertFalse(self.camera.startRecording("cf.mp4", "cs.mp4"))
        self.assertFalse(self.camera.is_recording)
        self.assertIsNone(self.camera.start_auto_recording())


class PitchTrigger(unittest.TestCase):
    """The 2D tab records when the arm comes down, named after the clip's first frame."""

    @classmethod
    def setUpClass(cls):
        from unittest.mock import Mock
        from PyQt5.QtWidgets import QApplication
        import Src.UI_Control.widgets.pitch_widget as pitch_widget
        cls.app = QApplication.instance() or QApplication([])
        cls.module, cls.Mock = pitch_widget, Mock

    def setUp(self):
        old = os.getcwd()
        os.chdir(UI_DIR)
        self.addCleanup(os.chdir, old)
        with patch.object(self.module.PosePitchTabControl, "load_video_list"):
            self.tab = self.module.PosePitchTabControl(SimpleNamespace(setImageSize=self.Mock()))
        self.addCleanup(self.tab.deleteLater)
        self.capture = FakeCapture(pre_roll=1000)
        self.tab.camera.video_thread = self.capture
        self.tab.camera.is_opened = True
        self.tab._prepare_recording_paths = self.Mock()

    def signal(self, name):
        self.tab.pose_estimater_2.person_id = 0
        with patch.object(self.tab.pose_estimater_2, "getPersonDf", return_value=np.zeros((26, 4))), \
                patch.object(self.tab.pitching_analyzer, "process", return_value=name):
            self.tab.pitherAnaylze()

    def test_knee_up_no_longer_records_and_pitched_does(self):
        self.signal("START")
        self.assertFalse(self.tab.is_auto_recording)
        self.signal("PITCHED")
        self.assertTrue(self.tab.is_auto_recording)
        (start_time,), _ = self.tab._prepare_recording_paths.call_args
        from datetime import datetime
        self.assertEqual(start_time, datetime.fromtimestamp(self.capture.raw.first_wall_time()))
        self.signal("STOP")  # the analyzer returning to idle does not cut the clip short
        self.assertTrue(self.tab.is_auto_recording)


if __name__ == "__main__":
    unittest.main()

"""Recording keeps every camera frame; a pitch is cut from the last 540 frames plus 60 more."""
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
from PyQt5.QtCore import Qt

import numpy as np

UI_DIR = Path(__file__).resolve().parents[1]
os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ.setdefault("CONDA_PREFIX", sys.prefix)
sys.path.insert(0, str(UI_DIR.parents[1]))

import Src.UI_Control.main  # noqa: F401  (Qt/SDK DLL order)
from Src.cameras import manual_recording
from Src.cameras.settings import choose_frame_rate
from Src.cameras.video_control import Camera
from Src.cameras.video_threads import (RawFrameBuffer, VideoCaptureThread, PRE_TRIGGER_FRAMES,
                                       POST_TRIGGER_FRAMES, PITCH_CLIP_FRAMES, MANUAL_PRE_FRAMES)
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

    def __init__(self, pre_roll=3, fps=180., bayer=False):
        self.t, self.fps, self.index, self.bayer = 0., fps, 0, bayer
        self.raw = RawFrameBuffer(PRE_TRIGGER_FRAMES, clock=lambda: self.t)
        self.camera1 = self.camera2 = SimpleNamespace(get_fps=lambda: 180)
        self.frame_ready = SimpleNamespace(disconnect=lambda: None)
        self.stop_capture = self.wait = self.deleteLater = lambda: None
        self.capture(pre_roll)

    def pair(self, value):
        if self.bayer:  # small raw Bayer images that a video can be written from
            return np.full((48, 64), value % 256, np.uint8), np.full((48, 64), 255 - value % 256, np.uint8)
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

    def test_a_recording_is_taken_in_parts_and_only_by_its_own_session(self):
        capture = FakeCapture(pre_roll=100)
        first = capture.raw.start(5)
        frames, times = capture.raw.drain(first)
        self.assertEqual(numbers(frames), list(range(95, 100)))
        self.assertEqual(len(times), 5)
        capture.capture(3)
        self.assertEqual(numbers(capture.raw.drain(first)[0]), [100, 101, 102])
        self.assertEqual(capture.raw.drain(first), ([], []))  # nothing new yet
        capture.raw.stop()
        second = capture.raw.start(0)
        capture.capture(2)
        self.assertEqual(capture.raw.drain(first), ([], []))  # an old recording's writer gets nothing
        self.assertEqual(capture.raw.stop(first), ([], []))   # and cannot stop the new one
        self.assertEqual(numbers(capture.raw.stop(second)[0]), [103, 104])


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

    def test_recording_needs_an_open_camera(self):
        self.camera.video_thread = None
        self.assertFalse(self.camera.startRecording("cf.mp4", "cs.mp4"))
        self.assertFalse(self.camera.is_recording)
        self.assertIsNone(self.camera.start_auto_recording())


def wait_until(condition, timeout=20.0):
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("timed out")
        time.sleep(0.01)


class ManualRecording(unittest.TestCase):
    """The 錄影 button: no length limit; frames go to disk while recording, videos after."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = temp.name
        self.paths = (os.path.join(self.folder, "CF_x.mp4"), os.path.join(self.folder, "CS_x.mp4"))
        self.camera = Camera()
        self.capture = FakeCapture(pre_roll=1000, bayer=True)
        self.camera.video_thread = self.capture
        self.camera.is_opened = True
        self.addCleanup(self.finish)

    def finish(self):
        recorder = self.camera.recorder
        self.camera.stop_recording()
        if recorder is not None:
            self.assertTrue(recorder.wait(30000))

    def video(self, path):
        video = cv2.VideoCapture(path)
        try:
            return int(video.get(cv2.CAP_PROP_FRAME_COUNT)), video.get(cv2.CAP_PROP_FPS)
        finally:
            video.release()

    def test_frames_reach_the_disk_while_recording_and_become_videos_after_the_stop(self):
        self.assertTrue(self.camera.startRecording(*self.paths))
        self.assertTrue(self.camera.is_recording)
        self.assertFalse(self.camera.startRecording(*self.paths))  # one at a time
        recorder = self.camera.recorder
        saved = []
        recorder.saved.connect(lambda *args: saved.append(args), Qt.DirectConnection)
        for _ in range(4):  # 4 seconds at 180 fps
            self.capture.capture(180)
        wait_until(lambda: recorder.frames == MANUAL_PRE_FRAMES + 720)
        self.assertTrue(os.path.exists(self.paths[0] + manual_recording.SPOOL_SUFFIX))
        self.assertEqual(len(self.capture.raw), 0)  # moved out of memory
        self.assertIs(self.camera.stop_recording(), recorder)
        self.assertIsNone(self.camera.stop_recording())
        self.assertFalse(self.camera.manual_recording)
        self.assertTrue(recorder.wait(30000))
        self.assertEqual(recorder.phase, "saved")
        [(front, side, frames, fps)] = saved
        self.assertEqual((front, side, frames), (*self.paths, MANUAL_PRE_FRAMES + 720))
        self.assertAlmostEqual(fps, 180, places=6)  # from the frames' capture times
        for path in self.paths:
            count, fps = self.video(path)
            self.assertEqual(count, MANUAL_PRE_FRAMES + 720)
            self.assertAlmostEqual(fps, 180, places=0)
            self.assertFalse(os.path.exists(path + manual_recording.SPOOL_SUFFIX))
        self.assertEqual(recorder.percent, 100)

    def test_the_stop_keeps_the_frames_not_yet_on_disk(self):
        self.assertTrue(self.camera.startRecording(*self.paths))
        recorder = self.camera.recorder
        self.capture.capture(50)
        self.camera.stop_recording()  # at once: the last frames come from the stop itself
        self.capture.capture(50)       # after the stop: not part of it
        self.assertTrue(recorder.wait(30000))
        self.assertEqual(recorder.frames, MANUAL_PRE_FRAMES + 50)
        self.assertEqual(self.video(self.paths[1])[0], MANUAL_PRE_FRAMES + 50)

    def test_a_nearly_full_disk_refuses_to_start(self):
        full = SimpleNamespace(free=manual_recording.MIN_FREE_BYTES - 1)
        with patch.object(manual_recording.shutil, "disk_usage", return_value=full):
            self.assertFalse(self.camera.startRecording(*self.paths))
        self.assertIn("空間不足", self.camera.record_error)
        self.assertFalse(self.camera.is_recording)

    def test_a_disk_too_slow_stops_the_recording_and_keeps_what_it_has(self):
        with patch.object(manual_recording, "MAX_BACKLOG_FRAMES", 100):
            self.assertTrue(self.camera.startRecording(*self.paths))  # 135 frames already waiting
            recorder = self.camera.recorder
            wait_until(lambda: recorder.phase != "recording")
        self.assertIn("跟不上", self.camera.manual_record_problem())
        self.capture.capture(10)  # no longer recorded
        self.assertIs(self.camera.stop_recording(), recorder)
        self.assertTrue(recorder.wait(30000))
        self.assertEqual((recorder.phase, recorder.frames), ("saved", MANUAL_PRE_FRAMES))

    def test_closing_the_camera_ends_the_recording_and_writes_it(self):
        self.assertTrue(self.camera.startRecording(*self.paths))
        recorder = self.camera.recorder
        self.capture.capture(20)
        self.camera.close_camera()
        self.assertIsNone(self.camera.video_thread)
        self.assertFalse(self.camera.manual_recording)
        self.assertTrue(recorder.wait(30000))
        self.assertEqual((recorder.phase, recorder.frames), ("saved", MANUAL_PRE_FRAMES + 20))

    def test_the_caller_connects_before_the_recording_starts(self):
        running = []
        self.assertTrue(self.camera.startRecording(
            *self.paths, on_ready=lambda recorder: running.append(recorder.isRunning())))
        self.assertEqual(running, [False])  # so not even an early failure is missed

    def test_a_disk_filling_up_keeps_what_fits_and_leaves_room_for_the_videos(self):
        pair_bytes = 2 * 48 * 64
        limit = MANUAL_PRE_FRAMES + 40  # pairs the disk has room for

        def free(folder):
            recorder = self.camera.recorder
            written = recorder.frames if recorder is not None else 0
            return manual_recording.RESERVE_BYTES + (limit - written) * pair_bytes + 10 ** 10 * (recorder is None)

        with patch.object(manual_recording, "free_bytes", side_effect=free):
            self.assertTrue(self.camera.startRecording(*self.paths))
            recorder = self.camera.recorder
            self.capture.capture(100)
            wait_until(lambda: recorder.phase != "recording")
        self.assertIn("空間不足", self.camera.manual_record_problem())
        self.assertFalse(self.camera.manual_record_failed())
        self.assertIs(self.camera.stop_recording(), recorder)
        self.assertTrue(recorder.wait(30000))
        self.assertEqual((recorder.phase, recorder.frames), ("saved", limit))
        self.assertEqual(self.video(self.paths[0])[0], limit)
        self.assertEqual(len(self.capture.raw), 0)  # the rest freed, not kept in memory

    def test_a_failed_write_keeps_the_whole_pairs_before_it(self):
        import builtins
        real_open = builtins.open

        class FillsUp:
            """A raw file whose disk is full after `room` frames."""
            def __init__(self, file, room):
                self.file, self.room = file, room

            def write(self, data):
                if self.room == 0:
                    raise OSError(28, "No space left on device")
                self.room -= 1
                return self.file.write(data)

            def close(self):
                self.file.close()

        def fake_open(path, mode="r", *args, **kwargs):
            file = real_open(path, mode, *args, **kwargs)
            if "w" in mode and str(path).startswith(self.paths[0]):
                return FillsUp(file, MANUAL_PRE_FRAMES + 20)  # front: 20 pairs after the pre-roll
            return file

        with patch.object(manual_recording, "open", fake_open, create=True):
            self.assertTrue(self.camera.startRecording(*self.paths))
            recorder = self.camera.recorder
            self.capture.capture(60)
            wait_until(lambda: recorder.phase != "recording")
            self.camera.stop_recording()
            self.assertTrue(recorder.wait(30000))
        self.assertEqual((recorder.phase, recorder.frames), ("saved", MANUAL_PRE_FRAMES + 20))
        self.assertIn("空間不足", recorder.problem)
        for path in self.paths:
            self.assertEqual(self.video(path)[0], MANUAL_PRE_FRAMES + 20)


class RecorderStops(unittest.TestCase):
    """The user's stop and a stop by the recorder itself (disk too slow) can come together:
    whichever takes the last frames, they are written once."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.paths = (os.path.join(temp.name, "CF_x.mp4"), os.path.join(temp.name, "CS_x.mp4"))
        self.capture = FakeCapture(pre_roll=10, bayer=True)

    def recorder(self):
        session = self.capture.raw.start(5)
        self.capture.capture(5)  # 10 pairs, none on disk yet
        return manual_recording.ManualRecorder(self.capture.raw, session, *self.paths)

    def test_the_users_stop_first(self):
        recorder = self.recorder()
        recorder.end()
        recorder._take_rest("硬碟寫入速度跟不上")  # the recorder's own stop finds it stopped
        recorder.run()  # here, not as a thread
        self.assertEqual((recorder.phase, recorder.frames), ("saved", 10))

    def test_the_recorders_stop_first(self):
        recorder = self.recorder()
        recorder._take_rest("硬碟寫入速度跟不上")
        recorder.end()
        recorder.run()
        self.assertEqual((recorder.phase, recorder.frames), ("saved", 10))
        self.assertIn("跟不上", recorder.problem)


class LeftoverSpools(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def test_raw_files_of_unfinished_recordings_are_removed(self):
        pitch = self.folder / "TSG" / "20261210" / "UnNamed" / "20261210_1000_P01"
        pitch.mkdir(parents=True)
        spool = pitch / ("CF_x.mp4" + manual_recording.SPOOL_SUFFIX)
        spool.write_bytes(b"\0" * 1000)
        keep = [pitch / "CF_x.mp4", pitch / "notes.frames"]
        for path in keep:
            path.write_bytes(b"video")
        self.assertEqual(manual_recording.remove_leftover_spools([self.folder]), (1, 1000))
        self.assertFalse(spool.exists())
        self.assertTrue(all(path.exists() for path in keep))
        self.assertEqual(manual_recording.remove_leftover_spools([self.folder / "missing"]), (0, 0))

    @unittest.skipUnless(os.name == "nt", "an open file cannot be deleted only on Windows")
    def test_a_recording_still_writing_is_left_alone(self):
        spool = self.folder / ("CS_x.mp4" + manual_recording.SPOOL_SUFFIX)
        with open(spool, "wb") as file:
            file.write(b"\0" * 10)
            self.assertEqual(manual_recording.remove_leftover_spools([self.folder]), (0, 0))
        self.assertTrue(spool.exists())

    def test_free_space_is_read_where_the_folder_will_be(self):
        full = SimpleNamespace(free=10 ** 12)
        with patch.object(manual_recording.shutil, "disk_usage", return_value=full) as usage:
            self.assertEqual(manual_recording.free_space_problem(self.folder / "new" / "P01"), "")
        usage.assert_called_once_with(str(self.folder))


class CaptureFailures(unittest.TestCase):
    """One incomplete image pair is skipped; only seconds without images end the capture."""

    def thread(self, grab):
        from PyQt5.QtCore import QThread
        thread = VideoCaptureThread.__new__(VideoCaptureThread)
        QThread.__init__(thread)
        thread.cameras = SimpleNamespace(release=lambda: None, get_grayscale_images=grab)
        thread.keep_raw, thread.raw, thread.rate = True, RawFrameBuffer(10), SimpleNamespace(tick=lambda: None)
        thread.running, thread.failure, thread.dropped = True, "", 0
        return thread

    def test_a_few_failed_grabs_are_skipped(self):
        frame = np.zeros((4, 4), np.uint8)
        results = iter([True, False, False, True, True])

        def grab():
            ok = next(results, None)
            if ok is None:
                thread.running = False
                ok = True
            return (True, frame, frame) if ok else (False, None, None)
        thread = self.thread(grab)
        thread.run()
        self.assertEqual((thread.dropped, thread.failure, len(thread.raw.recent)), (2, "", 4))

    def test_seconds_without_images_end_it_with_a_reason(self):
        thread = self.thread(lambda: (False, None, None))
        failures = []
        thread.failed.connect(failures.append, Qt.DirectConnection)
        with patch.object(VideoCaptureThread, "FAIL_AFTER_S", 0.05):
            thread.run()
        self.assertIn("沒有送出完整畫面", thread.failure)
        self.assertEqual(failures, [thread.failure])

    def test_a_camera_that_restarted_alone_ends_it(self):
        # A timed-out grab restarts that camera's acquisition, not the other's: pairs after it
        # could be frames apart, so the capture ends and reconnecting starts both together.
        frame = np.zeros((4, 4), np.uint8)
        state = {"restarts": 0, "grabs": 0}

        def grab():
            state["grabs"] += 1
            if state["grabs"] == 3:
                state["restarts"] += 1
                return False, None, None
            return True, frame, frame
        thread = self.thread(grab)
        thread.cameras.restarts = lambda: state["restarts"]
        thread.run()
        self.assertIn("不再同步", thread.failure)
        self.assertEqual((state["grabs"], thread.dropped, len(thread.raw.recent)), (3, 1, 2))

    def test_a_camera_error_ends_it_with_a_reason(self):
        def unplugged():
            raise RuntimeError("Spinnaker: device removed")
        thread = self.thread(unplugged)
        thread.run()
        self.assertIn("device removed", thread.failure)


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

    def test_the_pitcher_is_selected_once_someone_is_seen_without_toggling_every_frame(self):
        import pandas as pd
        tab, toggles = self.tab, []
        tab.ui.selectCheckBox.stateChanged.connect(toggles.append)
        tab.pose_estimater_2.pre_person_df = pd.DataFrame()
        for _ in range(5):  # live frames with nobody in view
            tab._select_pitcher()
        self.assertTrue(tab.ui.showSkeletonCheckBox.isChecked())
        self.assertEqual(toggles, [])
        self.assertIsNone(tab.pose_estimater_2.person_id)
        tab.pose_estimater_2.pre_person_df = pd.DataFrame([
            {'person_id': 3, 'bbox': [0, 0, 50, 100]}, {'person_id': 7, 'bbox': [0, 0, 10, 10]}])
        tab._select_pitcher()
        self.assertEqual(tab.pose_estimater_2.person_id, 3)  # the biggest person
        self.assertEqual(toggles, [2])


if __name__ == "__main__":
    unittest.main()

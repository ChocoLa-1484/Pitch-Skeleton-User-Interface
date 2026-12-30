"""Coarse-to-fine pose scheduling for high-frame-rate clips."""
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

UI_DIR = Path(__file__).resolve().parents[1]
os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ.setdefault("CONDA_PREFIX", sys.prefix)
sys.path.insert(0, str(UI_DIR.parents[1]))

from Src.analysis.coarse_fine import coarse_step, coarse_events, dense_window
from Src.analysis.pitch_events import detect_pitch_events, PitchEvents
from Src.UI_Control.tests.test_pitch_events import ARM, delivery, pitch_rows, pose_table

LEAD, TAIL = 90, 90


def high_rate_rows(factor=3):
    """The 60 fps synthetic pitch held for ``factor`` frames each, with still
    frames before and after, as a 180 fps clip."""
    base = pitch_rows()
    poses = [base[0]['keypoints']] * LEAD
    for row in base:
        poses += [row['keypoints']] * factor
    poses += [base[-1]['keypoints']] * TAIL
    return poses


class CoarseFineRules(unittest.TestCase):
    def test_step_targets_about_60_fps(self):
        self.assertEqual([coarse_step(f) for f in (30, 68, 90, 120, 179, 240)], [1, 1, 2, 2, 3, 4])
        for bad in (None, 0, -5, float('nan'), 'x'):
            self.assertEqual(coarse_step(bad), 1)

    def test_coarse_events_use_original_frame_numbers(self):
        poses = high_rate_rows()
        df = pd.DataFrame([{'frame_number': i, 'person_id': 1, 'keypoints': p} for i, p in enumerate(poses)])
        events = coarse_events(df, 180, 3)
        self.assertEqual((events.fc, events.mer, events.br), (LEAD + 30, LEAD + 45, LEAD + 51))

    def test_dense_frames_hold_the_release_of_an_arm_the_head_hides(self):
        # The coarse pass sees every third frame. Taking the raised arm for the release put
        # the dense frames before the real one, so the fine pass could not find it either.
        p = delivery()
        p[:, 16, 0] += np.interp(np.arange(150), [85, 104], [0., 360.])  # pivot foot steps past
        p[94:108, ARM, 2] = .3
        for hand in ('right', 'left'):
            df = pose_table(p, hand)
            first, last = dense_window(coarse_events(df, 180, 3, hand), 180, 150)
            exact = detect_pitch_events(df, 180, hand)
            self.assertLessEqual(first, exact.fc)
            self.assertGreaterEqual(last, 108)
            scanned = df[(df.frame_number % 3 == 0) | df.frame_number.between(first, last)]
            events = detect_pitch_events(scanned, 180, hand)
            self.assertEqual((events.fc, events.mer, events.br), (exact.fc, exact.mer, exact.br))

    def test_window_spans_contact_to_after_release(self):
        events = PitchEvents(fc=300, mer=330, br=340)
        self.assertEqual(dense_window(events, 180, 1000), (255, 367))
        self.assertEqual(dense_window(PitchEvents(mer=330, br=340), 180, 1000), (222, 367))
        self.assertEqual(dense_window(PitchEvents(fc=20, mer=40, br=995), 180, 1000), (0, 999))
        self.assertIsNone(dense_window(PitchEvents(fc=20), 180, 1000))


class CoarseFineScan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_cwd = os.getcwd()
        os.chdir(UI_DIR)
        cls.addClassCleanup(os.chdir, cls.old_cwd)
        import Src.UI_Control.main  # noqa: F401  (Qt/SDK DLL order)
        from PyQt5.QtWidgets import QApplication
        import Src.UI_Control.widgets.pitch_widget as pitch_widget
        cls.module = pitch_widget
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        with patch.object(self.module.PosePitchTabControl, 'load_video_list'):
            self.tab = self.module.PosePitchTabControl(SimpleNamespace(setImageSize=Mock()))
        self.addCleanup(self.close_tab)
        self.poses = high_rate_rows()
        loader = self.tab.video_loader
        loader.video_fps = 180.
        loader.total_frames = len(self.poses)
        loader.video_frames = [np.zeros((4, 4, 3), np.uint8)] * len(self.poses)
        loader.video_frames_2 = [np.zeros((4, 4, 3), np.uint8)] * len(self.poses)
        self.calls = []
        estimator = self.tab.pose_estimater_2

        def fake_detect(image, frame_num, is_video=True):
            if frame_num in estimator.processed_frames:
                return
            self.calls.append(frame_num)
            estimator.person_data.append({'frame_number': frame_num, 'person_id': 1,
                                          'bbox': [0, 0, 1, 1], 'keypoints': self.poses[frame_num]})
            estimator.person_df = pd.DataFrame(estimator.person_data)
            estimator.processed_frames.add(frame_num)
            estimator.pose_revision += 1
        estimator.detectKpt = fake_detect
        self.tab.single_video_scan_running = True

    def close_tab(self):
        self.tab.single_video_scan_running = False
        self.tab.timer.stop()
        self.tab.close()
        self.tab.deleteLater()
        self.app.processEvents()

    def test_high_rate_scan_infers_fewer_frames_and_finds_the_same_events(self):
        total = len(self.poses)
        self.assertEqual(self.tab._scan_side_poses(total), total - 1)
        estimator = self.tab.pose_estimater_2
        inferred = sorted(estimator.processed_frames)
        self.assertLess(len(inferred), total)
        # The fine pass is the final run of consecutive frames, coarse frames
        # inside it included (inferred a second time, in order).
        end = self.calls[-1]
        start = end
        while self.calls[-(end - start + 2)] == start - 1:
            start -= 1
        self.assertLess(start, end)
        self.assertTrue(any(f % 3 == 0 for f in range(start, end + 1)))
        self.assertEqual(inferred, sorted(set(range(0, total, 3)) | set(range(start, end + 1))))
        full = pd.DataFrame([{'frame_number': i, 'person_id': 1, 'keypoints': p}
                             for i, p in enumerate(self.poses)])
        expected = detect_pitch_events(full, 180.)
        got = detect_pitch_events(estimator.person_df, 180.)
        self.assertEqual((got.fc, got.mer, got.br), (expected.fc, expected.mer, expected.br))
        self.assertEqual(self.tab.image_drawer_2.pose_gap_fill, 2)
        self.assertEqual(sorted(self.tab.pose_analyzer_2.processed_frames), inferred)

    def wait_for(self, condition, timeout=20):
        deadline = time.monotonic() + timeout
        while not condition():
            self.assertLess(time.monotonic(), deadline, "background analysis did not finish")
            self.app.processEvents()
            time.sleep(.01)

    def test_recorded_pitch_is_scanned_in_a_worker_then_played_without_inference(self):
        self.tab.single_video_scan_running = False
        self.tab.is_auto_recorded_video = True
        estimator = self.tab.pose_estimater_2
        threads = []
        detect = estimator.detectKpt

        def detect_in_worker(*args, **kwargs):
            threads.append(threading.current_thread())
            detect(*args, **kwargs)
        estimator.detectKpt = detect_in_worker
        with patch.object(self.tab, 'playBtnClicked') as play, \
                patch.object(self.tab, '_mirror_single_video_analysis') as mirror, \
                patch.object(self.tab, '_complete_video_analysis') as complete:
            self.tab.scan_recorded_pitch()
            self.assertTrue(self.tab.single_video_scan_running)
            self.assertFalse(self.tab.ui.playBtn.isEnabled())
            self.wait_for(lambda: not self.tab.single_video_scan_running)
        self.assertNotIn(threading.main_thread(), threads)
        self.assertLess(len(self.calls), len(self.poses))
        self.assertTrue(self.tab._poses_prescanned)
        self.assertFalse(self.tab.ui.skeletonVideoCheckBox.isChecked())
        self.assertIsNotNone(self.tab.wrist_speed_frame)
        mirror.assert_not_called()
        complete.assert_not_called()  # the pitch ends with its replay
        play.assert_called_once()
        self.assertFalse(self.tab.single_video_scan_running)
        # Playback must not turn per-frame inference back on.
        self.tab.is_play = False
        self.tab.video_loader.video_name = self.tab.video_loader.video_name_2 = 'clip'
        self.tab.video_loader.is_loading = False
        inferred = len(self.calls)
        with patch.object(self.tab, 'playFrame'):
            self.tab.playBtnClicked()
        self.assertFalse(self.tab.ui.skeletonVideoCheckBox.isChecked())
        self.tab.ui.frameSlider.setValue(7)  # a frame the coarse pass skipped
        self.assertEqual(len(self.calls), inferred)
        self.assertLess(len(estimator.processed_frames), len(self.poses))

    def test_stopped_recording_is_analysed_from_memory_while_it_is_written(self):
        """No file is read back: the raw frames go straight to the analysis."""
        self.tab.single_video_scan_running = False
        self.tab.video_loader.reset()
        folder = tempfile.mkdtemp()
        self.tab.video_filename = os.path.join(folder, 'CF_test.mp4')
        self.tab.video_filename_2 = os.path.join(folder, 'CS_test.mp4')
        raw = [(np.zeros((4, 4), np.uint8), np.zeros((4, 4), np.uint8)) for _ in self.poses]
        with patch.object(self.tab, 'playBtnClicked') as play, \
                patch.object(self.tab, 'startTabletCapture'), \
                patch.object(self.tab.video_loader, 'loadVideo') as load:
            self.tab._begin_recorded_analysis(raw, 180)
            self.wait_for(lambda: self.tab._poses_prescanned)
        load.assert_not_called()
        loader = self.tab.video_loader
        self.assertEqual(loader.total_frames, len(self.poses))
        self.assertEqual(loader.video_frames_2[0].shape, (4, 4, 3))  # Bayer converted to BGR
        self.assertEqual(loader.video_name_2, 'CS_test')
        self.assertTrue(self.tab.is_auto_recorded_video)
        self.assertLess(len(self.tab.pose_estimater_2.processed_frames), len(self.poses))
        self.assertIsNotNone(self.tab.wrist_speed_frame)
        play.assert_called()
        self.check_saved_before_the_replay_ends(Path(folder) / 'CF_test_BRandRapsodo.json')

    def check_saved_before_the_replay_ends(self, path):
        """The user can label it, open another pitch or record the next one before this one's replay ends."""
        tab, saved = self.tab, lambda: json.loads(path.read_text(encoding='utf-8'))
        release, tab.is_video = tab.wrist_speed_frame, True             # the camera was closed
        self.assertEqual((saved()['Keyframes']['BR']['frame'], saved()['metrics']), (release, None))
        self.assertTrue(path.with_name('CS_test.json').is_file())
        tab.ui.frameSlider.blockSignals(True)
        tab.ui.frameSlider.setValue(release + 2)
        tab.ui.frameSlider.blockSignals(False)
        tab.set_keyframe_label('br')
        self.assertEqual(saved()['Keyframes']['BR']['frame'], release + 2)
        self.assertFalse(tab._analysis_finalized)       # its replay still has to end
        # The Rapsodo shows this pitch a little later; the next numbers are the next pitch's.
        tab._pitch_trigger_at = time.time() - 1
        for numbers, kept in (({'entry_id': 7, 'velocity_mph': 120.}, 120.), ({'entry_id': 7, 'velocity_mph': 121.}, 121.),
                              ({'entry_id': 8, 'velocity_mph': 90.}, 121.)):
            tab.onTabletCaptureMetrics(numbers)
            self.assertEqual(saved()['metrics'], {'entry_id': 7, 'velocity_mph': kept})
        self.assertEqual(saved()['Keyframes']['BR']['frame'], release + 2)

    def test_a_recorded_pitch_is_scanned_before_it_is_played_at_any_frame_rate(self):
        """Analysed while it plays, it would be lost when the user goes on before the end."""
        self.tab.single_video_scan_running, self.tab.is_auto_recorded_video = False, True
        loader = self.tab.video_loader
        with tempfile.TemporaryDirectory() as folder:
            loader.folder_path, loader.video_name, loader.video_name_2 = folder, 'CF_test', 'CS_test'
            loader.video_size = (4, 4)
            for loader.video_fps in (60., 180.):
                with patch.object(self.tab, 'scan_recorded_pitch') as scan, patch.object(self.tab, 'playBtnClicked') as play:
                    self.tab.updateVideoInfo()
                    self.app.processEvents()
                scan.assert_called_once()
                play.assert_not_called()

    def test_stop_starts_writing_and_analysis_together(self):
        frames = [(np.zeros((4, 4), np.uint8),) * 2] * 5
        self.tab.is_auto_recording = True
        self.tab.video_filename, self.tab.video_filename_2 = 'CF.mp4', 'CS.mp4'
        with patch.object(self.tab.camera, 'stop_auto_recording', return_value=(frames, 179.6)), \
                patch.object(self.module, 'FramesToVideoWriterThread') as writer, \
                patch.object(self.tab, '_begin_recorded_analysis') as analyse:
            self.tab.stopAutoRecording()
            writer.return_value.start.assert_called_once()
            self.wait_for(lambda: analyse.called)
        self.assertEqual(writer.call_args.kwargs['fps'], 180)
        analyse.assert_called_once_with(frames, 180)

    def test_camera_cannot_reopen_while_a_scan_owns_the_estimators(self):
        with patch.object(self.tab.camera, 'toggleCamera') as toggle:
            self.tab.ui.cameraCheckBox.setChecked(True)
        toggle.assert_not_called()
        self.assertFalse(self.tab.ui.cameraCheckBox.isChecked())

    def test_scan_uses_the_playback_offset_for_the_side_view(self):
        self.tab.video_loader.frame_offset = 2
        seen = []
        self.tab.pose_estimater_2.detectKpt = lambda image, frame_num, is_video=True: seen.append(image)
        frames = [np.full((4, 4, 3), i, np.uint8) for i in range(10)]
        self.tab.video_loader.video_frames_2 = frames
        self.tab.video_loader.video_frames = frames
        self.tab._infer_side_frames([5], "細補", 10)
        self.assertEqual(int(seen[0][0, 0, 0]), 3)

    def test_normal_rate_scan_infers_every_frame(self):
        self.tab.video_loader.video_fps = 68.
        total = len(self.poses)
        self.tab._scan_side_poses(total)
        self.assertEqual(self.calls, list(range(total)))
        self.assertEqual(self.tab.image_drawer_2.pose_gap_fill, 0)


if __name__ == '__main__':
    unittest.main()

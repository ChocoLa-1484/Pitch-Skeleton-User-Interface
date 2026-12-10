"""Regression coverage for the real 2D widget, without camera capture/inference."""
import gc
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

UI_DIR = Path(__file__).resolve().parents[1]
os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ.setdefault("CONDA_PREFIX", sys.prefix)
if Path("C:/Windows/Fonts").is_dir():
    os.environ["QT_QPA_FONTDIR"] = "C:/Windows/Fonts"
sys.path.insert(0, str(UI_DIR.parents[1]))


class PitchReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_cwd = os.getcwd()
        os.chdir(UI_DIR)
        cls.addClassCleanup(os.chdir, cls.old_cwd)
        # Match the application's Qt/SDK DLL order, without constructing Model.
        import Src.UI_Control.main as main
        from PyQt5.QtWidgets import QApplication
        import Src.UI_Control.widgets.pitch_widget as pitch_widget
        import numpy as np
        import pandas as pd
        cls.module, cls.np, cls.pd = pitch_widget, np, pd
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        with patch.object(self.module.PosePitchTabControl, 'load_video_list'):
            self.tab = self.module.PosePitchTabControl(SimpleNamespace(setImageSize=Mock()))
        self.addCleanup(self.close_tab)
        self.tab.is_video = True
        self.tab.output_dir = str(self.folder)
        self.tab.frame_offset = 0
        loader = self.tab.video_loader
        loader.video_name, loader.video_name_2 = 'CF_test', 'CS_test'
        loader.video_path = str(self.folder / 'CF_test.mp4')
        loader.video_path_2 = str(self.folder / 'CS_test.mp4')
        loader.folder_path = str(self.folder)
        loader.video_fps = loader.video_fps_raw = 60.
        loader.video_size = (640, 480)
        loader.total_frames = 12
        loader.frame_offset = 0
        loader.is_loading = False
        frames = [self.np.full((480, 640, 3), 50 + i, self.np.uint8) for i in range(12)]
        loader.video_frames, loader.video_frames_2 = frames, [x.copy() for x in frames]
        self.tab.initFrameSlider()
        self.show_sidebar('回放')  # the layout follows the right sidebar's tab

    def show_sidebar(self, title):
        tabs = self.tab.ui.tabWidget
        tabs.setCurrentIndex(next(i for i in range(tabs.count()) if tabs.tabText(i) == title))

    def close_tab(self):
        self.tab.timer.stop()
        if hasattr(self.tab, '_play_timer'):
            self.tab._play_timer.stop()
        self.tab.single_video_scan_running = False
        self.app.removeEventFilter(self.tab)
        self.tab.close()
        self.tab.deleteLater()
        self.app.processEvents()

    def test_video_list_tolerates_missing_record_folder(self):
        # P1-013: a fresh install has no Db/Record yet; the 2D tab must open with an empty list.
        missing = self.folder / 'no_record_yet'
        self.module.PosePitchTabControl.load_video_list(self.tab, str(missing))
        self.assertEqual(self.tab.tree.topLevelItemCount(), 0)
        self.assertFalse(missing.exists())

        pitch = self.folder / 'rec' / '20261115_Pitcher01' / '1200_P01'
        pitch.mkdir(parents=True)
        (pitch / 'CS_1200_P01.mp4').touch()
        self.module.PosePitchTabControl.load_video_list(self.tab, str(self.folder / 'rec'))
        self.assertEqual(self.tab.tree.topLevelItemCount(), 1)

    def test_recording_context_restores_left_hand_for_2d(self):
        (self.folder / 'recording_context.json').write_text(json.dumps({
            'schema': 'pitch_recording_v1', 'pitch_hand': 'left',
            'front': 'front', 'side': 'side-L', 'calibrations': {}}), encoding='utf-8')
        with patch.object(self.tab, '_load_saved_analysis', return_value=False), \
                patch.object(self.tab, 'updateFrame'), patch.object(self.tab, 'playBtnClicked'):
            self.tab.updateVideoInfo()
        self.assertTrue(self.tab.ui.pitchInput_L.isChecked())
        self.assertEqual(self.tab.camera.pitch_hand, 'left')
        self.assertEqual(self.tab.pose_estimater.pitch_hand_id, 9)
        self.assertEqual(self.tab.pose_estimater_2.pitch_hand_id, 9)

    def set_events(self):
        self.tab.preparation_frame = 2
        self.tab.foot_contact_frame = 4
        self.tab.max_shoulder_angle_frame = 7
        self.tab.max_shoulder_angle_value = 160.
        self.tab.wrist_speed_frame = 10
        self.tab.max_wrist_speed_after_er = 15.
        self.tab.mer_locked = self.tab.release_locked = True

    def pose_row(self, frame):
        points = [[200. + i * 3 + frame, 100. + i * 9, .95, 0] for i in range(26)]
        return {'frame_number': frame, 'person_id': 1, 'bbox': [100, 50, 400, 450], 'keypoints': points}

    def set_poses(self):
        rows = [self.pose_row(f) for f in range(12)]
        for estimator, analyzer in ((self.tab.pose_estimater, self.tab.pose_analyzer),
                                    (self.tab.pose_estimater_2, self.tab.pose_analyzer_2)):
            estimator.setProcessedData(self.pd.DataFrame(rows))
            for frame in range(12):
                analyzer.addAnalyzeInfo(frame)

    def test_mer_br_scenes_survive_gc_and_redraw_without_accumulating(self):
        self.set_events()
        self.set_poses()
        self.tab._render_keyframe_results()
        for view in (self.tab.ui.fcView, self.tab.ui.merView, self.tab.ui.brView):
            self.assertIs(view.scene().parent(), view)
        gc.collect()
        self.app.processEvents()
        self.tab._render_keyframe_results()
        for view in (self.tab.ui.fcView, self.tab.ui.merView, self.tab.ui.brView):
            self.assertEqual(len(view.scene().items()), 1)
        self.assertTrue(self.tab.ui.maxER_ptn.isEnabled())
        self.assertTrue(self.tab.ui.release_ptn.isEnabled())

    def test_shared_detector_uses_ground_contact_and_raised_arm(self):
        from Src.UI_Control.tests.test_pitch_events import pitch_rows
        rows = pitch_rows()
        self.tab.pose_estimater_2.setProcessedData(self.pd.DataFrame(rows))
        self.tab.video_loader.total_frames = len(rows)
        self.tab.video_loader.video_frames = self.tab.video_loader.video_frames_2 = [self.tab.video_loader.video_frames[0]] * len(rows)
        for frame in range(len(rows)):
            self.tab.pose_analyzer_2.addAnalyzeInfo(frame)
            self.tab.phaseDetection(frame)
        self.assertEqual((self.tab.foot_contact_frame, self.tab.max_shoulder_angle_frame, self.tab.wrist_speed_frame), (10, 15, 17))
        self.assertTrue(self.tab.mer_locked and self.tab.release_locked)

    def test_single_person_landing_does_not_require_manual_person_selection(self):
        self.set_poses()
        self.assertIsNone(self.tab.pose_estimater_2.person_id)
        self.assertTrue(self.tab.pose_analyzer_2.is_left_ankle_landed(8))
        extra = self.pose_row(8)
        extra['person_id'] = 2
        rows = [self.pose_row(i) for i in range(12)] + [extra]
        self.tab.pose_estimater_2.setProcessedData(self.pd.DataFrame(rows))
        self.assertFalse(self.tab.pose_analyzer_2.is_left_ankle_landed(8))

    def test_landing_uses_the_last_frames_that_have_the_ankle(self):
        self.set_poses()
        rows = [self.pose_row(i) for i in range(12)]
        for row in rows[9:]:
            row['keypoints'] = None  # no ankle in the last frames
        self.tab.pose_estimater_2.setProcessedData(self.pd.DataFrame(rows))
        self.assertTrue(self.tab.pose_analyzer_2.is_left_ankle_landed(11))  # frames 4-8 decide
        self.assertFalse(self.tab.pose_analyzer_2.is_left_ankle_landed(3))  # only four frames

    def test_switching_videos_while_playing_stops_playback_without_a_dialog(self):
        self.tab.is_play = True
        self.tab.playFrame(0)
        self.assertTrue(self.tab._play_timer.isActive())
        with patch.object(self.tab.video_loader, 'loadVideo') as load, \
                patch.object(self.tab, 'checkVideoLoad'), \
                patch.object(self.tab, 'display_roi_from_json'), \
                patch.object(self.module.QMessageBox, 'warning') as warning:
            self.tab._open_replay_videos([str(self.folder / 'CS_test.mp4')])
            load.assert_called_once()
            self.assertFalse(self.tab.is_play)
            self.assertFalse(self.tab._play_timer.isActive())
            # The playback timer firing while the new video loads: just stop, no 「請稍等」 box
            # (its event loop ran the new video's setup underneath it, and crashed).
            self.tab.is_play = True
            self.tab.video_loader.is_loading = True
            self.tab._playNextFrame()
        warning.assert_not_called()
        self.assertFalse(self.tab.is_play)

    def test_raw_frame_fallback_and_missing_frame_guard(self):
        with patch.object(self.tab.image_drawer_2, 'drawAngleInfo', side_effect=ValueError('bad pose')):
            self.assertTrue(self.tab._display_keyframe_image(7, self.tab.ui.merView, 'max_shoulder_er'))
        self.assertTrue(self.tab._display_keyframe_image(10, self.tab.ui.brView))
        for value in (None, -1, 12):
            self.assertFalse(self.tab._display_keyframe_image(value, self.tab.ui.brView))

    def test_enable_analysis_does_not_reset_or_reload_known_events(self):
        self.set_events()
        with patch.object(self.tab, 'updateVideoInfo') as reload:
            self.tab.toggleSkeletonVideo(2)
        reload.assert_not_called()
        self.assertEqual(self.tab.max_shoulder_angle_frame, 7)
        self.assertEqual(self.tab.wrist_speed_frame, 10)
        self.assertTrue(self.tab.pose_estimater_2.is_detect)

    def test_explicit_reanalysis_clears_events_but_reuses_loaded_skeleton(self):
        self.set_events()
        self.set_poses()
        with patch.object(self.tab, 'playBtnClicked') as play:
            self.tab.restart_video_analysis()
        self.assertIsNone(self.tab.max_shoulder_angle_frame)
        self.assertIsNone(self.tab.wrist_speed_frame)
        self.assertEqual(len(self.tab.pose_estimater_2.person_df), 12)
        self.assertTrue(self.tab.pose_analyzer_2.analyze_df.empty)
        self.assertEqual(self.tab._last_phase_frame, -1)
        play.assert_called_once()

    def test_first_playback_frame_is_analyzed_even_if_slider_already_zero(self):
        self.tab.is_play = True
        self.tab._current_play_frame = 0
        with patch.object(self.tab, 'analyzeFrame') as analyze:
            self.tab._playNextFrame()
        analyze.assert_called_once()
        self.assertEqual(self.tab._current_play_frame, 1)

    def test_first_analysis_frame_keeps_front_camera_baseline(self):
        self.tab.ui.skeletonVideoCheckBox.blockSignals(True)
        self.tab.ui.skeletonVideoCheckBox.setChecked(True)
        self.tab.ui.skeletonVideoCheckBox.blockSignals(False)
        self.tab.pose_estimater.detectKpt = Mock(return_value=(None, None, 60))
        self.tab.pose_estimater_2.detectKpt = Mock(return_value=(None, None, 60))
        self.tab.analyzeFrame()
        self.tab.pose_estimater.detectKpt.assert_called_once()
        self.assertEqual(self.tab.pose_estimater.detectKpt.call_args.args[1], 0)
        self.tab.pose_estimater_2.detectKpt.assert_called_once()

    def test_normal_offline_last_frame_exports_and_renders_late_release(self):
        self.set_events()
        self.set_poses()
        self.tab.ui.skeletonVideoCheckBox.blockSignals(True)
        self.tab.ui.skeletonVideoCheckBox.setChecked(True)
        self.tab.ui.skeletonVideoCheckBox.blockSignals(False)
        self.tab.ui.frameSlider.blockSignals(True)
        self.tab.ui.frameSlider.setValue(11)
        self.tab.ui.frameSlider.blockSignals(False)
        self.tab._last_phase_frame = 11
        self.tab._analysis_dirty = True
        self.tab.pose_estimater_2.detectKpt = Mock(return_value=(None, None, 60))
        self.tab.analyzeFrame()
        self.assertTrue(self.tab._analysis_finalized)
        self.assertTrue(self.tab.release_view_rendered)
        self.assertEqual(len(self.tab.ui.brView.scene().items()), 1)
        payload = json.loads((self.folder / 'CF_test_BRandRapsodo.json').read_text(encoding='utf-8'))
        self.assertEqual(payload['Keyframes']['BR']['frame'], 10)
        self.assertEqual(len(json.loads((self.folder / 'CS_test.json').read_text())), 12)
        with patch.object(self.tab, 'exportReleasePointJson') as export:
            self.tab._complete_video_analysis()
        export.assert_not_called()

    def test_single_video_scan_also_exports(self):
        self.tab.single_video_mode = True
        self.tab.video_loader.video_name = self.tab.video_loader.video_name_2 = 'single'
        def infer(image, frame, is_video):
            estimator = self.tab.pose_estimater_2
            estimator.setProcessedData(self.pd.DataFrame([self.pose_row(i) for i in range(frame + 1)]))
            return None, None, 60
        self.tab.pose_estimater_2.detectKpt = infer
        with patch.object(self.tab, 'phaseDetection', side_effect=lambda frame: self.set_events() if frame == 11 else None):
            self.tab.scan_single_video_keyframes()
        self.assertTrue((self.folder / 'single_BRandRapsodo.json').is_file())
        self.assertEqual(len(json.loads((self.folder / 'single.json').read_text())), 12)
        self.assertFalse(self.tab.single_video_scan_running)

    def test_single_video_scan_reuses_poses_and_detects_events_once(self):
        self.tab.single_video_mode = True
        self.set_poses()
        with patch.object(self.tab.pose_estimater_2, 'processImage',
                          side_effect=AssertionError('cached frame was inferred again')), \
                patch.object(self.tab, 'phaseDetection') as detect:
            self.tab.scan_single_video_keyframes()
        detect.assert_called_once_with(11)
        self.assertEqual(self.tab.pose_analyzer_2.processed_frames, set(range(12)))
        self.assertEqual(len(self.tab.pose_estimater_2.person_df), 12)

    def test_single_video_scan_cancel_does_not_export_completion(self):
        self.tab.single_video_mode = True
        self.set_poses()
        def cancel():
            self.tab.single_video_scan_running = False
        with patch.object(self.module.QApplication, 'processEvents', side_effect=cancel), \
                patch.object(self.tab, '_complete_video_analysis') as complete:
            self.tab.scan_single_video_keyframes()
        complete.assert_not_called()
        self.assertTrue(self.tab.ui.playBtn.isEnabled())

    def test_reanalysis_ignores_slow_motion_but_restores_playback_rate(self):
        self.set_poses()
        self.tab.ui.slowMotionInput.setCurrentText('0.5')
        normal_interval = self.tab._get_play_interval_ms()
        with patch.object(self.tab, 'playBtnClicked'):
            self.tab.restart_video_analysis()
        self.assertEqual(self.tab._get_play_interval_ms(), 0)
        self.tab._complete_video_analysis()
        self.assertEqual(self.tab._get_play_interval_ms(), normal_interval)

    def test_replaying_analyzed_frame_skips_measurements(self):
        self.set_poses()
        with patch.object(self.tab.pose_estimater_2, 'getPersonDf',
                          side_effect=AssertionError('recomputed an analyzed frame')):
            self.tab.pose_analyzer_2.addAnalyzeInfo(4)

    def test_fast_analysis_finalizes_events_when_last_pose_is_missing(self):
        self.set_poses()
        self.tab.ui.skeletonVideoCheckBox.blockSignals(True)
        self.tab.ui.skeletonVideoCheckBox.setChecked(True)
        self.tab.ui.skeletonVideoCheckBox.blockSignals(False)
        self.tab.ui.frameSlider.blockSignals(True)
        self.tab.ui.frameSlider.setValue(11)
        self.tab.ui.frameSlider.blockSignals(False)
        self.tab._fast_analysis = True
        self.tab._analysis_preview_at = float('inf')
        with patch.object(self.tab.pose_estimater_2, 'getPersonDf', return_value=self.pd.DataFrame()), \
                patch.object(self.tab, 'phaseDetection') as phase, \
                patch.object(self.tab, 'updateFrame'), \
                patch.object(self.tab, '_complete_video_analysis'):
            self.tab.analyzeFrame()
        phase.assert_called_once_with(11)

    def test_replay_restores_mer_br_without_roi_or_skeleton(self):
        payload = {'Analysis': {'event_detection': self.module.EVENT_METHOD},
                   'Keyframes': {'preparation_frame': 2, 'FC': {'frame': 4},
                    'MER': {'frame': 7, 'shoulder_angle': 160.}, 'BR': {'frame': 10, 'wrist_speed': 15.}}}
        (self.folder / 'CF_test_BRandRapsodo.json').write_text(json.dumps(payload))
        self.assertTrue(self.tab._load_saved_analysis())
        self.assertEqual(self.tab.max_shoulder_angle_frame, 7)
        self.assertEqual(self.tab.wrist_speed_frame, 10)
        self.assertEqual(len(self.tab.ui.merView.scene().items()), 1)
        self.assertEqual(len(self.tab.ui.brView.scene().items()), 1)

    def test_export_preserves_roi_and_sanitizes_nonfinite_values(self):
        self.set_events()
        path = self.folder / 'CF_test_BRandRapsodo.json'
        path.write_text(json.dumps({'roi_frame_1': 'keep', 'metrics': {'spin': 100}, 'external': 42}))
        self.tab.max_wrist_speed_after_er = float('nan')
        self.tab.exportReleasePointJson()
        payload = json.loads(path.read_text(encoding='utf-8'), parse_constant=lambda x: self.fail(x))
        self.assertEqual(payload['roi_frame_1'], 'keep')
        self.assertEqual(payload['metrics'], {'spin': 100})
        self.assertEqual(payload['external'], 42)
        self.assertIsNone(payload['Keyframes']['BR']['wrist_speed'])

    def test_loaded_replay_restores_skeleton_without_inference(self):
        self.set_events()
        self.set_poses()
        self.tab._complete_video_analysis()
        before = {p.name: p.read_bytes() for p in self.folder.glob('*.json')}
        self.tab.ui.showSkeletonCheckBox.setChecked(False)
        with patch.object(self.tab.pose_estimater, 'detectKpt', side_effect=AssertionError('replay inferred')), \
             patch.object(self.tab.pose_estimater_2, 'detectKpt', side_effect=AssertionError('replay inferred')):
            self.tab.updateVideoInfo()
            self.tab._play_timer.stop()
            self.assertTrue(self.tab.ui.showSkeletonCheckBox.isChecked())
            self.assertFalse(self.tab.ui.skeletonVideoCheckBox.isChecked())
            self.assertTrue(self.tab.image_drawer.show_skeleton)
            self.assertTrue(self.tab.image_drawer_2.show_skeleton)
            for frame in (11, 4, 7, 0):
                self.tab.ui.frameSlider.setValue(frame)
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.folder.glob('*.json')})
        self.assertFalse(hasattr(self.tab, 'save_analysis_button'))

    def test_reanalysis_automatically_exports_json(self):
        self.set_poses()
        self.tab.restart_video_analysis()
        self.tab._play_timer.stop()
        for _ in range(12):
            self.tab._playNextFrame()
        self.assertTrue(self.tab._analysis_finalized)
        result = json.loads((self.folder / 'CF_test_BRandRapsodo.json').read_text(encoding='utf-8'))
        self.assertEqual(result['Analysis']['video_total_frames'], 12)

    def test_left_replay_is_raw_and_right_replay_has_skeleton(self):
        self.set_poses()
        self.tab.image_drawer.setShowSkeleton(True)
        self.tab.image_drawer_2.setShowSkeleton(True)
        self.tab.show_br_points = False
        with patch.object(self.tab, 'showImage') as show:
            self.tab.updateFrame(frame_num=4)
        raw = self.tab.video_loader.video_frames[4]
        self.np.testing.assert_array_equal(show.call_args_list[0].args[0], raw)
        self.assertFalse(self.np.array_equal(show.call_args_list[1].args[0], raw))

    def test_release_checkbox_draws_and_clears_without_changing_source_frames(self):
        self.tab.single_video_mode = True  # the side video is on the left, where points are drawn
        self.set_poses()
        self.set_events()
        self.tab.br_points = [(100, 100)]
        raw = self.tab.video_loader.video_frames[4].copy()
        self.tab.ui.frameSlider.setValue(4)
        with patch.object(self.tab, 'showImage') as show:
            self.tab.ui.showBR_checkBox.setChecked(True)
            self.assertFalse(self.np.array_equal(show.call_args_list[-2].args[0], raw))
            self.tab.ui.showBR_checkBox.setChecked(False)
            self.np.testing.assert_array_equal(show.call_args_list[-2].args[0], raw)
        self.np.testing.assert_array_equal(self.tab.video_loader.video_frames[4], raw)
        self.assertEqual(self.tab.br_points, [(100, 100)])
        self.tab.ui.frameSlider.setValue(11)
        self.assertFalse(self.tab.ui.showBR_checkBox.isChecked())

    def test_replay_shows_the_side_video_raw_left_and_with_skeleton_right(self):
        loader = self.tab.video_loader
        loader.video_frames_2 = [frame + 1 for frame in loader.video_frames]  # CF and CS differ
        self.tab.ui.frameSlider.setValue(4)
        with patch.object(self.tab, 'showImage') as show:
            self.tab.updateFrame(frame_num=4)
        left, right = (call.args for call in show.call_args_list[-2:])
        self.assertIs(left[2], self.tab.ui.FrameView)
        self.np.testing.assert_array_equal(left[0], loader.video_frames_2[4 - self.tab.frame_offset])
        self.assertIs(right[2], self.tab.ui.FrameView_2)
        self.assertEqual([label.text() for label in self.tab.ui.view_titles], ['側面 CS', '側面骨架'])
        self.assertFalse(self.tab.ui.showSkeletonCheckBox.isEnabled())
        # The 「即時」 tab shows CF left and CS right, also for a loaded CF + CS recording.
        with patch.object(self.tab, 'showImage') as show:
            self.show_sidebar('即時')
        left, right = (call.args for call in show.call_args_list[-2:])
        self.np.testing.assert_array_equal(left[0], loader.video_frames[4])
        self.assertEqual([label.text() for label in self.tab.ui.view_titles], ['正面 CF', '側面 CS'])
        self.assertTrue(self.tab.ui.showSkeletonCheckBox.isEnabled())
        with patch.object(self.tab, 'showImage') as show:
            self.show_sidebar('關鍵幀標註')
        self.np.testing.assert_array_equal(show.call_args_list[-2].args[0],
                                           loader.video_frames_2[4 - self.tab.frame_offset])

    def test_left_hand_events_measurements_and_overlays_use_right_leg_left_arm(self):
        from Src.UI_Control.tests.test_pitch_events import pitch_rows
        rows = pitch_rows()
        for row in rows:
            p = self.np.array(row['keypoints'])
            p[:, 0] = 640 - p[:, 0]
            for a, b in ((5, 6), (7, 8), (9, 10), (11, 12), (13, 14),
                         (15, 16), (20, 21), (22, 23), (24, 25)):
                p[[a, b]] = p[[b, a]]
            row['keypoints'] = p.tolist()
        self.tab.ui.pitchInput_L.setChecked(True)
        self.tab.pose_estimater_2.setProcessedData(self.pd.DataFrame(rows))
        # 0.25 cm per side pixel: as if the venue's side camera distance / fx said so.
        self.tab.pose_analyzer_2.cm_per_px = self.tab.image_drawer_2.cm_per_px = .25
        loader = self.tab.video_loader
        loader.total_frames = len(rows)
        loader.video_frames = loader.video_frames_2 = [loader.video_frames[0]] * len(rows)
        for frame in range(len(rows)):
            self.tab.pose_analyzer_2.addAnalyzeInfo(frame)
            self.tab.phaseDetection(frame)
        self.assertEqual((self.tab.preparation_frame, self.tab.foot_contact_frame,
                          self.tab.max_shoulder_angle_frame, self.tab.wrist_speed_frame), (2, 10, 15, 17))
        data = self.tab._get_frame_analysis_data(17)
        self.assertGreater(data['wrist_speed_2d'], 0)
        drawer = self.tab.image_drawer_2
        self.assertEqual(drawer.pitch_joints.wrist, 9)
        self.assertEqual(drawer.pitch_joints.knee, 14)
        # Distances run from the pivot ankle at the knee-lift peak (frame 2), in cm.
        points = {row['frame_number']: self.np.array(row['keypoints']) for row in rows}
        pivot = points[2][drawer.pitch_joints.rear_ankle, 0]
        self.assertAlmostEqual(drawer._calculate_stride_distance(10, 2),
                               abs(points[10][drawer.pitch_joints.ankle, 0] - pivot) * .25)
        self.assertAlmostEqual(drawer._calculate_extension_distance(17, 2),
                               abs(points[17][drawer.pitch_joints.wrist, 0] - pivot) * .25)
        self.assertTrue(self.np.isfinite(self.tab.max_shoulder_angle_value))

    def test_distances_need_a_scale_and_not_frame_one(self):
        from Src.UI_Control.tests.test_pitch_events import pitch_rows
        # A coarse-to-fine scan of a 180 fps clip never infers frame 1.
        rows = [row for row in pitch_rows() if row['frame_number'] != 1]
        self.tab.pose_estimater_2.setProcessedData(self.pd.DataFrame(rows))
        drawer, analyzer = self.tab.image_drawer_2, self.tab.pose_analyzer_2
        drawer.cm_per_px = analyzer.cm_per_px = .3
        self.assertIsNotNone(drawer._calculate_stride_distance(10, 2))
        self.assertIsNotNone(drawer._calculate_stride_distance(10))  # first inferred frame
        # Without a venue scale nothing is converted with a made-up constant.
        drawer.cm_per_px = analyzer.cm_per_px = None
        self.assertIsNone(drawer._calculate_stride_distance(10, 2))
        self.assertIsNone(drawer._calculate_extension_distance(17, 2))
        self.assertTrue(self.np.isnan(analyzer._calculate_2d_joint_velocity(10, 17)))

    def test_only_keyframe_headings_pause_and_seek(self):
        from PyQt5.QtCore import Qt
        from PyQt5.QtTest import QTest
        self.set_events()
        self.set_poses()
        self.tab._render_keyframe_results()
        self.tab._play_timer = Mock()
        for frame, view, button in ((4, self.tab.ui.fcView, self.tab.ui.footContact_ptn),
                                    (7, self.tab.ui.merView, self.tab.ui.maxER_ptn),
                                    (10, self.tab.ui.brView, self.tab.ui.release_ptn)):
            self.tab.ui.frameSlider.setValue(0)
            self.tab.is_play = True
            self.tab._play_timer.stop.reset_mock()
            QTest.mouseClick(view.viewport(), Qt.LeftButton)
            self.assertEqual(self.tab.ui.frameSlider.value(), 0)
            self.assertTrue(self.tab.is_play)
            self.tab._play_timer.stop.assert_not_called()
            button.click()
            self.assertEqual(self.tab.ui.frameSlider.value(), frame)
            self.assertFalse(self.tab.is_play)
            self.tab._play_timer.stop.assert_called()

    def test_single_side_replay_remaps_paired_timeline_to_source_frames(self):
        self.tab.single_video_mode = True
        self.tab.video_loader.video_name = self.tab.video_loader.video_name_2 = 'CS_test'
        payload = {'video_name': 'CF_test', 'video_name_2': 'CS_test',
                   'Analysis': {'pose_frame_number_space': 'playback_timeline', 'frame_offset': 2,
                                'event_detection': self.module.EVENT_METHOD},
                   'Keyframes': {'FC': {'frame': 4}, 'MER': {'frame': 7}, 'BR': {'frame': 10}}}
        (self.folder / 'CS_test_BRandRapsodo.json').write_text(json.dumps(payload))
        rows = [self.pose_row(i) for i in range(2, 12)]
        (self.folder / 'CS_test.json').write_text(json.dumps(rows))
        self.assertTrue(self.tab._load_saved_analysis())
        self.assertEqual((self.tab.foot_contact_frame, self.tab.max_shoulder_angle_frame, self.tab.wrist_speed_frame), (2, 5, 8))
        for estimator in (self.tab.pose_estimater, self.tab.pose_estimater_2):
            self.np.testing.assert_array_equal(estimator.getPersonDf(frame_num=0, is_kpt=True), rows[0]['keypoints'])

    def test_saved_pose_timeline_takes_precedence_over_old_single_video_events(self):
        from Src.analysis.pose_replay import pose_timeline, saved_pose_offset
        old = {'video_name': 'CS_test', 'video_name_2': 'CS_test',
               'Analysis': {'pose_frame_number_space': 'playback_timeline', 'frame_offset': 0}}
        (self.folder / 'CS_test_BRandRapsodo.json').write_text(json.dumps(old))
        self.set_poses()
        self.set_events()
        self.tab.setFrameOffset(2)
        self.assertTrue(self.tab._complete_video_analysis())
        metadata = pose_timeline(self.folder, ['CS_test', 'CF_test'])
        self.assertEqual(saved_pose_offset(metadata, 'CS_test'), 2)
        # Preserve the independent single-video events; only pose metadata changes.
        self.assertEqual(json.loads((self.folder / 'CS_test_BRandRapsodo.json').read_text()), old)

    def test_filling_a_missing_pose_frame_keeps_loaded_history(self):
        estimator = self.tab.pose_estimater_2
        estimator.setProcessedData(self.pd.DataFrame([self.pose_row(1), self.pose_row(3)]))
        estimator.setDetect(True)
        with patch.object(estimator, 'processImage', return_value=(None, [])):
            estimator.detectKpt(self.tab.video_loader.video_frames[2], 2, is_video=True)
        self.assertEqual(estimator.person_df.frame_number.tolist(), [1, 3])
        self.assertEqual(estimator.processed_frames, {1, 2, 3})

    def test_export_failure_remains_retryable(self):
        self.set_events()
        self.tab._analysis_dirty = True
        with patch.object(self.tab.video_loader, 'saveVideo', side_effect=OSError('disk full')):
            self.assertFalse(self.tab._complete_video_analysis())
        self.assertTrue(self.tab._analysis_dirty)
        self.assertFalse(self.tab._analysis_finalized)
        self.assertIn('失敗', self.tab.ui.RecordStatelabel.text())

    def test_empty_camera_does_not_erase_existing_pose_json(self):
        path = self.folder / 'CF_test.json'
        original = [self.pose_row(1), self.pose_row(3)]
        path.write_text(json.dumps(original))
        self.tab.pose_estimater_2.setProcessedData(self.pd.DataFrame([self.pose_row(2)]))
        self.tab.video_loader.saveVideo(str(self.folder))
        self.assertEqual(json.loads(path.read_text()), original)
        self.tab.pose_estimater.setProcessedData(self.pd.DataFrame([self.pose_row(1)]))
        self.tab.video_loader.saveVideo(str(self.folder))
        self.assertEqual([r['frame_number'] for r in json.loads(path.read_text())], [1, 3])

    def test_old_video_completion_callback_cannot_finalize_new_video(self):
        self.tab._video_end_pending = True
        self.tab._video_generation = 2
        with patch.object(self.tab, 'handleVideoEnd') as handle:
            self.tab._finishVideoEnd(1)
        handle.assert_not_called()

    def label_file(self):
        return self.folder / 'CS_test_keyframe_labels.json'

    def test_keyframe_labels_save_side_frames_and_override_auto_events(self):
        self.tab.is_video = True
        self.tab.single_video_mode = False
        self.tab.frame_offset = 2
        self.set_events()
        self.tab._auto_keyframes = {'fc': 4, 'mer': 7, 'br': 10}
        self.tab.ui.frameSlider.setValue(5)
        self.tab.set_keyframe_label('fc')
        self.tab.ui.frameSlider.setValue(9)
        self.tab.set_keyframe_label('br')
        data = json.loads(self.label_file().read_text(encoding='utf-8'))
        # Stored in the side video's own frame indices (timeline - offset).
        self.assertEqual(data['labels'], {'fc': 3, 'mer': None, 'br': 7})
        self.assertEqual(data['auto']['fc'], 2)
        self.assertEqual((self.tab.foot_contact_frame, self.tab.wrist_speed_frame), (5, 9))
        self.assertEqual(self.tab.ui.footContact_label.text(), '第5幀（標註）')
        # Automatic detection cannot overwrite a label.
        result = SimpleNamespace(preparation=1, fc=4, mer=7, br=10, mer_confirmed=True, br_confirmed=True)
        with patch.object(self.module, 'detect_pitch_events', return_value=result):
            self.tab._last_phase_frame = -1
            self.tab.phaseDetection(11)
        self.assertEqual((self.tab.foot_contact_frame, self.tab.max_shoulder_angle_frame,
                          self.tab.wrist_speed_frame), (5, 7, 9))
        # Reloading maps side frames back onto the timeline.
        self.tab._manual_keyframes = {}
        self.tab._load_keyframe_labels()
        self.assertEqual(self.tab._manual_keyframes, {'fc': 5, 'br': 9})

    def test_keyframe_labels_reject_wrong_order_and_clear_restores_auto(self):
        self.tab.is_video = True
        self.tab.single_video_mode = True
        self.set_events()
        self.tab._auto_keyframes = {'fc': 4, 'mer': 7, 'br': 10}
        self.tab.ui.frameSlider.setValue(8)
        self.tab.set_keyframe_label('br')
        self.tab.ui.frameSlider.setValue(9)
        self.tab.set_keyframe_label('mer')
        self.assertIn('FC < MER < BR', self.tab.label_status.text())
        self.assertNotIn('mer', self.tab._manual_keyframes)
        self.tab.clear_keyframe_labels()
        self.assertFalse(self.label_file().exists())
        self.assertEqual(self.tab.wrist_speed_frame, 10)

    def test_hand_labelled_fc_restarts_the_stride_phase_and_flags_auto_conflicts(self):
        self.tab.is_video = True
        self.tab.single_video_mode = True
        self.set_events()
        self.tab._auto_preparation = 2
        self.tab._auto_keyframes = {'fc': 4, 'mer': 7, 'br': 10}
        with patch.object(self.module, 'knee_lift_peak', return_value=6) as peak:
            self.tab.ui.frameSlider.setValue(8)
            self.tab.set_keyframe_label('fc')
        # The stride phase now starts at a knee lift before the labelled FC.
        self.assertEqual(peak.call_args.kwargs['before_frame'], 8)
        self.assertEqual(self.tab.preparation_frame, 6)
        # The automatic MER (7) is not after the labelled FC (8): say so, draw no band.
        self.assertIn('注意', self.tab.label_status.text())
        self.assertIn('FC 第8幀不在 MER 第7幀之前', self.tab.label_status.text())
        self.tab.window().resize(1600, 900)
        self.tab.show()
        overlay = self.tab.overlay
        overlay.repaint()
        self.app.processEvents()
        names = [band[3] for band in overlay.segments if len(band) > 3]
        self.assertIn('舉臂', names)  # the band exists, but with end < start it is not painted
        self.assertEqual(len(overlay.label_rects), len([b for b in overlay.segments if b[1] > b[0]]))
        self.tab.clear_keyframe_labels()
        self.assertEqual((self.tab.preparation_frame, self.tab.foot_contact_frame), (2, 4))

    def test_follow_through_is_a_time_window_without_a_measured_duration(self):
        self.set_events()
        for fps, frames in ((60., 7), (180., 22)):
            self.tab.video_loader.video_fps = fps
            self.tab._update_phase_segments()
            band = self.tab.overlay.segments[-1]
            self.assertEqual((band[0], band[1], band[3], band[4]), (10, 10 + frames, '跟隨', False))
        self.tab.window().resize(1600, 900)
        self.tab.show()
        self.tab.overlay.repaint()
        self.app.processEvents()
        # Only the measured phases carry seconds; the follow-through label is its name.
        self.assertEqual(len(self.tab.overlay.label_rects), 4)

    def test_side_scale_comes_from_the_recording_then_the_venue(self):
        with patch.object(self.module, 'side_cm_per_px', return_value=.2):
            self.assertEqual(self.tab._apply_side_scale({'pitch_hand': 'right', 'side_cm_per_px': .31}), .31)
            self.assertEqual(self.tab.image_drawer_2.cm_per_px, .31)
            self.assertEqual(self.tab.pose_analyzer_2.cm_per_px, .31)
            self.assertIsNone(self.tab.image_drawer.cm_per_px)  # front camera has no scale
            # Saved for the other hand, or never saved: this venue's setting.
            self.assertEqual(self.tab._apply_side_scale({'pitch_hand': 'left', 'side_cm_per_px': .31}), .2)
            self.assertEqual(self.tab._apply_side_scale({'pitch_hand': 'right'}), .2)
        with patch.object(self.module, 'side_cm_per_px', return_value=None):
            self.assertIsNone(self.tab._apply_side_scale({}))
        self.assertIn('不換算公分', self.tab.ui.FC_label.toolTip())

    def test_old_rule_results_are_redetected(self):
        payload = {'video_name': 'CF_test', 'video_name_2': 'CS_test',
                   'Analysis': {'event_detection': 'side_view_ground_contact_raised_arm_v3',
                                'pitch_hand': 'right', 'frame_offset': 0},
                   'Keyframes': {'preparation_frame': 1, 'FC': {'frame': 3}, 'MER': {'frame': 6},
                                 'BR': {'frame': 8}}}
        (self.folder / 'CF_test_BRandRapsodo.json').write_text(json.dumps(payload), encoding='utf-8')
        self.assertFalse(self.tab._load_saved_analysis())
        payload['Analysis']['event_detection'] = self.module.EVENT_METHOD
        (self.folder / 'CF_test_BRandRapsodo.json').write_text(json.dumps(payload), encoding='utf-8')
        self.assertTrue(self.tab._load_saved_analysis())
        self.assertEqual(self.tab.wrist_speed_frame, 8)

    def rapsodo_crops(self, value=90):
        for index in range(3):
            self.tab.onTabletCaptureRoiFrame({'roi_index': index, 'frame': self.np.full((40, 30, 3), value, self.np.uint8),
                                              'ball_center': None})

    def test_live_rapsodo_shows_only_in_the_live_tab(self):
        metrics = {'velocity_mph': 112.3, 'total_spin_rpm': 2201, 'spin_direction': '1:15',
                   'spin_efficiency_pct': 91.0}
        self.rapsodo_crops()
        self.tab.onTabletCaptureMetrics(metrics)
        self.assertTrue(self.tab.ui.RoiLabel.pixmap() is None or self.tab.ui.RoiLabel.pixmap().isNull())
        self.assertEqual(self.tab.ui.RapsodoDataLabel.text(), '')
        self.show_sidebar('即時')  # what came in meanwhile is shown at once
        self.app.processEvents()
        label, picture = self.tab.ui.RoiLabel, self.tab.ui.RoiLabel.pixmap()
        self.assertFalse(picture.isNull())
        # As large as the box allows: its full width or its full height.
        self.assertTrue(picture.width() >= label.width() - 1 or picture.height() >= label.height() - 1)
        self.assertIn('112.3', self.tab.ui.RapsodoDataLabel.text())
        self.assertIn('1:15', self.tab.ui.RapsodoDataLabel.text())
        self.tab.onTabletCaptureMetrics({**metrics, 'velocity_mph': 120.0})
        self.assertIn('120.0', self.tab.ui.RapsodoDataLabel.text())

    def test_pitch_location_counts_once_the_marker_settles(self):
        for point in [(5, 5), (9, 12), (14, 20), (20, 30), (20, 30), (21, 30), (20, 31), (20, 30)]:
            self.tab._add_live_ball_center(point)
        self.assertEqual(self.tab.ball_center_live, [(21, 30)])
        for point in [(60, 10), (60, 10), (60, 10), (60, 10)]:
            self.tab._add_live_ball_center(point)
        self.assertEqual(self.tab.ball_center_live, [(21, 30), (60, 10)])

    def test_export_takes_rapsodo_only_for_the_recorded_pitch(self):
        self.set_events()
        path = self.folder / 'CF_test_BRandRapsodo.json'
        self.rapsodo_crops()
        self.tab.ball_center_live = [(12, 20)]
        self.tab.onTabletCaptureMetrics({'velocity_mph': 110.0})
        # A video loaded from the list: the live screen is not its Rapsodo.
        self.tab.exportReleasePointJson()
        payload = json.loads(path.read_text(encoding='utf-8'))
        self.assertIsNone(payload['roi_frame_1'])
        self.assertIsNone(payload['metrics'])
        self.assertIsNone(payload['ball_center'])
        # Just recorded: the screen is; the numbers only if read after the pitch.
        path.unlink()
        self.tab.is_auto_recorded_video = True
        self.tab._pitch_trigger_at = time.time() + 60
        self.tab.exportReleasePointJson()
        payload = json.loads(path.read_text(encoding='utf-8'))
        self.assertTrue(payload['roi_frame_1'] and payload['roi_frame_3'])
        self.assertEqual(payload['ball_center'], [12., 20.])
        self.assertIsNone(payload['metrics'])
        path.unlink()
        self.tab._pitch_trigger_at = time.time() - 60
        self.tab.exportReleasePointJson()
        self.assertEqual(json.loads(path.read_text(encoding='utf-8'))['metrics'], {'velocity_mph': 110.0})

    def test_rapsodo_source_menu(self):
        devices = [(0, 'Iriun Webcam'), (1, 'Live Gamer Ultra-Video')]
        with patch.object(self.module, 'list_video_devices', return_value=devices), \
             patch.object(self.module, 'load_source', return_value=None), \
             patch.object(self.tab, 'startTabletCapture') as start:
            self.tab._init_tablet_source()
        start.assert_called_once()
        combo = self.tab.tabletSourceCombo
        self.assertEqual(self.tab.tablet_source, 1)
        self.assertEqual([combo.itemText(i) for i in range(combo.count())],
                         ['不使用', '0：Iriun Webcam', '1：Live Gamer Ultra-Video'])
        self.assertEqual(combo.currentText(), '1：Live Gamer Ultra-Video')
        with patch.object(self.module, 'save_source') as save, \
             patch.object(self.tab, 'startTabletCapture') as start:
            self.tab._tablet_source_chosen(0)  # 「不使用」
            save.assert_called_once_with('')
            self.assertIsNone(self.tab.tablet_source)
            self.tab._tablet_source_chosen(1)
            save.assert_called_with('Iriun Webcam')
        self.assertEqual(self.tab.tablet_source, 0)
        self.assertEqual(start.call_count, 2)

    def test_rapsodo_source_menu_without_a_card(self):
        with patch.object(self.module, 'list_video_devices', return_value=[(0, 'Iriun Webcam')]), \
             patch.object(self.module, 'load_source', return_value='Live Gamer Ultra-Video'), \
             patch.object(self.tab, 'startTabletCapture') as start:
            self.tab._init_tablet_source()
        start.assert_not_called()
        self.assertIsNone(self.tab.tablet_source)
        self.assertEqual(self.tab.tabletSourceCombo.currentText(), 'Live Gamer Ultra-Video（未接上）')
        self.assertIn('沒有找到擷取卡', self.tab.tabletStatusLabel.text())
        self.assertTrue(self.tab.tabletStatusLabel.isHidden())  # the replay tab is open
        self.show_sidebar('即時')
        self.assertFalse(self.tab.tabletStatusLabel.isHidden())
        self.assertFalse(self.tab.startTabletCapture())  # nothing to read

    def test_rapsodo_header_shows_the_source_live_and_the_pitch_range_in_replay(self):
        ui = self.tab.ui
        self.assertTrue(ui.spinBox.isVisibleTo(self.tab))  # 回放 is open
        self.assertFalse(self.tab.tabletSourceCombo.isVisibleTo(self.tab))
        self.assertFalse(self.tab.tabletUnitCombo.isVisibleTo(self.tab))
        self.show_sidebar('即時')
        self.assertFalse(ui.spinBox.isVisibleTo(self.tab))
        self.assertTrue(self.tab.tabletSourceCombo.isVisibleTo(self.tab))
        self.assertTrue(self.tab.tabletUnitCombo.isVisibleTo(self.tab))

    def test_rapsodo_velocity_unit_menu(self):
        combo = self.tab.tabletUnitCombo
        self.assertEqual([combo.itemData(i) for i in range(combo.count())], ['kph', 'mph'])
        thread = Mock()
        thread.isRunning.return_value = True
        self.tab.tablet_capture_thread = thread
        try:
            with patch.object(self.module, 'save_velocity_unit') as save:
                self.tab._tablet_unit_chosen(1)  # mph: the screen in use is read in mph from now on
            save.assert_called_once_with('mph')
            thread.set_velocity_unit.assert_called_once_with('mph')
        finally:
            self.tab.tablet_capture_thread = None

    def test_replay_rapsodo_without_numbers(self):
        import base64
        png = base64.b64encode(self.module.cv2.imencode('.png', self.np.full((40, 30, 3), 90, self.np.uint8))[1]).decode()
        path = self.folder / 'CF_test_BRandRapsodo.json'
        path.write_text(json.dumps({'roi_frame_1': png, 'roi_frame_2': png, 'roi_frame_3': png, 'metrics': None}))
        self.tab.display_roi_from_json(str(path), self.tab.ui.RoiLabel, self.tab.ui.RapsodoDataLabel,
                                       self.tab.spin_direction_widget)
        self.assertFalse(self.tab.ui.RoiLabel.pixmap().isNull())
        self.assertIn('球速：N/A', self.tab.ui.RapsodoDataLabel.text())


if __name__ == '__main__':
    unittest.main()

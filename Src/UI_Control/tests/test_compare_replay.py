"""Exercise comparison controls with real Qt widgets and saved pose data."""
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

UI_DIR = Path(__file__).resolve().parents[1]
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
os.environ['QT_QPA_FONTDIR'] = 'C:/Windows/Fonts'
os.environ.setdefault('CONDA_PREFIX', sys.prefix)


class CompareReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old = os.getcwd()
        os.chdir(UI_DIR)
        cls.addClassCleanup(os.chdir, old)
        import Src.UI_Control.main
        from PyQt5.QtWidgets import QApplication
        from Src.UI_Control.widgets import video_widget_compare
        import numpy as np
        import pandas as pd
        cls.app = QApplication.instance() or QApplication([])
        cls.module, cls.np, cls.pd = video_widget_compare, np, pd

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.tab = self.module.PoseVideoCompareTabControl(SimpleNamespace(setImageSize=Mock()))
        self.addCleanup(self.close_tab)
        self.estimators = (self.tab.pose_estimater, self.tab.pose_estimater_2,
                           self.tab.pose_estimater_3, self.tab.pose_estimater_4)
        self.drawers = (self.tab.image_drawer, self.tab.image_drawer_2,
                        self.tab.image_drawer_3, self.tab.image_drawer_4)
        for group, loader in enumerate((self.tab.video_loader, self.tab.video_loader_2)):
            loader.video_name, loader.video_name_2 = f'CF_{group}', f'CS_{group}'
            loader.folder_path = str(self.folder)
            loader.total_frames, loader.video_fps = (12, 18)[group], 60.
            loader.video_size, loader.is_loading, loader.frame_offset = (320, 180), False, 0
            frames = [self.np.full((180, 320, 3), 30 + frame + group * 40, self.np.uint8)
                      for frame in range(loader.total_frames)]
            loader.video_frames, loader.video_frames_2 = frames, [frame.copy() for frame in frames]
            for camera in range(2):
                rows = [{'frame_number': frame, 'person_id': 1, 'bbox': [30, 20, 290, 170],
                         'keypoints': [[40 + i * 8 + frame, 30 + (i % 10) * 12, .99, 0] for i in range(26)]}
                        for frame in range(loader.total_frames)]
                estimator = self.estimators[group * 2 + camera]
                estimator.setProcessedData(self.pd.DataFrame(rows))
                estimator.detectKpt = Mock(side_effect=AssertionError('Replay must not run inference'))
            self.tab.initFrameSlider(loader.total_frames, (self.tab.ui.frameSlider_2, self.tab.ui.frameSlider_3)[group],
                                     (self.tab.ui.frameNumLabel_2, self.tab.ui.frameNumLabel_3)[group])
        self.tab._configure_master_slider()
        self.tab.initGraph()

    def close_tab(self):
        self.tab.is_play = False
        if self.tab._play_timer is not None:
            self.tab._play_timer.stop()
        for attr in ('pose_analyzer', 'pose_analyzer_2', 'pose_analyzer_3', 'pose_analyzer_4'):
            viewer = getattr(self.tab, attr).viewer3D
            viewer.timer.stop()
            viewer.canvas.close()
        self.tab.close()
        self.tab.deleteLater()
        self.app.processEvents()

    def test_skeletons_render_for_all_four_views_during_seek_and_playback(self):
        with patch.object(self.tab, 'showImage') as display:
            self.tab.ui.showSkeletonCheckBox.setChecked(True)
            self.assertEqual(display.call_count, 4)
            for group, call in enumerate(display.call_args_list):
                source = (self.tab.video_loader, self.tab.video_loader_2)[group // 2].getVideoImage(0)[group % 2]
                self.assertFalse(self.np.array_equal(call.args[0], source))
            self.tab.ui.frameSlider_3.setValue(4)
            self.tab.ui.frameSlider.setValue(3)
            self.assertEqual((self.tab.ui.frameSlider_2.value(), self.tab.ui.frameSlider_3.value()), (3, 7))
            self.tab.playBtnClicked()
            self.tab._play_timer.stop()
            self.tab._playNextFrame()
            self.assertEqual((self.tab.ui.frameSlider_2.value(), self.tab.ui.frameSlider_3.value()), (4, 8))
            for estimator in self.estimators:
                estimator.detectKpt.assert_not_called()
            self.assertTrue(all(drawer.show_skeleton for drawer in self.drawers))

    def test_independent_seek_updates_sync_offset_and_playback_without_snapping_back(self):
        self.tab.ui.frameSlider.setValue(3)
        self.tab.ui.frameSlider_3.setValue(7)
        self.assertEqual(self.tab.ui.frameSlider_2.value(), 3)
        self.assertEqual(self.tab.compare_frame_offset, 4)
        self.tab.ui.frameSlider.setValue(5)
        self.assertEqual((self.tab.ui.frameSlider_2.value(), self.tab.ui.frameSlider_3.value()), (5, 9))
        self.tab.playBtnClicked()
        self.tab._play_timer.stop()
        self.tab.ui.frameSlider_2.setValue(6)
        self.tab._playNextFrame()
        self.assertEqual((self.tab.ui.frameSlider_2.value(), self.tab.ui.frameSlider_3.value()), (7, 10))

    def test_sync_slider_reaches_longer_clip_end_and_toggles_preserve_positions(self):
        self.tab.ui.frameSlider.setValue(16)
        self.assertEqual((self.tab.ui.frameSlider_2.value(), self.tab.ui.frameSlider_3.value()), (11, 16))
        self.tab.ui.showSkeletonCheckBox.setChecked(True)
        self.tab.ui.showBboxCheckBox.setChecked(True)
        self.assertEqual((self.tab.ui.frameSlider_2.value(), self.tab.ui.frameSlider_3.value()), (11, 16))
        self.assertTrue(all(drawer.show_bbox for drawer in self.drawers))

    def test_bottom_overlay_uses_its_own_frame_number(self):
        self.tab.ui.frameSlider_3.setValue(5)
        with patch.object(self.drawers[2], 'drawInfo', wraps=self.drawers[2].drawInfo) as front, \
             patch.object(self.drawers[3], 'drawInfo', wraps=self.drawers[3].drawInfo) as side:
            self.tab.ui.frameSlider.setValue(4)
        self.assertEqual(front.call_args.args[1], 9)
        self.assertEqual(side.call_args.args[1], 9)

    def test_playback_finishes_at_longer_clip_and_restarts(self):
        self.tab.ui.frameSlider.setValue(16)
        self.tab.playBtnClicked()
        self.tab._play_timer.stop()
        self.tab._playNextFrame()
        self.assertEqual((self.tab.ui.frameSlider_2.value(), self.tab.ui.frameSlider_3.value()), (11, 17))
        self.tab._playNextFrame()
        self.assertFalse(self.tab.is_play)
        self.tab.playBtnClicked()
        self.tab._play_timer.stop()
        self.assertTrue(self.tab.is_play)
        self.assertEqual((self.tab.ui.frameSlider_2.value(), self.tab.ui.frameSlider_3.value()), (0, 0))

    def write_events(self, group, data):
        path = self.folder / f'events_{group}.json'
        path.write_text(json.dumps(data), encoding='utf-8')
        return str(path)

    def test_independent_keyframes_and_edits_do_not_change_other_group_or_saved_json(self):
        paths = [self.write_events(group, {'Keyframes': {'preparation_frame': group + 1,
                 'FC': {'frame': fc}, 'MER': {'frame': mer, 'shoulder_angle': None}, 'BR': {'frame': br}}})
                 for group, (fc, mer, br) in enumerate(((3, 5, 8), (7, 10, 15)))]
        before = [Path(path).read_bytes() for path in paths]
        self.tab.display_keyframe_data_from_json(*paths)
        self.tab.ui.footContact_ptn_2.click()
        self.assertEqual((self.tab.ui.frameSlider_2.value(), self.tab.ui.frameSlider_3.value()), (0, 7))
        self.tab.ui.maxER_ptn.click()
        self.assertEqual((self.tab.ui.frameSlider_2.value(), self.tab.ui.frameSlider_3.value()), (5, 7))
        self.tab.keyframe_edits[1, 'wrist_speed_frame'].setValue(14)
        self.assertEqual((self.tab.wrist_speed_frame, self.tab.wrist_speed_frame_2), (8, 14))
        self.assertEqual(self.tab.ui.frameSlider_2.value(), 5)
        self.assertEqual([Path(path).read_bytes() for path in paths], before)

    def test_missing_events_in_one_group_do_not_disable_valid_events_in_other_group(self):
        path = self.write_events(1, {'foot_contact': {'frame_number': 6, 'stride_distance_cm': None},
                                     'max_shoulder_er': {'frame_number': 9, 'shoulder_angle_deg': None},
                                     'release': {'frame_number': None}})
        self.tab.display_keyframe_data_from_json(None, path, is_processed=True)
        self.assertFalse(self.tab.ui.footContact_ptn.isEnabled())
        self.assertTrue(self.tab.ui.footContact_ptn_2.isEnabled())
        self.assertTrue(self.tab.ui.maxER_ptn_2.isEnabled())
        self.assertFalse(self.tab.ui.release_ptn_2.isEnabled())
        self.tab._update_phase_visualization()  # Partial phases must be safe.

    def test_2d_load_restores_all_skeletons_and_builds_each_full_curve(self):
        for index, estimator in enumerate(self.estimators):
            name = ('CF', 'CS')[index % 2] + f'_{index // 2}'
            estimator.person_df.to_json(self.folder / f'{name}.json', orient='records')
            estimator.reset()
        with patch.object(self.tab.pose_analyzer, 'addAnalyzeInfo') as first, \
             patch.object(self.tab.pose_analyzer_3, 'addAnalyzeInfo') as second:
            self.tab.load2DProcessedData()
        self.assertEqual((first.call_count, second.call_count), (12, 18))
        self.assertTrue(all(not estimator.person_df.empty for estimator in self.estimators))

    def save_poses(self, suffix='', offset=None):
        """Write each camera's poses as the 2D page (list) or the 3D page ({Analysis, records}) saves them."""
        for index, estimator in enumerate(self.estimators):
            name = ('CF', 'CS')[index % 2] + f'_{index // 2}'
            rows = json.loads(estimator.person_df.to_json(orient='records'))
            data = rows if offset is None else {'Analysis': {'frame_offset': offset}, 'records': rows}
            (self.folder / f'{name}{suffix}.json').write_text(json.dumps(data), encoding='utf-8')
            estimator.reset()

    def test_2d_load_reads_the_release_json_a_both_view_analysis_saves_as_cf(self):
        self.save_poses()
        for group, (prep, fc) in enumerate(((2, 4), (3, 9))):
            (self.folder / f'CF_{group}_BRandRapsodo.json').write_text(json.dumps({
                'Analysis': {'frame_offset': 2},
                'Keyframes': {'preparation_frame': prep, 'FC': {'frame': fc, 'stride_distance': 80.},
                              'MER': {'frame': fc + 1, 'shoulder_angle': 170.}, 'BR': {'frame': fc + 2}}}),
                encoding='utf-8')
        self.tab.load2DProcessedData()
        self.assertEqual((self.tab.preparation_frame, self.tab.preparation_frame_2), (2, 3))
        self.assertEqual((self.tab.foot_contact_frame, self.tab.foot_contact_frame_2), (4, 9))
        self.assertEqual((self.tab.video_loader.frame_offset, self.tab.video_loader_2.frame_offset), (2, 2))
        self.assertIn('170', self.tab.ui.MER_label_3.text())
        self.assertTrue(all(not estimator.person_df.empty for estimator in self.estimators))

    def test_2d_load_takes_keyframes_found_again_from_the_side_video_alone(self):
        from Src.analysis.pitch_events import EVENT_METHOD
        from Src.analysis.pose_replay import save_pose_timeline
        self.save_poses()
        rules = {'CF_0': 'older', 'CS_0': EVENT_METHOD, 'CF_1': EVENT_METHOD, 'CS_1': EVENT_METHOD}
        for name, event_method in rules.items():
            alone = name.startswith('CS')
            first, second = name.replace('CF', 'CS') if alone else name, name.replace('CF', 'CS')
            (self.folder / f'{name}_BRandRapsodo.json').write_text(json.dumps({
                'video_name': first, 'video_name_2': second, 'wrist_point': [50, 60] if alone else [10, 20],
                'Analysis': {'event_detection': event_method, 'frame_offset': 0 if alone else 2,
                             'pose_frame_number_space': 'playback_timeline'},
                'Keyframes': {'preparation_frame': 1, 'FC': {'frame': 4 if alone else 3},
                              'MER': {'frame': 6 if alone else 5}, 'BR': {'frame': 7}}}), encoding='utf-8')
        # The side view's poses were last saved on its own timeline (A) and with the front view (B).
        save_pose_timeline(self.folder, 'CS_0', 'CS_0', 'CS_0', 0)
        save_pose_timeline(self.folder, 'CS_1', 'CF_1', 'CS_1', 2)
        self.tab.load2DProcessedData()
        tab = self.tab
        self.assertEqual((tab.preparation_frame, tab.foot_contact_frame, tab.max_shoulder_angle_frame,
                          tab.wrist_speed_frame), (3, 6, 8, 9))
        self.assertEqual((tab.foot_contact_frame_2, tab.max_shoulder_angle_frame_2, tab.wrist_speed_frame_2), (3, 5, 7))
        self.assertEqual((tab.video_loader.frame_offset, tab.video_loader_2.frame_offset), (2, 2))
        self.assertEqual(tab.br_points, [[50, 60], [10, 20]])
        nose = [estimator.getPersonDf(frame_num=6, is_select=True, is_kpt=True)[0][0] for estimator in self.estimators]
        self.assertEqual(nose, [46, 44, 46, 46])  # side view A: its own frame 4

    def test_2d_load_tells_when_a_left_handers_keyframes_come_from_older_rules(self):
        self.save_poses()
        notice = '下組 B 左投的關鍵幀是舊規則找的'
        for manual, shown in (([], True), (['br'], False)):
            for group, hand in enumerate(('right', 'left')):
                (self.folder / f'CF_{group}_BRandRapsodo.json').write_text(json.dumps({
                    'Analysis': {'event_detection': 'older', 'pitch_hand': hand, 'manual_events': manual},
                    'Keyframes': {'BR': {'frame': 5}}}), encoding='utf-8')
            self.tab.load2DProcessedData()
            self.assertEqual(notice in self.tab.graph_status.text(), shown)
            self.assertNotIn('上組 A 左投', self.tab.graph_status.text())

    def test_3d_load_reads_the_newest_method_the_3d_page_saved(self):
        self.save_poses('_legacy_poses', offset=1)
        for group in range(2):
            for method, fc in (('pnp', 3), ('legacy', 5 + group)):
                (self.folder / f'CF_{group}_{method}_keyframes.json').write_text(json.dumps({
                    'knee_up': {'frame_number': 1}, 'foot_contact': {'frame_number': fc},
                    'max_shoulder_er': {'frame_number': fc + 1, 'shoulder_angle_deg': 160.},
                    'release': {'frame_number': fc + 2, 'wrist_speed_mps': 30.}}), encoding='utf-8')
            # legacy is newer than pnp; pnp has no pose files and must not be chosen
            stamp = os.path.getmtime(self.folder / f'CF_{group}_legacy_keyframes.json')
            os.utime(self.folder / f'CF_{group}_pnp_keyframes.json', (stamp - 60, stamp - 60))
        self.tab.loadProcessedData()
        self.assertEqual((self.tab.foot_contact_frame, self.tab.foot_contact_frame_2), (5, 6))
        self.assertEqual((self.tab.video_loader.frame_offset, self.tab.video_loader_2.frame_offset), (1, 1))
        self.assertTrue(all(not estimator.person_df.empty for estimator in self.estimators))
        self.assertNotIn('缺少', self.tab.graph_status.text())

    def test_3d_load_still_reads_pitches_saved_before_the_method_suffix(self):
        self.save_poses()
        for group in range(2):
            (self.folder / f'CF_{group}_keyframes.json').write_text(json.dumps({
                'knee_up': {'frame_number': 2}, 'foot_contact': {'frame_number': 7},
                'max_shoulder_er': {'frame_number': 8}, 'release': {'frame_number': 9}}), encoding='utf-8')
        self.tab.loadProcessedData()
        self.assertEqual((self.tab.foot_contact_frame, self.tab.foot_contact_frame_2), (7, 7))
        self.assertTrue(all(not estimator.person_df.empty for estimator in self.estimators))

    def curve(self, analyzer):
        return self.np.asarray(analyzer.get_frame_angleOrSpeed_data(speed_name='shoulder_hiple_angle')[1], float)

    def test_curve_takes_the_front_view_first_and_each_pitchers_own_hand(self):
        from Src.UI_Control.tests.test_body_angles import Rig, delivery, pose_rows
        second = self.folder / 'second'
        second.mkdir()
        self.tab.video_loader_2.folder_path = str(second)
        # Group A says right in its 2D result; group B only has the recording's hand.
        (self.folder / 'CF_0_BRandRapsodo.json').write_text(json.dumps({
            'Analysis': {'pitch_hand': 'right', 'frame_offset': 0}}), encoding='utf-8')
        (second / 'recording_context.json').write_text(json.dumps({
            'schema': 'pitch_recording_v1', 'pitch_hand': 'left'}), encoding='utf-8')
        for group, (folder, hand, frames) in enumerate(((self.folder, 'right', 12), (second, 'left', 18))):
            for camera, prefix in enumerate(('CF', 'CS')):
                (folder / f'{prefix}_{group}.json').write_text(
                    json.dumps(pose_rows(delivery(hand, frames), camera)), encoding='utf-8')
        for analyzer in (self.tab.pose_analyzer, self.tab.pose_analyzer_3):
            viewer = analyzer.viewer3D
            viewer.K_L, viewer.K_R, viewer.F = Rig.K_SIDE, Rig.K_FRONT, Rig.fundamental()
        self.tab.load2DProcessedData()
        for analyzer, frames in ((self.tab.pose_analyzer, 12), (self.tab.pose_analyzer_3, 18)):
            self.np.testing.assert_allclose(self.curve(analyzer), [35.] * frames, atol=1.)
        self.assertEqual([label.text().split(':')[0] for label in (self.tab.ui.BR_label_2, self.tab.ui.BR_label_6)],
                         ['右手腕速度', '左手腕速度'])

    def write_3d_result(self, group, method, **analysis):
        """What the 3D page saves for one pitch: keyframes and per-frame values."""
        analysis = {'method': method, 'frame_offset': 0, **analysis}
        for kind, data in (('keyframes', {'foot_contact': {'frame_number': 4, 'shoulder_hip_angle_deg': 41.},
                                          'max_shoulder_er': {'frame_number': 6, 'shoulder_angle_deg': 160.},
                                          'release': {'frame_number': 8, 'wrist_speed_mps': 30.}}),
                           ('analysis', {'frames': [{'frame_number': n, 'shoulder_hiple_angle': 40. + n / 4.}
                                                    for n in range(12)]})):
            (self.folder / f'CF_{group}_{method}_{kind}.json').write_text(
                json.dumps({'Analysis': analysis, **data}), encoding='utf-8')

    def test_3d_curve_is_the_one_the_3d_page_saved_with_its_calibration(self):
        self.save_poses('_pnp_poses', offset=0)
        self.write_3d_result(0, 'pnp', pitch_hand='right', value_rules=2)
        self.write_3d_result(1, 'pnp', pitch_hand='left', value_rules=2)
        self.tab.loadProcessedData()
        for analyzer in (self.tab.pose_analyzer, self.tab.pose_analyzer_3):
            self.np.testing.assert_allclose(self.curve(analyzer), 40. + self.np.arange(12) / 4.)
        self.assertEqual(self.tab.ui.FC_label.text().split()[0], '41.0')
        self.assertTrue(self.tab.ui.BR_label_6.text().startswith('左手腕速度'))
        self.assertNotIn('舊的算法', self.tab.graph_status.text())

    def test_3d_values_of_the_old_rules_are_not_shown(self):
        self.save_poses('_pnp_poses', offset=0)
        self.write_3d_result(0, 'pnp', pitch_hand='right', value_rules=2)
        self.write_3d_result(1, 'pnp', heel_halpe_index=25)  # saved before 2026-12-24
        self.tab.loadProcessedData()
        self.assertEqual(len(self.curve(self.tab.pose_analyzer)), 12)
        self.assertTrue(self.tab.pose_analyzer_3.analyze_df.empty)
        self.assertEqual([label.text() for label in self.tab._metric_labels(1)], ['—'] * 3)
        self.assertEqual(self.tab.foot_contact_frame_2, 4)  # the keyframes are still right
        self.assertIn('下組 B 的 3D 數值是舊的算法', self.tab.graph_status.text())
        self.assertNotIn('上組 A', self.tab.graph_status.text())
        self.tab.initGraph()  # an empty curve must still draw
        self.tab.ui.frameSlider.setValue(3)

    def test_chart_has_visible_curves_and_uses_each_groups_actual_frame(self):
        for analyzer, count, bias in ((self.tab.pose_analyzer, 12, 0), (self.tab.pose_analyzer_3, 18, 20)):
            analyzer.analyze_df = self.pd.DataFrame({'frame_number': range(count),
                                                   'shoulder_hiple_angle': [float(f + bias) for f in range(count)]})
        self.tab.initGraph()
        self.tab.ui.frameSlider_3.setValue(4)
        self.tab.ui.frameSlider.setValue(2)
        graph = self.tab.graph_plotter
        self.assertEqual(len(graph._displayed_plots), 1)
        self.assertGreaterEqual(self.tab.ui.graph_widget.minimumHeight(), 180)
        self.assertEqual(graph.scatters_1[2].data['y'].tolist(), [2.])
        self.assertEqual(graph.scatters_2[2].data['y'].tolist(), [26.])
        self.tab.pose_analyzer_3.analyze_df.loc[6, 'shoulder_hiple_angle'] = float('nan')
        self.tab.pose_analyzer_3._frame_data_cache.clear()
        self.tab._update_graph()
        self.assertEqual(len(graph.scatters_2[2].data), 0)


if __name__ == '__main__':
    unittest.main()

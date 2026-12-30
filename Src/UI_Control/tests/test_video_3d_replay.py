"""Real Qt 3D-page regression tests and synthetic metric geometry (no inference)."""
import gc
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

UI_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(UI_DIR.parents[1]))
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
os.environ.setdefault('CONDA_PREFIX', sys.prefix)
os.environ['QT_QPA_FONTDIR'] = 'C:/Windows/Fonts'


class Video3DFixture(unittest.TestCase):
    """The 3D page with two short clips, a real-size rig and matching skeletons."""
    @classmethod
    def setUpClass(cls):
        old = os.getcwd()
        os.chdir(UI_DIR)
        cls.addClassCleanup(os.chdir, old)
        import Src.UI_Control.main as main
        import cv2
        import numpy as np
        import pandas as pd
        import Src.UI_Control.widgets.video_widget_2 as video_widget_2
        from PyQt5.QtWidgets import QApplication
        from Src.UI_Control.viewers.metric_3d_viewer import MetricTriangulate3DViewer
        cls.cv2, cls.np, cls.pd = cv2, np, pd
        cls.module, cls.Viewer = video_widget_2, MetricTriangulate3DViewer
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.rig_path = self.folder / 'stereo.json'
        self.K = self.np.array([[700., 0, 320], [0, 700., 240], [0, 0, 1]])
        self.dist = self.np.array([.03, -.005, .001, -.001, 0.])
        camera = {'intrinsic_matrix': self.K.tolist(), 'distortion_coefficients': self.dist.tolist(), 'image_size': [640, 480]}
        self.rig = {'schema': 'metric_stereo_v1', 'method': 'pnp', 'units': 'mm',
                    'coordinate_convention': 'X_cs = R_cs_from_cf @ X_cf + t_cs_from_cf_mm',
                    'intrinsics': {'cf': camera, 'cs': camera},
                    'R_cs_from_cf': self.np.eye(3).tolist(), 't_cs_from_cf_mm': [-1000., 0, 0], 'warnings': []}
        self.rig_path.write_text(json.dumps(self.rig), encoding='utf-8')
        self.viewers = []
        self.tab = None
        self.addCleanup(self.close_all)

    def close_all(self):
        self.finish_jobs()
        if self.tab is not None:
            self.tab.is_play = False
            self.tab._set_analysis_running(False)
            if hasattr(self.tab, '_play_timer'):
                self.tab._play_timer.stop()
            self.viewers.extend([self.tab.viewer3d, self.tab.pose_analyzer.viewer3D, self.tab.pose_analyzer_2.viewer3D])
            self.tab.close()
        for viewer in {v for v in self.viewers if v is not None}:
            viewer.timer.stop()
            viewer.canvas.close()
        self.app.processEvents()

    def finish_jobs(self):
        """Background work is done and its result has reached the window."""
        from Src.UI_Control.widgets.calibration_choice import BackgroundJob
        BackgroundJob.wait_all()
        self.app.processEvents()

    def viewer(self, camera='cf'):
        viewer = self.Viewer(self.rig_path, camera, 60.)
        self.viewers.append(viewer)
        return viewer

    def points(self, shift=0.):
        rng = self.np.random.default_rng(2)
        xyz = rng.uniform([-300, -800, 4500], [500, 700, 6000], (26, 3))
        xyz[:, 0] += shift
        pairs = []
        for translation in ([0., 0, 0], [-1000., 0, 0]):
            pixels = self.cv2.projectPoints(xyz, self.np.zeros(3), self.np.array(translation), self.K, self.dist)[0].reshape(-1, 2)
            pairs.append({'keypoints': self.np.c_[pixels, self.np.full(26, .99)].tolist()})
        return xyz / 1000., pairs

    def setup_tab(self, mock_events=True):
        # These clips are too short to show how far they are apart; most tests want 0.
        usual = patch('Src.analysis.camera_sync.PAIR_OFFSET', 0)
        usual.start()
        self.addCleanup(usual.stop)
        self.tab = self.module.PoseVideoTabControl(SimpleNamespace(setImageSize=Mock()))
        tab, loader = self.tab, self.tab.video_loader
        loader.video_name, loader.video_name_2 = 'CF_test', 'CS_test'
        loader.folder_path = str(self.folder)
        loader.video_path, loader.video_path_2 = (str(self.folder / (n + '.avi')) for n in (loader.video_name, loader.video_name_2))
        frames = [self.np.full((480, 640, 3), 40 + n, self.np.uint8) for n in range(12)]
        for path in (loader.video_path, loader.video_path_2):
            writer = self.cv2.VideoWriter(path, self.cv2.VideoWriter_fourcc(*'MJPG'), 60, (640, 480))
            self.assertTrue(writer.isOpened())
            for frame in frames:
                writer.write(frame)
            writer.release()
        loader.video_frames, loader.video_frames_2 = frames, [f.copy() for f in frames]
        loader.total_frames, loader.video_fps = 12, 60.
        loader.video_size, loader.is_loading = (640, 480), False
        # 預設已改回學姊的方法（legacy）；這組測試驗證的是棋盤 PnP 公制模式，需明確選取
        self.assertEqual(tab.calibration_combo.currentData(), 'legacy')
        tab.calibration_combo.setCurrentIndex(tab.calibration_combo.findData('pnp'))
        tab.calibration_path.setText(str(self.rig_path))
        tab.updateVideoInfo()
        tab._analysis_timer.stop()  # Drive the sequential scan deterministically.
        self.assertTrue(tab._calibration_ready, tab.calibration_status.text())
        rows = [[], []]
        for f in range(12):
            _, pairs = self.points(shift=f * 10.)
            for i in range(2):
                rows[i].append({'frame_number': f, 'person_id': 1, 'bbox': [0, 0, 639, 479], 'keypoints': pairs[i]['keypoints']})
        for estimator, data in zip((tab.pose_estimater, tab.pose_estimater_2), rows):
            estimator.setProcessedData(self.pd.DataFrame(data))
            estimator.detectKpt = Mock(return_value=(None, None, 60))
        tab.preparation_frame, tab.foot_contact_frame = 2, 4
        tab.max_shoulder_angle_frame, tab.wrist_speed_frame = 7, 11
        tab.mer_locked = tab.release_locked = True
        if mock_events:
            # This camera geometry fixture is not a pitching motion. Keep event
            # timing deterministic while exercising real reconstruction and I/O.
            from Src.analysis.pitch_events import PitchEvents
            events = patch.object(self.module, 'detect_pitch_events', return_value=PitchEvents(2, 4, 7, 11, True, True))
            events.start()
            self.addCleanup(events.stop)
        return tab

    def run_tab_frames(self, tab, passes=1):
        if not tab._analysis_running:
            tab.toggleDetect()
        for f in range(passes * tab.video_loader.total_frames):
            tab._analysis_timer.stop()
            tab._analyze_next_frame()
        self.assertTrue(tab._analysis_complete, tab.calibration_status.text())
        tab._play_timer.stop()
        tab.is_play = False

    def saved(self, method, kind):
        return json.loads((self.folder / f'CF_test_{method}_{kind}.json').read_text(encoding='utf-8'))

    def reload(self, tab, offset=None):
        """Open the pitch again, or set another offset and apply it; whether it is analysed again."""
        if offset is None:
            tab.updateVideoInfo()
        else:
            tab.offset_spin.setValue(offset)
            tab.apply_calibration()
        analysing = tab._analysis_running
        tab._analysis_timer.stop()
        if hasattr(tab, '_play_timer'):
            tab._play_timer.stop()
        tab.is_play = False
        return analysing


class Video3DTests(Video3DFixture):
    def test_recording_context_restores_left_hand_and_saved_metric_calibration(self):
        tab = self.setup_tab()
        saved = self.folder / 'calibration_pnp.json'
        saved.write_text(json.dumps(self.rig), encoding='utf-8')
        (self.folder / 'recording_context.json').write_text(json.dumps({
            'schema': 'pitch_recording_v1', 'pitch_hand': 'left',
            'front': 'front', 'side': 'side-L', 'calibrations': {'pnp': saved.name}}), encoding='utf-8')
        tab.calibration_combo.setCurrentIndex(tab.calibration_combo.findData('legacy'))
        tab.updateVideoInfo()
        tab._analysis_timer.stop()
        self.assertEqual(tab.pitch_hand, 'left')
        self.assertEqual(tab.heel_combo.currentData(), 24)
        self.assertEqual(tab.pose_estimater.pitch_hand_id, 9)
        self.assertEqual(tab.calibration_combo.currentData(), 'pnp')
        self.assertEqual(Path(tab.calibration_path.text()), saved)
        self.assertTrue(tab._calibration_ready, tab.calibration_status.text())

    def test_distortion_and_camera_order_recover_true_scale(self):
        xyz, pairs = self.points()
        for order in ('cf', 'cs'):
            viewer = self.viewer(order)
            viewer.add_2d_keypoints(*(pairs if order == 'cf' else pairs[::-1]), 0)
            self.np.testing.assert_allclose(viewer.all_3d_frames[0], xyz, atol=1e-6)
            _, moved = self.points(650.)
            viewer.add_2d_keypoints(*(moved if order == 'cf' else moved[::-1]), 1)
            self.assertAlmostEqual(viewer.displacement(1), .65, places=6)
            self.assertAlmostEqual(viewer.joint_speed(25, 1), 39., places=5)

    def test_release_checkbox_updates_both_images_and_3d_marker_for_each_hand(self):
        tab = self.setup_tab()
        self.run_tab_frames(tab)
        from Src.UI_Control.rendering.release_points import release_point
        for wrist in (10, 9):
            for estimator in (tab.pose_estimater, tab.pose_estimater_2):
                estimator.setPitchHandId(wrist)
            with patch.object(tab, 'showImage') as show:
                tab.ui.showBR_checkBox.setChecked(True)
                self.assertTrue(tab.viewer3d.release_marker.visible)
                points = [release_point(estimator, tab.wrist_speed_frame)
                          for estimator in (tab.pose_estimater, tab.pose_estimater_2)]
                self.assertNotEqual(points[0], points[1])
                enabled = [call.args[0].copy() for call in show.call_args_list[-2:]]
                tab.ui.showBR_checkBox.setChecked(False)
                self.assertFalse(tab.viewer3d.release_marker.visible)
                for image, call in zip(enabled, show.call_args_list[-2:]):
                    self.assertFalse(self.np.array_equal(image, call.args[0]))

    def test_nothing_is_measured_at_a_hand_hidden_at_release(self):
        """A candidate release (hand out of sight) has no wrist position: no speed, distance or marker."""
        from Src.analysis.pitch_events import PitchEvents
        tab = self.setup_tab()
        with patch.object(tab.image_drawer, 'draw_styled_metric', side_effect=lambda image, *args, **kw: image) as drawn:
            def labels():
                names = [call.args[2] for call in drawn.call_args_list]
                drawn.reset_mock()
                return names
            self.run_tab_frames(tab)
            self.assertIn('手腕速度', labels())
            self.assertNotEqual(tab.ui.BR_label_3.text(), '--\n--')
            with patch.object(self.module, 'detect_pitch_events', return_value=PitchEvents(2, 4, 7, 11, True, False)):
                self.run_tab_frames(tab)
            names = labels()
        self.assertNotIn('手腕速度', names)
        self.assertNotIn('初始腳跟至手腕3D距離', names)
        self.assertIn('前膝彎曲', names)            # the stride leg is in sight all the same
        self.assertEqual(tab.ui.BR_label_3.text(), '--\n--')
        self.assertIn('候選', tab.ui.release_label.text())
        tab.ui.showBR_checkBox.setChecked(True)
        self.assertFalse(tab.viewer3d.release_marker.visible)
        release = self.saved('pnp', 'keyframes')['release']
        self.assertEqual(release['frame_number'], 11)
        self.assertEqual([release['wrist_speed_mps'], release['extension_distance_cm']], [None, None])

    def test_a_pitch_without_rapsodo_numbers_can_be_opened(self):
        """`metrics` is null when the tablet's numbers were not read; the picture may be missing too."""
        import base64
        tab = self.setup_tab()
        picture = base64.b64encode(self.cv2.imencode('.png', self.np.full((30, 20, 3), 90, self.np.uint8))[1]).decode()
        full = {'roi_frame_1': picture, 'roi_frame_2': picture,
                'metrics': {'velocity_mph': 133.1, 'total_spin_rpm': 2026, 'spin_direction': '01:04'}}

        def opened(name, data):
            for path in self.folder.glob('*_BRandRapsodo.json'):
                path.unlink()
            if data is not None:
                (self.folder / f'{name}_BRandRapsodo.json').write_text(json.dumps(data), encoding='utf-8')
            with patch.object(tab.video_loader, 'loadVideo'), patch.object(tab, 'checkVideoLoad') as check:
                tab.loadVideo(video_path=str(self.folder / 'CF_test.avi'))
            check.assert_called_once_with()
            return tab.ui.RapsodoDataLabel_2.text(), tab.rapsodo_picture.pixmap, tab.spin_direction_widget._direction

        for name in ('CF_test', 'CS_test'):
            text, pixmap, direction = opened(name, full)
            self.assertIn('133.1', text)
            self.assertIn('2026', text)
            self.assertEqual((pixmap.width(), pixmap.height()), (46, 30))     # both crops, not stretched
            self.assertEqual(direction, '01:04')
        text, pixmap, direction = opened('CF_test', dict(full, metrics=None))
        self.assertIn('N/A', text)
        self.assertIsNotNone(pixmap)
        self.assertIn('N/A', opened('CF_test', dict(full, metrics={'velocity_mph': None}))[0])
        for data in (None, {}, {'metrics': None, 'roi_frame_1': None}, {'roi_frame_1': 'not a picture'}):
            with self.subTest(data=data):           # nothing of the pitch opened before stays
                opened('CF_test', full)
                self.assertEqual(opened('CF_test', data), ('', None, 'N/A'))

    def test_rejected_joint_and_degenerate_ray_do_not_crash_other_joints(self):
        viewer = self.viewer()
        xyz, pairs = self.points()
        pairs[0]['keypoints'][10][2] = .1
        pairs[1]['keypoints'][4][:2] = pairs[0]['keypoints'][4][:2]
        pairs[1]['keypoints'][3][1] += 100
        viewer.add_2d_keypoints(*pairs, 0)
        self.assertTrue(self.np.isnan(viewer.all_3d_frames[0][[3, 4, 10]]).all())
        self.np.testing.assert_allclose(viewer.all_3d_frames[0][25], xyz[25], atol=1e-6)
        self.assertTrue(self.np.isnan(viewer.arm_cocking_angle(0)))
        viewer.save_to_json(self.folder / 'points.json')
        saved = json.loads((self.folder / 'points.json').read_text())
        self.assertEqual(saved['frames'][0]['keypoints'][10], [None] * 3)

    def test_velocity_does_not_bridge_missing_frames(self):
        viewer = self.viewer()
        for f in (0, 2):
            _, pairs = self.points(f * 10.)
            viewer.add_2d_keypoints(*pairs, f)
        self.assertTrue(self.np.isnan(viewer.joint_speed(10, 2)))

    def test_full_analysis_exports_last_frame_br_without_skeleton_checkbox(self):
        tab = self.setup_tab()
        tab.ui.showSkeletonCheckBox.setChecked(False)
        self.assertFalse(tab.ui.showSkeletonCheckBox.isChecked())
        self.run_tab_frames(tab)
        output = json.loads((self.folder / 'CF_test_pnp_keyframes.json').read_text(encoding='utf-8'))
        self.assertEqual(output['release']['frame_number'], 11)
        self.assertAlmostEqual(output['foot_contact']['stride_distance_cm'], 4., places=5)
        self.assertEqual(len(output['Analysis']['analyzed_frames']), 12)
        self.assertEqual(output['Analysis']['calibration_snapshot'], self.rig)
        self.assertTrue((self.folder / 'CF_test_pnp_analysis.json').is_file())
        self.assertTrue((self.folder / 'CS_test_pnp_poses.json').is_file())
        gc.collect()
        self.app.processEvents()
        for view in (tab.ui.fcView, tab.ui.merView, tab.ui.brView):
            self.assertIs(view.scene().parent(), view)
            self.assertEqual(len(view.scene().items()), 1)
        tab._render_keyframe_results()
        self.assertEqual(len(tab.ui.brView.scene().items()), 1)

    def test_restore_without_roi_and_reject_stale_calibration(self):
        tab = self.setup_tab()
        self.run_tab_frames(tab)
        tab.is_processed = True
        tab.updateVideoInfo()
        self.assertEqual(tab.wrist_speed_frame, 11)
        self.assertEqual(len(tab.viewer3d.all_3d_frames), 12)
        tab.viewer3d.set_frame(7)
        self.assertTrue(tab.viewer3d._camera_range_initialized)
        self.assertEqual(len(tab.ui.merView.scene().items()), 1)
        self.rig['t_cs_from_cf_mm'][0] = -1100.
        self.rig_path.write_text(json.dumps(self.rig), encoding='utf-8')
        tab.updateVideoInfo()
        self.assertIsNone(tab.wrist_speed_frame)
        self.assertEqual(len(tab.viewer3d.all_3d_frames), 0)

    def analyse_delivery(self, tab, hand, method):
        """Analyse one synthetic delivery thrown with this hand and return the saved keyframes."""
        from Src.UI_Control.tests.test_body_angles import Rig, delivery
        tab.set_pitch_hand(hand)
        tab.calibration_combo.setCurrentIndex(tab.calibration_combo.findData(method))
        if method == 'legacy':  # the recording's own F matrix, for either hand
            (self.folder / 'calibration.json').write_text(json.dumps({
                'front': 'F', 'side': 'S', 'K_F': Rig.K_FRONT.tolist(), 'K_S': Rig.K_SIDE.tolist(),
                'dist_F': [0.] * 5, 'dist_S': [0.] * 5, 'F': Rig.fundamental().tolist()}), encoding='utf-8')
        else:
            tab.calibration_path.setText(str(self.rig_path))
        self.assertTrue(tab._apply_selected_calibration(), tab.calibration_status.text())
        rows = [[], []]
        for frame, body in enumerate(delivery(hand, 12)):
            views = Rig.poses(body) if method == 'legacy' else [
                self.np.c_[self.cv2.projectPoints((body + [0., 0., 6.]) * 1000., self.np.zeros(3), self.np.array(t),
                                                  self.K, self.dist)[0].reshape(-1, 2), self.np.full(26, .99)].tolist()
                for t in ([0., 0, 0], [-1000., 0, 0])]
            for camera in range(2):
                rows[camera].append({'frame_number': frame, 'person_id': 1, 'bbox': [0, 0, 639, 479],
                                     'keypoints': views[camera]})
        for estimator, data in zip((tab.pose_estimater, tab.pose_estimater_2), rows):
            estimator.setProcessedData(self.pd.DataFrame(data))
        self.run_tab_frames(tab)
        return self.saved(method, 'keyframes')

    def change_result(self, method, change):
        """Rewrite the saved keyframes and per-frame values as an older program left them."""
        for kind in ('keyframes', 'analysis'):
            data = self.saved(method, kind)
            change(data)
            (self.folder / f'CF_test_{method}_{kind}.json').write_text(json.dumps(data), encoding='utf-8')

    @staticmethod
    def without_hand_and_with_wrong_sign(data):
        """A result from before 2026-12-24."""
        for field in ('value_rules', 'pitch_hand', 'label_frames'):
            del data['Analysis'][field]
        for row in [data.get('foot_contact', {}), *data.get('frames', [])]:
            for name in ('shoulder_hip_angle_deg', 'shoulder_hiple_angle'):
                if name in row:
                    row[name] = -row[name]

    def test_a_left_hander_is_saved_with_the_values_of_the_same_right_handed_delivery(self):
        tab = self.setup_tab()
        for method, digits in (('pnp', 4), ('legacy', 0)):  # the F-matrix viewer shows whole degrees
            with self.subTest(method=method):
                results = {}
                for hand, side, wrist in (('right', '右', 'right wrist'), ('left', '左', 'left wrist')):
                    data = self.analyse_delivery(tab, hand, method)
                    self.assertEqual(data['Analysis']['pitch_hand'], hand)
                    self.assertTrue(tab.ui.BR_label_2.text().startswith(side + '手腕速度'))
                    if method == 'pnp':
                        self.assertIn(wrist, data['Analysis']['extension_definition'])
                    results[hand] = [data[event][name] for event, name in (
                        ('foot_contact', 'shoulder_hip_angle_deg'), ('foot_contact', 'stride_distance_cm'),
                        ('max_shoulder_er', 'shoulder_angle_deg'), ('release', 'wrist_speed_mps'),
                        ('release', 'extension_distance_cm'))]
                self.np.testing.assert_allclose(results['left'], results['right'], atol=1e-5)
                angles = self.np.array(results['right'])[[0, 2]]  # 35.5 at FC; 62.4 - 7 * 8 behind vertical at MER
                self.np.testing.assert_allclose(angles, [35.5, 96.4], atol=1e-4 if digits else 1.)

    def test_an_older_result_gets_the_right_sign_and_keeps_its_manual_keyframes(self):
        tab = self.setup_tab()
        for method, digits in (('pnp', 4), ('legacy', 0)):
            with self.subTest(method=method):
                self.analyse_delivery(tab, 'right', method)
                tab.ui.frameSlider.setValue(5)
                tab._set_manual_event('foot_contact_frame')
                self.change_result(method, self.without_hand_and_with_wrong_sign)
                self.assertLess(self.saved(method, 'keyframes')['foot_contact']['shoulder_hip_angle_deg'], 0)
                self.assertTrue(self.reload(tab))
                self.run_tab_frames(tab)
                for estimator in (tab.pose_estimater, tab.pose_estimater_2):
                    estimator.detectKpt.assert_not_called()  # the saved skeletons were used
                self.assertEqual((tab.foot_contact_frame, tab._manual_events), (5, {'foot_contact_frame': 5}))
                self.assertTrue(tab.ui.FC_label.text().startswith('35.'), tab.ui.FC_label.text())
                data = self.saved(method, 'keyframes')
                self.assertEqual(data['foot_contact']['frame_number'], 5)
                self.assertAlmostEqual(data['foot_contact']['shoulder_hip_angle_deg'], 35.5, delta=1e-4 if digits else 1.)
                self.assertEqual(data['Analysis']['manual_events'], ['foot_contact_frame'])
                # From now on it is an up-to-date result: loading it again writes nothing.
                before = {p.name: p.read_bytes() for p in self.folder.glob('*.json')}
                self.assertFalse(self.reload(tab))
                self.assertEqual(before, {p.name: p.read_bytes() for p in self.folder.glob('*.json')})

    def test_older_rules_look_again_for_all_keyframes_but_the_corrected_ones(self):
        from Src.analysis.pitch_events import PitchEvents
        tab = self.setup_tab()
        self.analyse_delivery(tab, 'left', 'pnp')
        self.assertFalse(self.reload(tab))
        tab.ui.frameSlider.setValue(5)
        tab._set_manual_event('foot_contact_frame')
        self.change_result('pnp', lambda data: data['Analysis'].update(event_detection='side_view_release_anchored_v4'))
        with patch.object(self.module, 'detect_pitch_events', return_value=PitchEvents(1, 3, 6, 9, True, True)):
            self.assertTrue(self.reload(tab))
            self.run_tab_frames(tab)
        data = self.saved('pnp', 'keyframes')
        self.assertEqual([data[event]['frame_number'] for event in ('foot_contact', 'max_shoulder_er', 'release')], [5, 6, 9])
        self.assertEqual(data['Analysis']['manual_events'], ['foot_contact_frame'])
        self.assertEqual(data['Analysis']['event_detection'], self.module.EVENT_METHOD)

    def test_corrections_survive_new_skeletons_another_offset_method_or_folder(self):
        tab = self.setup_tab()
        self.analyse_delivery(tab, 'right', 'pnp')
        tab.ui.frameSlider.setValue(5)
        tab._set_manual_event('foot_contact_frame')
        rows = tab.pose_estimater_2.person_df.to_dict('records')

        def new_skeletons():
            (self.folder / 'CS_test.json').write_text(json.dumps(rows), encoding='utf-8')

        def copied_elsewhere():
            def change(data):
                for source in data['Analysis']['sources'].values():
                    source.update(path='D:/elsewhere/' + Path(source['path']).name, mtime_ns=1)
            self.change_result('pnp', change)

        for name, change, offset, frame in (('skeletons', new_skeletons, None, 5), ('folder', copied_elsewhere, None, 5),
                                            ('offset', lambda: None, 1, 6)):
            with self.subTest(changed=name):
                change()
                self.assertTrue(self.reload(tab, offset))
                self.run_tab_frames(tab)
                self.assertEqual(self.saved('pnp', 'keyframes')['foot_contact']['frame_number'], frame)
        tab.calibration_combo.setCurrentIndex(tab.calibration_combo.findData('legacy'))
        self.assertTrue(tab._apply_selected_calibration(), tab.calibration_status.text())
        self.assertEqual(tab._manual_events, {'foot_contact_frame': 6})
        # The same name, but another video: nothing was corrected there.
        Path(tab.video_loader.video_path).write_bytes(b'x')
        tab.updateVideoInfo()
        self.assertEqual(tab._manual_events, {})

    def test_labels_of_the_2d_tab_are_used_and_followed(self):
        from Src.analysis.keyframe_labels import save_labels
        tab = self.setup_tab()
        self.run_tab_frames(tab)
        self.assertTrue(self.reload(tab, offset=1))     # a label counts the side video's own frames
        self.run_tab_frames(tab)
        self.assertEqual((tab.foot_contact_frame, tab.max_shoulder_angle_frame, tab.wrist_speed_frame), (4, 7, 11))
        for labels, frames in (({'fc': 5, 'mer': 8}, (6, 9, 11)), ({'mer': 3}, (None, 4, 11)), ({}, (4, 7, 11))):
            with self.subTest(labels=labels):
                save_labels(self.folder, 'CS_test', labels)
                self.assertTrue(self.reload(tab), 'other labels need other values')
                self.run_tab_frames(tab)
                self.assertEqual((tab.foot_contact_frame, tab.max_shoulder_angle_frame, tab.wrist_speed_frame), frames)
                self.assertEqual(self.saved('pnp', 'keyframes')['Analysis']['manual_events'], [])
                self.assertFalse(self.reload(tab))

    def test_the_newer_of_a_label_and_a_correction_counts(self):
        from Src.analysis.keyframe_labels import save_labels
        tab = self.setup_tab()
        self.run_tab_frames(tab)

        def correct(attr, frame):
            tab.ui.frameSlider.setValue(frame)
            tab._set_manual_event(attr)

        def opened_again():
            if self.reload(tab):
                self.run_tab_frames(tab)
            self.assertFalse(self.reload(tab), 'the same pitch would be analysed every time')
            return [tab.foot_contact_frame, tab.max_shoulder_angle_frame, tab.wrist_speed_frame], sorted(tab._manual_events)

        correct('foot_contact_frame', 5)
        save_labels(self.folder, 'CS_test', {'fc': 3})          # labelled in the 2D tab afterwards
        self.assertEqual(opened_again(), ([3, 7, 11], []))
        correct('foot_contact_frame', 5)                        # corrected here knowing the label
        self.assertEqual(opened_again(), ([5, 7, 11], ['foot_contact_frame']))
        save_labels(self.folder, 'CS_test', {'fc': 3, 'mer': 8})
        self.assertEqual(opened_again(), ([5, 8, 11], ['foot_contact_frame']))
        correct('foot_contact_frame', 6)
        save_labels(self.folder, 'CS_test', {'fc': 3, 'mer': 5})    # the correction is now behind the new label
        self.assertEqual(opened_again(), ([3, 5, 11], []))
        # A label made while the pitch is open here is older than a correction after it.
        save_labels(self.folder, 'CS_test', {'fc': 2, 'mer': 5})
        correct('foot_contact_frame', 4)
        self.assertEqual(opened_again(), ([4, 5, 11], ['foot_contact_frame']))
        save_labels(self.folder, 'CS_test', {'mer': 5})             # so is one taken away
        correct('foot_contact_frame', 1)
        self.assertEqual(opened_again(), ([1, 5, 11], ['foot_contact_frame']))

    def test_analysing_again_takes_todays_labels_and_skeletons_and_no_corrections(self):
        from Src.analysis.keyframe_labels import save_labels
        tab = self.setup_tab()
        self.run_tab_frames(tab)
        tab.ui.frameSlider.setValue(5)
        tab._set_manual_event('foot_contact_frame')
        # The settings changed since: applying them must not bring the correction back.
        tab.offset_spin.setValue(1)
        self.assertFalse(tab._calibration_ready)
        tab.analyse_again()
        tab._analysis_timer.stop()
        self.assertEqual((tab._manual_events, tab.frame_offset), ({}, 1))
        self.run_tab_frames(tab)
        self.assertEqual(tab.foot_contact_frame, 4)
        # The 2D tab labels the open pitch and saves other skeletons.
        save_labels(self.folder, 'CS_test', {'fc': 2, 'mer': 5})
        rows = [dict(row, frame_number=row['frame_number'] - 1) for row in tab.pose_estimater_2.person_df.to_dict('records')
                if row['frame_number'] > 0]
        rows[0]['keypoints'] = [[x + 10, y, score] for x, y, score in rows[0]['keypoints']]
        for name, skeletons in (('CF_test', tab.pose_estimater.person_df.to_dict('records')), ('CS_test', rows)):
            (self.folder / f'{name}.json').write_text(json.dumps(skeletons), encoding='utf-8')
        tab.analyse_again()
        self.run_tab_frames(tab)
        self.assertEqual((tab.foot_contact_frame, tab.max_shoulder_angle_frame, tab.wrist_speed_frame), (3, 6, 11))
        self.np.testing.assert_allclose(tab.pose_estimater_2.getPersonDf(frame_num=1, is_kpt=True), rows[0]['keypoints'])
        self.assertFalse(self.reload(tab))

    def test_new_skeletons_are_smoothed_at_the_videos_frame_rate(self):
        tab = self.setup_tab()
        self.assertEqual([tab.pose_estimater.frame_rate, tab.pose_estimater_2.frame_rate], [60., 60.])

    def test_a_pitch_keeps_its_own_hand_whatever_the_other_tabs_show(self):
        tab = self.setup_tab()
        self.analyse_delivery(tab, 'right', 'legacy')
        tab.ui.frameSlider.setValue(5)
        tab._set_manual_event('foot_contact_frame')
        before = {p.name: p.read_bytes() for p in self.folder.glob('*.json')}
        tab.pitch_hand_handler = Mock(return_value=True)
        tab.set_pitch_hand('left')                  # the main window, for a pitch in another tab
        self.assertFalse(self.reload(tab))
        tab.pitch_hand_handler.assert_called_with('right')
        self.assertEqual(tab.pitch_hand, 'right')
        tab.set_pitch_hand('left')
        self.assertTrue(tab._apply_selected_calibration())      # 「套用設定」
        self.assertEqual(tab.pitch_hand, 'right')
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.folder.glob('*.json')})
        # The heel box of this tab is this pitch's own setting.
        tab.heel_combo.setCurrentIndex(tab.heel_combo.findData(24))
        self.assertTrue(tab._apply_selected_calibration())
        tab._resume_loaded_video()
        self.assertTrue(tab._analysis_running)
        self.run_tab_frames(tab)
        data = self.saved('legacy', 'keyframes')
        self.assertEqual((data['Analysis']['pitch_hand'], data['foot_contact']['frame_number']), ('left', 5))
        tab.pitch_hand_handler.return_value = False             # while a recording runs
        tab.set_pitch_hand('right')
        self.assertFalse(tab._apply_selected_calibration())
        self.assertIn('停止錄影', tab.calibration_status.text())

    def test_the_hand_corrected_last_on_either_page_counts(self):
        tab = self.setup_tab()
        self.analyse_delivery(tab, 'right', 'legacy')
        path = self.folder / 'CF_test_BRandRapsodo.json'
        path.write_text(json.dumps({'video_name': 'CF_test', 'video_name_2': 'CS_test', 'Keyframes': {'BR': {'frame': 9}},
                                    'Analysis': {'pitch_hand': 'left', 'event_detection': self.module.EVENT_METHOD}}),
                        encoding='utf-8')
        result = (self.folder / 'CF_test_legacy_keyframes.json').stat()
        for seconds, hand in ((-60, 'right'), (60, 'left')):
            with self.subTest(later=seconds):
                os.utime(path, (result.st_atime + seconds, result.st_mtime + seconds))
                self.assertEqual(self.reload(tab), hand == 'left')      # analysed again with the other hand
                self.assertEqual(tab.pitch_hand, hand)

    def test_method_switch_invalidates_cache_and_8point_changes_scale(self):
        tab = self.setup_tab()
        self.run_tab_frames(tab)
        tab.calibration_combo.setCurrentIndex(1)
        self.assertFalse(tab._calibration_ready)
        self.assertIsNone(tab.wrist_speed_frame)
        self.assertFalse(tab.viewer3d.all_3d_frames)
        self.rig['method'] = '8point'
        self.rig['t_cs_from_cf_mm'][0] = -2000.
        self.rig_path.write_text(json.dumps(self.rig), encoding='utf-8')
        tab.calibration_path.setText(str(self.rig_path))
        self.assertTrue(tab._apply_selected_calibration())
        xyz, pairs = self.points()
        tab.viewer3d.add_2d_keypoints(*pairs, 0)
        self.np.testing.assert_allclose(tab.viewer3d.all_3d_frames[0], xyz * 2, atol=2e-6)
        self.assertIs(tab.pose_analyzer.viewer3D, tab.viewer3d)
        self.assertIs(tab.pose_analyzer_2.viewer3D, tab.viewer3d)

    def test_bad_calibration_never_falls_back_to_legacy(self):
        tab = self.setup_tab()
        tab.calibration_path.setText(str(self.folder / 'missing.json'))
        self.assertFalse(tab._apply_selected_calibration())
        self.assertFalse(tab._calibration_ready)
        self.assertFalse(tab.viewer3d.all_3d_frames)

    def test_the_offset_is_found_by_itself_and_can_be_set_by_hand(self):
        from Src.analysis.camera_sync import SideOffset
        tab = self.setup_tab()
        shown = lambda: (tab.offset_spin.value(), tab.offset_auto.isChecked(), tab.offset_spin.isEnabled())
        self.assertEqual(shown(), (0, True, False))
        # The first scan finds the skeletons, and with them that the side video is a frame ahead.
        with patch('Src.analysis.camera_sync.measure_offset', return_value=1.2) as measure:
            self.run_tab_frames(tab, passes=2)
        self.assertEqual(measure.call_count, 1)
        self.assertEqual((tab.frame_offset, tab.video_loader.frame_offset, *shown()), (1, 1, 1, True, False))
        self.assertIn('快 20 ms（1.2 幀）', tab.offset_note.text())
        meta = self.saved('pnp', 'keyframes')['Analysis']
        self.assertEqual((meta['frame_offset'], meta['offset_source'], meta['offset_exact']), (1, 'measured', 1.2))
        self.assertIsNone(tab.pose_estimater_2.getPersonDf(frame_num=0))
        self.np.testing.assert_allclose(tab.pose_estimater_2.getPersonDf(frame_num=1, is_kpt=True),
                                        self.points(0.)[1][1]['keypoints'])
        for estimator in (tab.pose_estimater, tab.pose_estimater_2):
            estimator.detectKpt.assert_not_called()     # from the skeletons of the first pass
        self.assertFalse(self.reload(tab), 'the same pitch would be analysed every time')
        self.assertEqual(shown(), (1, True, False))

        # A number entered here is kept with the pitch, until 「自動」 is chosen again.
        tab.offset_auto.click()
        self.assertEqual(shown(), (1, False, True))
        tab.offset_spin.setValue(4)
        tab.offset_auto.click()
        self.assertEqual(shown(), (1, True, False))     # what was measured is still known
        tab.offset_auto.click()
        self.assertTrue(self.reload(tab, offset=-1))
        self.run_tab_frames(tab)
        self.assertEqual(self.saved('pnp', 'keyframes')['Analysis']['offset_source'], 'hand')
        self.assertFalse(self.reload(tab))
        self.assertEqual(shown(), (-1, False, True))
        with patch.object(self.module, 'side_offset_of_pitch', return_value=SideOffset(1, 'measured', 1.2)) as found:
            tab.offset_auto.click()
        self.assertFalse(found.call_args[0][-1])        # what was entered here does not count
        self.assertEqual(shown(), (1, True, False))
        self.assertFalse(tab._calibration_ready)        # to be applied

    def test_a_scan_that_confirms_the_offset_is_not_repeated(self):
        from Src.analysis.camera_sync import SideOffset
        # Cameras that were in step know it better than skeletons that are half a frame off.
        for known, measured, source in ((None, -.3, 'measured'), (SideOffset(0, 'recorded'), .8, 'recorded')):
            with self.subTest(source):
                tab = self.setup_tab()
                if known:
                    tab._show_offset(known)
                with patch('Src.analysis.camera_sync.measure_offset', return_value=measured):
                    self.run_tab_frames(tab)
                self.assertIn('同步', tab.offset_note.text())
                meta = self.saved('pnp', 'keyframes')['Analysis']
                self.assertEqual((meta['frame_offset'], meta['offset_source']), (0, source))
        self.assertFalse(self.reload(tab))

    def test_nothing_is_repeated_when_the_skeletons_could_not_be_saved(self):
        tab = self.setup_tab()      # without them the second pass would run the pose model again
        with patch('Src.analysis.camera_sync.measure_offset', return_value=3.), \
                patch.object(tab.viewer3d, 'save_to_json', side_effect=OSError('disk full')):
            self.run_tab_frames(tab)
        self.assertEqual((tab.frame_offset, tab._analysis_dirty), (0, True))

    def test_offset_rejects_boundary_clipping(self):
        tab = self.setup_tab()
        tab.offset_spin.setValue(2)
        self.assertTrue(tab._apply_selected_calibration())
        self.assertFalse(tab._valid_stereo_frame(0))
        self.assertFalse(tab._valid_stereo_frame(1))
        self.assertTrue(tab._valid_stereo_frame(2))
        tab.offset_spin.setValue(-2)
        tab._apply_selected_calibration()
        self.assertFalse(tab._valid_stereo_frame(11))

    def test_preview_falls_back_to_original_on_overlay_error(self):
        tab = self.setup_tab()
        with patch.object(tab.image_drawer, 'drawAngleInfo', side_effect=ValueError('missing pose')):
            tab._display_keyframe_with_text(7, tab.ui.merView, 'max_shoulder_er')
        self.assertEqual(len(tab.ui.merView.scene().items()), 1)

    def test_save_failure_keeps_retry_available(self):
        tab = self.setup_tab()
        self.run_tab_frames(tab)
        tab._analysis_dirty = True
        with patch.object(tab.viewer3d, 'save_to_json', side_effect=OSError('disk full')):
            tab._complete_video_analysis(manual=True)
        self.assertTrue(tab._analysis_dirty)
        tab._complete_video_analysis(manual=True)
        self.assertFalse(tab._analysis_dirty)

    def test_legacy_mode_still_exports_replay_and_coordinates(self):
        tab = self.setup_tab()
        rows = [e.person_df.copy() for e in (tab.pose_estimater, tab.pose_estimater_2)]
        tab.calibration_combo.setCurrentIndex(2)
        self.assertTrue(tab._apply_selected_calibration())
        # 3D 以側面相機為原點：K_L＝側面；CF 在前時由 viewer 對調輸入
        self.np.testing.assert_array_equal(tab.viewer3d.K_L, tab.K_S)
        self.np.testing.assert_array_equal(tab.viewer3d.K_R, tab.K_F)
        self.np.testing.assert_array_equal(tab.viewer3d.F, tab.F)
        self.assertTrue(tab.viewer3d.swap_inputs)
        for estimator, df in zip((tab.pose_estimater, tab.pose_estimater_2), rows):
            estimator.setProcessedData(df)
        tab.preparation_frame, tab.foot_contact_frame = 2, 4
        tab.max_shoulder_angle_frame, tab.wrist_speed_frame = 7, 11
        tab.mer_locked = tab.release_locked = True
        self.run_tab_frames(tab)
        self.assertTrue((self.folder / 'CF_test_legacy_keyframes.json').is_file())
        coordinates = json.loads((self.folder / 'CF_test_legacy_3D.json').read_text())
        self.assertIsInstance(coordinates, list)
        self.assertEqual(len(coordinates), 12)
        tab.updateVideoInfo()
        tab._play_timer.stop()
        self.assertFalse(tab._analysis_running)
        self.assertTrue(tab.viewer3d._camera_range_initialized)

    def test_the_view_ends_close_to_the_skeleton_in_every_unit(self):
        """With the F matrix one unit is 21.56 m: a fixed margin made the skeleton tiny."""
        from Src.UI_Control.viewers.triangulate_3d_viewer import Triangulate3DViewer
        skeleton = self.np.random.RandomState(3).uniform(-1., 1., (26, 3))  # metres
        for viewer in (self.Viewer(self.rig_path, 'cs', 60.), Triangulate3DViewer(self.K, self.K, self.np.eye(3))):
            self.viewers.append(viewer)
            points = skeleton / viewer.metres_per_unit
            viewer.all_3d_frames = {5: points}
            viewer.fit_view()
            for axis, shown in enumerate((viewer.view.camera._xlim, viewer.view.camera._ylim, viewer.view.camera._zlim)):
                room = (shown[1] - shown[0] - self.np.ptp(points[:, axis])) * viewer.metres_per_unit
                self.assertLess(abs(room), .25, type(viewer).__name__)

    def test_processed_pose_timeline_remapping(self):
        tab = self.setup_tab()
        self.run_tab_frames(tab)
        tab.is_processed = True
        tab.offset_spin.setValue(2)
        self.assertTrue(tab._apply_selected_calibration())
        # Saved second-camera frame 0 now appears at playback frame 2.
        first = tab.pose_estimater_2.getPersonDf(frame_num=2, is_kpt=True)
        _, pairs = self.points(0.)
        self.np.testing.assert_allclose(first, pairs[1]['keypoints'])
        self.assertIsNone(tab.pose_estimater_2.getPersonDf(frame_num=0))

    def test_first_playback_frame_is_rendered_even_when_slider_already_zero(self):
        tab = self.setup_tab()
        tab._play_timer = Mock()
        tab._current_play_frame = 0
        tab.is_play = True
        with patch.object(tab, 'analyzeFrame') as analyze:
            tab._playNextFrame()
            analyze.assert_called_once()

    def test_automatic_analysis_then_cached_replay_never_infers_or_saves(self):
        tab = self.setup_tab()
        self.assertTrue(tab._analysis_running)
        self.run_tab_frames(tab)
        self.assertFalse(tab._analysis_dirty)
        before = {p.name: p.read_bytes() for p in self.folder.glob('*.json')}
        with patch.object(tab, '_analyze_video_frame', side_effect=AssertionError('replay analyzed')), \
             patch.object(tab.pose_estimater, 'detectKpt', side_effect=AssertionError('replay inferred')), \
             patch.object(tab.pose_estimater_2, 'detectKpt', side_effect=AssertionError('replay inferred')):
            tab.updateVideoInfo()
            self.assertFalse(tab._analysis_running)
            self.assertTrue(tab.is_play)
            tab._play_timer.stop()
            self.assertTrue(tab.ui.showSkeletonCheckBox.isChecked())
            self.assertTrue(tab.image_drawer.show_skeleton)
            self.assertTrue(tab.image_drawer_2.show_skeleton)
            for frame in (11, 0, 7, 4, 10):
                tab.ui.frameSlider.setValue(frame)
            self.assertEqual(tab.wrist_speed_frame, 11)
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.folder.glob('*.json')})

    def test_reanalysis_completes_every_frame_and_saves_without_button(self):
        tab = self.setup_tab()
        self.run_tab_frames(tab)
        output = self.folder / 'CF_test_pnp_keyframes.json'
        output.unlink()
        tab.toggleDetect()
        self.assertTrue(tab._analysis_running)
        self.assertFalse(tab.ui.frameSlider.isEnabled())
        self.run_tab_frames(tab)
        result = json.loads(output.read_text(encoding='utf-8'))
        self.assertTrue(result['Analysis']['scan_complete'])
        self.assertEqual(result['Analysis']['scanned_frames'], list(range(12)))
        self.assertFalse(hasattr(tab, 'save_analysis_button'))
        self.assertTrue(tab.ui.frameSlider.isEnabled())

    def test_analysis_throttles_preview_but_reconstructs_every_frame(self):
        tab = self.setup_tab()
        tab._analysis_preview_at = float('inf')
        with patch.object(tab, '_updateFrame') as preview, \
                patch.object(tab, 'phaseDetection') as events:
            for frame in range(12):
                tab._analyze_video_frame(frame)
        self.assertEqual(tab._analysis_frames, set(range(12)))
        self.assertEqual(set(tab.viewer3d.all_3d_frames), set(range(12)))
        self.assertEqual(preview.call_count, 1)
        self.assertEqual(preview.call_args[0][-1], 11)
        events.assert_called_once_with(11)

    def test_reanalysis_discards_manual_events_and_saves_new_detection(self):
        tab = self.setup_tab()
        self.run_tab_frames(tab)
        tab.ui.frameSlider.setValue(5)
        tab._set_manual_event('foot_contact_frame')
        self.assertEqual(tab.foot_contact_frame, 5)
        self.assertIn('foot_contact_frame', tab._manual_events)
        tab.ui.startCodeBtn.click()
        self.assertFalse(tab._manual_events)
        self.assertIsNone(tab.foot_contact_frame)
        self.run_tab_frames(tab)
        result = json.loads((self.folder / 'CF_test_pnp_keyframes.json').read_text(encoding='utf-8'))
        self.assertEqual(result['foot_contact']['frame_number'], 4)
        self.assertEqual(result['Analysis']['manual_events'], [])

    def test_keyframe_clicks_do_not_resize_video_frames(self):
        from PyQt5.QtCore import Qt
        from PyQt5.QtTest import QTest
        tab = self.setup_tab()
        self.run_tab_frames(tab)
        tab.resize(1366, 950)
        tab.show()
        self.app.processEvents()
        views = (tab.ui.FrameView, tab.ui.FrameView_2)
        self.assertEqual(tab.ui.FC_label_unit.text(), '°\ncm')
        self.assertEqual(tab.ui.MER_label_unit.text(), '°\n')
        self.assertEqual(tab.ui.BR_label_unit.text(), 'm/s\ncm')
        self.assertEqual(tab.ui.MER_label_2.text().count('\n'), 1)
        self.assertEqual(tab.ui.MER_label_3.text().count('\n'), 1)
        before = [view.geometry() for view in views]
        for frame, thumbnail, button in ((4, tab.ui.fcView, tab.ui.footContact_ptn),
                                         (7, tab.ui.merView, tab.ui.maxER_ptn),
                                         (11, tab.ui.brView, tab.ui.release_ptn)):
            tab.is_play = True
            button.click()
            self.app.processEvents()
            self.assertFalse(tab.is_play)
            self.assertEqual(tab.ui.frameSlider.value(), frame)
            self.assertEqual([view.geometry() for view in views], before)
            tab.ui.frameSlider.setValue(0)
            tab.is_play = True
            QTest.mouseClick(thumbnail.viewport(), Qt.LeftButton)
            self.app.processEvents()
            self.assertEqual(tab.ui.frameSlider.value(), 0)
            self.assertTrue(tab.is_play)
            self.assertEqual([view.geometry() for view in views], before)

    def test_sidebar_tabs_do_not_resize_video_or_keyframe_rows(self):
        tab = self.setup_tab()
        self.run_tab_frames(tab)
        tab.show()
        views = (tab.ui.FrameView, tab.ui.FrameView_2, tab.ui.fcView,
                 tab.ui.merView, tab.ui.brView, tab.ui.graph_widget)

        def settle_layout():
            # Layout requests and deferred image fitting use separate Qt turns.
            for _ in range(3):
                self.app.processEvents()

        for width, height in ((1366, 950), (1700, 1050), (1100, 800)):
            tab.resize(width, height)
            tab.ui.replay_sidebar.setCurrentIndex(0)
            settle_layout()
            before = [view.geometry() for view in views]
            for index in (1, 2, 3, 0, 2):
                with self.subTest(size=(width, height), sidebar=index):
                    tab.ui.replay_sidebar.setCurrentIndex(index)
                    settle_layout()
                    self.assertEqual([view.geometry() for view in views], before)
            tab.ui.maxER_ptn.click()
            settle_layout()
            self.assertEqual([view.geometry() for view in views], before)

    def test_overlay_matches_2d_for_low_confidence_missing_and_selected_joints(self):
        from Src.UI_Control.rendering.vis_image import ImageDrawer as Drawer2D
        tab = self.setup_tab()
        rows = tab.pose_estimater.person_df.to_dict('records')
        points = rows[0]['keypoints']
        points[10][2] = .4
        points[8][:2] = [float('nan'), float('nan')]
        tab.pose_estimater.setProcessedData(self.pd.DataFrame(rows))
        tab.pose_estimater.person_id = 1
        drawer = Drawer2D(tab.pose_estimater, tab.pose_analyzer)
        drawer.setShowSkeleton(True)
        tab.image_drawer.setShowSkeleton(True)
        frame = tab.video_loader.video_frames[0]
        two = drawer.drawInfo(frame, 0)
        three = tab.image_drawer.drawInfo(frame, 0)
        self.np.testing.assert_array_equal(two, three)
        self.assertFalse(self.np.array_equal(frame, three))

    def test_canonical_2d_poses_override_method_cache_and_invalidate_3d_results(self):
        tab = self.setup_tab()
        self.run_tab_frames(tab)
        rows = tab.pose_estimater_2.person_df.to_dict('records')
        rows[0]['keypoints'][10][0] += 10
        (self.folder / 'CS_test.json').write_text(json.dumps(rows))
        tab.updateVideoInfo()
        tab._analysis_timer.stop()
        self.assertTrue(tab._analysis_running)
        actual = tab.pose_estimater_2.getPersonDf(frame_num=0, is_kpt=True)
        self.np.testing.assert_array_equal(actual, rows[0]['keypoints'])

    def test_space_and_letters_play_and_step_whatever_has_the_focus(self):
        from PyQt5.QtCore import QEvent, Qt
        from PyQt5.QtGui import QKeyEvent
        tab = self.setup_tab()
        self.run_tab_frames(tab)
        # The page is not shown here: its OpenGL view cannot be drawn without a screen.
        press = lambda key: tab._keys.eventFilter(tab.ui.playBtn, QKeyEvent(QEvent.KeyPress, key, Qt.NoModifier))
        with patch('Src.UI_Control.widgets.keyframe_navigation.QApplication') as app:
            app.activeWindow.return_value, app.focusWidget.return_value = tab.window(), tab.ui.footContact_ptn
            for playing in (True, False):
                self.assertTrue(press(Qt.Key_Space))
                self.assertEqual(tab.is_play, playing)
            tab.ui.frameSlider.setValue(4)
            self.assertTrue(press(Qt.Key_D))
            self.assertEqual(tab.ui.frameSlider.value(), 5)
            self.assertTrue(press(Qt.Key_A))
            self.assertEqual(tab.ui.frameSlider.value(), 4)
            self.assertFalse(press(Qt.Key_Q))
            app.focusWidget.return_value = tab.offset_spin          # typing a number
            self.assertFalse(press(Qt.Key_Space))
            app.focusWidget.return_value, app.activeWindow.return_value = tab.ui.footContact_ptn, None    # a dialog
            self.assertFalse(press(Qt.Key_D))

    def test_cancel_load_keeps_current_replay(self):
        tab = self.setup_tab()
        with patch.object(self.module.QFileDialog, 'getOpenFileName', return_value=('', '')), \
             patch.object(tab.video_loader, 'loadVideo') as load:
            tab.loadVideo()
        load.assert_not_called()
        self.assertEqual(tab.wrist_speed_frame, 11)
        self.assertEqual(tab.video_loader.video_name, 'CF_test')

    def test_single_load_pairs_front_and_side_before_reset(self):
        tab = self.setup_tab()
        with patch.object(tab.video_loader, 'loadVideo') as load, patch.object(tab, 'checkVideoLoad'):
            tab.loadVideo(video_path=str(self.folder / 'CS_test.avi'))
        load.assert_called_once_with(str(self.folder / 'CF_test.avi'), str(self.folder / 'CS_test.avi'))

    def test_missing_pose_cache_is_rebuilt_even_with_saved_events(self):
        tab = self.setup_tab()
        self.run_tab_frames(tab)
        (self.folder / 'CS_test_pnp_poses.json').unlink()
        tab.updateVideoInfo()
        tab._analysis_timer.stop()
        self.assertTrue(tab._analysis_running)

    def test_manual_event_correction_autosaves_and_rejects_wrong_order(self):
        tab = self.setup_tab()
        self.run_tab_frames(tab)
        tab.ui.frameSlider.setValue(10)
        tab._set_manual_event('wrist_speed_frame')
        data = json.loads((self.folder / 'CF_test_pnp_keyframes.json').read_text(encoding='utf-8'))
        self.assertEqual(data['release']['frame_number'], 10)
        tab.ui.frameSlider.setValue(3)
        tab._set_manual_event('wrist_speed_frame')
        self.assertEqual(tab.wrist_speed_frame, 10)
        self.assertIn('FC < MER < BR', tab.calibration_status.text())

    def test_both_pages_agree_on_p02_p03_p04_without_metric_coordinates(self):
        from Src.UI_Control.widgets.pitch_widget import PosePitchTabControl
        tab = self.setup_tab(mock_events=False)
        tab._set_analysis_running(False)
        with patch.object(PosePitchTabControl, 'load_video_list'):
            pitch = PosePitchTabControl(SimpleNamespace(setImageSize=Mock()))
        try:
            # Both pages must agree, whatever the current event rules find.
            checked = 0
            for folder_name, stem in (
                    ('20261008_1050_P02', 'CS_20261008_1050_UnNamed02_P02'),
                    ('20261008_1050_P03', 'CS_20261008_1050_UnNamed02_P03'),
                    ('20261008_1052_P04', 'CS_20261008_1052_UnNamed02_P04')):
                path = UI_DIR.parents[1] / 'Db/Record/NCKU_Bullpen/20261008/UnNamed02' / folder_name / (stem + '.json')
                if not path.is_file():
                    continue
                checked += 1
                rows = json.loads(path.read_text(encoding='utf-8'))
                found = []
                for controller in (tab, pitch):
                    controller.resetPhaseDetection()
                    controller.pose_estimater_2.setProcessedData(self.pd.DataFrame(rows))
                    controller.pose_estimater.reset()
                    controller.video_loader.video_fps = 67.
                    with patch.object(controller, '_render_keyframe_results'):
                        for frame in range(max(r['frame_number'] for r in rows) + 1):
                            controller.phaseDetection(frame)
                    found.append((controller.foot_contact_frame, controller.max_shoulder_angle_frame,
                                  controller.wrist_speed_frame))
                self.assertEqual(found[0], found[1], stem)
                self.assertNotIn(None, found[0], stem)
                fc, mer, br = found[0]
                self.assertLess(fc, mer, stem)
                self.assertLess(mer, br, stem)
            if not checked:
                self.skipTest('Local P02/P03/P04 poses are not available')
        finally:
            pitch.timer.stop()
            pitch.close()
            pitch.deleteLater()



if __name__ == '__main__':
    unittest.main()

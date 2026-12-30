"""3D values of a synthetic delivery with known angles, thrown right-handed and left-handed.

A left-hander is the same body seen in a mirror, so both hands must give the same values,
in the F-matrix viewer as well as in the chessboard-calibrated one.
"""
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
os.environ['QT_QPA_FONTDIR'] = 'C:/Windows/Fonts'
os.environ.setdefault('CONDA_PREFIX', sys.prefix)

from Src.analysis.body_angles import arm_plane_angle, separation_angle  # noqa: E402

# The HALPE-26 joint seen at each joint's place in a mirror (left and right exchanged)
MIRROR = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 17, 18, 19, 21, 20, 23, 22, 25, 24]
UP = np.array([0., -1., 0.])  # camera axes: x right, y down, z away from the camera
SEPARATION, LAYBACK, KNEE = 35.5, 62.4, 130.4
FPS = 60.


def pitcher(hand='right', separation=SEPARATION, layback=LAYBACK, step=0.):
    """The 26 joints (metres, mid-hip near the origin) of a pitcher at foot contact.

    A right-hander throws towards +x: hips 20 degrees open, shoulders `separation` degrees
    behind them, forearm `layback` degrees behind vertical. All but the rear foot has moved
    `step` metres forward.
    """
    def level(degrees):  # horizontal direction, counter-clockwise seen from above
        angle = np.radians(degrees)
        return np.array([np.cos(angle), 0., np.sin(angle)])

    def leg(start, *degrees):  # joints 40 cm apart; degrees below the throwing direction
        joints = [start]
        for angle in np.radians(degrees):
            joints.append(joints[-1] + .4 * np.array([np.cos(angle), np.sin(angle), 0.]))
        return joints[1:]

    hips, shoulders = level(200.), level(200. - separation)  # both from left to right
    chest, forearm = np.cross(UP, shoulders), np.radians(layback)
    p = np.zeros((26, 3))
    p[18], p[[0, 1, 2, 3, 4, 17]] = .5 * UP, .7 * UP
    p[5], p[6] = p[18] - .19 * shoulders, p[18] + .19 * shoulders
    p[8] = p[6] + .3 * shoulders
    p[10] = p[8] + .25 * (np.cos(forearm) * UP - np.sin(forearm) * chest)
    p[7] = p[5] - .15 * shoulders + .2 * chest
    p[9] = p[7] + .2 * chest + .1 * UP
    p[11], p[12] = p[19] - .14 * hips, p[19] + .14 * hips
    p[13], p[15] = leg(p[11], 20., 200. - KNEE)
    p[14], p[16] = leg(p[12], 110., 130.)
    p[[20, 22, 24]] = p[15] + [[.15, .05, 0.], [.15, .05, .05], [-.05, .05, 0.]]
    p[[21, 23, 25]] = p[16] + [[.15, .05, 0.], [.15, .05, .05], [-.05, .05, 0.]]
    moving = [joint for joint in range(26) if joint not in (16, 21, 23, 25)]
    p[moving] += [step, 0., 0.]
    return p if hand == 'right' else (p * [-1., 1., 1.])[MIRROR]


def delivery(hand, frames=8):
    """One body per frame: a 5 cm step and 8 degrees less layback each time."""
    return [pitcher(hand, layback=LAYBACK - 8. * n, step=.05 * n) for n in range(frames)]


class Rig:
    """A side camera at the origin and a front camera 10 m away, both looking at the pitcher."""
    K_SIDE = np.array([[1400., 0., 960.], [0., 1400., 540.], [0., 0., 1.]])
    K_FRONT = np.array([[3000., 0., 960.], [0., 3000., 540.], [0., 0., 1.]])
    R = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])  # X_front = R @ X_side + T
    T = np.array([-6., 0., 10.])
    PITCHER = np.array([0., 0., 6.])

    @classmethod
    def fundamental(cls):
        x, y, z = cls.T
        cross = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
        return np.linalg.inv(cls.K_FRONT).T @ cross @ cls.R @ np.linalg.inv(cls.K_SIDE)

    @classmethod
    def poses(cls, body):
        """The (front, side) keypoint lists of one body."""
        side = body + cls.PITCHER
        views = []
        for K, points in ((cls.K_FRONT, side @ cls.R.T + cls.T), (cls.K_SIDE, side)):
            pixels = points @ K.T
            views.append(np.c_[pixels[:, :2] / pixels[:, 2:], np.full(26, .99)].tolist())
        return views

    @classmethod
    def metric_file(cls, path):
        def camera(K):
            return {'intrinsic_matrix': K.tolist(), 'distortion_coefficients': [0.] * 5, 'image_size': [1920, 1080]}
        path.write_text(json.dumps({
            'schema': 'metric_stereo_v1', 'method': 'pnp', 'units': 'mm', 'warnings': [],
            'coordinate_convention': 'X_cs = R_cs_from_cf @ X_cf + t_cs_from_cf_mm',
            'intrinsics': {'cf': camera(cls.K_FRONT), 'cs': camera(cls.K_SIDE)},
            'R_cs_from_cf': cls.R.T.tolist(), 't_cs_from_cf_mm': (-1000. * cls.R.T @ cls.T).tolist()}),
            encoding='utf-8')
        return path


def pose_rows(bodies, camera):
    """The saved pose JSON rows of one camera (0 front, 1 side)."""
    return [{'frame_number': n, 'person_id': 1, 'bbox': [0, 0, 1919, 1079], 'keypoints': Rig.poses(body)[camera]}
            for n, body in enumerate(bodies)]


class AngleFormulaTests(unittest.TestCase):
    def test_separation_is_positive_while_the_shoulders_are_behind_the_hips(self):
        for hand in ('right', 'left'):
            for separation in (50., 1., -25.):  # -25: the shoulders already turned past the hips
                with self.subTest(hand=hand, separation=separation):
                    body = pitcher(hand, separation)
                    self.assertAlmostEqual(separation_angle(body, UP, hand), separation)
                    self.assertAlmostEqual(separation_angle(body, body[18] - body[19], hand), separation)

    def test_arm_angle_is_the_throwing_arms(self):
        for hand in ('right', 'left'):
            for layback in (80., 0., -45.):  # laid back, vertical, forward
                with self.subTest(hand=hand, layback=layback):
                    self.assertAlmostEqual(arm_plane_angle(pitcher(hand, layback=layback), hand), 90. + layback)

    def test_undefined_angles_are_nan(self):
        body = pitcher()
        body[10] = body[8] + (body[8] - body[6])  # straight arm: no plane
        body[12] = body[11]                       # both hips in one place: no line
        self.assertTrue(np.isnan(arm_plane_angle(body)))
        self.assertTrue(np.isnan(separation_angle(body, UP)))
        self.assertTrue(np.isnan(separation_angle(pitcher(), np.zeros(3))))
        for joint in (6, 18):
            body = pitcher()
            body[joint] = np.nan
            self.assertTrue(np.isnan(arm_plane_angle(body)))
            self.assertTrue(np.isnan(separation_angle(body, body[18] - body[19])))


class PitcherValueTests(unittest.TestCase):
    """The per-frame values and the keyframe overlay, from 2D poses of both cameras."""
    @classmethod
    def setUpClass(cls):
        import vispy
        vispy.use('pyqt5')
        from PyQt5.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])
        import pandas as pd
        from Src.analysis.analyze_3d import PoseAnalyzer
        from Src.pose.detect_skeleton import PoseEstimater
        from Src.UI_Control.rendering.vis_image_3d import ImageDrawer
        from Src.UI_Control.viewers.metric_3d_viewer import MetricTriangulate3DViewer
        cls.pd, cls.PoseAnalyzer, cls.PoseEstimater = pd, PoseAnalyzer, PoseEstimater
        cls.ImageDrawer, cls.MetricViewer = ImageDrawer, MetricTriangulate3DViewer

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.rig_path = Rig.metric_file(Path(self.temp.name) / 'stereo.json')

    def close(self, viewer):
        viewer.timer.stop()
        viewer.canvas.close()

    def analyzer(self, hand, calibrated):
        bodies = delivery(hand)
        estimator = self.PoseEstimater(SimpleNamespace())
        estimator.setProcessedData(self.pd.DataFrame(pose_rows(bodies, 0)))
        estimator.setPersonId(1)
        estimator.setPitchHandId(9 if hand == 'left' else 10)
        analyzer = self.PoseAnalyzer(estimator, Rig.K_SIDE, Rig.K_FRONT, Rig.fundamental())
        analyzer.viewer3D.swap_inputs = True  # the front view comes first, as on the pages
        self.addCleanup(self.close, analyzer.viewer3D)
        if calibrated:
            analyzer.viewer3D = self.MetricViewer(self.rig_path, 'cf', FPS, 0, 24 if hand == 'left' else 25)
            self.addCleanup(self.close, analyzer.viewer3D)
        for frame, body in enumerate(bodies):
            analyzer.addAnalyzeInfo(frame, *({'keypoints': view} for view in Rig.poses(body)))
        return analyzer, bodies

    def test_both_hands_give_the_known_angles_in_both_viewers(self):
        for calibrated in (False, True):
            for hand in ('right', 'left'):
                with self.subTest(hand=hand, calibrated=calibrated):
                    analyzer, _ = self.analyzer(hand, calibrated)
                    exact = dict(places=4) if calibrated else dict(delta=1.)  # the F-matrix viewer cuts to integers
                    for frame, row in enumerate(analyzer.analyze_info):
                        self.assertAlmostEqual(row['shoulder_hiple_angle'], SEPARATION, **exact)
                        self.assertAlmostEqual(row['shoulder_angle'], 90. + LAYBACK - 8. * frame, **exact)
                        self.assertEqual(row['left_knee_3d'], int(KNEE))

    def test_speeds_are_the_throwing_wrists_and_the_front_ankles(self):
        for hand, wrist, ankle in (('right', 10, 15), ('left', 9, 16)):
            with self.subTest(hand=hand):
                analyzer, bodies = self.analyzer(hand, calibrated=True)
                analyzer.recalculate()      # as after a scan: each speed also uses the next frame
                flat = [np.asarray(Rig.poses(body)[0])[:, :2] for body in bodies]
                for n, row in enumerate(analyzer.analyze_info):
                    before, after = max(n - 1, 0), min(n + 1, len(bodies) - 1)
                    speed = lambda path, joint: FPS * np.linalg.norm(path[after][joint] - path[before][joint]) / (after - before)
                    self.assertAlmostEqual(row['ankle_speed'], .05 * FPS, places=4)
                    self.assertAlmostEqual(row['wrist_speed'], speed(bodies, wrist), places=4)
                    self.assertAlmostEqual(row['ankle_speed_2d'], speed(flat, ankle), places=4)
                    self.assertAlmostEqual(row['wrist_speed_2d'], speed(flat, wrist), places=4)

    def test_a_left_hander_has_the_values_of_the_same_right_handed_delivery(self):
        names = ('left_knee_3d', 'ankle_speed', 'ankle_x_diff', 'shoulder_angle', 'wrist_speed', 'shoulder_hiple_angle')
        for calibrated in (False, True):
            right, left = (self.analyzer(hand, calibrated)[0] for hand in ('right', 'left'))
            for analyzer in (right, left):
                analyzer.recalculate()
            drawers = [self.ImageDrawer(analyzer.pose_estimater, analyzer) for analyzer in (right, left)]
            for frame in range(8):
                with self.subTest(calibrated=calibrated, frame=frame):
                    for name in names:
                        if name == 'ankle_x_diff' and calibrated:
                            continue  # along the front camera's x axis: not a value of the body
                        self.assertAlmostEqual(right.analyze_info[frame][name], left.analyze_info[frame][name], delta=1e-6, msg=name)
                    for measure in ('_calculate_stride_distance', '_calculate_extension_distance'):
                        values = [getattr(drawer, measure)(frame) for drawer in drawers]
                        self.assertIsNotNone(values[0], measure)
                        self.assertAlmostEqual(*values, places=6, msg=measure)

    def test_distances_start_at_the_first_3d_frame_when_frame_2_has_none(self):
        # The side video's offset leaves the first frames without a 3D skeleton.
        for hand in ('right', 'left'):
            with self.subTest(hand=hand):
                analyzer, _ = self.analyzer(hand, calibrated=False)
                drawer = self.ImageDrawer(analyzer.pose_estimater, analyzer)
                measures = drawer._calculate_stride_distance, drawer._calculate_extension_distance
                expected = [measure(7) for measure in measures]  # the rear foot does not move
                for frame in range(3):
                    del analyzer.viewer3D.all_3d_frames[frame]
                self.assertNotIn(None, [measure(7) for measure in measures])
                np.testing.assert_allclose([measure(7) for measure in measures], expected)

    def test_recalculating_from_the_saved_joints_gives_the_analysed_values(self):
        for calibrated in (False, True):
            with self.subTest(calibrated=calibrated):
                analyzer, _ = self.analyzer('left', calibrated)
                before = self.pd.DataFrame(analyzer.analyze_info)
                analyzer.recalculate()
                after = self.pd.DataFrame(analyzer.analyze_info)
                self.assertEqual(analyzer.processed_frames, set(range(8)))
                # Only a speed changes: during the scan the frames after it were not there yet.
                speeds = [name for name in before if 'speed' in name]
                self.pd.testing.assert_frame_equal(before.drop(columns=['angle', *speeds]), after.drop(columns=['angle', *speeds]))
                self.assertTrue(np.isfinite(after[speeds].to_numpy(float)).all())

    def test_restored_values_can_be_plotted_when_none_was_measured(self):
        analyzer, _ = self.analyzer('right', calibrated=True)
        analyzer.restore([{'frame_number': n, 'shoulder_hiple_angle': None, 'wrist_speed': n * 1.5} for n in range(3)])
        frames, angles = analyzer.get_frame_angleOrSpeed_data(speed_name='shoulder_hiple_angle')
        self.assertEqual(list(frames), [0, 1, 2])
        self.assertTrue(np.isnan(np.asarray(angles, float)).all())
        self.assertEqual(analyzer.get_frame_angleOrSpeed_data(2, speed_name='wrist_speed')[1], 3.)
        self.assertEqual(analyzer.processed_frames, {0, 1, 2})
        analyzer.restore([])
        self.assertTrue(analyzer.analyze_df.empty)

    def keyframe_labels(self, analyzer, frame=5):
        """What the three keyframe pictures say: {keyframe: {label: (joint it points at, value)}}."""
        drawer, image = self.ImageDrawer(analyzer.pose_estimater, analyzer), np.zeros((1080, 1920, 3), np.uint8)
        points = np.asarray(analyzer.pose_estimater.getPersonDf(frame_num=frame, is_select=True, is_kpt=True), float)
        drawn = {}
        for kind in ('foot_contact', 'max_shoulder_er', 'release'):
            marked = drawn[kind] = {}

            def record(img, point, label, value, *args, **kwargs):
                joint = np.argmin(np.linalg.norm(points[:, :2] - np.asarray(point[:2], float), axis=1))
                marked[label] = int(joint), str(value)
                return img

            with patch.object(drawer, 'draw_styled_metric', side_effect=record), \
                    patch.object(drawer, '_draw_keypoint_trajectory', side_effect=lambda img, *a, **k: img) as path:
                drawer.drawAngleInfo(image.copy(), frame, keyframe_type=kind, start_frame=0)
        self.assertEqual(path.call_args.kwargs['kpt_index'], drawer.pitch_joints.wrist)
        return drawn

    def test_keyframe_overlay_marks_the_throwing_arm_and_the_front_leg(self):
        for hand, wrist, elbow, shoulder, knee, ankle, heel in (('right', 10, 8, 6, 13, 15, 25), ('left', 9, 7, 5, 14, 16, 24)):
            for calibrated in (False, True):
                with self.subTest(hand=hand, calibrated=calibrated):
                    analyzer, _ = self.analyzer(hand, calibrated)
                    drawn = {kind: {label: joint for label, (joint, _) in labels.items()}
                             for kind, labels in self.keyframe_labels(analyzer).items()}
                    stride, reach, turn = (('後腳3D位移', '初始腳跟至手腕3D距離', '手臂平面/軀幹角') if calibrated
                                           else ('跨步距離', '出手點距離', '最大肩外旋角度'))
                    self.assertEqual(drawn, {
                        'foot_contact': {'肩髖分離角度': 19, '肘彎曲': elbow, '前膝彎曲': knee, stride: heel if calibrated else ankle},
                        'max_shoulder_er': {turn: shoulder, '前膝彎曲': knee},
                        'release': {'手腕速度': wrist, reach: wrist, '前膝彎曲': knee}})

    def test_bends_on_the_keyframe_pictures_are_those_of_the_body_and_not_of_the_picture(self):
        """The front leg bends towards the front camera, whose picture shows it nearly straight."""
        for hand in ('right', 'left'):
            for calibrated in (False, True):
                with self.subTest(hand=hand, calibrated=calibrated):
                    analyzer, bodies = self.analyzer(hand, calibrated)
                    bend = str(180 - int(KNEE))
                    drawn = self.keyframe_labels(analyzer)
                    self.assertEqual([labels['前膝彎曲'][1] for labels in drawn.values()], [bend] * 3)
                    side = bodies[5][[5, 7, 9] if hand == 'left' else [6, 8, 10]]
                    upper, lower = side[1] - side[0], side[2] - side[1]
                    elbow = np.degrees(np.arccos(upper @ lower / np.linalg.norm(upper) / np.linalg.norm(lower)))
                    self.assertAlmostEqual(float(drawn['foot_contact']['肘彎曲'][1]), elbow, delta=1.)

    def test_a_bend_that_was_not_measured_in_3d_is_not_written(self):
        for calibrated in (False, True):
            with self.subTest(calibrated=calibrated):
                analyzer, _ = self.analyzer('right', calibrated)
                analyzer.viewer3D.all_3d_frames[5][13] = np.nan
                drawn = self.keyframe_labels(analyzer)
                self.assertFalse([kind for kind, labels in drawn.items() if '前膝彎曲' in labels])
                self.assertIn('肘彎曲', drawn['foot_contact'])          # each one by itself
                analyzer.viewer3D.all_3d_frames.pop(0), analyzer.viewer3D.all_3d_frames.pop(1)
                analyzer.viewer3D.all_3d_frames[2][:] = np.nan          # nowhere to measure the stride from
                self.assertIn('肘彎曲', self.keyframe_labels(analyzer)['foot_contact'])


if __name__ == '__main__':
    unittest.main()

"""The comparison page with real Qt widgets and saved results of two drawn pitches."""
import json
import os
from pathlib import Path
import sys
import tempfile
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
        import numpy as np
        from PyQt5.QtWidgets import QApplication
        from Src.analysis import compare_pitches, saved_pitch
        from Src.analysis.pitch_events import EVENT_METHOD
        from Src.analysis.saved_pitch import VALUE_RULES
        from Src.UI_Control.tests.test_pitch_metrics import EVENTS, pitch
        from Src.UI_Control.widgets import video_widget_compare
        cls.app = QApplication.instance() or QApplication([])
        cls.module, cls.data, cls.saved, cls.np = video_widget_compare, compare_pitches, saved_pitch, np
        cls.EVENT_METHOD, cls.VALUE_RULES, cls.pitch = EVENT_METHOD, VALUE_RULES, staticmethod(pitch)
        cls.EVENTS = EVENTS     # 20, 60, 66 and 75 of 121 frames at 100 fps

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        for module, name, value in ((self.data, 'side_cm_per_px', None), (self.data, 'load_roster', []),
                                    (self.saved, 'load_roster', [])):           # not this computer's venue and players
            patcher = patch.object(module, name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.folders = []
        for day, name in enumerate(('P01', 'P02')):
            self.folders.append(Path(self.temp.name) / 'Venue' / '20261210' / 'Someone' / name)
            self.folders[day].mkdir(parents=True)
        self.tab = self.module.PoseVideoCompareTabControl(Mock())
        self.addCleanup(self.close_tab)
        self.ui = self.tab.ui

    def close_tab(self):
        self.tab._stop()
        self.tab.close()
        self.tab.deleteLater()
        self.app.processEvents()

    # ---- saved pitches ----
    def save(self, group, late=0, left=False, br_confirmed=True, **analysis):
        """What the 2D page saves of a pitch whose events come ``late`` frames later than those of ``pitch()``."""
        folder, front, side = self.folders[group], f'CF_{group}', f'CS_{group}'
        points = self.pitch(left)
        points = self.np.concatenate([self.np.repeat(points[:1], late, axis=0), points])
        for name in (front, side):
            (folder / f'{name}.json').write_text(json.dumps(
                [{'frame_number': frame, 'person_id': 1, 'bbox': [150, 90, 600, 510], 'keypoints': points[frame].tolist()}
                 for frame in range(len(points))]), encoding='utf-8')
        events = self.EVENTS
        preparation, fc, mer, br = (frame + late for frame in (events.preparation, events.fc, events.mer, events.br))
        self.write(group, f'{front}_BRandRapsodo', {
            'video_name': front, 'video_name_2': side,
            'Analysis': {'event_detection': self.EVENT_METHOD, 'frame_offset': 0, 'pitch_hand': 'left' if left else 'right',
                         'pose_frame_number_space': 'playback_timeline', **analysis},
            'Keyframes': {'preparation_frame': preparation, 'FC': {'frame': fc}, 'MER': {'frame': mer},
                          'BR': {'frame': br, 'confirmed': br_confirmed}},
            'metrics': {'velocity_mph': 120. + group, 'spin_direction': '1:15'}})

    def write(self, group, name, data):
        (self.folders[group] / f'{name}.json').write_text(json.dumps(data), encoding='utf-8')

    def save_3d(self, group, fc=60, method='pnp', **analysis):
        analysis = {'method': method, 'frame_offset': 0, 'pitch_hand': 'right', 'value_rules': self.VALUE_RULES,
                    'event_detection': self.EVENT_METHOD, 'label_frames': {}, **analysis}
        self.write(group, f'CF_{group}_{method}_keyframes', {
            'Analysis': analysis, 'knee_up': {'frame_number': 20},
            'foot_contact': {'frame_number': fc, 'shoulder_hip_angle_deg': fc / 2., 'stride_distance_cm': 120.},
            'max_shoulder_er': {'frame_number': 66, 'shoulder_angle_deg': 160.},
            'release': {'frame_number': 75, 'wrist_speed_mps': 30., 'extension_distance_cm': 170.}})
        self.write(group, f'CF_{group}_{method}_analysis', {'frames': [
            {'frame_number': n, 'shoulder_hiple_angle': n / 2., 'left_knee_3d': 180. - n} for n in range(121)]})

    def videos(self, totals=(121, 121), rates=(100., 100.)):
        """Put drawn videos into the loaders, as if they had just been read."""
        for group, (total, fps) in enumerate(zip(totals, rates)):
            loader = self.tab.groups[group].loader
            loader.video_name, loader.video_name_2 = f'CF_{group}', f'CS_{group}'
            loader.folder_path = str(self.folders[group])
            loader.video_path = str(self.folders[group] / f'CF_{group}.mp4')
            loader.video_path_2 = str(self.folders[group] / f'CS_{group}.mp4')
            loader.total_frames, loader.video_fps, loader.video_size, loader.is_loading = total, fps, (320, 180), False
            loader.video_frames = [self.np.full((180, 320, 3), 40 + group * 60, self.np.uint8)] * total
            loader.video_frames_2 = list(loader.video_frames)
            for estimator in self.tab.groups[group].estimators:
                estimator.detectKpt = Mock(side_effect=AssertionError('The comparison must not run the pose model'))

    def show(self, **options):
        self.videos(**options)
        self.tab._wait_for_videos()

    def at(self):
        return tuple(widgets.slider.value() for widgets in self.ui.groups)

    def line(self, key):
        table = self.ui.table
        return tuple(table.item(table.row_of[key], column).text() for column in (1, 2, 3))

    # ---- tests ----
    def test_both_start_at_foot_contact_with_skeletons_in_all_four_views(self):
        self.save(0), self.save(1, late=10)
        with patch.object(self.module, 'show_in_view', wraps=self.module.show_in_view) as shown:
            self.show(totals=(121, 131))
            self.assertEqual(self.at(), (60, 70))
            self.assertTrue(self.ui.align_buttons['fc'].isChecked())
            self.assertEqual(self.ui.frameNumLabel.text(), '前導腳著地')
            for index, call in enumerate(shown.call_args_list[-4:]):
                source = self.tab.groups[index // 2].loader.video_frames[0]
                self.assertFalse(self.np.array_equal(call.args[0], source))
            self.ui.showSkeletonCheckBox.setChecked(False)
            for index, call in enumerate(shown.call_args_list[-4:]):
                self.np.testing.assert_array_equal(call.args[0], self.tab.groups[index // 2].loader.video_frames[0])
        self.assertEqual(self.at(), (60, 70))

    def test_common_slider_moves_both_and_reaches_the_ends_of_the_longer_clip(self):
        self.save(0), self.save(1, late=10)
        self.show(totals=(121, 151))
        slider = self.ui.frameSlider
        self.assertEqual((slider.minimum(), slider.maximum(), slider.value()), (-10, 140, 60))
        slider.setValue(63)
        self.assertEqual(self.at(), (63, 73))
        self.assertEqual(self.ui.frameNumLabel.text(), '前導腳著地 +30 ms')
        slider.setValue(slider.maximum())
        self.assertEqual(self.at(), (120, 150))
        slider.setValue(slider.minimum())
        self.assertEqual(self.at(), (0, 0))

    def test_moving_one_group_changes_the_alignment_and_nothing_else(self):
        self.save(0), self.save(1)
        self.show()
        self.ui.groups[1].slider.setValue(64)
        self.assertEqual(self.at(), (60, 64))
        self.assertFalse(any(button.isChecked() for button in self.ui.align_buttons.values()))
        self.assertEqual(self.ui.frameNumLabel.text(), '對齊點')
        self.ui.frameSlider.setValue(self.ui.frameSlider.value() + 2)
        self.assertEqual(self.at(), (62, 66))
        self.ui.groups[0].slider.setValue(50)
        self.assertEqual(self.at(), (50, 66))
        self.ui.align_buttons['br'].click()
        self.assertEqual(self.at(), (75, 75))
        self.ui.groups[0].events['fc'].click()              # one group only
        self.assertEqual(self.at(), (60, 75))
        self.ui.groups[1].events['fc'].click()              # now both are at foot contact again
        self.assertTrue(self.ui.align_buttons['fc'].isChecked())

    def test_clips_of_different_speed_move_by_the_same_time(self):
        self.save(0), self.save(1)
        self.show(rates=(100., 50.))
        self.assertEqual(self.at(), (60, 60))
        self.ui.frameSlider.setValue(self.ui.frameSlider.value() + 10)
        self.assertEqual(self.at(), (70, 65))
        self.assertEqual(self.ui.frameNumLabel.text(), '前導腳著地 +100 ms')
        for end, frames in ((self.ui.frameSlider.maximum(), (120, 120)), (self.ui.frameSlider.minimum(), (0, 0))):
            self.ui.frameSlider.setValue(end)
            self.assertEqual(self.at(), frames)

    def test_playback_keeps_to_the_time_that_passed_and_starts_again_at_the_end(self):
        self.save(0), self.save(1)
        self.show()
        self.ui.slowMotionInput.setCurrentText('0.5')
        with patch.object(self.module.time, 'perf_counter') as clock:
            clock.return_value = 10.
            self.tab.playBtnClicked()
            self.tab._play_timer.stop()
            self.tab._play_on()
            self.assertEqual(self.at(), (61, 61))
            clock.return_value = 10.1                       # drawing took 100 ms: 5 frames at half speed
            self.tab._play_on()
            self.assertEqual(self.at(), (66, 66))
            self.ui.frameSlider.setValue(30)                # the user goes back while it plays
            clock.return_value = 10.2
            self.tab._play_on()
            self.assertEqual(self.at(), (31, 31))
            clock.return_value = 20.
            self.tab._play_on()
            self.assertEqual(self.at(), (120, 120))
            self.tab._play_on()
            self.assertFalse(self.tab.is_play)
            self.assertEqual(self.ui.playBtn.text(), '▶︎')
            self.tab.playBtnClicked()
            self.assertTrue(self.tab.is_play)
            self.assertEqual(self.at(), (0, 0))
            self.tab.playBtnClicked()
            self.assertFalse(self.tab.is_play or self.tab._play_timer.isActive())

    def test_table_shows_both_values_and_their_difference(self):
        self.save(0), self.save(1)
        points = json.loads((self.folders[1] / 'CS_1.json').read_text(encoding='utf-8'))
        for row in points:                                  # B's front foot lands 100 px (a quarter of the height) further
            for joint in (15, 20, 22, 24):
                row['keypoints'][joint][0] += 100. * min(1., max(0., (row['frame_number'] - 20) / 40.))
        self.write(1, 'CS_1', points)
        self.show()
        self.assertEqual(self.line('stride_length'), ('75 %', '100 %', '+25 %'))
        self.assertEqual(self.line('ball_velocity'), ('120.0 kph', '121.0 kph', '+1.0 kph'))
        item = self.ui.table.item(self.ui.table.row_of['stride_length'], 3)
        self.assertTrue(item.font().bold())
        self.assertFalse(self.ui.table.item(self.ui.table.row_of['ball_velocity'], 3).font().bold())
        self.assertIn('跨步長度', self.ui.summary.text())
        delegate = self.ui.table.itemDelegateForColumn(3)
        from PyQt5.QtCore import QRect
        right, left = (delegate.bar(QRect(0, 0, 200, 26), share) for share in (1., -4.))
        self.assertAlmostEqual(right.width(), delegate.BAR / 4)
        self.assertAlmostEqual(left.right(), right.left())
        self.assertAlmostEqual(left.width(), delegate.BAR / 2)          # never longer than its half

    def test_a_clicked_value_shows_its_moment_and_curve(self):
        self.save(0), self.save(1, late=5)
        self.show(totals=(121, 126))
        self.ui.table.cellClicked.emit(self.ui.table.row_of['trunk_tilt_br'], 0)
        self.assertEqual(self.at(), (75, 80))
        self.assertEqual(self.ui.chart.curve_key(), 'trunk_tilt')
        self.assertEqual([label.text() for label in self.ui.chart.values], ['35°', '35°'])
        self.assertEqual(self.ui.chart.difference.text(), '差 0°')
        self.ui.table.cellClicked.emit(0, 0)                            # a heading does nothing
        self.assertEqual(self.at(), (75, 80))

    def test_chart_draws_both_over_the_time_from_the_aligned_moment(self):
        self.save(0), self.save(1, late=5)
        self.show(totals=(121, 126))
        chart = self.ui.chart
        for line, frames in zip(chart.lines, (121, 126)):
            ms, values = line.getData()
            self.assertEqual(len(ms), frames)
            self.assertAlmostEqual(values[list(ms).index(0.)], 50., delta=.6)
        left, right = chart.plot.viewRange()[0]
        self.assertEqual((left, right), (-250., 300.))                  # the delivery
        chart.whole.setChecked(True)
        self.assertEqual(chart.plot.viewRange()[0], [-650., 600.])      # everything
        self.assertEqual([[texts[0] for *_, texts in row] for row in chart.rows.rows],
                         [['跨步 400 ms', '舉臂 60 ms', '加速 90 ms', '跟隨']] * 2)
        chart.sought.emit(150.)                                         # clicked in the chart
        self.assertEqual(self.at(), (75, 80))
        self.assertEqual([round(cursor.value(), 6) for cursor in chart.cursors], [150., 150.])

    def test_a_direction_that_starts_again_is_not_a_line_across_the_chart(self):
        self.save(0), self.save(1)
        points = json.loads((self.folders[1] / 'CS_1.json').read_text(encoding='utf-8'))
        for row in points:                                  # B's forearm points down and swings past straight down
            elbow, frame = row['keypoints'][8], row['frame_number']
            row['keypoints'][10][:2] = elbow[0] + 80 - frame, elbow[1] + 60
        self.write(1, 'CS_1', points)
        self.show()
        chart = self.ui.chart
        chart.show_curve('forearm')
        ms, values = chart.lines[1].getData()
        jump = list(ms).index(210.)                         # frame 81: the hand is behind the elbow from here
        self.assertTrue(self.np.isnan(values[jump]))
        self.assertEqual([round(values[at]) for at in (jump - 1, jump + 1)], [-90, 269])
        self.assertEqual(len(ms), 122)
        self.assertEqual(len(chart.lines[0].getData()[0]), 121)

    def test_a_missing_curve_or_joint_leaves_only_that_pitch_empty(self):
        self.save(0), self.save(1, br_confirmed=False)
        self.show()
        chart = self.ui.chart
        chart.show_curve('wrist_speed')
        self.ui.align_buttons['br'].click()
        self.assertEqual([label.text() for label in chart.values], ['5.0 身高/s', '—'])
        self.assertEqual(chart.difference.text(), '')
        self.assertEqual([len(line.getData()[0]) > 0 if line.getData()[0] is not None else False for line in chart.lines],
                         [True, False])

    def test_keyframes_can_be_tried_without_changing_the_files(self):
        self.save(0), self.save(1)
        before = {path: path.read_bytes() for folder in self.folders for path in folder.iterdir()}
        self.show()
        self.ui.groups[1].spins['br'].setValue(77)
        self.assertEqual(self.at(), (60, 77))
        self.assertEqual([group.pitch.events.br for group in self.tab.groups], [75, 77])
        self.assertEqual(self.line('delivery_time'), ('150 ms', '170 ms', '+20 ms'))
        self.assertEqual(self.line('ball_velocity')[1], '121.0 kph')
        self.ui.groups[1].spins['br'].setValue(-1)
        self.assertEqual(self.line('delivery_time')[1:], ('—', '—'))
        self.assertFalse(self.ui.groups[1].events['br'].isEnabled() or self.ui.align_buttons['br'].isEnabled())
        self.assertTrue(self.ui.groups[0].events['br'].isEnabled())
        self.assertEqual({path: path.read_bytes() for path in before}, before)

    def test_a_pitch_without_events_does_not_disable_the_other(self):
        self.save(0)
        self.show()
        self.assertTrue(self.ui.groups[0].events['fc'].isEnabled())
        self.assertFalse(self.ui.groups[1].events['fc'].isEnabled())
        self.assertFalse(any(button.isEnabled() for button in self.ui.align_buttons.values()))
        self.assertEqual(self.at(), (0, 0))
        self.assertIn('下組 B：缺少側面骨架', self.ui.notices.text())
        self.ui.groups[0].events['br'].click()
        self.assertEqual(self.at(), (75, 0))

    def test_2d_and_3d_results_can_be_switched_at_the_same_picture(self):
        self.save(0), self.save(1)
        self.save_3d(0, fc=58)
        self.show()
        self.assertFalse(self.ui.bodyDataBtn.isEnabled())
        self.assertIn('下組 B還沒有 3D 分析結果', self.ui.bodyDataBtn.toolTip())
        self.save_3d(1, fc=64)
        self.show()
        self.ui.frameSlider.setValue(66)
        self.assertEqual(self.at(), (66, 66))
        self.ui.bodyDataBtn.click()
        self.assertEqual(self.line('separation_fc'), ('29°', '32°', '+3°'))
        self.assertEqual(self.line('knee_br')[:2], ('75°', '75°'))
        self.assertNotIn('stride_length', self.ui.table.row_of)
        self.assertEqual(self.at(), (66, 72))                           # A stays; both 80 ms after foot contact
        self.assertIn('PnP 校正', self.ui.groups[0].name.text())
        self.ui.groups[1].spins['fc'].setValue(70)                      # known from the saved curve
        self.assertEqual(self.line('separation_fc'), ('29°', '35°', '+6°'))
        self.assertEqual(self.line('heel_fc'), ('120 cm', '—', '—'))
        self.show()                                                     # the choice is kept for the next pitches
        self.assertTrue(self.ui.bodyDataBtn.isChecked())
        self.ui.sideDataBtn.click()
        self.assertEqual(self.line('stride_length')[0], '75 %')

    def test_a_tried_keyframe_stays_when_the_data_is_switched(self):
        self.save(0), self.save(1)
        self.save_3d(0), self.save_3d(1, fc=64)
        self.show()
        spin = self.ui.groups[0].spins['fc']
        spin.setValue(50)
        with patch.object(self.module, 'load_pitch', side_effect=AssertionError('shown already')):
            self.ui.sideDataBtn.click()
        self.assertEqual((spin.value(), self.line('delivery_time')[0]), (50, '250 ms'))
        self.ui.bodyDataBtn.click()
        self.assertEqual((spin.value(), self.line('separation_fc')[0]), (50, '25°'))
        self.assertEqual(self.ui.groups[1].spins['fc'].value(), 64)
        self.ui.sideDataBtn.click()
        self.assertEqual(spin.value(), 50)
        spin.setValue(60)                                               # where it was saved
        self.assertEqual(self.tab.groups[0].moved, {})
        self.show()                                                     # other pitches: nothing is carried over
        spin.setValue(50)
        with patch.object(self.tab.groups[0].loader, 'loadVideo'), patch.object(self.tab.groups[1].loader, 'loadVideo'), \
                patch.object(self.tab, '_wait_for_videos'):
            self.tab.loadVideo(*self.paths())
        self.show()
        self.assertEqual(spin.value(), 60)

    def test_what_the_other_tabs_saved_meanwhile_is_read_when_the_page_is_shown_again(self):
        self.save(0), self.save(1)
        self.save_3d(0, fc=58)
        self.show()
        self.tab.show()
        self.assertFalse(self.ui.bodyDataBtn.isEnabled())
        self.ui.groups[0].spins['br'].setValue(77)
        self.ui.align_buttons['fc'].click()
        self.tab.hide()                                                 # B is analysed in the 3D tab
        self.save_3d(1, fc=64)
        self.tab.show()
        self.assertTrue(self.ui.bodyDataBtn.isEnabled())
        self.assertEqual((self.at(), self.ui.groups[0].spins['br'].value()), ((60, 60), 77))
        self.ui.bodyDataBtn.click()
        self.assertEqual(self.line('separation_fc'), ('29°', '32°', '+3°'))
        self.tab.hide()                                                 # and again, with another foot contact
        self.save_3d(1, fc=66)
        os.utime(self.folders[1] / 'CF_1_pnp_keyframes.json', (2e9, 2e9))
        self.tab.show()
        self.assertEqual((self.line('separation_fc')[1], self.at()), ('33°', (60, 68)))     # A stays where it was
        self.tab.hide()
        with patch.object(self.module, 'load_pitch', side_effect=AssertionError('nothing new')):
            self.tab.show()

    def test_a_clear_difference_of_a_direction_is_told_without_more(self):
        self.save(0), self.save(1)
        self.show()
        for group, forearm in zip(self.tab.groups, (-70., 238.)):
            group.pitch.values['forearm_fc'] = forearm
        self.tab._show_values()
        self.assertIn('前臂方向', self.ui.summary.text())
        self.assertIn('相差 <b>52°</b>', self.ui.summary.text())
        self.assertNotIn('多', self.ui.summary.text())

    def test_two_kinds_of_3d_results_are_pointed_out(self):
        self.save(0), self.save(1)
        self.save_3d(0), self.save_3d(1, method='legacy', value_rules=self.VALUE_RULES - 1)
        self.show()
        self.ui.bodyDataBtn.click()
        text = self.ui.notices.text()
        self.assertIn('兩球用不同的 3D 校正方法', text)
        self.assertIn('下組 B：3D 數值是舊的算法', text)
        self.assertEqual(self.line('separation_fc')[1:], ('—', '—'))
        self.assertEqual(self.line('delivery_time')[1:], ('—', '—'))    # nor the times of its old keyframes
        self.assertFalse(self.ui.notices.isHidden())
        self.assertEqual(self.ui.summary.text(), '兩球沒有明顯的差異。')   # of the ball, which both have
        for group in (0, 1):
            (self.folders[group] / f'CF_{group}_BRandRapsodo.json').unlink()
        self.show()
        self.assertEqual(self.ui.summary.text(), '沒有兩球都有的數值可以比較。')

    def test_release_points_are_drawn_beside_each_other_only_for_one_camera_position(self):
        self.save(0), self.save(1, left=True)
        self.show()
        rings = lambda group: [item for item in self.ui.groups[group].views[1].scene().items()
                               if type(item).__name__ == 'QGraphicsEllipseItem']
        self.assertEqual(rings(0), [])
        self.ui.showBR_checkBox.setChecked(True)
        self.assertEqual({(ring.x(), ring.y()) for ring in rings(0)}, {(540., 140.), (460., 140.)})
        self.assertEqual(len(rings(1)), 4)
        self.tab.groups[1].pitch.folder = Path(self.temp.name) / 'Venue' / '20261211' / 'Someone' / 'P02'
        self.tab._draw_groups()
        self.assertEqual({(ring.x(), ring.y()) for ring in rings(0)}, {(540., 140.)})

    def test_rapsodo_data_of_both(self):
        self.save(0), self.save(1)
        data = json.loads((self.folders[1] / 'CF_1_BRandRapsodo.json').read_text(encoding='utf-8'))
        del data['metrics']
        self.write(1, 'CF_1_BRandRapsodo', data)
        self.show()
        self.assertIn('球速：120.0 kph', self.ui.balls[0].text.text())
        self.assertEqual(self.ui.balls[1].text.text(), '沒有 Rapsodo 資料')

    def test_keys_work_wherever_the_focus_is_but_not_while_typing(self):
        from PyQt5.QtCore import Qt
        from PyQt5.QtTest import QTest
        self.save(0), self.save(1)
        self.show()
        self.tab.show()
        self.app.setActiveWindow(self.tab)
        button, field = self.ui.groups[0].events['br'], self.ui.groups[0].spins['fc']
        button.setFocus()
        QTest.keyClick(button, Qt.Key_D)
        self.assertEqual(self.at(), (61, 61))
        QTest.keyClick(button, Qt.Key_A)
        self.assertEqual(self.at(), (60, 60))
        QTest.keyClick(button, Qt.Key_Space)                # plays, does not press the button
        self.assertTrue(self.tab.is_play)
        self.tab._stop()
        at = self.at()
        field.setFocus()
        for key in (Qt.Key_Space, Qt.Key_D):
            QTest.keyClick(field, key)
        self.assertEqual((self.at(), self.tab.is_play), (at, False))
        button.setFocus()
        self.tab.hide()                                     # another tab is shown
        QTest.keyClick(button, Qt.Key_D)
        self.assertEqual(self.at(), at)

    # ---- choosing videos ----
    def paths(self):
        paths = [str(self.folders[group] / f'{role}_{group}.mp4') for group in (0, 1) for role in ('CF', 'CS')]
        for path in paths:
            Path(path).touch()
        return paths

    def test_loading_reads_both_pairs_and_cancel_keeps_the_present_ones(self):
        self.save(0), self.save(1)
        self.show()
        loaders = [group.loader for group in self.tab.groups]
        with patch.object(self.module, 'CompareVideoDialog') as dialog, \
                patch.object(loaders[0], 'loadVideo') as first, patch.object(loaders[1], 'loadVideo') as second:
            dialog.return_value.exec_.return_value = self.module.QDialog.Rejected
            self.ui.loadOriginalVideoBtn.click()
            self.assertEqual(dialog.call_args.kwargs['paths'], [str(self.folders[group] / f'{role}_{group}.mp4')
                                                                for group in (0, 1) for role in ('CF', 'CS')])
            first.assert_not_called()
            self.assertTrue(all(group.pitch for group in self.tab.groups))
            dialog.return_value.exec_.return_value = self.module.QDialog.Accepted
            paths = dialog.return_value.paths.return_value = self.paths()
            for loader in loaders:
                loader.is_loading = True
            with patch.object(self.module.QMessageBox, 'information') as busy:
                self.ui.loadOriginalVideoBtn.click()
                busy.assert_called_once()
            for loader in loaders:
                loader.is_loading = False
            def start(*_):
                self.assertEqual([loader.video_frames for loader in loaders], [None, None])     # freed first
                loaders[0].is_loading = True
            first.side_effect = start
            self.ui.loadOriginalVideoBtn.click()
            first.assert_called_once_with(*paths[:2])
            second.assert_called_once_with(*paths[2:])
        self.assertIsNone(self.tab.groups[0].pitch)
        self.assert_nothing_shown()
        self.assertFalse(self.ui.playBtn.isEnabled())
        self.assertIn('讀取影片中', self.ui.groups[0].name.text())
        self.tab.playBtnClicked()                                       # nothing to play yet
        self.assertFalse(self.tab.is_play)
        self.show()
        self.assertEqual(self.at(), (60, 60))

    def assert_nothing_shown(self):
        """No number, curve or picture of the pitches that were open before."""
        self.assertEqual((self.ui.table.rowCount(), self.ui.summary.text()), (0, ''))
        self.assertTrue(self.ui.notices.isHidden())
        self.assertEqual([box.text.text() for box in self.ui.balls], ['', ''])
        self.assertEqual([len(view.scene().items()) for widgets in self.ui.groups for view in widgets.views], [0] * 4)
        chart = self.ui.chart
        for item in chart.lines + chart.dots:
            ms = item.getData()[0]
            self.assertTrue(ms is None or not len(ms))
        self.assertEqual(([label.text() for label in chart.values], chart.rows.rows), (['—', '—'], ((), ())))
        chart.curve_box.setCurrentIndex(2)                              # still nothing, and no error
        chart.show_moment(5., (1, 1))
        self.assertEqual([label.text() for label in chart.values], ['—', '—'])

    def test_wrong_pairs_and_unreadable_videos_are_told(self):
        paths = self.paths()
        with patch.object(self.module.QMessageBox, 'warning') as warning:
            self.tab.loadVideo(*paths[:2], *paths[:2])
            warning.assert_called_once()
        self.save(0), self.save(1)
        self.show()
        self.assertGreater(self.ui.table.rowCount(), 0)
        second = self.tab.groups[1].loader
        with patch.object(self.tab.groups[0].loader, 'loadVideo', side_effect=lambda *_: self.videos()), \
                patch.object(second, 'loadVideo', side_effect=lambda *_: setattr(second, 'total_frames', 0)):
            self.tab.loadVideo(*paths)
        self.assertIn('載入失敗', self.ui.groups[1].name.text())
        self.assert_nothing_shown()                                     # not the numbers of the pair before
        self.assertFalse(self.ui.frameSlider.isEnabled())


if __name__ == '__main__':
    unittest.main()

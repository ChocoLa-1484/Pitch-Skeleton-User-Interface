"""One saved pitch as the comparison page reads it, and the lines and curves of two of them."""
import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from Src.analysis import compare_pitches, saved_pitch
from Src.analysis.compare_pitches import (CURVES_2D, CURVES_3D, EMPTY, METRICS_3D, MOMENTS, SHOWN_BY, SPREAD, ComparedPitch,
                                          clear_differences, compared_values, curve_pair, difference_text, has_3d_result,
                                          load_pitch, move_event, value_at)
from Src.analysis.keyframe_labels import save_labels
from Src.analysis.pitch_events import EVENT_METHOD
from Src.analysis.pitch_metrics import METRICS
from Src.analysis.pose_replay import save_pose_timeline
from Src.analysis.saved_pitch import VALUE_RULES
from Src.UI_Control.tests.test_pitch_metrics import EVENTS, FPS, KNOWN, pitch

TOTAL = 121
FOUND = (EVENTS.preparation, EVENTS.fc, EVENTS.mer, EVENTS.br)


class ComparePitchesTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name) / 'Someone' / 'P01'
        self.folder.mkdir(parents=True)
        for module, name, value in ((compare_pitches, 'side_cm_per_px', None), (compare_pitches, 'load_roster', []),
                                    (saved_pitch, 'load_roster', [])):          # not this computer's venue and players
            patcher = patch.object(module, name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def write(self, name, data):
        (self.folder / f'{name}.json').write_text(json.dumps(data), encoding='utf-8')

    def save_poses(self, points=None, shift=2, name='CS_a'):
        """A side skeleton whose saved frame numbers are ``shift`` ahead of the video's own."""
        points = pitch() if points is None else points
        self.write(name, [{'frame_number': frame + shift, 'person_id': 1, 'keypoints': points[frame].tolist()}
                          for frame in range(len(points))])

    def save_events(self, name='CF_a', frames=FOUND, pair=True, mer_confirmed=True, br_confirmed=True, **analysis):
        preparation, fc, mer, br = frames
        self.write(f'{name}_BRandRapsodo', {
            'video_name': name, 'video_name_2': name.replace('CF', 'CS'),
            'Analysis': {'event_detection': EVENT_METHOD, 'frame_offset': 2 if pair else 0, 'pitch_hand': 'right',
                         'pose_frame_number_space': 'playback_timeline', **analysis},
            'Keyframes': {'preparation_frame': preparation, 'FC': {'frame': fc},
                          'MER': {'frame': mer, 'confirmed': mer_confirmed}, 'BR': {'frame': br, 'confirmed': br_confirmed}}})

    def load(self, three_d=False, total=TOTAL):
        return load_pitch(self.folder, 'CF_a', 'CS_a', FPS, total, three_d)

    def events_of(self, pitch):
        return pitch.events.preparation, pitch.events.fc, pitch.events.mer, pitch.events.br

    def save_pair(self, left=False, **options):
        """A pitch as the 2D page saves it: side video 2 frames behind, everything on the playback timeline."""
        self.save_poses(pitch(left), shift=2)
        save_pose_timeline(self.folder, 'CS_a', 'CF_a', 'CS_a', 2)
        self.save_events(frames=tuple(frame + 2 for frame in FOUND), pitch_hand='left' if left else 'right', **options)

    def test_both_videos_at_the_same_moment(self):
        # The page shows the side video at the offset of the recording, whatever it was analysed with.
        self.save_pair()
        self.assertEqual(self.load().offset, 2)                     # nothing is known about it
        with patch('Src.analysis.camera_sync.measure_offset', return_value=7.8):
            pitch_ = self.load()
        self.assertEqual((pitch_.offset, self.events_of(pitch_)), (8, tuple(frame + 8 for frame in FOUND)))
        self.assertEqual(pitch_.side_rows.frame_number.min(), 8)
        self.assertEqual(pitch_.values['stride_time'], self.load().values['stride_time'])
        self.write('recording_context', {'schema': 'pitch_recording_v1', 'pitch_hand': 'right', 'side_lag_s': .002})
        self.assertEqual(self.load().offset, 0)

    def test_values_curves_and_release_point_of_both_hands(self):
        for left in (False, True):
            with self.subTest(left=left):
                self.save_pair(left)
                pitch_ = self.load()
                self.assertEqual(self.events_of(pitch_), tuple(frame + 2 for frame in FOUND))
                self.assertEqual((pitch_.hand, pitch_.offset), ('left' if left else 'right', 2))
                for key, value in KNOWN.items():
                    self.assertAlmostEqual(pitch_.values[key], value, delta=.6, msg=key)
                frames, bend = pitch_.curves['knee_flexion']
                self.assertAlmostEqual(bend[list(frames).index(62)], 50., delta=.6)
                self.assertEqual(set(pitch_.curves), {'knee_flexion', 'trunk_tilt', 'forearm', 'hip_speed_heights',
                                                      'wrist_speed_heights'})
                self.assertAlmostEqual(pitch_.release_point[0], 460. if left else 540.)
                self.assertEqual(pitch_.notices, ['缺少正面骨架'])

    def test_recording_scale_height_and_hand(self):
        self.save_poses(shift=0)
        self.write('recording_context', {'schema': 'pitch_recording_v1', 'pitch_hand': 'left', 'side_cm_per_px': .5})
        self.assertEqual(self.load().hand, 'left')
        self.save_events(pair=False, name='CS_a')                       # a right-hander after all
        self.assertIsNone(self.load().values['stride_length_cm'])       # that scale belongs to the other mound side
        with patch.object(compare_pitches, 'load_roster', return_value=[{'code': 'someone', 'height_cm': 180.}]):
            self.assertAlmostEqual(self.load().values['stride_length_cm'], 135., delta=.1)
        self.write('recording_context', {'schema': 'pitch_recording_v1', 'pitch_hand': 'right', 'side_cm_per_px': .5})
        self.assertAlmostEqual(self.load().values['stride_length_cm'], 300. * .5, delta=.1)

    def test_a_result_of_the_side_video_alone_is_moved_to_the_pair(self):
        self.save_poses(shift=0)                                        # the side video's own frames
        self.save_events('CS_a', pair=False)
        self.write('CF_a', [])
        self.assertEqual(self.events_of(self.load()), tuple(frame + 2 for frame in FOUND))
        self.assertAlmostEqual(self.load().values['knee_flexion_br'], 35., delta=.6)

    def test_keyframes_of_older_rules_are_found_again(self):
        with patch.object(compare_pitches, 'detect_pitch_events',
                          wraps=compare_pitches.detect_pitch_events) as detect:
            for hand in ('right', 'left'):
                self.save_pair(hand == 'left', event_detection='older')
                pitch_ = self.load()
                self.assertEqual(detect.call_args.args[2], hand)
                self.assertNotIn('舊規則', ''.join(pitch_.notices))
            detect.reset_mock()
            self.save_pair()
            self.load()
            detect.assert_not_called()
        found = compare_pitches.PitchEvents(25, 63, 70, 79)
        with patch.object(compare_pitches, 'detect_pitch_events', return_value=found):
            # Only what a person corrected stays; it is in the label file, on the side video's frames.
            save_labels(self.folder, 'CS_a', {'fc': None, 'mer': None, 'br': 80})
            for method in ('older', EVENT_METHOD):
                self.save_pair(event_detection=method, manual_events=['br'])
                self.assertEqual(self.events_of(self.load()), (25, 63, 70, 82))
            save_labels(self.folder, 'CS_a', {})                        # cleared in the other view since
            self.assertEqual(self.events_of(self.load()), (25, 63, 70, 79))
        with patch.object(compare_pitches, 'detect_pitch_events', return_value=compare_pitches.PitchEvents()):
            self.save_pair(event_detection='older')
            pitch_ = self.load()
        self.assertEqual(pitch_.events.br, EVENTS.br + 2)               # nothing found hides nothing
        self.assertIn('關鍵幀是舊規則找的，現在的規則在這一球找不到', pitch_.notices)

    def test_a_pitch_never_opened_in_the_2d_tab(self):
        self.assertEqual(self.load().notices, ['缺少正面骨架', '缺少側面骨架'])
        self.save_poses(shift=0)
        with patch.object(compare_pitches, 'detect_pitch_events', return_value=replace(EVENTS, br_confirmed=False)):
            pitch_ = self.load()
        self.assertEqual(self.events_of(pitch_), FOUND)
        self.assertIsNone(pitch_.release_point)                         # the hand was out of sight
        for key in ('wrist_speed_heights', 'release_height'):
            self.assertIsNone(pitch_.values[key])
        self.assertNotIn('wrist_speed_heights', pitch_.curves)
        with patch.object(compare_pitches, 'detect_pitch_events', return_value=compare_pitches.PitchEvents()):
            self.assertIn('找不到關鍵幀，可在「2D 投球分析」手動標註', self.load().notices)

    def test_labels_replace_keyframes_and_drop_the_ones_on_the_wrong_side(self):
        self.save_pair(br_confirmed=False)
        points = pitch()
        points[[24, 71], 13, 1] = 310., 305.                            # the lead knee: its lift, a stray one later
        self.save_poses(points)
        self.assertIn('出手時看不到投球手，出手幀是推算的，不計算手腕的數值', self.load().notices)
        save_labels(self.folder, 'CS_a', {'fc': 64, 'mer': None, 'br': 70})        # the side video's frames
        pitch_ = self.load()
        self.assertEqual(self.events_of(pitch_), (26, 66, 68, 72))      # with the knee lift before that contact
        self.assertTrue(pitch_.events.br_confirmed)                     # a person saw the hand
        self.assertNotIn('推算', ''.join(pitch_.notices))
        save_labels(self.folder, 'CS_a', {'fc': 68, 'mer': None, 'br': None})
        self.assertEqual(self.events_of(self.load()), (26, 70, None, 77))          # MER at 68 is before it
        (self.folder / 'CS_a_keyframe_labels.json').write_text('{"schema": "other"}', encoding='utf-8')
        self.assertEqual(self.load().events.fc, 62)

    def test_ball_values_come_from_the_file_that_has_them(self):
        self.save_pair()
        self.assertIsNone(self.load().values['ball_velocity'])
        self.write('CS_a_BRandRapsodo', {'metrics': {'velocity_mph': 121.5, 'total_spin_rpm': 2100,
                                                     'spin_efficiency_pct': None, 'spin_direction': '12:45'}})
        values = self.load().values
        self.assertEqual([values[key] for key in ('ball_velocity', 'ball_spin', 'ball_efficiency', 'ball_direction')],
                         [121.5, 2100., None, 45])
        self.write('CS_a_BRandRapsodo', {'metrics': {'velocity_mph': 'x', 'spin_direction': '45'}})
        self.assertEqual(self.load().values['ball_direction'], None)

    def test_a_camera_with_hardly_any_skeletons_is_pointed_out(self):
        self.save_pair()
        for frames, notices in ((range(0, TOTAL, 3), []), (range(5), ['正面骨架只有 5 幀，其他畫面看不到骨架'])):
            self.write('CF_a', [{'frame_number': frame, 'person_id': 1, 'keypoints': pitch()[0].tolist()} for frame in frames])
            self.assertEqual(self.load().notices, notices)

    # ---- 3D ----
    def save_3d(self, method='pnp', name='CF_a', fc=30, stamp=None, frames=True, **analysis):
        analysis = {'method': method, 'frame_offset': 1, 'fps': 90., 'pitch_hand': 'left', 'value_rules': VALUE_RULES,
                    'event_detection': EVENT_METHOD, 'label_frames': {}, **analysis}
        suffix = f'_{method}' if method else ''
        path = self.folder / f'{name}{suffix}_keyframes.json'
        path.write_text(json.dumps({
            'Analysis': analysis, 'knee_up': {'frame_number': 10},
            'foot_contact': {'frame_number': fc, 'shoulder_hip_angle_deg': 41., 'stride_distance_cm': 120.},
            'max_shoulder_er': {'frame_number': fc + 9, 'shoulder_angle_deg': 160.},
            'release': {'frame_number': fc + 18, 'wrist_speed_mps': 30., 'extension_distance_cm': 170.}}), encoding='utf-8')
        if frames:
            self.write(f'{name}{suffix}_analysis', {'frames': [
                {'frame_number': n, 'shoulder_hiple_angle': n / 2., 'left_knee_3d': 180. - n, 'wrist_speed': None}
                for n in range(60)]})
        if stamp:
            os.utime(path, (stamp, stamp))

    def test_newest_3d_result_and_the_names_of_its_distances(self):
        self.assertFalse(has_3d_result(self.folder, 'CF_a', 'CS_a'))
        self.save_3d('legacy', fc=33, stamp=2e9)
        self.save_3d('pnp', fc=30, stamp=1e9)
        self.assertTrue(has_3d_result(self.folder, 'CF_a', 'CS_a'))
        pitch_ = self.load(three_d=True)
        self.assertEqual((pitch_.method, pitch_.hand, pitch_.offset, pitch_.fps), ('legacy', 'left', 1, 90.))
        self.assertEqual(self.events_of(pitch_), (10, 33, 42, 51))
        shown = {key: value for key, value in pitch_.values.items() if value is not None}
        self.assertEqual({key: shown[key] for key in ('separation_fc', 'stride_fc', 'shoulder_mer', 'wrist_br', 'extension_br')},
                         {'separation_fc': 41., 'stride_fc': 120., 'shoulder_mer': 160., 'wrist_br': 30., 'extension_br': 170.})
        self.assertEqual((shown['knee_fc'], shown['knee_br']), (33., 51.))         # of the frames themselves
        self.assertAlmostEqual(shown['delivery_time'], 200.)
        self.assertEqual(set(pitch_.curves), {'separation', 'knee'})               # no wrist speed was saved
        self.save_3d('pnp', fc=30, stamp=3e9)
        values = self.load(three_d=True).values
        self.assertEqual((values['heel_fc'], values['arm_mer'], values['hand_br']), (120., 160., 170.))
        self.assertNotIn('stride_fc', values)

    def test_nothing_is_shown_of_a_wrist_that_was_hidden_or_of_old_value_rules(self):
        self.save_3d(br_confirmed=False)
        values = self.load(three_d=True).values
        self.assertNotIn('wrist_br', values)
        self.assertNotIn('hand_br', values)
        self.assertAlmostEqual(values['delivery_time'], 200.)
        self.assertEqual(values['separation_fc'], 41.)
        self.save_3d(value_rules=VALUE_RULES - 1)
        pitch_ = self.load(three_d=True)
        self.assertNotIn('separation_fc', pitch_.values)
        self.assertEqual((pitch_.events.fc, pitch_.curves), (30, {}))              # the keyframes are still shown
        move_event(pitch_, 'fc', 31)
        self.assertNotIn('delivery_time', pitch_.values)                           # but nothing is measured with them
        self.assertIn('3D 數值是舊的算法，請先在「3D 骨架回放」開啟這一球更新', pitch_.notices)

    def test_labels_or_rules_changed_after_the_3d_analysis(self):
        notice = '3D 分析之後關鍵幀的規則或標註改過，請先在「3D 骨架回放」開啟這一球更新'
        self.save_3d()
        self.assertNotIn(notice, self.load(three_d=True).notices)
        save_labels(self.folder, 'CS_a', {'fc': 31, 'mer': None, 'br': None})
        self.assertIn(notice, self.load(three_d=True).notices)
        self.save_3d(label_frames={'foot_contact_frame': 32})
        self.assertNotIn(notice, self.load(three_d=True).notices)
        self.save_3d(event_detection='older', label_frames={'foot_contact_frame': 32})
        self.assertIn(notice, self.load(three_d=True).notices)

    def test_first_3d_pages_result_counts_the_side_videos_frames(self):
        self.save_3d('', name='CS_a', frames=False, frame_offset=None, fps=None, value_rules=None)
        pitch_ = self.load(three_d=True)
        self.assertEqual((pitch_.method, pitch_.offset, pitch_.fps), ('legacy', 2, FPS))
        self.assertEqual(self.events_of(pitch_), (12, 32, 41, 50))

    def test_no_3d_result(self):
        self.save_pair()
        pitch_ = self.load(three_d=True)
        self.assertEqual(self.events_of(pitch_), (None,) * 4)
        self.assertIn('沒有 3D 分析結果，請先在「3D 骨架回放」開啟這一球', pitch_.notices)
        self.assertFalse(pitch_.side_rows.empty)                        # the skeleton can still be drawn

    def test_3d_skeletons_are_the_ones_of_the_result(self):
        self.save_pair()
        self.save_3d()
        self.write('CS_a_pnp_poses', {'Analysis': {'frame_offset': 1}, 'records': [
            {'frame_number': 5, 'person_id': 1, 'keypoints': pitch()[0].tolist()}]})
        self.assertEqual(self.load(three_d=True).side_rows.frame_number.tolist(), [5])

    def test_a_keyframe_moved_away_and_back_has_its_saved_values_again(self):
        self.save_3d()
        for key, at in (('fc', 30), ('mer', 39), ('br', 48)):
            pitch_ = self.load(three_d=True)
            before = pitch_.events, dict(pitch_.values)
            move_event(pitch_, key, at + 1)
            self.assertNotEqual((pitch_.events, pitch_.values), before)
            move_event(pitch_, key, at)
            self.assertEqual((pitch_.events, pitch_.values), before)
        self.save_pair(br_confirmed=False)
        pitch_ = self.load()
        self.assertIsNone(pitch_.values['release_height'])
        self.assertIn('不計算手腕的數值', ''.join(pitch_.notices))
        move_event(pitch_, 'br', EVENTS.br + 3)
        self.assertIsNotNone(pitch_.values['release_height'])                      # a person saw the hand there
        self.assertNotIn('手腕', ''.join(pitch_.notices))
        move_event(pitch_, 'br', EVENTS.br + 2)
        self.assertIsNone(pitch_.values['release_height'])
        self.assertIn('不計算手腕的數值', ''.join(pitch_.notices))
        # A 3D result has the wrist's values at no other frame either.
        self.save_3d(br_confirmed=False)
        pitch_ = self.load(three_d=True)
        self.assertIn('出手幀是推算的', ''.join(pitch_.notices))
        move_event(pitch_, 'br', 50)
        self.assertNotIn('出手幀是推算的', ''.join(pitch_.notices))
        self.assertIn('沒有存手腕的數值', ''.join(pitch_.notices))

    def test_a_keyframe_missing_in_the_3d_result_can_be_set(self):
        self.save_3d()
        data = json.loads((self.folder / 'CF_a_pnp_keyframes.json').read_text(encoding='utf-8'))
        data['foot_contact'] = data['release'] = {}
        self.write('CF_a_pnp_keyframes', data)
        pitch_ = self.load(three_d=True)
        self.assertEqual((pitch_.values['knee_fc'], pitch_.values['knee_br']), (None, None))
        move_event(pitch_, 'fc', 30), move_event(pitch_, 'br', 50)
        self.assertEqual((pitch_.values['knee_fc'], pitch_.values['knee_br'], pitch_.values['separation_fc']), (30., 50., 15.))

    # ---- two pitches ----
    def pair(self, first, second):
        return [ComparedPitch(self.folder, 'CF', 'CS', FPS, TOTAL, values=values) for values in (first, second)]

    def lines(self, first, second, three_d=False):
        return {line.metric.key: line for line in compared_values(*self.pair(first, second), three_d)}

    def test_differences_are_those_of_the_numbers_shown(self):
        lines = self.lines({'knee_flexion_fc': 45.6, 'stride_time': .5, 'trunk_tilt_fc': 3.},
                           {'knee_flexion_fc': 53.4, 'stride_time': .5, 'trunk_tilt_br': 3.})
        self.assertEqual(lines['knee_flexion_fc'].texts, ('46°', '53°', '+7°'))
        self.assertAlmostEqual(lines['knee_flexion_fc'].share, 7.8 / SPREAD['knee_flexion_fc'])
        self.assertEqual(lines['stride_time'].texts[2].split()[0].strip('+0.'), '')
        self.assertEqual(lines['trunk_tilt_fc'].texts, ('3°', EMPTY, EMPTY))
        self.assertIsNone(lines['trunk_tilt_fc'].share)
        self.assertEqual(lines['release_height'].texts, (EMPTY,) * 3)              # still in the table

    def test_two_directions_differ_by_the_shorter_way_round(self):
        line = self.lines({'forearm_fc': -70.}, {'forearm_fc': 238.})['forearm_fc']
        self.assertEqual(line.texts, ('-70°', '238°', '-52°'))
        self.assertAlmostEqual(line.share, -52. / SPREAD['forearm_fc'])
        self.assertEqual((clear_differences([line]), line.more), ([line], False))   # the larger number is not "more"
        line = self.lines({'forearm_fc': 100.}, {'forearm_fc': 150.})['forearm_fc']
        self.assertEqual((line.texts[2], clear_differences([line]), line.more), ('+50°', [line], False))
        for angles, text, more in (((10., 30.), '+20°', True), ((-100., 100.), '-160°', False)):
            line = self.lines(*({'separation_fc': angle} for angle in angles), three_d=True)['separation_fc']
            self.assertEqual((line.texts[2], line.more), (text, more))
        self.assertEqual(difference_text(170.4, -170.4, 0, '°', turns=True), '+20°')
        self.assertEqual(difference_text(-90., 200., 0, '°/s'), '+290 °/s')        # a speed is no direction
        points = np.array([0, 3, 6]), np.array([-60., -84., 249.])
        self.assertEqual(value_at(points, 1, 2, turns=True), -68.)
        self.assertIsNone(value_at(points, 4, 2, turns=True))           # nothing in between is known
        self.assertEqual(value_at(points, 6, 2, turns=True), 249.)

    def test_both_pitches_are_shown_in_one_unit(self):
        with_scale = {'stride_length': 75., 'stride_length_cm': 135., 'wrist_speed': 9., 'wrist_speed_heights': 5.}
        without = {'stride_length': 70., 'wrist_speed_heights': 4.}
        lines = self.lines(with_scale, without)
        self.assertEqual(lines['stride_length'].texts, ('75 %', '70 %', '-5 %'))
        self.assertEqual(lines['wrist_speed'].texts, ('5.0 身高/s', '4.0 身高/s', '-1.0 身高/s'))
        self.assertEqual(self.lines(with_scale, with_scale)['wrist_speed'].texts[0], '9.0 m/s')
        self.assertEqual(self.lines(with_scale, {})['wrist_speed'].texts, ('9.0 m/s', EMPTY, EMPTY))

    def test_ball_and_method_lines_only_where_there_is_something(self):
        lines = self.lines({'ball_direction': 0, 'ball_velocity': 120.}, {'ball_direction': 690, 'ball_velocity': 121.5})
        self.assertEqual(lines['ball_direction'].texts, ('12:00', '11:30', '-0:30'))
        self.assertEqual(lines['ball_velocity'].texts[2], '+1.5 kph')
        self.assertNotIn('ball_spin', lines)
        lines = self.lines({'heel_fc': 50., 'separation_fc': None}, {'heel_fc': 60.}, three_d=True)
        self.assertEqual(lines['heel_fc'].texts, ('50 cm', '60 cm', '+10 cm'))
        self.assertIn('separation_fc', lines)
        for key in ('stride_fc', 'shoulder_mer', 'extension_br', 'ball_velocity'):
            self.assertNotIn(key, lines)

    def test_curves_of_two_pitches_share_their_unit(self):
        first, second = self.pair({}, {})
        wrist = next(curve for curve in CURVES_2D if curve.key == 'wrist_speed')
        first.curves = {'wrist_speed': 'A m/s', 'wrist_speed_heights': 'A heights'}
        self.assertEqual(curve_pair(wrist, first, second), ('A m/s', None, 'm/s'))
        second.curves = {'wrist_speed_heights': 'B heights'}
        self.assertEqual(curve_pair(wrist, first, second), ('A heights', 'B heights', '身高/s'))
        second.curves['wrist_speed'] = 'B m/s'
        self.assertEqual(curve_pair(wrist, first, second), ('A m/s', 'B m/s', 'm/s'))

    def test_every_value_has_its_moment_curve_and_usual_difference(self):
        curves = {curve.key for curve in CURVES_2D + CURVES_3D}
        for metric in METRICS + METRICS_3D:
            self.assertIn(MOMENTS[metric.key], ('fc', 'mer', 'br'), metric.key)
            self.assertGreater(SPREAD[metric.key], 0, metric.key)
            self.assertIn(SHOWN_BY.get(metric.key, 'knee'), curves, metric.key)


if __name__ == '__main__':
    unittest.main()

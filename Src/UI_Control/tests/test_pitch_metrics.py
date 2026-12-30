"""Sport-science values against a drawn pitch whose lengths, angles and speeds are known."""
import unittest

import numpy as np
import pandas as pd

from Src.analysis.pitch_events import PitchEvents
from Src.analysis.pitch_metrics import (AT_THE_WRIST, BY_KEY, LENGTHS, METRICS, SPEEDS, number_text,
                                        reference_text, side_view_curves, side_view_metrics, value_parts, value_text)

FPS, HEIGHT = 100., 400.
EVENTS = PitchEvents(20, 60, 66, 75)
KNOWN = {'stride_time': .4, 'cocking_time': 60, 'acceleration_time': 90, 'delivery_time': 150, 'mer_timing': 40,
         'stride_length': 75, 'knee_flexion_fc': 50, 'knee_flexion_br': 35, 'knee_extension': 15,
         'knee_extension_speed': 100, 'trunk_tilt_fc': -5, 'trunk_tilt_br': 35, 'forearm_fc': 120,
         'release_height': 90, 'release_extension': 85}
SWAPPED = ((5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (20, 21), (22, 23), (24, 25))


def pitch(left=False):
    """Points (frame, joint, x-y-confidence): a right-hander 400 px tall throwing to the right,
    or his mirror image."""
    frame = np.arange(121)
    p = np.zeros((len(frame), 26, 3))
    p[:, :, 2] = .9

    def put(joint, x, y):
        p[:, joint, 0], p[:, joint, 1] = x, y

    ramp = lambda values: np.interp(frame, [20, 60], values)
    turn = lambda at_fc, at_br: np.interp(frame, [60, 75], [at_fc, at_br])
    hips, lead = 210. + 2. * np.clip(frame - 20, 0, None), ramp([220., 500.])
    for joint in (11, 12, 19):
        put(joint, hips, 300.)
    put(16, 200., 480.), put(15, lead, 480.)
    for joint in (21, 23, 25):
        put(joint, 200., 500.)
    for joint in (20, 22, 24):
        put(joint, lead, 500.)
    half = np.tan(np.radians(turn(50., 35.)) / 2) / 2  # the knee beside the middle of hip and ankle
    put(13, (hips + lead) / 2 + half * 180., 390. - half * (lead - hips))
    put(14, 205., 390.)
    tilt = np.radians(turn(-5., 35.))
    put(18, hips + 120. * np.sin(tilt), 300. - 120. * np.cos(tilt))
    put(17, hips, 100.)
    for joint in (0, 1, 2, 3, 4, 5, 6, 7, 9):
        put(joint, hips, 180.)
    put(8, hips, 200.)
    back = np.radians(120.)
    put(10, np.where(frame < 68, hips + 60. * np.cos(back), 540. + 20. * (frame - 75)),
        np.where(frame < 68, 200. - 60. * np.sin(back), 140.))
    if left:
        p[:, :, 0] = 1000. - p[:, :, 0]
        for a, b in SWAPPED:
            p[:, [a, b]] = p[:, [b, a]]
    return p


def table(points, frames=None):
    return pd.DataFrame([{'frame_number': int(frame), 'person_id': 1, 'keypoints': points[frame].tolist()}
                         for frame in (range(len(points)) if frames is None else frames)])


def measure(points, frames=None, hand='right', events=EVENTS, **options):
    return side_view_metrics(table(points, frames), events, FPS, hand, **options)


class PitchMetricsTests(unittest.TestCase):
    def check(self, values, expected, delta=.6):
        for key, value in expected.items():
            self.assertIsNotNone(values[key], key)
            self.assertAlmostEqual(values[key], value, delta=delta, msg=key)

    def test_known_pitch_for_both_hands(self):
        for hand in ('right', 'left'):
            with self.subTest(hand=hand):
                values = measure(pitch(hand == 'left'), hand=hand, height_cm=180.)
                self.check(values, KNOWN)
                self.check(values, {'stride_length_cm': 135., 'release_height_cm': 162., 'release_extension_cm': 153.,
                                    'height_px': HEIGHT}, .01)
                self.check(values, {'hip_speed': .9, 'wrist_speed': 9., 'hip_speed_heights': .5,
                                    'wrist_speed_heights': 5.}, .02)
                self.assertEqual(set(BY_KEY) - {key for key, value in values.items() if value is not None}, set())

    def test_the_camera_scale_comes_before_the_height(self):
        values = measure(pitch(), cm_per_px=.5, height_cm=180.)
        self.assertEqual(values['cm_per_px'], .5)
        self.assertAlmostEqual(values['stride_length_cm'], 150., delta=.01)

    def test_without_any_scale_lengths_are_shares_of_the_height(self):
        values = measure(pitch())
        self.check(values, KNOWN)
        for key in LENGTHS:
            self.assertIsNone(values[key + '_cm'])
        for key in SPEEDS:
            self.assertIsNone(values[key])
        self.assertEqual(value_text(BY_KEY['wrist_speed'], values), '5.0 身高/s')
        self.assertEqual(value_text(BY_KEY['stride_length'], values), '75 %')

    def test_nothing_is_measured_at_a_hand_that_was_hidden(self):
        values = measure(pitch(), hand_seen=False, height_cm=180.)
        for key in AT_THE_WRIST:
            self.assertIsNone(values[key], key)
        self.check(values, {key: value for key, value in KNOWN.items() if key not in AT_THE_WRIST})

    def test_a_skeleton_on_somebody_else_for_a_moment_is_no_hip_speed(self):
        for step in (1, 3):                                  # every frame, or every third one saved
            for wrong in (slice(42, 45), slice(0, 24), slice(72, 121)):    # in between, at the start, at the end
                points = pitch()
                points[wrong, 19, 0] += 900.
                with self.subTest(step=step, wrong=wrong):
                    self.check(measure(points, range(0, 121, step)), {'hip_speed_heights': .5}, .02)

    def test_joints_and_events_that_are_missing_leave_only_their_values_empty(self):
        points = pitch()
        points[:, 13, 2] = .2                                # lead knee never seen
        values = measure(points)
        for key in ('knee_flexion_fc', 'knee_flexion_br', 'knee_extension', 'knee_extension_speed'):
            self.assertIsNone(values[key], key)
        self.assertAlmostEqual(values['stride_length'], 75., delta=.01)
        values = measure(pitch(), events=PitchEvents(20, 60, None, None))
        self.assertIsNone(values['knee_flexion_br'])
        self.assertIsNone(values['wrist_speed_heights'])
        self.assertAlmostEqual(values['knee_flexion_fc'], 50., delta=.01)
        for empty in (pd.DataFrame(), table(pitch(), [])):
            values = side_view_metrics(empty, EVENTS, FPS, 'right')
            self.assertAlmostEqual(values['delivery_time'], 150.)       # times need no skeleton
            self.assertIsNone(values['stride_length'])

    def test_one_wrong_head_does_not_change_the_body_height(self):
        points = pitch()
        points[30, 17, 1] = -900.
        self.assertAlmostEqual(measure(points)['height_px'], HEIGHT)

    def test_a_knee_that_jumped_to_the_other_leg_is_not_a_fast_knee(self):
        points = pitch()
        points[67:70, 13, :2] += [60., 0.]                   # three frames on the other leg
        values = measure(points)
        self.assertIsNone(values['knee_extension_speed'])
        self.assertAlmostEqual(values['knee_flexion_fc'], 50., delta=.01)   # steady at both events
        self.assertAlmostEqual(values['knee_flexion_br'], 35., delta=.01)
        points = pitch()
        points[74:77, 13, :2] += [60., 0.]                   # at release itself
        values = measure(points)
        self.assertIsNone(values['knee_flexion_br'])
        self.assertIsNone(values['knee_extension'])

    def test_a_coarse_to_fine_table_gives_the_same_values(self):
        # Every third frame outside foot contact to release, as the page scans 180 fps clips.
        frames = sorted(set(range(0, 121, 3)) | set(range(55, 81)))
        self.check(measure(pitch(), frames, height_cm=180.), {**KNOWN, 'hip_speed': .9, 'wrist_speed': 9.})

    def test_curves_pass_through_the_values_of_the_table(self):
        for left in (False, True):
            for frames in (None, sorted(set(range(0, 121, 3)) | set(range(55, 81)))):
                points, hand = pitch(left), 'left' if left else 'right'
                values = measure(points, frames, hand, height_cm=180.)
                curves = side_view_curves(table(points, frames), EVENTS, FPS, hand, values)
                for curve, key, frame in (('knee_flexion', 'knee_flexion_fc', 60), ('knee_flexion', 'knee_flexion_br', 75),
                                          ('trunk_tilt', 'trunk_tilt_br', 75), ('forearm', 'forearm_fc', 60),
                                          ('wrist_speed', 'wrist_speed', 75)):
                    with self.subTest(left=left, coarse=frames is not None, key=key):
                        at, numbers = curves[curve]
                        self.assertAlmostEqual(numbers[list(at).index(frame)], values[key], delta=.6)
                at, numbers = curves['hip_speed']                    # only around the pitch
                self.assertTrue(10 <= at[0] <= 12 and 93 <= at[-1] <= 95)
                self.assertAlmostEqual(np.nanmax(numbers), values['hip_speed'], delta=.02)

    def test_curves_that_cannot_be_measured_are_left_out(self):
        values = measure(pitch(), hand_seen=False)
        self.assertEqual(set(side_view_curves(table(pitch()), EVENTS, FPS, 'right', values)),
                         {'knee_flexion', 'trunk_tilt', 'forearm', 'hip_speed_heights'})
        points = pitch()
        points[:, 13, 2] = .2                                # lead knee never seen
        self.assertNotIn('knee_flexion', side_view_curves(table(points), EVENTS, FPS, 'right', measure(points)))
        self.assertEqual(side_view_curves(pd.DataFrame(), EVENTS, FPS, 'right', {}), {})

    def test_texts(self):
        self.assertEqual([number_text(value) for value in (-.3, 0., 3.6, -2.)], ['0', '0', '4', '-2'])
        self.assertEqual(value_parts(BY_KEY['stride_length'], {'stride_length': 78.2, 'stride_length_cm': 139.4}),
                         ('78', '%・139 cm'))
        self.assertEqual(value_parts(BY_KEY['stride_length'], {'stride_length_cm': 139.4}), ('139', 'cm'))
        self.assertEqual(value_text(BY_KEY['trunk_tilt_br'], {'trunk_tilt_br': 34.6}), '35°')
        self.assertEqual(value_text(BY_KEY['stride_time'], {'stride_time': .4}), '0.40 s')
        for values in (None, {}, {'mer_timing': None}):
            self.assertIsNone(value_parts(BY_KEY['mer_timing'], values))
            self.assertEqual(value_text(BY_KEY['mer_timing'], values), '—')
        self.assertEqual([reference_text(BY_KEY[key]) for key in ('delivery_time', 'trunk_tilt_br', 'wrist_speed')],
                         ['約 145 ms', '33–37°', ''])
        self.assertEqual(len(BY_KEY), len(METRICS))


if __name__ == '__main__':
    unittest.main()

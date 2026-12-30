"""Timing regressions: airborne pauses and early backward swings are not events."""
import unittest
import numpy as np
import pandas as pd

from Src.analysis.pitch_events import detect_pitch_events, PitchEventDetector
from Src.analysis.PitchingAnalyzer import PitchingAnalyzer


def pitch_rows():
    rows = []
    for frame in range(22):
        p = np.full((26, 4), [300., 300., .95, 0.])
        p[11, :2], p[13, :2], p[15, :2] = [300, 300], [360, 410], [430, 480]
        p[16, :2] = [200, 480]
        p[[20, 22, 24], :2] = [[450, 500], [445, 500], [420, 500]]
        if frame < 5:
            p[15, :2] = [230, 380]
            p[13, 1] = 200 + 10 * abs(frame - 2)
            p[[20, 22, 24], 1] = 400
        elif frame < 10:
            p[15, :2] = [420, 435]  # Stationary, but still above the ground.
            p[[20, 22, 24], 1] = 455
        p[6, :2], p[8, :2], p[10, :2] = [300, 200], [340, 260], [220, 250]
        if frame >= 10:
            p[8, :2], p[10, :2] = [340, 180], [300, 100]
        if frame == 15:
            p[10, :2] = [240, 160]
        elif frame == 16:
            p[10, :2] = [260, 100]
        elif frame == 17:
            p[10, :2] = [420, 110]
        elif frame > 17:
            p[10, :2] = [500 + (frame - 18) * 10, 170]
        p[0] = [np.nan, np.nan, 0., 0.]  # Face is irrelevant to these timings.
        rows.append({'frame_number': frame, 'person_id': 1, 'bbox': [0, 0, 640, 480], 'keypoints': p.tolist()})
    return rows


def delivery():
    """Key points of a right-hander's 180 fps pitch towards the right of the image: foot
    contact at frame 60, largest lay-back at 100, release at 105."""
    frame, leg = np.arange(150), 200.
    p = np.zeros((150, 26, 4))
    p[:, :, 2] = .95

    def put(joint, x, y):
        p[:, joint, 0], p[:, joint, 1] = x * leg, y * leg

    hips = np.interp(frame, [10, 80, 149], [2., 3., 3.1])
    lead = np.interp(frame, [20, 60], [2.2, 3.4])
    ground = np.interp(frame, [20, 60], [2.7, 2.9])
    put(11, hips, 2.), put(12, hips, 2.)
    put(15, lead, ground), put(20, lead + .15, ground + .08), put(22, lead + .12, ground + .08), put(24, lead - .05, ground + .08)
    put(13, (hips + lead) / 2, np.interp(frame, [0, 10, 20], [2.45, 1.8, 2.4]))
    put(16, 2., 2.9), put(14, (hips + 2.) / 2, 2.45)
    shoulder = hips + np.interp(frame, [60, 110], [-.1, .3])
    put(5, shoulder, 1.3), put(6, shoulder, 1.3)
    put(7, shoulder + .2, 1.6), put(9, shoulder + .45, 1.55)  # glove arm, below the shoulder
    elbow = shoulder + np.interp(frame, [95, 105, 112], [-.2, .1, .35])
    angle = np.radians(np.interp(frame, [50, 60, 75, 100, 113], [270, 180, 90, 148, -47]))
    put(8, elbow, 1.25), put(10, elbow + .3 * np.cos(angle), 1.25 - .3 * np.sin(angle))
    return p


def pose_table(p, hand='right'):
    """A left-hander throws the same way in the image: the side camera then films the back."""
    if hand == 'left':
        p = p.copy()
        for right in range(6, 17, 2):
            p[:, [right - 1, right]] = p[:, [right, right - 1]]
        for left in (20, 22, 24):
            p[:, [left, left + 1]] = p[:, [left + 1, left]]
    return pd.DataFrame([{'frame_number': i, 'person_id': 1, 'keypoints': points.tolist()}
                         for i, points in enumerate(p)])


ARM, GLOVE_ARM, LEAD_FOOT = [8, 10], [7, 9], [15, 20, 22, 24]


class KneeLiftTests(unittest.TestCase):
    def test_without_a_foot_contact_the_knee_lift_is_before_the_lay_back(self):
        p = delivery()
        p[60:, [15, 20, 22, 24], 0] += 3. * np.arange(90)[:, None]   # the lead foot slides on
        p[102:104, 13, 1] = 300.                    # and its knee looks higher than at the lift just before release
        for hand in ('right', 'left'):
            events = detect_pitch_events(pose_table(p, hand), 180, hand)
            self.assertEqual((events.preparation, events.fc, events.mer, events.br), (10, None, 100, 105))


class ThrowingArmTests(unittest.TestCase):
    """The side camera sees a left-hander's back, where the head hides the arm around lay-back."""

    def check(self, p, fc=60, mer=100, br=105, sure=True, seen=True, rows=slice(None)):
        for hand in ('right', 'left'):
            with self.subTest(hand=hand):
                table = pose_table(p, hand).iloc[rows]  # one row per frame
                event = detect_pitch_events(table, 180., hand)
                self.assertEqual((event.mer, event.br, event.mer_confirmed, event.br_confirmed), (mer, br, sure, seen))
                self.assertAlmostEqual(event.fc, fc, delta=2)

    def test_arm_in_sight(self):
        self.check(delivery())

    def test_hidden_arm_taken_for_the_glove_arm(self):
        # The jump back from the glove arm is faster than the throw, but not the release.
        p = delivery()
        p[94:101, ARM] = p[94:101, GLOVE_ARM]
        self.check(p, mer=101)
        p[94:104, ARM] = p[94:104, GLOVE_ARM]
        self.check(p, mer=93, sure=False)  # it may have laid back further while it was hidden

    def test_arm_comes_out_from_behind_the_head_after_release(self):
        p = delivery()
        p[94:108, ARM, 2] = .3
        self.check(p, mer=93, sure=False, seen=False)

    def test_lay_back_was_never_seen(self):
        p = delivery()
        p[76:108, ARM, 2] = .3
        self.check(p, mer=98, sure=False, seen=False)  # the usual 40 ms before release

    def test_frames_without_a_person_count_as_hidden(self):
        # They have no row at all, so counting rows would see a complete swing.
        self.check(delivery(), mer=97, sure=False, seen=False, rows=[*range(98), *range(108, 150)])
        # The coarse scan leaves out two of three frames everywhere; that hides nothing.
        for hand in ('right', 'left'):
            event = detect_pitch_events(pose_table(delivery(), hand).iloc[::3], 180., hand)
            self.assertEqual((event.mer, event.br, event.mer_confirmed, event.br_confirmed), (99, 105, True, True))

    def test_arm_blurred_until_it_is_below_the_shoulder(self):
        # At 70 fps the hand is often found again only after it has swung past the shoulder.
        p = delivery()
        p[101:115, ARM, 2] = .3
        self.check(p, br=107, sure=False, seen=False)

    def test_foot_that_was_not_found_does_not_turn_the_throw_round(self):
        # Throwing from a stand: the hips stay, so the feet tell the direction to the plate.
        p = delivery()
        p[:, [11, 12], 0] = 2.6 * 200
        self.check(p)
        p[95:115, 16, 0] += 3 * 200
        p[95:115, 16, 2] = .1
        self.check(p)

    def test_arm_exchanged_for_something_out_of_reach(self):
        p = delivery()
        p[86:89, ARM, 0] += 1.4 * 200
        self.check(p)

    def test_pivot_foot_steps_past_the_lead_foot_before_release(self):
        p = delivery()
        steps = np.interp(np.arange(150), [85, 104], [0., 1.8 * 200])
        p[:, 16, 0] += steps
        self.check(p)
        p[94:108, ARM, 2] = .3  # and the arm is hidden, as with the first left-handers recorded
        self.check(p, mer=93, sure=False, seen=False)

    def test_hand_that_was_not_laid_back_is_no_pitch(self):
        p = delivery()
        angle = np.radians(np.interp(np.arange(150), [50, 60, 113], [-60, 85, 0]))
        p[:, 10, 0] = p[:, 8, 0] + 60 * np.cos(angle)
        p[:, 10, 1] = p[:, 8, 1] - 60 * np.sin(angle)
        for hand in ('right', 'left'):
            self.assertIsNone(detect_pitch_events(pose_table(p, hand), 180., hand).br)

    def test_walking_back_with_the_arm_out_is_no_pitch(self):
        # The hips turn round, and with them the direction to the plate; the arm does not move.
        p = delivery()
        p[:, ARM] = p[:, [6, 6]] + [[[-60., -20., 0., 0.], [-120., -50., 0., 0.]]]
        p[80:, :, 0] -= np.linspace(0, 1.2 * 200, 70)[:, None]
        for hand in ('right', 'left'):
            self.assertIsNone(detect_pitch_events(pose_table(p, hand), 180., hand).br)

    def test_foot_contact_survives_the_passing_pivot_foot(self):
        p = delivery()
        p[86:89, LEAD_FOOT, 0] += 50.
        self.check(p)
        p[74:76, LEAD_FOOT, 0] -= 20.  # noise cuts the time before into short pieces
        self.check(p)

    def test_a_toe_that_touches_and_slides_on_is_not_the_contact_yet(self):
        p = delivery()
        shift = np.interp(np.arange(150), [20, 45, 56, 60], [2.2, 3.32, 3.32, 3.4]) * 200 - p[:, 15, 0]
        p[:, LEAD_FOOT, 0] += shift[:, None]
        p[45:, LEAD_FOOT, 1] = p[60, LEAD_FOOT, 1]
        self.check(p)


class PitchEventTests(unittest.TestCase):
    def test_live_trigger_uses_opposite_leg_and_throwing_wrist_for_each_hand(self):
        for hand, knee, wrist, other_knee, other_wrist in (('right', 13, 10, 14, 9), ('left', 14, 9, 13, 10)):
            detector = PitchingAnalyzer(hand)
            detector.init_frames = 0
            p = np.full((26, 4), [300., 500., .95, 0.])
            p[[11, 12], 1] = 300
            p[18, 1] = 200
            p[other_knee, 1] = 200
            self.assertIsNone(detector.process(p))
            p[knee, 1], p[knee, 2] = 200, .1
            self.assertIsNone(detector.process(p))
            p[knee, 2] = .95
            self.assertEqual(detector.process(p), 'START')
            p[15, 0], p[16, 0] = 100, 500
            p[other_wrist, 1] = 100
            detector.process(p)
            self.assertEqual(detector.state, 'KNEEUP')
            p[wrist, 1] = 100
            detector.process(p)
            self.assertEqual(detector.state, 'DELIVERY')
            p[wrist, 1] = 500
            self.assertEqual(detector.process(p), 'PITCHED')  # recording is triggered here
            for _ in range(detector.follow_frames - 1):
                self.assertIsNone(detector.process(p))
            self.assertEqual(detector.process(p), 'STOP')

    def live_pose(self, scale, knee_up=False, arm_up=False, stride=False, arm_down=False):
        """Right-handed side view; every length is a multiple of `scale` (leg = 2 * scale)."""
        p = np.full((26, 4), [0., 0., .95, 0.])
        p[:, :2] = [3 * scale, 3 * scale]
        p[[11, 12], 1] = 3 * scale              # hips
        p[13, :2] = [3 * scale, 4 * scale]      # lead knee, one leg-half below the hip
        p[15, :2] = [3 * scale, 5 * scale]      # lead ankle
        p[16, :2] = [3 * scale, 5 * scale]      # pivot ankle
        p[18, 1] = 2 * scale                    # neck
        p[10, 1] = 4 * scale                    # throwing wrist by the hip
        if knee_up:
            p[13, 1] = 3.1 * scale
        if arm_up:
            p[10, 1] = 1.5 * scale
        if stride:
            p[15, 0] = 4.5 * scale              # ankles 1.5 * scale = 0.75 leg apart
        if arm_down:
            p[10, 1] = 3.5 * scale
        return p

    def run_live(self, scale, poses):
        detector = PitchingAnalyzer('right')
        detector.init_frames = 0
        signals = []
        for pose in poses:
            signals.append(detector.process(self.live_pose(scale, **pose)))
        return detector, signals

    def test_live_trigger_scales_with_the_pitcher_size_in_the_image(self):
        sequence = [{}, {'knee_up': True}, {'arm_up': True, 'stride': True}, {'arm_down': True}]
        # A far camera (small pitcher) and a near one trigger the same way; the old
        # fixed 80 / 300 / 30 px thresholds only matched one camera distance.
        for scale in (40., 100., 300.):
            detector, signals = self.run_live(scale, sequence)
            self.assertEqual(signals, [None, 'START', None, 'PITCHED'], scale)

    def test_live_trigger_needs_arm_up_and_stride_but_not_on_the_same_frame(self):
        # Sampled at ~30 fps the raised arm and the full stride can land on different frames.
        _, signals = self.run_live(100., [{}, {'knee_up': True}, {'arm_up': True}, {'stride': True},
                                          {'arm_down': True}])
        self.assertEqual(signals, [None, 'START', None, None, 'PITCHED'])
        detector, signals = self.run_live(100., [{}, {'knee_up': True}, {'arm_up': True}, {'arm_down': True}])
        self.assertEqual(signals, [None, 'START', None, None])   # no stride: no pitch
        self.assertEqual(detector.state, 'KNEEUP')

    def run_timed(self, poses):
        """(seconds, pose options) pairs, fed with those frame times."""
        detector = PitchingAnalyzer('right', log=False)
        detector.init_frames = 0
        return [detector.process(self.live_pose(100., **pose), now=t) for t, pose in poses]

    def test_a_knee_lift_without_a_pitch_is_forgotten(self):
        # Knee up, then down for longer than KNEE_DOWN_SECONDS (stepping off the mound): a
        # stride with the glove raised for the return throw, then the arm hanging, is no pitch.
        late = PitchingAnalyzer.KNEE_DOWN_SECONDS + 1
        signals = self.run_timed([(0, {}), (.1, {'knee_up': True}), (.2, {}),
                                  (late, {'arm_up': True, 'stride': True}), (late + .1, {'arm_down': True})])
        self.assertEqual(signals, [None, 'START', None, None, None])
        # The same movements soon after the knee came down are the pitch.
        signals = self.run_timed([(0, {}), (.1, {'knee_up': True}), (.2, {}),
                                  (.4, {'arm_up': True, 'stride': True}), (.5, {'arm_down': True})])
        self.assertEqual(signals, [None, 'START', None, None, 'PITCHED'])

    def test_a_knee_held_up_does_not_time_out(self):
        held = [(i / 10, {'knee_up': True}) for i in range(1, 60)]  # 6 s at the balance point
        signals = self.run_timed([(0, {})] + held + [(6.0, {'arm_up': True, 'stride': True}),
                                                     (6.1, {'arm_down': True})])
        self.assertEqual(signals.count('START'), 1)
        self.assertEqual(signals[-1], 'PITCHED')

    def test_a_lifted_knee_that_is_hidden_does_not_time_out(self):
        for hidden in ('knee', 'hip'):
            detector = PitchingAnalyzer('right', log=False)
            detector.init_frames = 0
            joint = {'knee': 13, 'hip': 12}[hidden]
            def show(t, trusted=True, **pose):
                points = self.live_pose(100., **pose)
                if not trusted:
                    points[joint, 2] = .4
                return detector.process(points, now=t)
            show(0.)
            self.assertEqual(show(.1, knee_up=True), 'START')
            show(.2)                                         # one frame shows the other leg
            for i in range(3, 50):                           # balance point: the knee is up, not seen
                show(i / 10, trusted=False, knee_up=True)
            self.assertEqual(detector.state, 'KNEEUP', hidden)
            show(5., arm_up=True, stride=True)
            self.assertEqual(show(5.1, arm_down=True), 'PITCHED', hidden)

    def test_the_arm_gets_the_whole_time_to_come_down(self):
        # The knee came down 1.9 s before the stride (a pause in the delivery): still this pitch.
        signals = self.run_timed([(0, {}), (.1, {'knee_up': True}), (.2, {}), (2.1, {'arm_up': True, 'stride': True}),
                                  (2.5, {'arm_up': True}), (2.6, {'arm_down': True})])
        self.assertEqual(signals[-1], 'PITCHED')

    def test_knee_lift_peak_before_a_given_foot_contact(self):
        from Src.analysis.pitch_events import knee_lift_peak
        df = pd.DataFrame(pitch_rows())
        self.assertEqual(knee_lift_peak(df, 60., 'right', before_frame=10), 2)
        self.assertEqual(knee_lift_peak(df, 60., 'right', before_frame=2), 1)  # only frames before it
        self.assertIsNone(knee_lift_peak(df, 60., 'right', before_frame=0))
        self.assertIsNone(knee_lift_peak(pd.DataFrame(), 60., 'right', before_frame=10))

    def test_ground_contact_and_raised_arm_reject_the_early_false_peaks(self):
        event = detect_pitch_events(pd.DataFrame(pitch_rows()))
        self.assertEqual((event.preparation, event.fc, event.mer, event.br), (2, 10, 15, 17))
        self.assertTrue(event.mer_confirmed and event.br_confirmed)

    def test_timing_is_invariant_to_image_scale_translation_and_throwing_side(self):
        for scale in (.5, 2.):
            for left in (False, True):
                rows = pitch_rows()
                for row in rows:
                    p = np.array(row['keypoints'])
                    if left:
                        p[:, 0] = 800 - p[:, 0]
                        for a, b in ((1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12),
                                     (13, 14), (15, 16), (20, 21), (22, 23), (24, 25)):
                            p[[a, b]] = p[[b, a]]
                    p[:, :2] = p[:, :2] * scale + 50
                    row['keypoints'] = p.tolist()
                event = detect_pitch_events(pd.DataFrame(rows), throwing_hand='left' if left else 'right')
                self.assertEqual((event.fc, event.mer, event.br), (10, 15, 17))

    def test_missing_support_points_cannot_produce_contact(self):
        rows = pitch_rows()
        for row in rows:
            for i in (20, 22, 24):
                row['keypoints'][i][2] = .2
        self.assertIsNone(detect_pitch_events(pd.DataFrame(rows)).fc)

    def test_multiple_people_are_never_combined_into_one_motion(self):
        rows = pitch_rows()
        extra = dict(rows[5], person_id=2)
        self.assertIsNone(detect_pitch_events(pd.DataFrame(rows + [extra])).fc)
        self.assertEqual(detect_pitch_events(pd.DataFrame(rows + [extra]), person_id=1).fc, 10)

    def test_gaps_cannot_confirm_landing(self):
        rows = [row for row in pitch_rows() if row['frame_number'] != 11]
        self.assertEqual(detect_pitch_events(pd.DataFrame(rows)).fc, 12)

    def test_cached_prefixes_match_full_detector_for_both_hands_and_rates(self):
        for hand in ('right', 'left'):
            rows = pitch_rows()
            if hand == 'left':
                for row in rows:
                    p = np.array(row['keypoints'])
                    p[:, 0] = 800 - p[:, 0]
                    for a, b in ((5, 6), (7, 8), (9, 10), (11, 12),
                                 (13, 14), (15, 16), (20, 21), (22, 23), (24, 25)):
                        p[[a, b]] = p[[b, a]]
                    row['keypoints'] = p.tolist()
            # Imported observations may not be sorted; seek backwards as well.
            df = pd.DataFrame(rows[::-1])
            cache = PitchEventDetector()
            for fps in (30, 60, 180):
                for frame in list(range(22)) + [10, 21, 4, 17]:
                    self.assertEqual(
                        detect_pitch_events(df, fps, hand, frame, cache=cache),
                        detect_pitch_events(df, fps, hand, frame))

    def test_cache_reloads_replaced_appended_and_revised_observations(self):
        df = pd.DataFrame(pitch_rows()[:16])
        cache = PitchEventDetector()
        self.assertIsNone(cache.detect(df).br)
        # A growing dataframe can keep its identity.
        for row in pitch_rows()[16:]:
            df.loc[len(df)] = row
        self.assertEqual(cache.detect(df).br, 17)
        # Nested edits require the estimator's monotonic pose_revision.
        for points in df.keypoints:
            for index in (20, 22, 24):
                points[index][2] = .2
        self.assertIsNone(cache.detect(df, revision=1).fc)
        df = pd.DataFrame(pitch_rows())
        self.assertEqual(cache.detect(df, revision=1).fc, 10)
        for points in df.keypoints:
            for index in (20, 22, 24):
                points[index][2] = .2
        cache.invalidate()
        self.assertIsNone(cache.detect(df, revision=1).fc)

    def test_cache_switches_person_hand_and_fps_without_stale_events(self):
        rows = pitch_rows()
        other = [dict(row, person_id=2) for row in pitch_rows()]
        for row in other:
            for index in (20, 22, 24):
                row['keypoints'][index][2] = .2
        df = pd.DataFrame(rows + other)
        cache = PitchEventDetector()
        self.assertEqual(cache.detect(df, person_id=1).fc, 10)
        self.assertIsNone(cache.detect(df, person_id=2).fc)
        left = cache.detect(df, person_id=1, throwing_hand='left')
        self.assertEqual(left, detect_pitch_events(df, person_id=1, throwing_hand='left'))
        self.assertNotEqual(left.fc, 10)
        self.assertIsNone(cache.detect(df, person_id=1, fps=180).fc)
        self.assertEqual(cache.detect(df, person_id=1, fps=60).fc, 10)

    def test_later_duplicate_person_or_bad_row_does_not_change_earlier_prefix(self):
        for extra in (dict(pitch_rows()[-1]),
                      dict(pitch_rows()[-1], person_id=2, frame_number=22),
                      dict(pitch_rows()[-1], keypoints=[], frame_number=22)):
            df = pd.DataFrame(pitch_rows() + [extra])
            cache = PitchEventDetector()
            self.assertEqual(cache.detect(df, through_frame=20).br, 17)
            self.assertIsNone(cache.detect(df).fc)

    def test_modifying_returned_events_does_not_change_cached_result(self):
        df = pd.DataFrame(pitch_rows())
        cache = PitchEventDetector()
        cache.detect(df).fc = 99
        self.assertEqual(cache.detect(df).fc, 10)

    def test_invalid_fps_uses_default_timing(self):
        df = pd.DataFrame(pitch_rows())
        for fps in (None, 0, float('nan'), float('inf'), 'unknown'):
            self.assertEqual(detect_pitch_events(df, fps).fc, 10)


if __name__ == '__main__':
    unittest.main()

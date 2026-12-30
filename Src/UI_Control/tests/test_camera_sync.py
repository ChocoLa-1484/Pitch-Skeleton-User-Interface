"""The time offset between the two cameras' videos, from the movement both of them see."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from Src.analysis.camera_sync import SideOffset, joint_tracks, measure_offset, side_offset_of_pitch
from Src.analysis.pose_replay import save_pose_timeline


def heights(joint, seconds, phase=0.):
    """How high a joint of a throwing person is: slow steps, and one fast movement at 1.5 s."""
    slow = .25 * np.sin(2 * np.pi * (.7 + .04 * joint) * seconds + joint + phase)
    fast = .5 * np.tanh((seconds - 1.5 - .01 * joint - phase) / .06) * np.sign(8.5 - joint)
    return slow + fast


def rows(frames, fps, late=0., scale=200., person=1, noise=0., phase=0., seed=0, shift=0):
    """Skeleton rows of a camera whose frame f shows the moment (f + late) / fps."""
    random = np.random.RandomState(seed)
    result = []
    for frame in frames:
        points = np.zeros((26, 3))
        for joint in range(26):
            y = scale * heights(joint, (frame + late) / fps, phase)
            points[joint] = 500 + 3 * joint, 400 - y + noise * random.randn(), .9
        result.append({'frame_number': int(frame) + shift, 'person_id': person, 'keypoints': points.tolist()})
    return result


def measured(front, side, fps):
    return measure_offset(joint_tracks(front), joint_tracks(side), fps)


class MeasuredOffset(unittest.TestCase):
    def test_a_side_video_that_is_ahead(self):
        # Side frame = front frame - offset: a side video that is ahead shows a moment earlier.
        for fps, offset in ((180., 5.4), (117., 7.9), (68., 2.2), (32., 3.6), (180., 0.), (60., -1.3)):
            frames = range(int(3 * fps))
            front = rows(frames, fps, noise=1.)
            side = rows(frames, fps, late=offset, scale=130., noise=1., seed=1)
            with self.subTest(fps=fps, offset=offset):
                self.assertAlmostEqual(measured(front, side, fps), offset, delta=.25)

    def test_skeletons_with_gaps_and_other_people(self):
        fps, frames = 180., range(540)
        front = rows([frame for frame in frames if frame % 3 == 0 or 200 < frame < 330], fps)
        front += rows(frames, fps, person=7, phase=2.)             # someone else, seen for longer
        side = rows([frame for frame in frames if not 300 < frame < 315], fps, late=6., scale=90.)
        self.assertAlmostEqual(measured(front, side, fps), 6., delta=.2)

    def test_no_number_when_the_views_do_not_agree(self):
        fps, frames = 120., range(360)
        front = rows(frames, fps)
        stranger = [{**row, 'keypoints': points['keypoints']} for row, points in
                    zip(rows(frames, fps), rows(frames, fps, scale=0., noise=3.))]
        for name, side in (('nobody', []), ('noise', stranger), ('short', rows(range(20), fps)),
                           ('not at the same time', rows(range(400, 700), fps)),
                           ('more than 0.2 s', rows(frames, fps, late=60.))):
            with self.subTest(name):
                self.assertIsNone(measured(front, side, fps))

    def test_joints_out_of_sight_are_left_out(self):
        fps, frames = 120., range(360)
        side = rows(frames, fps, late=4.)
        for row in side:
            for joint in range(5, 11):          # guessed positions of a hidden upper body
                row['keypoints'][joint] = [0., 1000. * np.sin(row['frame_number']), .2]
        self.assertAlmostEqual(measured(rows(frames, fps), side, fps), 4., delta=.2)

    def test_a_guessed_arm_does_not_pull_the_offset_away(self):
        # Behind the body the model still names a position, and is sure of it.
        fps, frames = 120., range(360)
        side = rows(frames, fps, late=4.)
        for row in side:
            for joint in (6, 8, 10):
                row['keypoints'][joint][1] = 400 - 500 * heights(joint, (row['frame_number'] + 13.) / fps)
        self.assertAlmostEqual(measured(rows(frames, fps), side, fps), 4., delta=.2)


class PitchOffset(unittest.TestCase):
    """Where a page takes the offset of a pitch from."""
    FPS = 120.

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.front, self.side = 'CF_20261210_0932', 'CS_20261210_0932'
        for name in (self.front, self.side):
            (self.folder / f'{name}.mp4').write_bytes(b'video of ' + name.encode())

    def offset(self, context=None):
        return side_offset_of_pitch(self.folder, self.front, self.side, self.FPS, context)

    def write(self, name, content):
        (self.folder / f'{name}.json').write_text(json.dumps(content), encoding='utf-8')

    def skeletons(self, offset, shift=0):
        frames = range(300)
        self.write(self.front, rows(frames, self.FPS))
        self.write(self.side, rows(frames, self.FPS, late=offset, shift=shift))

    def result_3d(self, method='legacy', **meta):
        sources = {name: {'path': f'D:/elsewhere/{name}.mp4', 'size': (self.folder / f'{name}.mp4').stat().st_size}
                   for name in (self.front, self.side)}
        self.write(f'{self.front}_{method}_keyframes', {'Analysis': {'sources': sources, **meta}})

    def test_the_usual_one_without_anything_to_go_by(self):
        self.assertEqual(self.offset(), SideOffset(2, 'usual'))
        self.write(self.front, {'not': 'rows'})
        self.assertEqual(self.offset({}), SideOffset(2, 'usual'))

    def test_a_recording_says_how_late_its_side_images_are(self):
        self.assertEqual(self.offset({'side_lag_s': .002}), SideOffset(0, 'recorded'))
        self.assertEqual(self.offset({'side_lag_s': .0055}), SideOffset(1, 'recorded'))
        self.assertEqual(self.offset({'side_lag_s': None}).source, 'usual')

    def test_the_skeletons_can_contradict_the_recording(self):
        self.skeletons(7.8)
        found = self.offset({'side_lag_s': .002})
        self.assertEqual((found.frames, found.source), (8, 'measured'))
        self.assertAlmostEqual(found.exact, 7.8, delta=.1)
        self.skeletons(.7)          # but not over a fraction of a frame
        self.assertEqual(self.offset().frames, 1)
        self.assertEqual(self.offset({'side_lag_s': .002}), SideOffset(0, 'recorded'))

    def test_a_pitch_analysed_on_the_3d_page_only(self):
        frames = range(300)
        for name, late in ((self.front, 0.), (self.side, 5.)):
            self.write(f'{name}_pnp_poses', {'records': rows(frames, self.FPS, late=late, shift=2 if late else 0), 'Analysis': {
                'video_name': self.front, 'video_name_2': self.side, 'frame_offset': 2, 'offset_source': 'usual'}})
        self.assertEqual((self.offset().frames, self.offset().source), (5, 'measured'))

    def test_skeletons_saved_on_another_timeline(self):
        # The 2D page writes the side skeletons with the offset it used; the videos did not change.
        self.skeletons(5., shift=2)
        save_pose_timeline(self.folder, self.side, self.front, self.side, 2)
        self.assertEqual(self.offset().frames, 5)

    def test_what_the_3d_page_used_counts_for_every_page(self):
        self.skeletons(5.)
        self.result_3d(frame_offset=0)                  # from before the offset was found by itself
        self.assertEqual(self.offset().frames, 5)
        self.result_3d(frame_offset=2, offset_source='usual')
        self.assertEqual(self.offset().frames, 5)
        self.result_3d(frame_offset=6, offset_source='measured', offset_exact=5.6)
        self.assertEqual(self.offset(), SideOffset(6, 'measured', 5.6))
        self.result_3d(frame_offset=9, offset_source='hand')
        self.assertEqual(self.offset(), SideOffset(9, 'hand'))

    def test_another_video_under_the_same_name_is_measured_anew(self):
        self.skeletons(5.)
        self.result_3d(frame_offset=9, offset_source='hand')
        (self.folder / f'{self.side}.mp4').write_bytes(b'recorded again')
        self.assertEqual(self.offset().source, 'measured')


if __name__ == '__main__':
    unittest.main()

"""Which of a pitch's saved event files is used, for what, and on which timeline."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from Src.analysis import saved_pitch
from Src.analysis.keyframe_labels import save_labels
from Src.analysis.pitch_events import EVENT_METHOD
from Src.analysis.pose_replay import pose_timeline, save_pose_timeline, saved_pose_offset
from Src.analysis.saved_pitch import (best_events, camera_names, event_files, folder_events, rapsodo_data,
                                      recorded_hand, results_3d, saved_keyframes, saved_release_point, side_offset)


def events(br=None, method=EVENT_METHOD, **analysis):
    return {'Analysis': {'event_detection': method, **analysis}, 'Keyframes': {'BR': {'frame': br}}}


def saved_twice(pair, alone):
    """The event files of a pitch analysed as a pair (2 frames ahead of the side video) and as the side video alone."""
    pair['Analysis']['frame_offset'], alone['Analysis']['frame_offset'] = 2, 0
    return {'CF_a': {'video_name': 'CF_a', 'video_name_2': 'CS_a', **pair},
            'CS_a': {'video_name': 'CS_a', 'video_name_2': 'CS_a', **alone}}


class SavedPitchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)

    def save(self, name, data):
        (self.folder / f'{name}_BRandRapsodo.json').write_text(json.dumps(data), encoding='utf-8')

    def save_pose(self, name, frame, wrist, joint=10):
        points = [[0., 0., .9]] * 26
        points[joint] = [*wrist, .9]
        (self.folder / f'{name}.json').write_text(
            json.dumps([{'frame_number': frame, 'person_id': 1, 'keypoints': points}]), encoding='utf-8')

    def test_file_names(self):
        self.assertEqual(camera_names('CS_1040_P05'), ('CF_1040_P05', 'CS_1040_P05'))
        self.assertEqual(camera_names('CF_1040_P05'), ('CF_1040_P05', 'CS_1040_P05'))
        self.assertEqual(camera_names('clip'), ('clip', 'clip'))

    def test_the_best_event_file(self):
        old = 'side_view_ground_contact_raised_arm_v3'
        for pair, alone, best in ((events(10), events(11), 'CF_a'),              # a tie: the first
                                  (events(10, old), events(11), 'CS_a'),         # current rules
                                  (events(10, old), events(), 'CF_a')):          # nothing found hides nothing
            self.assertEqual(best_events(saved_twice(pair, alone), self.folder), best)
        self.assertIsNone(best_events({}, self.folder))

    def test_the_label_file_decides_between_two_files_corrected_by_hand(self):
        """Only the file of the open view is written when a label is made, moved or cleared."""
        by_hand = lambda br: events(br, manual_events=['br'])
        for label, pair, alone, best in ((8, events(10), by_hand(8), 'CS_a'),
                                         (8, by_hand(10), events(11), 'CF_a'),       # 10 of the pair is 8 there
                                         (9, by_hand(10), by_hand(9), 'CS_a'),       # moved since
                                         (None, by_hand(10), events(11), 'CS_a'),    # cleared since
                                         (8, events(10), events(11), 'CF_a')):       # in neither yet
            with self.subTest(label=label, best=best):
                save_labels(self.folder, 'CS_a', {'br': label})
                self.assertEqual(best_events(saved_twice(pair, alone), self.folder), best)
        (self.folder / 'CS_a_keyframe_labels.json').write_text('{"schema": "other"}', encoding='utf-8')
        self.assertEqual(best_events(saved_twice(events(10), events(11)), self.folder), 'CF_a')

    def test_the_hand_that_threw_a_pitch(self):
        folder, left, right = self.folder / 'LinTzuWei' / 'P01', {'pitch_hand': 'left'}, {'pitch_hand': 'right'}
        found, nothing = (lambda **analysis: {'CF_a': events(9, **analysis)}), {'CF_a': events(pitch_hand='left')}
        with patch.object(saved_pitch, 'load_roster', return_value=[]):
            self.assertEqual(recorded_hand(folder, found(**left), right), 'left')     # its keyframes come first
            self.assertEqual(recorded_hand(folder, nothing, right), 'right')          # this hand found nothing
            self.assertEqual(recorded_hand(folder, found(), None), 'right')           # from before left-handers
            self.assertIsNone(recorded_hand(folder, {}, None))
        with patch.object(saved_pitch, 'load_roster', return_value=[{'code': 'lintzuwei', 'hand': 'left'}]):
            self.assertEqual([recorded_hand(folder, files, context) for files, context in (
                ({}, None), (found(), None), ({}, right), (found(**right), None))], ['left', 'left', 'right', 'right'])

    def test_the_newest_3d_result_says_the_hand_when_it_is_later_than_the_keyframes(self):
        def result(method, content, saved):
            path = self.folder / f'CF_a_{method}_keyframes.json'
            path.write_text(content if isinstance(content, str) else json.dumps(content), encoding='utf-8')
            os.utime(path, (saved, saved))

        said = lambda hand: {'Analysis': {'pitch_hand': hand}}
        result('legacy', said('right'), 100)
        result('pnp', said('left'), 300)
        result('8point', '{', 400)
        results = results_3d(self.folder, 'CF_a')
        self.assertEqual([(method, data) for _, method, data in results], [('pnp', said('left')), ('legacy', said('right'))])
        self.assertEqual(results_3d(self.folder, 'CF_b'), [])
        path = self.folder / 'CF_a_BRandRapsodo.json'
        hand = lambda results: recorded_hand(self.folder, event_files(self.folder, 'CF_a'), {'pitch_hand': 'right'}, results)
        for saved, keyframes, expected in ((200, events(9, pitch_hand='right'), 'left'),     # corrected there later
                                           (500, events(9, pitch_hand='right'), 'right'),    # and here again
                                           (500, events(9), 'left'),                         # names no hand
                                           (500, events(pitch_hand='right'), 'left')):       # found nothing
            with self.subTest(saved=saved, keyframes=keyframes):
                self.save('CF_a', keyframes)
                os.utime(path, (saved, saved))
                self.assertEqual(hand(results), expected)
        self.assertEqual(hand([(900, 'pnp', said(None))]), 'right')

    def test_reading_skips_broken_files_and_names_the_nameless(self):
        self.save('CF_a', {'Keyframes': []})
        self.save('CS_a', events(9))
        (self.folder / 'CF_b_BRandRapsodo.json').write_text('{', encoding='utf-8')
        files = event_files(self.folder, 'CF_a', 'CS_a', 'CF_a', 'CF_b', 'CF_missing')
        self.assertEqual(list(files), ['CF_a', 'CS_a'])
        self.assertEqual(files['CS_a']['video_name'], 'CS_a')
        self.assertEqual(list(folder_events(self.folder)), ['CF_a', 'CS_a'])
        self.assertEqual(saved_keyframes(files['CF_a']), dict.fromkeys(('preparation', 'fc', 'mer', 'br')))
        self.assertEqual(saved_keyframes(files['CS_a'])['br'], 9)
        self.assertIsNone(saved_keyframes({'Keyframes': {'BR': {'frame': 9.5}}})['br'])

    def test_rapsodo_numbers_are_taken_from_the_file_that_has_them(self):
        picture, numbers = {'roi_frame_1': 'png', 'metrics': None}, {'metrics': {'spin': 2200}}
        self.assertIs(rapsodo_data({'CF': picture, 'CS': numbers}), numbers)
        self.assertIs(rapsodo_data({'CF': {}, 'CS': picture}), picture)
        self.assertEqual(rapsodo_data({'CF': {}}), {})

    def test_offset_between_a_file_and_the_side_video(self):
        pair = {'video_name': 'CF_a', 'video_name_2': 'CS_a'}
        self.assertEqual(side_offset({**pair, 'Analysis': {'frame_offset': 0}}, 'CS_a'), 0)
        self.assertEqual(side_offset({**pair, 'Analysis': {'frame_offset': 3}}, 'CS_a'), 3)
        self.assertEqual(side_offset(pair, 'CS_a'), 2)                       # saved before the offset was
        self.assertEqual(side_offset({'video_name': 'CS_a', 'video_name_2': 'CS_a'}, 'CS_a'), 0)

    def timeline_offsets(self, stem):
        """How far the (front, side) skeleton's frame numbers are ahead of their videos."""
        names = 'CF_' + stem, 'CS_' + stem
        return tuple(saved_pose_offset(pose_timeline(self.folder, [name, *names]), name) for name in names)

    def test_timeline_of_skeletons_saved_before_it_was_written_down(self):
        pair = lambda stem: {'video_name': 'CF_' + stem, 'video_name_2': 'CS_' + stem}
        self.assertEqual(self.timeline_offsets('20260507_1101_P01'), (0, 0))     # nothing known: their own frames
        for stem, side in (('20260507_1101_P01', 2), ('20260327_1431_P02', 0)):  # pairs had no offset before April
            self.save('CF_' + stem, pair(stem))
            self.assertEqual(self.timeline_offsets(stem), (0, side))
        self.save('CF_20260507_1102_P01', {**pair('20260507_1102_P01'), 'video_name': 'CS_20260507_1102_P01'})
        self.assertEqual(self.timeline_offsets('20260507_1102_P01'), (0, 0))     # the side video alone
        # The first 3D page wrote both skeletons again, on the side video's frames.
        (self.folder / 'CS_20260507_1101_P01_keyframes.json').write_text('{}', encoding='utf-8')
        self.assertEqual(self.timeline_offsets('20260507_1101_P01'), (-2, 0))

    def test_an_analysis_of_the_side_video_alone_says_nothing_about_the_front_skeletons(self):
        stem, playback = '20260505_1406_P05', {'pose_frame_number_space': 'playback_timeline', 'frame_offset': 0}
        (self.folder / f'CS_{stem}_keyframes.json').write_text('{}', encoding='utf-8')     # by the first 3D page
        self.assertEqual(self.timeline_offsets(stem), (-2, 0))
        self.save(f'CS_{stem}', {'video_name': f'CS_{stem}', 'video_name_2': f'CS_{stem}', **events(9, **playback)})
        self.assertEqual(self.timeline_offsets(stem), (-2, 0))

    def test_a_written_timeline_comes_first(self):
        self.save('CF_20260507_1101_P01', {'video_name': 'CF_20260507_1101_P01', 'video_name_2': 'CS_20260507_1101_P01'})
        self.save_pose('CS_20260507_1101_P01', 10, (310., 140.))
        save_pose_timeline(self.folder, 'CS_20260507_1101_P01', 'CS_20260507_1101_P01', 'CS_20260507_1101_P01', 0)
        self.assertEqual(self.timeline_offsets('20260507_1101_P01'), (0, 0))

    def release(self):
        return saved_release_point(self.folder, folder_events(self.folder))

    def test_release_point_is_in_the_side_picture(self):
        # A front + side pair: wrist_point is the front camera's, so the side skeleton decides.
        pair = {'video_name': 'CF_a', 'video_name_2': 'CS_a', 'wrist_point': [900, 900], **events(12, frame_offset=2)}
        self.save('CF_a', pair)
        self.assertIsNone(self.release())                                    # no side skeleton saved
        self.save_pose('CS_a', 10, (310., 140.))                             # on the side video's own frames
        self.assertEqual(self.release(), (310., 140.))
        self.save('CF_a', {**pair, 'wrist_point_side': [320, 150]})          # saved with the pitch
        self.assertEqual(self.release(), (320, 150))
        hidden = json.loads(json.dumps(pair))
        hidden['Keyframes']['BR']['confirmed'] = False                       # the hand was out of sight
        self.save('CF_a', hidden)
        self.assertIsNone(self.release())

    def test_release_point_of_a_side_video_analysis(self):
        self.save('CS_a', {'video_name': 'CS_a', 'video_name_2': 'CS_a', 'wrist_point': [330, 160], **events(10)})
        self.assertEqual(self.release(), (330, 160))
        self.assertIsNone(saved_release_point(self.folder, {}))

    def test_release_point_of_a_left_hander_uses_the_left_wrist(self):
        self.save('CF_a', {'video_name': 'CF_a', 'video_name_2': 'CS_a', **events(12, frame_offset=2, pitch_hand='left')})
        self.save_pose('CS_a', 10, (410., 140.), joint=9)
        self.assertEqual(self.release(), (410., 140.))


if __name__ == '__main__':
    unittest.main()

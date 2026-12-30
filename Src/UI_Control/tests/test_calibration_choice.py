"""Which calibration the 3D page takes for a recording, and its check against the scene."""
import json
from pathlib import Path
import threading
import unittest
from unittest.mock import patch

from Src.UI_Control.tests.test_video_3d_replay import Video3DFixture


class CalibrationChoiceTests(Video3DFixture):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from Src.calibration import calib_store
        from Src.UI_Control.widgets import calibration_choice
        cls.choice, cls.store = calibration_choice, calib_store

    def setUp(self):
        super().setUp()
        self.venue = self.folder / 'venue'
        self.venue.mkdir()
        venue = patch.object(self.store, 'CALIB_DIR', str(self.venue))
        venue.start()
        self.addCleanup(venue.stop)
        self.compared = []      # what fitting_calibration was asked, and what it answers
        self.answer = {}

        def fitting(paths, pictures):
            self.compared.append([Path(path) for path in paths])
            path = self.answer.get('path', paths[0])
            status = self.answer.get('status', 'same')
            tried = [(p, status if p == path else 'moved', '背景對不上') for p in paths]
            if status not in ('same', 'turned'):
                return {'path': None, 'rig': None, 'checks': {}, 'status': None, 'tried': [(p, 'moved', '背景對不上') for p in paths]}
            checks = {role: {'status': status if role == 'cs' else 'same', 'R': self.answer.get('R'), 'turn_deg': 4.1}
                      for role in ('cf', 'cs')}
            return {'path': path, 'rig': json.loads(Path(path).read_text(encoding='utf-8')), 'checks': checks,
                    'status': status, 'tried': tried}

        compare = patch.object(self.choice, 'fitting_calibration', side_effect=fitting)
        compare.start()
        self.addCleanup(compare.stop)
        self.checks = patch.object(self.choice.CalibrationChoice, 'start_environment_check')
        self.checks.start()
        self.addCleanup(self.stop_checks)

    def stop_checks(self):
        if self.checks is not None:
            self.checks.stop()
            self.checks = None

    def calibrate(self, kind, date, pictures=True, cameras='_CFF_CSS', **changes):
        """A calibration file of this venue as the calibration programs name it."""
        folder = self.venue / kind / (date + cameras)
        path = folder / 'pnp' / 'stereo.json' if kind == 'chessboard' else folder / 'stereo.json'
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({**self.rig, **changes}), encoding='utf-8')
        if pictures:
            for role in ('cf', 'cs'):
                (path.parent / f'reference_{role}.jpg').write_bytes(b'picture')
        return path

    def record(self, **calibrations):
        """What a recording saves beside its videos."""
        for method, rig in calibrations.items():
            (self.folder / f'calibration_{method}.json').write_text(json.dumps(rig), encoding='utf-8')
        (self.folder / 'recording_context.json').write_text(json.dumps({
            'schema': 'pitch_recording_v1', 'pitch_hand': 'right', 'front': 'F', 'side': 'S',
            'calibrations': {method: f'calibration_{method}.json' for method in calibrations}}), encoding='utf-8')

    def load(self):
        """Load the pitch as a new one with the automatic choice; returns whether it is analysed."""
        tab = self.tab
        analysing = self.reload(tab)
        self.finish_jobs()
        analysing = analysing or tab._analysis_running
        tab._analysis_timer.stop()
        return analysing

    def automatic_tab(self):
        tab = self.setup_tab()
        tab._set_analysis_running(False)
        for name, estimator in (('CF_test', tab.pose_estimater), ('CS_test', tab.pose_estimater_2)):
            (self.folder / f'{name}.json').write_text(json.dumps(estimator.person_df.to_dict('records')), encoding='utf-8')
        tab._set_choice(self.choice.AUTOMATIC)
        return tab

    def slow_comparison(self):
        """Comparisons wait for the returned event: the user goes on meanwhile."""
        go, picture = threading.Event(), self.choice.background_picture

        def wait(*args):
            go.wait(5)
            return picture(*args)

        slow = patch.object(self.choice, 'background_picture', side_effect=wait)
        slow.start()
        self.addCleanup(slow.stop)
        self.addCleanup(go.set)
        return go

    def listed(self):
        combo = self.tab.calibration_list
        return [combo.itemText(n) for n in range(combo.count())]

    def test_the_calibration_whose_cameras_stood_there_is_used_and_remembered(self):
        tab = self.automatic_tab()
        frame = self.calibrate('wood_frame', '20261210')
        board = self.calibrate('chessboard', '20261211')
        self.calibrate('chessboard', '20261212', cameras='_CFother_CSS')
        self.record()
        self.answer['path'] = frame
        self.assertTrue(self.load(), tab.calibration_status.text())
        self.assertEqual(self.compared, [[board, frame]])       # own cameras only, newest first
        self.assertEqual((Path(tab.calibration_path.text()), tab.calibration_combo.currentData()), (frame, 'pnp'))
        self.assertEqual([tab.calibration_list.currentData(), len(self.listed())], ['automatic', 4])
        self.assertIn('木框 PnP 2026-12-10 ✔ 相機位置相符', self.listed()[0])
        self.assertIn('棋盤格 PnP 2026-12-11 ✘ 相機位置不同', self.listed()[1])
        self.run_tab_frames(tab)
        self.assertEqual(self.saved('pnp', 'keyframes')['Analysis']['calibration_path'], str(frame.resolve()))
        # The next time its result is shown at once; 「套用設定」 compares again.
        self.assertFalse(self.load())
        self.assertEqual(len(self.compared), 1)
        self.assertIn('木框 PnP 2026-12-10 上次分析使用', self.listed()[0])
        self.answer['path'] = board
        tab.apply_calibration()
        self.finish_jobs()
        tab._analysis_timer.stop()
        self.assertEqual((len(self.compared), Path(tab.calibration_path.text())), (2, board))

    def test_a_turned_camera_is_corrected_for_this_pitch_only(self):
        tab = self.automatic_tab()
        path = self.calibrate('wood_frame', '20261210')
        original = path.read_bytes()
        self.record()
        turn = self.cv2.Rodrigues(self.np.array([0., self.np.deg2rad(2.), 0.]))[0]
        self.answer.update(status='turned', R=turn.tolist())
        self.assertTrue(self.load(), tab.calibration_status.text())
        corrected = self.folder / 'calibration_pnp_turned.json'
        self.assertEqual(Path(tab.calibration_path.text()), corrected)
        saved = json.loads(corrected.read_text(encoding='utf-8'))
        self.np.testing.assert_allclose(saved['R_cs_from_cf'], turn)
        self.assertEqual(path.read_bytes(), original)
        self.assertTrue(all((self.folder / f'calibration_pnp_turned_{role}.jpg').is_file() for role in ('cf', 'cs')))
        self.assertIn('木框 PnP 2026-12-10 ↻', self.listed()[0])
        self.run_tab_frames(tab)
        self.assertFalse(self.load())       # its result, without another comparison
        self.assertEqual(len(self.compared), 1)

    def test_no_3d_values_when_no_calibration_fits_but_the_replay_stays(self):
        tab = self.automatic_tab()
        self.calibrate('wood_frame', '20261210')
        self.record()
        self.answer['status'] = 'moved'
        self.assertFalse(self.load())
        self.assertFalse(tab._calibration_ready)
        self.assertIn('沒有適用的校正，因此不計算 3D。背景對不上', tab.calibration_status.text())
        self.assertTrue(tab.image_drawer.show_skeleton)
        self.assertEqual(list(self.folder.glob('CF_test_*')), [])
        # Nothing at all was calibrated for these cameras.
        self.record()
        for path in self.venue.rglob('stereo.json'):
            path.unlink()
        self.assertFalse(self.load())
        self.assertIn('沒有外參校正', tab.calibration_status.text())

    def test_a_recordings_own_calibration_without_pictures_is_the_last_resort(self):
        tab = self.automatic_tab()
        self.record(pnp=self.rig)
        self.assertTrue(self.load(), tab.calibration_status.text())
        self.assertEqual((self.compared, Path(tab.calibration_path.text())), ([], self.folder / 'calibration_pnp.json'))
        self.calibrate('wood_frame', '20261210')
        self.answer['status'] = 'moved'
        self.assertTrue(self.load())
        self.assertEqual((len(self.compared), Path(tab.calibration_path.text())), (1, self.folder / 'calibration_pnp.json'))
        self.assertIn('無法比對相機位置', self.listed()[0])

    def test_a_picked_calibration_is_taken_as_it_is(self):
        tab = self.automatic_tab()
        frame, board = self.calibrate('wood_frame', '20261210'), self.calibrate('chessboard', '20261211')
        self.record(pnp=self.rig)
        self.answer['path'] = board
        self.load()
        self.compared.clear()
        index = tab.calibration_list.findData(str(frame))
        tab.calibration_list.setCurrentIndex(index)
        tab.calibration_list.activated.emit(index)
        self.assertFalse(tab._calibration_ready)
        tab.apply_calibration()
        tab._analysis_timer.stop()
        self.assertEqual((self.compared, tab.viewer3d.rig_path), ([], frame.resolve()))
        self.assertTrue(self.load())        # also for the next pitch of these cameras
        self.assertEqual((self.compared, tab.viewer3d.rig_path), ([], frame.resolve()))
        # Its own method and file fields say so, and the list follows a change there.
        tab.calibration_combo.setCurrentIndex(tab.calibration_combo.findData('8point'))
        self.assertEqual(tab.calibration_list.currentData(), 'own')

    def test_the_answer_for_an_earlier_pitch_is_ignored(self):
        tab = self.automatic_tab()
        frame, board = self.calibrate('wood_frame', '20261210'), self.calibrate('chessboard', '20261211')
        self.record()
        self.answer['path'] = frame
        go = self.slow_comparison()
        tab.updateVideoInfo()
        self.assertIn('正在比對相機位置', tab.calibration_status.text())
        tab._set_choice(self.choice.OWN)
        tab._use_calibration('pnp', board)
        tab.updateVideoInfo()
        tab._analysis_timer.stop()
        go.set()
        self.finish_jobs()
        self.assertEqual(tab.viewer3d.rig_path, board.resolve())

    def test_an_answer_does_not_start_work_on_the_pitch_that_is_loading(self):
        tab = self.automatic_tab()
        self.calibrate('wood_frame', '20261210')
        self.record()
        self.answer.update(status='turned', R=self.np.eye(3).tolist())
        after = self.folder / 'after'
        after.mkdir()
        for name in ('CF_next.avi', 'CS_next.avi'):
            (after / name).write_bytes(b'video')
        go = self.slow_comparison()
        tab.updateVideoInfo()

        def loading(front, side):
            loader = tab.video_loader       # the old frames stay until the new ones are read
            loader.is_loading, loader.folder_path = True, str(after)
            loader.video_name, loader.video_name_2 = 'CF_next', 'CS_next'

        with patch.object(tab.video_loader, 'loadVideo', side_effect=loading), patch.object(tab, 'checkVideoLoad'):
            tab.loadVideo(video_path=str(after / 'CF_next.avi'))
        go.set()
        self.finish_jobs()
        self.assertFalse(tab._analysis_running or tab._calibration_ready)
        self.assertEqual(sorted(path.name for path in after.iterdir()), ['CF_next.avi', 'CS_next.avi'])
        tab.video_loader.is_loading = False

    def test_settings_applied_while_the_next_pitch_loads_wait_for_it(self):
        tab = self.automatic_tab()
        frame = self.calibrate('wood_frame', '20261210')
        self.record()
        self.load()
        self.run_tab_frames(tab)
        self.compared.clear()
        after = self.folder / 'after'
        after.mkdir()
        loader = tab.video_loader           # the new pitch's folder, still with the old frames
        loader.is_loading, loader.folder_path = True, str(after)
        for choice in (self.choice.AUTOMATIC, str(frame)):
            with self.subTest(choice=choice):
                tab._set_choice(choice)
                tab.apply_calibration()
                self.finish_jobs()
                self.assertFalse(tab._analysis_running)
                self.assertIn('影片讀取中', tab.calibration_status.text())
        self.assertEqual((self.compared, list(after.iterdir())), ([], []))
        loader.is_loading = False

    def test_automatic_picked_again_means_the_calibration_found_for_the_pitch(self):
        tab = self.automatic_tab()
        frame, board = self.calibrate('wood_frame', '20261210'), self.calibrate('chessboard', '20261211')
        self.record()
        self.answer['path'] = frame

        def pick(choice):
            index = tab.calibration_list.findData(choice)
            tab.calibration_list.setCurrentIndex(index)
            tab.calibration_list.activated.emit(index)

        self.load()
        self.run_tab_frames(tab)
        pick(str(board))
        pick(self.choice.AUTOMATIC)
        self.assertEqual(Path(tab.calibration_path.text()), frame)
        tab.analyse_again()
        self.run_tab_frames(tab)
        self.assertEqual((len(self.compared), tab.viewer3d.rig_path), (1, frame.resolve()))
        # Opened with a file the user had picked, nothing was looked for yet: 「重新分析」 does that
        # first, and then it is a new analysis, not the saved one with its corrections.
        tab.ui.frameSlider.setValue(5)
        tab._set_manual_event('foot_contact_frame')
        pick(str(board))
        self.load()
        pick(self.choice.AUTOMATIC)
        tab.analyse_again()
        self.finish_jobs()
        tab._analysis_timer.stop()
        self.assertEqual((len(self.compared), tab.viewer3d.rig_path), (2, frame.resolve()))
        self.assertTrue(tab._analysis_running)
        self.assertEqual(tab._manual_events, {})
        # The next pitch is opened as usual again: its saved result is shown.
        self.run_tab_frames(tab)
        self.assertFalse(self.load())

    def test_what_the_user_picks_while_comparing_is_kept(self):
        tab = self.automatic_tab()
        frame, board = self.calibrate('wood_frame', '20261210'), self.calibrate('chessboard', '20261211')
        self.record()
        self.answer['path'] = frame

        def from_list():
            index = tab.calibration_list.findData(str(board))
            tab.calibration_list.setCurrentIndex(index)
            tab.calibration_list.activated.emit(index)

        def typed():
            tab._use_calibration('pnp')
            tab.calibration_path.setText(str(board))
            tab.calibration_path.textEdited.emit(str(board))

        for pick, choice in ((from_list, str(board)), (typed, self.choice.OWN)):
            with self.subTest(pick=pick.__name__):
                tab._set_choice(self.choice.AUTOMATIC)
                go = self.slow_comparison()
                tab.updateVideoInfo()
                pick()
                go.set()
                self.finish_jobs()
                self.assertFalse(tab._calibration_ready)
                self.assertIn('請套用校正', tab.calibration_status.text())
                tab.apply_calibration()
                tab._analysis_timer.stop()
                self.assertEqual((tab.viewer3d.rig_path, tab.calibration_list.currentData()), (board.resolve(), choice))

    def test_analysing_again_waits_for_the_comparison(self):
        tab = self.automatic_tab()
        frame = self.calibrate('wood_frame', '20261210')
        self.record()
        go = self.slow_comparison()
        tab.updateVideoInfo()
        tab.analyse_again()
        self.assertFalse(tab._analysis_running)
        self.assertIn('正在比對相機位置', tab.calibration_status.text())
        go.set()
        self.finish_jobs()
        tab._analysis_timer.stop()
        self.assertEqual((tab.viewer3d.rig_path, tab._analysis_running), (frame.resolve(), True))

    def test_a_job_keeps_no_pictures_after_its_answer(self):
        pictures = [self.np.zeros(3)]
        job = self.choice.BackgroundJob(lambda: len(pictures), lambda result, error: None)
        self.finish_jobs()
        self.assertIsNone(job.function)

    def test_another_tabs_hand_does_not_change_the_calibration_found_for_a_pitch(self):
        tab = self.automatic_tab()
        frame = self.calibrate('wood_frame', '20261210')
        self.calibrate('chessboard', '20261211')
        self.record()
        self.answer['path'] = frame
        self.load()
        self.run_tab_frames(tab)
        tab.set_pitch_hand('left')
        self.assertEqual(Path(tab.calibration_path.text()), frame)
        tab.analyse_again()
        tab._analysis_timer.stop()
        self.assertEqual((tab.viewer3d.rig_path, tab.pitch_hand), (frame.resolve(), 'right'))
        # A file picked by hand stays as well; only the usual file follows the hand.
        tab._set_analysis_running(False)
        with patch.object(self.module, 'calibration_path', side_effect=lambda hand, method: Path(hand) / method):
            tab.calibration_combo.setCurrentIndex(tab.calibration_combo.findData('8point'))
            self.assertEqual(Path(tab.calibration_path.text()), Path('right/8point'))
            tab.set_pitch_hand('left')
            self.assertEqual(Path(tab.calibration_path.text()), Path('left/8point'))
            tab.calibration_path.setText('picked.json')
            tab.set_pitch_hand('right')
            self.assertEqual(tab.calibration_path.text(), 'picked.json')

    def test_scene_check_is_written_below_the_status_and_opens_its_table(self):
        tab = self.setup_tab()
        self.stop_checks()          # the real check
        self.run_tab_frames(tab)
        self.finish_jobs()
        status, check = tab.calibration_status.text().split(self.choice.ENVIRONMENT)
        self.assertIn('分析完成（右投）', status)
        self.assertIn('請勿採用', check)       # random points are no upright person
        self.assertIsNone(tab.environment_dialog)
        tab.environment_button.click()
        self.finish_jobs()
        self.assertEqual(tab.calibration_status.text().count(self.choice.ENVIRONMENT), 1)
        table = tab.environment_dialog.table
        self.assertTrue(tab.environment_dialog.isVisible())
        self.assertIn('stereo.json', tab.environment_dialog.summary.text())
        self.assertGreater(table.rowCount(), 3)
        # A correction saves again; the warning belongs to the calibration and stays.
        tab.ui.frameSlider.setValue(5)
        tab._set_manual_event('foot_contact_frame')
        self.assertIn('分析完成', tab.calibration_status.text())
        self.assertIn('請勿採用', tab.calibration_status.text())
        # Another analysis renews the open table, another pitch closes it.
        with patch.object(tab.environment_dialog, 'show_result') as renewed:
            self.run_tab_frames(tab)
            self.finish_jobs()
        self.assertEqual(renewed.call_count, 1)
        with patch.object(tab.video_loader, 'loadVideo'), patch.object(tab, 'checkVideoLoad'):
            tab.loadVideo(video_path=str(self.folder / 'CF_test.avi'))
        self.assertFalse(tab.environment_dialog.isVisible())
        self.assertIsNone(tab._environment)

    def test_view_buttons_turn_the_3d_view_and_stay_for_the_next_viewer(self):
        tab = self.setup_tab()
        self.run_tab_frames(tab)
        angles = {}
        for name, button in tab.ui.view_buttons.items():
            button.click()
            camera = tab.viewer3d.view.camera
            angles[name] = (round(camera.azimuth), round(camera.elevation))
            self.assertEqual([n for n, b in tab.ui.view_buttons.items() if b.isChecked()], [name])
        self.assertEqual(angles['top'][1], 90)
        self.assertEqual((angles['front'][1], angles['oblique'][1]), (0, 12))
        self.assertEqual(tab.viewer3d.view_name, 'top')
        self.assertTrue(tab._apply_selected_calibration())
        self.assertEqual(tab.viewer3d.view_name, 'top')


if __name__ == '__main__':
    unittest.main()

"""Real main-window hand synchronization with models/camera capture mocked."""
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["QT_QPA_FONTDIR"] = "C:/Windows/Fonts"

from PyQt5.QtWidgets import QFrame


class PitchHandUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import Src.UI_Control.main as main
        from Src.cameras import pitch_profiles
        cls.main, cls.profiles = main, pitch_profiles
        cls.app = main.QApplication.instance() or main.QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        store = self.profiles.calib_store
        self.addCleanup(store.restore_state, store.state())  # Main switches the venue globally
        store.CALIB_ROOT = self.temp.name
        store.set_venue(None)
        self.profiles.save_profile("right", "front", "side-R")
        self.profiles.save_profile("left", "front", "side-L")
        with patch.object(self.main, "Model", return_value=SimpleNamespace(setImageSize=Mock(), clear_gpu_cache=Mock())),                 patch.object(self.main, "detect_connected_serials", return_value=[]):
            self.window = self.main.Main()
        self.addCleanup(self.close_window)

    def close_window(self):
        self.window.close()
        self.app.processEvents()

    def test_switch_from_each_tab_synchronizes_camera_and_analysis_hand(self):
        self.window.pitch_tab.ui.pitchInput_L.setChecked(True)
        self.assertEqual(self.window.pitch_hand, "left")
        for _, camera in self.window.camera_sources():
            self.assertEqual(camera.pitch_hand, "left")
        self.assertEqual(self.window.video_tab.heel_combo.currentData(), 24)
        self.assertEqual(self.window.video_tab.pose_estimater.pitch_hand_id, 9)
        self.window.video_tab.calibration_combo.setCurrentIndex(0)
        self.assertIn("left", self.window.video_tab.calibration_path.text())
        self.window.video_tab.heel_combo.setCurrentIndex(0)
        self.assertEqual(self.window.pitch_hand, "right")
        self.assertTrue(self.window.pitch_tab.ui.pitchInput.isChecked())
        self.assertEqual(self.window.pitch_tab.pose_estimater_2.pitch_hand_id, 10)
        self.assertEqual(self.window.pitch_hand_combo.currentData(), "right")

    def test_12pt_text_fits_the_sidebars_without_scrolling_sideways(self):
        from PyQt5.QtWidgets import QScrollArea
        from Src.UI_Control.widgets import appearance
        self.assertIn("font-size: 12pt", appearance.STYLESHEET.split("\n")[1])
        window = self.window
        window.resize(1920, 1080)
        window.show()
        for tab_index, sidebar in ((1, window.pitch_tab.ui.tabWidget), (2, window.video_tab.ui.replay_sidebar)):
            window.ui.Two_d_Tab.setCurrentIndex(tab_index)
            for page in range(sidebar.count()):
                sidebar.setCurrentIndex(page)
                for _ in range(5):
                    self.app.processEvents()
                bar = sidebar.tabBar()
                self.assertLessEqual(sum(bar.tabRect(i).width() for i in range(bar.count())), bar.width(),
                                     "sidebar tabs need scroll arrows")
                for area in sidebar.widget(page).findChildren(QScrollArea) + [sidebar.widget(page)]:
                    if isinstance(area, QScrollArea) and area.isVisible():
                        self.assertFalse(area.horizontalScrollBar().isVisible(), sidebar.tabText(page))

    def test_every_tab_fits_a_laptop_without_scrolling(self):
        """1280×680 usable pixels leave about 1216×625 for the window."""
        window = self.window
        window.show()
        for width, height, banner in ((1920, 1000, True), (1216, 625, False)):
            window.resize(width, height)
            for index, page in enumerate(window.responsive_pages):
                window.ui.Two_d_Tab.setCurrentIndex(index)
                for _ in range(6):
                    self.app.processEvents()
                self.assertEqual((page.verticalScrollBar().maximum(), page.horizontalScrollBar().maximum()), (0, 0),
                                 (page.kind, width, height))
            self.assertEqual(window.findChild(QFrame, 'appHeader').isVisible(), banner)

    def test_camera_settings_tab_follows_the_open_cameras(self):
        tabs = self.window.ui.Two_d_Tab
        self.assertEqual([tabs.tabText(i) for i in range(tabs.count())],
                         ['相機設定', '2D 投球分析', '3D 骨架回放', '雙組比較'])
        self.assertIs(tabs.currentWidget(), self.window.responsive_pages[1])
        # The parameters sit inside 「相機設定」, beside the venue and camera assignments.
        camera_page = self.window.camera_tab
        self.assertTrue(camera_page.isAncestorOf(self.window.tuning_tab))
        self.assertTrue(camera_page.isAncestorOf(self.window.pitch_camera_assignments))
        self.assertIsNone(self.window.tuning_tab.open_box)  # 「連接相機」 is the tab's own button
        self.assertEqual(self.window._tuning_cameras(), (None, None))
        front, side = object(), object()
        # Leaving a tab closes its cameras, so the 2D tab's cameras are never tuned here.
        pitch_camera = self.window.pitch_tab.camera
        pitch_camera.is_opened = True
        pitch_camera.video_thread = SimpleNamespace(running=True, camera1=front, camera2=side)
        self.addCleanup(setattr, pitch_camera, 'video_thread', None)
        self.addCleanup(setattr, pitch_camera, 'is_opened', False)
        self.assertEqual(self.window._tuning_cameras(), (None, None))
        camera = self.window.camera_tab.camera
        camera.is_opened = True
        camera.video_thread = SimpleNamespace(running=True, camera1=front, camera2=side)
        self.addCleanup(setattr, camera, 'video_thread', None)
        self.addCleanup(setattr, camera, 'is_opened', False)
        self.window.camera_tab.last_frame_cf, self.window.camera_tab.last_frame_cs = 'cf', 'cs'
        self.addCleanup(setattr, self.window.camera_tab, 'last_frame_cf', None)
        self.addCleanup(setattr, self.window.camera_tab, 'last_frame_cs', None)
        self.assertEqual(self.window._tuning_cameras(), (front, side))
        self.assertEqual(self.window._tuning_frames(), ('cf', 'cs'))
        self.assertIsNone(self.window._tuning_fps())
        camera.video_thread.rate = SimpleNamespace(value=179.6)
        self.assertEqual(self.window._tuning_fps(), 179.6)
        self.assertIn('相機開啟中', self.window._scan_blocked())
        self.assertEqual(self.window._tuning_lock(), '')
        camera.manual_recording = True
        self.addCleanup(setattr, camera, 'manual_recording', False)
        self.assertIn('錄影', self.window._tuning_lock())

    def opened_camera(self, tab):
        """Mark a tab's camera open without hardware; closing it goes through its real handler."""
        camera = tab.camera
        box = tab.ui.cameraCheckBox
        box.blockSignals(True)
        box.setChecked(True)
        box.blockSignals(False)
        camera.is_opened = True
        tab.is_video = False
        patcher = patch.object(camera, "toggleCamera",
                               side_effect=lambda on: setattr(camera, "is_opened", bool(on)) or (0, 0, 0))
        toggle = patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(setattr, camera, "is_opened", False)
        return toggle

    def test_switching_tabs_closes_the_cameras_of_the_tab_left(self):
        tabs = self.window.ui.Two_d_Tab
        toggle = self.opened_camera(self.window.pitch_tab)
        tabs.setCurrentIndex(2)  # 3D
        toggle.assert_called_with(False)
        self.assertFalse(self.window.pitch_tab.ui.cameraCheckBox.isChecked())
        toggle = self.opened_camera(self.window.camera_tab)
        tabs.setCurrentIndex(0)  # its own tab keeps it open
        toggle.assert_not_called()
        tabs.setCurrentIndex(1)
        toggle.assert_called_with(False)
        self.assertFalse(self.window.camera_tab.ui.cameraCheckBox.isChecked())

    def test_camera_tab_has_no_camera_id_and_equal_photo_and_record_buttons(self):
        ui, tab = self.window.camera_tab.ui, self.window.camera_tab
        for widget in (ui.CameraIdLabel, ui.CameraIdInput, ui.FPSLabel, ui.FPSInfoLabel, ui.recordCheckBox):
            self.assertTrue(widget.isHidden(), widget.objectName())
        record = tab.recordButton
        grid = ui.gridLayout
        self.assertEqual(grid.getItemPosition(grid.indexOf(ui.pictureButton))[:2], (1, 0))
        self.assertEqual(grid.getItemPosition(grid.indexOf(record))[:2], (1, 1))
        self.assertEqual(type(record), type(ui.pictureButton))
        with patch.object(tab, "startRecording", return_value=True) as start, \
                patch.object(tab.camera, "stop_recording", return_value=None) as stop:
            record.click()
            start.assert_called_once()
            self.assertTrue(ui.recordCheckBox.isChecked())
            self.assertEqual(record.text(), "停止錄影")
            record.click()
            stop.assert_called_once()
        self.assertFalse(ui.recordCheckBox.isChecked())
        self.assertEqual(record.text(), "開始錄影")

    def fake_recording(self, tab, count=1):
        """Recordings without hardware: the tab's own start and stop paths, recorders mocked.
        Files would go to temp folders. Returns the recorders and the camera's open state at
        each stop."""
        import Src.UI_Control.widgets.camera_widget as camera_widget
        camera = tab.camera
        recorders = [Mock(isFinished=Mock(return_value=False), paths=("CF.mp4", "CS.mp4"),
                          seconds=Mock(return_value=1.0), phase="recording", percent=0,
                          problem="", error="") for _ in range(count)]
        pending, stops = iter(recorders), []

        def start(front, side, on_ready=None):
            camera.recorder = next(pending)
            if on_ready is not None:
                on_ready(camera.recorder)  # before it starts, like the real one
            camera.manual_recording = True
            camera.video_path, camera.video_path_2 = front, side
            return True

        def stop():
            if not camera.manual_recording:
                return None
            stops.append(camera.is_opened)
            camera.manual_recording = False
            return camera.recorder

        def paths(start_time=None):
            tab.output_dir = self.temp.name
            tab.video_filename = os.path.join(self.temp.name, "CF.mp4")
            tab.video_filename_2 = os.path.join(self.temp.name, "CS.mp4")
        for patcher in (patch.object(camera, "startRecording", side_effect=start),
                        patch.object(camera, "recording_refusal", return_value=""),
                        patch.object(camera, "video_thread", SimpleNamespace(
                            serial_front="front", serial_side="side-R", frame_ready=Mock(),
                            stop_capture=Mock(), wait=Mock(), deleteLater=Mock())),
                        patch.object(camera, "stop_recording", side_effect=stop),
                        patch.object(camera_widget, "MANUAL_RECORD_DIR", Path(self.temp.name)),
                        patch.object(tab, "_prepare_recording_paths", side_effect=paths, create=True)):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.addCleanup(setattr, camera, "manual_recording", False)
        for recorder in recorders:  # or closing the window waits for them
            self.addCleanup(setattr, recorder.isFinished, "return_value", True)
        return recorders, stops

    def test_closing_the_camera_while_recording_writes_it_and_keeps_every_writer(self):
        window = self.window
        for tab, kept in ((window.camera_tab, "manual_writers"), (window.pitch_tab, "_writers")):
            with self.subTest(tab=type(tab).__name__):
                self.opened_camera(tab)
                recorders, stops = self.fake_recording(tab, 2)
                tab.ui.recordCheckBox.setChecked(True)
                tab.ui.recordCheckBox.setChecked(False)  # still being written ...
                tab.ui.recordCheckBox.setChecked(True)  # ... when the next one starts
                tab.ui.cameraCheckBox.setChecked(False)  # 中斷連接 while recording
                self.assertEqual(stops, [True, True])  # stopped before the camera closed
                self.assertFalse(tab.ui.recordCheckBox.isChecked())
                self.assertEqual(getattr(tab, kept), recorders)  # neither dropped while running
                for recorder in recorders:
                    recorder.saved.connect.assert_called_once()
                    recorder.failed.connect.assert_called_once()
                    recorder.progress.connect.assert_called_once()

    def test_closing_the_window_stops_the_recording_and_waits_until_it_is_written(self):
        window, tab = self.window, self.window.camera_tab
        self.opened_camera(tab)
        [recorder], stops = self.fake_recording(tab)
        tab.ui.recordCheckBox.setChecked(True)
        window.show()
        self.assertFalse(window.close())  # still writing: the window stays
        self.assertEqual(stops, [True])  # the recording in progress was stopped and kept
        self.assertFalse(tab.ui.cameraCheckBox.isChecked())
        self.assertTrue(window.isVisible())
        dialog, timer = window._write_wait
        self.assertTrue(dialog.isVisible())
        self.assertTrue(timer.isActive())
        window.close()  # closing again keeps the same wait
        self.assertEqual(window._write_wait, (dialog, timer))
        window._check_writes_before_close()
        self.assertTrue(window.isVisible())
        recorder.isFinished.return_value = True
        window._check_writes_before_close()  # what the timer runs
        self.assertFalse(window.isVisible())
        self.assertIsNone(window._write_wait)
        self.assertFalse(timer.isActive())

    def test_camera_tab_shows_recording_time_writing_progress_and_the_saved_video(self):
        tab = self.window.camera_tab
        self.opened_camera(tab)
        [recorder], _ = self.fake_recording(tab)
        tab.recordButton.click()
        self.assertIn("錄影中 00:00", tab.statusLabel.text())
        tab.camera.manual_record_seconds = Mock(return_value=75.4)
        tab.camera.manual_record_problem = Mock(return_value="")
        tab.camera.lost = Mock(return_value="")
        tab.camera.take_latest_frames = Mock(return_value=None)
        for name in ("manual_record_seconds", "manual_record_problem", "lost", "take_latest_frames"):
            self.addCleanup(delattr, tab.camera, name)
        tab.analyzeFrame()
        self.assertIn("錄影中 01:15", tab.statusLabel.text())  # no 15-second limit any more
        self.assertTrue(tab.camera.manual_recording)
        tab.recordButton.click()
        self.assertIn("影片寫入中 0%", tab.statusLabel.text())
        recorder.phase = "writing"
        with patch.object(tab, "sender", return_value=recorder):
            tab._record_progress(42)
        self.assertIn("影片寫入中 42%", tab.statusLabel.text())
        tab._record_saved("D:/影片/CF.mp4", "D:/影片/CS.mp4", 900, 180.0)
        self.assertIn("影片已儲存", tab.statusLabel.text())
        self.assertIn("900 幀", tab.statusLabel.text())
        with patch.object(self.main.QMessageBox, "warning") as warning:
            tab._record_failed("disk full")
        warning.assert_called_once()
        self.assertIn("disk full", tab.statusLabel.text())

    def test_recording_stops_with_a_reason_when_the_disk_cannot_keep_it(self):
        for tab in (self.window.camera_tab, self.window.pitch_tab):
            with self.subTest(tab=type(tab).__name__):
                self.opened_camera(tab)
                _, stops = self.fake_recording(tab)
                tab.ui.recordCheckBox.setChecked(True)
                camera = tab.camera
                camera.manual_record_problem = Mock(return_value="硬碟寫入速度跟不上")
                camera.lost = Mock(return_value="")
                camera.take_latest_frames = Mock(return_value=(np.zeros((8, 8, 3), np.uint8),) * 2)
                camera.auto_record_complete = Mock(return_value=False)
                for name in ("manual_record_problem", "lost", "take_latest_frames", "auto_record_complete"):
                    self.addCleanup(delattr, camera, name)
                with patch.object(self.main.QMessageBox, "warning") as warning, \
                        patch.object(tab, "updateFrame", create=True):
                    tab.analyzeFrame()
                warning.assert_called_once()
                self.assertEqual(stops, [True])
                self.assertFalse(tab.ui.recordCheckBox.isChecked())

    def test_a_refused_recording_leaves_the_button_off_and_no_folder_behind(self):
        import Src.UI_Control.widgets.camera_widget as camera_widget
        import Src.UI_Control.widgets.pitch_widget as pitch_widget
        record_root = Path(self.temp.name) / "Record"
        for module, name in ((camera_widget, "MANUAL_RECORD_DIR"), (pitch_widget, "RECORD_DIR")):
            patcher = patch.object(module, name, record_root)
            patcher.start()
            self.addCleanup(patcher.stop)
        for tab in (self.window.camera_tab, self.window.pitch_tab):
            with self.subTest(tab=type(tab).__name__):
                self.opened_camera(tab)
                camera = tab.camera
                with patch.object(camera, "video_thread", SimpleNamespace(serial_front="front", serial_side="side-R")), \
                        patch.object(camera, "recording_refusal", return_value="磁碟剩餘空間不足（1.0 GB）"), \
                        patch.object(camera, "startRecording") as start, \
                        patch.object(tab, "_prepare_recording_paths", create=True) as prepare, \
                        patch.object(self.main.QMessageBox, "warning") as warning:
                    if tab is self.window.camera_tab:
                        tab.recordButton.click()
                        self.assertFalse(tab.recordButton.isChecked())
                        self.assertEqual(tab.recordButton.text(), "開始錄影")
                    else:
                        tab.ui.recordCheckBox.setChecked(True)
                warning.assert_called_once()
                self.assertIn("空間不足", warning.call_args[0][2])
                start.assert_not_called()
                prepare.assert_not_called()  # no pitch folder, no pitch number used
                self.assertFalse(tab.ui.recordCheckBox.isChecked())
                self.assertFalse(record_root.exists())

    def test_a_recording_that_failed_says_so_once_and_not_writing(self):
        for tab in (self.window.camera_tab, self.window.pitch_tab):
            with self.subTest(tab=type(tab).__name__):
                self.opened_camera(tab)
                [recorder], stops = self.fake_recording(tab)
                tab.ui.recordCheckBox.setChecked(True)
                # The raw file could not be written: the recorder's failed signal showed why.
                recorder.problem, recorder.error, recorder.phase = "", "無法建立暫存檔", "failed"
                camera = tab.camera
                camera.lost = Mock(return_value="")
                camera.take_latest_frames = Mock(return_value=(np.zeros((8, 8, 3), np.uint8),) * 2)
                camera.auto_record_complete = Mock(return_value=False)
                for name in ("lost", "take_latest_frames", "auto_record_complete"):
                    self.addCleanup(delattr, camera, name)
                with patch.object(self.main.QMessageBox, "warning") as warning, \
                        patch.object(tab, "updateFrame", create=True):
                    tab.analyzeFrame()
                warning.assert_not_called()  # no second warning
                self.assertEqual(stops, [True])
                self.assertFalse(tab.ui.recordCheckBox.isChecked())
                status = tab.statusLabel if tab is self.window.camera_tab else tab.ui.RecordStatelabel
                self.assertNotIn("寫入中", status.text())
                self.assertNotIn("寫入影片中", status.text())
                self.assertIn("失敗", status.text())

    def test_a_video_saved_before_the_stop_is_not_shown_as_writing(self):
        tab = self.window.camera_tab
        self.opened_camera(tab)
        [recorder], _ = self.fake_recording(tab)
        tab.recordButton.click()
        tab._record_saved("D:/影片/CF.mp4", "D:/影片/CS.mp4", 30, 180.0)
        recorder.phase = "saved"  # (the disk-full stop wrote it before this stop)
        tab.recordButton.click()
        self.assertIn("影片已儲存", tab.statusLabel.text())

    def test_a_lost_camera_shows_disconnected_and_why(self):
        for tab in (self.window.camera_tab, self.window.pitch_tab):
            with self.subTest(tab=type(tab).__name__):
                self.opened_camera(tab)
                tab.camera.lost = Mock(return_value="相機超過 3 秒沒有送出完整畫面")
                self.addCleanup(delattr, tab.camera, "lost")
                with patch.object(self.main.QMessageBox, "warning") as warning:
                    tab.analyzeFrame()
                warning.assert_called_once()
                self.assertIn("3 秒", warning.call_args[0][2])
                self.assertFalse(tab.ui.cameraCheckBox.isChecked())
                self.assertEqual(tab.ui.cameraCheckBox.text(), "連接相機")
                self.assertFalse(tab.camera.is_opened)

    def test_switching_hand_keeps_the_live_skeleton_on(self):
        tab = self.window.pitch_tab
        self.opened_camera(tab)
        tab.ui.showSkeletonCheckBox.setCheckState(2)
        self.addCleanup(tab.ui.showSkeletonCheckBox.setCheckState, 0)
        self.assertTrue(self.window.set_pitch_hand("left"))
        self.assertTrue(tab.camera.is_opened)  # reopened with the left-handed pair
        self.assertTrue(tab.ui.showSkeletonCheckBox.isChecked())
        self.assertEqual(tab.pose_estimater_2.pitch_hand_id, 9)  # analysed as left-handed

    def test_a_failed_connection_leaves_the_button_ready_to_try_again(self):
        for tab in (self.window.camera_tab, self.window.pitch_tab):
            with self.subTest(tab=type(tab).__name__):
                button = tab.ui.cameraCheckBox
                texts = []
                def fail(on):
                    if on:
                        texts.append((button.text(), button.isEnabled()))  # while it connects
                        raise RuntimeError("Spinnaker: camera in use")
                    return (0, 0, 0)
                with patch.object(tab.camera, "toggleCamera", side_effect=fail), \
                        patch.object(self.main.QMessageBox, "warning") as warning:
                    button.click()
                self.assertEqual(texts, [("連接中…", False)])
                warning.assert_called_once()
                self.assertIn("camera in use", warning.call_args[0][2])
                self.assertEqual((button.isChecked(), button.text(), button.isEnabled()),
                                 (False, "連接相機", True))

    def test_photos_are_stored_under_the_camera_serials(self):
        import numpy as np
        tab = self.window.camera_tab
        tab.photo_dir = Path(self.temp.name) / "photos"
        self.addCleanup(setattr, tab, "photo_dir", None)
        tab.camera.video_thread = SimpleNamespace(serial_front="111", serial_side="222")
        self.addCleanup(setattr, tab.camera, "video_thread", None)
        tab.last_frame_cf = tab.last_frame_cs = np.zeros((8, 8, 3), np.uint8)
        self.addCleanup(setattr, tab, "last_frame_cf", None)
        self.addCleanup(setattr, tab, "last_frame_cs", None)
        tab.savePicture()
        self.assertTrue((tab.photo_dir / "cf_111" / "01.jpg").exists())
        self.assertTrue((tab.photo_dir / "cs_222" / "01.jpg").exists())
        self.assertIn("照片已儲存（第 01 組）", tab.statusLabel.text())
        tab.photo_dir = Path(self.temp.name) / "照片"  # cv2.imwrite alone cannot write here
        tab.savePicture()
        self.assertTrue((tab.photo_dir / "cf_111" / "01.jpg").stat().st_size > 0)
        tab.savePicture()
        self.assertIn("第 02 組", tab.statusLabel.text())

    def test_camera_boxes_are_level_with_the_settings_panel(self):
        from PyQt5.QtCore import QPoint
        window = self.window
        window.ui.Two_d_Tab.setCurrentIndex(0)  # 相機設定
        window.show()
        panel = window.camera_tab.ui.settingGroupBox
        scroll = panel.parentWidget().parentWidget()  # the panel's scroll area viewport
        for size in ((1920, 1040), (1366, 768)):
            window.resize(*size)
            for _ in range(5):
                self.app.processEvents()

            def top_bottom(widget):
                top = widget.mapTo(window, QPoint(0, 0)).y()
                return top, top + widget.height()

            for column in window.tuning_tab.columns:
                self.assertEqual(top_bottom(column)[0], top_bottom(panel)[0], size)  # titles in one line
                self.assertEqual(top_bottom(column)[1], top_bottom(scroll)[1], size)  # same bottom edge

    def test_clicking_the_parameter_previews_never_raises(self):
        import sys
        from PyQt5.QtCore import Qt
        from PyQt5.QtTest import QTest
        errors = []
        with patch.object(sys, "excepthook", lambda *exc: errors.append(exc[1])):
            for column in self.window.tuning_tab.columns:
                QTest.mouseClick(column.view, Qt.LeftButton)
            QTest.mouseClick(self.window.camera_tab, Qt.LeftButton)
            self.app.processEvents()
        self.assertEqual(errors, [])

    def test_camera_tab_refuses_cameras_the_2d_tab_holds(self):
        self.opened_camera(self.window.pitch_tab)
        camera = self.window.camera_tab.camera
        with patch.object(camera, "toggleCamera") as toggle,                 patch.object(self.main.QMessageBox, "warning") as warning:
            self.window.camera_tab.ui.cameraCheckBox.setChecked(True)
        toggle.assert_not_called()
        warning.assert_called_once()
        self.assertFalse(self.window.camera_tab.ui.cameraCheckBox.isChecked())

    def test_switching_tabs_never_cuts_a_recording(self):
        tabs = self.window.ui.Two_d_Tab
        toggle = self.opened_camera(self.window.pitch_tab)
        camera = self.window.pitch_tab.camera
        camera.manual_recording = True
        self.addCleanup(setattr, camera, "manual_recording", False)
        with patch.object(self.main.QMessageBox, "warning") as warning:
            tabs.setCurrentIndex(0)
        warning.assert_called_once()
        self.assertEqual(tabs.currentIndex(), 1)
        toggle.assert_not_called()
        self.assertTrue(camera.is_opened)

    def show_sidebar(self, title):
        tabs = self.window.pitch_tab.ui.tabWidget
        tabs.setCurrentIndex(next(i for i in range(tabs.count()) if tabs.tabText(i) == title))

    def test_2d_views_follow_the_sidebar_tab(self):
        tab = self.window.pitch_tab
        titles = lambda: [label.text() for label in tab.ui.view_titles]
        box = tab.ui.showSkeletonCheckBox
        self.show_sidebar("即時")
        self.assertEqual(titles(), ["正面 CF", "側面 CS"])  # also before a camera is open
        self.assertTrue(box.isEnabled())
        self.show_sidebar("回放")
        self.assertEqual(titles(), ["側面 CS", "側面骨架"])
        self.assertFalse(box.isEnabled())  # replay: follows the analysis, not clickable
        self.show_sidebar("關鍵幀標註")
        self.assertEqual(titles(), ["側面 CS", "側面骨架"])
        self.show_sidebar("即時")
        self.opened_camera(tab)
        tab.ui.startPitchCheckBox.setCheckState(2)
        self.addCleanup(tab.ui.startPitchCheckBox.setCheckState, 0)
        self.assertTrue(box.isChecked())  # the analysis shows both skeletons
        self.assertFalse(box.isEnabled())
        tab.ui.startPitchCheckBox.setCheckState(0)
        self.assertTrue(box.isEnabled())

    def test_live_skeleton_is_detected_and_drawn_on_both_views(self):
        import numpy as np
        tab = self.window.pitch_tab
        self.show_sidebar("即時")
        self.opened_camera(tab)
        front, side = np.zeros((40, 60, 3), np.uint8), np.ones((40, 60, 3), np.uint8)
        tab.camera.take_latest_frames = Mock(return_value=(front, side))
        self.addCleanup(delattr, tab.camera, "take_latest_frames")
        tab.camera.manual_record_seconds = Mock(return_value=0)
        tab.camera.auto_record_complete = Mock(return_value=False)
        self.addCleanup(delattr, tab.camera, "manual_record_seconds")
        self.addCleanup(delattr, tab.camera, "auto_record_complete")
        shown = []
        with patch.object(tab.pose_estimater, "detectKpt", return_value=(None, None, 0)) as cf,              patch.object(tab.pose_estimater_2, "detectKpt", return_value=(None, None, 0)) as cs,              patch.object(tab.image_drawer, "drawInfo", return_value=front + 7) as left_draw,              patch.object(tab.image_drawer_2, "drawInfo", return_value=side + 7),              patch.object(tab, "showImage", side_effect=lambda image, scene, view: shown.append(image)):
            tab.analyzeFrame()
            cf.assert_not_called()  # skeleton off: the front view is the raw image
            left_draw.assert_not_called()  # and nothing is drawn for it
            self.assertEqual(int(shown[0].max()), 0)
            tab.ui.showSkeletonCheckBox.setCheckState(2)
            self.addCleanup(tab.ui.showSkeletonCheckBox.setCheckState, 0)
            shown.clear()
            tab.analyzeFrame()
            cf.assert_called_once()
            self.assertEqual(cs.call_count, 2)
            self.assertEqual(int(shown[0].max()), 7)  # front skeleton drawn
            self.assertEqual(int(shown[1].max()), 8)

    def test_pitch_hand_rows_are_not_squeezed_by_the_stylesheet(self):
        window = self.window
        panel = window.pitch_camera_assignments
        form = window._pitch_hand_form
        labels = [form.labelForField(window.pitch_hand_combo)] + [
            panel.form.labelForField(panel.stacks[role]) for role in ("front", "side")]
        for label in labels:
            self.assertGreaterEqual(label.width(), label.sizeHint().width(), label.text())
        boxes = [window.pitch_hand_combo, *panel.fields.values(), *panel.stacks.values()]
        heights = {box.height() for box in boxes}
        self.assertEqual(len(heights), 1)
        for box in [window.pitch_hand_combo, *panel.fields.values()]:
            self.assertGreaterEqual(box.height(), box.sizeHint().height())

    def test_camera_fields_follow_selected_hand_and_keep_unsaved_edits(self):
        from PyQt5.QtCore import QPoint
        panel = self.window.pitch_camera_assignments
        self.window.ui.Two_d_Tab.setCurrentIndex(0)
        self.window.show()
        self.window.resize(1500, 960)
        for _ in range(4):
            self.app.processEvents()

        def geometry(hand):
            return [(edit.mapTo(panel, QPoint(0, 0)), edit.size())
                    for role in ('front', 'side') for edit in [panel.fields[hand, role]]]

        original = geometry('right')
        panel.fields['right', 'front'].setText('edited-front')
        self.window.set_pitch_hand('left')
        for _ in range(4):
            self.app.processEvents()
        self.assertEqual(geometry('left'), original)
        for hand in ('left', 'right'):
            for role in ('front', 'side'):
                self.assertEqual(panel.fields[hand, role].isHidden(), hand == 'right')
        self.assertEqual(self.window.pitch_tab.pitching_analyzer.hand, 'left')
        self.window.set_pitch_hand('right')
        for _ in range(4):
            self.app.processEvents()
        self.assertEqual(geometry('right'), original)
        self.assertEqual(panel.fields['right', 'front'].text(), 'edited-front')

    def test_2d_3d_video_cards_and_sliders_have_same_size(self):
        from PyQt5.QtCore import Qt
        from PyQt5.QtWidgets import QLabel
        self.window.show()
        for width, height in ((1500, 960), (980, 800)):
            self.window.resize(width, height)
            sizes = []
            heading_fonts = []
            for index in (1, 2):
                self.window.ui.Two_d_Tab.setCurrentIndex(index)
                for _ in range(4):
                    self.app.processEvents()
                ui = (self.window.pitch_tab if index == 1 else self.window.video_tab).ui
                sizes.append([(getattr(ui, name).width(), getattr(ui, name).height())
                              for name in ('FrameView', 'FrameView_2', 'fcView', 'merView', 'brView', 'frameSlider')])
                sizes[-1].extend([(getattr(ui, name).width(), getattr(ui, name).height())
                                  for name in ('footContact_ptn', 'maxER_ptn', 'release_ptn')])
                self.assertFalse(ui.frameSlider.isHidden())
                self.assertTrue(ui.resetBRBtn.isHidden())
                headings = self.window.responsive_pages[index].findChildren(QLabel, 'viewTitle')
                # 2D opens on its 「即時」 sidebar tab (CF and CS), like 3D.
                expected = ['正面 CF', '側面 CS']
                self.assertEqual([label.text() for label in headings], expected)
                heading_fonts.append([(label.font().weight(), label.font().pointSize()) for label in headings])
                if index == 1:
                    self.assertTrue(ui.line.isHidden())
                    skeleton_row = ui.gridLayout.getItemPosition(ui.gridLayout.indexOf(ui.showSkeletonCheckBox))
                    release_row = ui.gridLayout.getItemPosition(ui.gridLayout.indexOf(ui.showBR_checkBox))
                    self.assertEqual(release_row[:2], (skeleton_row[0] + 1, skeleton_row[1]))
                else:
                    self.assertTrue(ui.selectCheckBox.isHidden())
                    self.assertEqual(ui.FC_label_unit.text(), '°\ncm')
                    self.assertEqual(ui.MER_label_unit.text(), '°\n')
                    self.assertEqual(ui.BR_label_unit.text(), 'm/s\ncm')
                    for metric in (ui.MER_label_2, ui.MER_label_3, ui.MER_label_unit):
                        self.assertTrue(metric.alignment() & Qt.AlignVCenter)
            self.assertEqual(sizes[0], sizes[1], (width, height, sizes))
            self.assertEqual(heading_fonts[0], heading_fonts[1])

    def test_live_camera_reconnects_with_corresponding_serials_and_blocks_during_recording(self):
        camera = self.window.camera_tab.camera
        calls = []

        def toggle(enabled):
            calls.append((enabled, self.profiles.profile_serials(camera.pitch_hand)))
            camera.is_opened = enabled
            return 1920, 1080, 179

        with patch.object(camera, "toggleCamera", side_effect=toggle):
            self.window.camera_tab.ui.cameraCheckBox.setChecked(True)
            self.window.set_pitch_hand("left")
            self.assertEqual(calls, [(True, ("front", "side-R")), (False, ("front", "side-R")),
                                     (True, ("front", "side-L"))])
            camera.is_auto_recording = True
            with patch.object(self.main.QMessageBox, "warning"):
                self.assertFalse(self.window.set_pitch_hand("right"))
            self.assertEqual(self.window.pitch_hand, "left")
            self.assertEqual(self.window.pitch_hand_combo.currentData(), "left")
            self.assertEqual(len(calls), 3)
            camera.is_auto_recording = False
            self.window.camera_tab.ui.cameraCheckBox.setChecked(False)


if __name__ == "__main__":
    unittest.main()

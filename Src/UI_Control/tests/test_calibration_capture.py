"""Regression tests for corner layouts and camera rescan feedback."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, Mock, patch

os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
from PyQt5.QtWidgets import QApplication


class CalibrationCaptureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sdk_patch = patch.dict(sys.modules, {"PySpin": MagicMock()})
        sdk_patch.start()
        cls.addClassCleanup(sdk_patch.stop)
        import Src.calibration.calib as calib
        import Src.calibration.calibrate as calibrate
        cls.calib = calib
        cls.gui = calibrate
        cls.app = QApplication.instance() or QApplication([])

    def collector(self):
        with patch.object(self.calib, "list_cameras", return_value=[]), \
             patch.object(self.calib.calib_store, "load_roles", return_value=None), \
             patch.object(self.calib.calib_store, "load_intrinsics", return_value={}):
            window = self.calib.CalibWindow()
        self.addCleanup(window.close)
        window.timer.stop()
        # The synthetic samples here are 8 x 7 inner corners (the window opens on 8 x 5, 80 mm).
        window.spn_cols.setValue(8)
        window.spn_rows.setValue(7)
        window.spn_square.setValue(100.0)
        window.camera = Mock()
        window.connected_sn = "TEST"
        window.last_frame = np.zeros((160, 120, 3), dtype=np.uint8)
        window.image_size = (120, 160)
        # Live captures save PNGs; keep them out of the real Db folder.
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        intrinsic = patch.object(self.calib.calib_store, "INTRINSIC_DIR", temp.name)
        intrinsic.start()
        self.addCleanup(intrinsic.stop)
        return window

    def test_capture_accepts_2d_and_3d_corners_and_rejects_duplicates(self):
        points = np.mgrid[0:8, 0:7].T.reshape(-1, 2).astype(np.float32) * 10
        for first_shape in ((56, 2), (56, 1, 2)):
            for next_shape in ((56, 2), (56, 1, 2)):
                with self.subTest(first=first_shape, next=next_shape):
                    window = self.collector()
                    samples = [points.reshape(first_shape),
                               points.reshape(next_shape),
                               (points + [6, 8]).astype(np.float32).reshape(next_shape)]
                    with patch.object(self.calib, "find_chessboard_corners", side_effect=samples):
                        window.capture_sample()
                        window.capture_sample()
                        self.assertEqual(window.captured_count, 1)
                        window.capture_sample()
                    self.assertEqual(window.captured_count, 2)
                    self.assertEqual(len(window.objpoints), 2)
                    self.assertEqual(window.imgpoints[-1].shape, (56, 1, 2))
                    np.testing.assert_array_equal(window.imgpoints[-1].reshape(-1, 2), points + [6, 8])

    def test_capture_rejects_changed_board_size_without_corrupting_samples(self):
        window = self.collector()
        window.imgpoints = [np.zeros((56, 2), dtype=np.float32)]
        window.objpoints = [np.zeros((56, 3), dtype=np.float32)]
        window.captured_count = 1
        window.spn_cols.setValue(7)
        corners = np.zeros((49, 1, 2), dtype=np.float32)
        with patch.object(self.calib, "find_chessboard_corners", return_value=corners):
            window.capture_sample()
        self.assertEqual(window.captured_count, 1)
        self.assertEqual(len(window.objpoints), 1)
        self.assertIn("清空樣本", window.log_area.toPlainText())

    def test_live_capture_saves_photo_under_hand_and_view(self):
        from datetime import datetime
        window = self.collector()
        window.hand_buttons["left"].setChecked(True)
        window.view_buttons["CS"].setChecked(True)
        points = (np.mgrid[0:8, 0:7].T.reshape(-1, 2).astype(np.float32) * 10).reshape(-1, 1, 2)
        with patch.object(self.calib, "find_chessboard_corners", return_value=points):
            self.assertTrue(window.capture_sample())
        saved = Path(window._photo_paths[0])
        today = datetime.now().strftime("%Y%m%d")
        self.assertEqual(saved.parent.parts[-3:-1], ("Intrinsic_" + today, "Left_CS"))
        self.assertRegex(saved.parent.name, r"^TEST_{}_[0-9a-f]{{6}}$".format(today))
        self.assertRegex(saved.name, r"^001_\d{6}_\d{3}\.png$")
        self.assertTrue(saved.exists())
        # A second capture in the same session uses the same capture folder.
        moved = points + 40
        with patch.object(self.calib, "find_chessboard_corners", return_value=moved):
            self.assertTrue(window.capture_sample())
        self.assertEqual(Path(window._photo_paths[1]).parent, saved.parent)
        # Output location is locked while samples exist.
        self.assertFalse(window.target_card.isEnabled())
        with patch.object(self.calib.QMessageBox, "question",
                          return_value=self.calib.QMessageBox.Yes) as ask:
            window.reset_samples()
        ask.assert_called_once()
        self.assertFalse(saved.parent.exists())   # user chose to delete; the empty capture folder goes too
        self.assertTrue(window.target_card.isEnabled())
        # The next session after reset gets a new capture folder.
        with patch.object(self.calib, "find_chessboard_corners", return_value=points):
            self.assertTrue(window.capture_sample())
        self.assertNotEqual(Path(window._photo_paths[0]).parent, saved.parent)

    def test_auto_capture_waits_for_steady_board_then_accepts_in_background(self):
        window = self.collector()
        points = (np.mgrid[0:8, 0:7].T.reshape(-1, 2).astype(np.float32) * 10).reshape(-1, 1, 2)
        window._preview_found, window._preview_stable = True, False
        with patch.object(self.calib, "find_chessboard_corners", return_value=points):
            window.btn_auto.setChecked(True)
            window._next_capture_at = 0
            window._auto_tick()
            self.assertIsNone(window._pending)          # board still moving
            self.assertIn("拿穩", window.lbl_status.text())
            window._preview_stable = True
            window._auto_tick()
            window._pending[0].result(timeout=5)
            window._auto_tick()
        self.assertEqual(window.captured_count, 1)
        self.assertGreater(window._next_capture_at, 0)
        window.btn_auto.setChecked(False)
        self.assertFalse(window.auto_running)

    def test_rescan_updates_live_serials_and_keeps_connected_role(self):
        with patch.object(self.calib, "list_cameras", return_value=[("B", "model"), ("A", "model")]) as scan, \
             patch.object(self.gui.calib_store, "load_roles", return_value=("oldF", "oldS")), \
             patch.object(self.gui.calib_store, "load_intrinsics", return_value={"oldF": {}, "oldS": {}}):
            window = self.gui.CalibrationWindow()
            self.addCleanup(window.close)
            self.assertEqual(window.front_combo.currentText(), "A")
            self.assertEqual(window.side_combo.currentText(), "B")
            self.assertIn("2 台", window.scan_status.text())
            self.assertIn("A", window.scan_status.text())
            self.assertIn("oldF", [window.front_combo.itemText(i) for i in range(window.front_combo.count())])
            scan.return_value = [("B", "model"), ("C", "model")]
            window.scan_button.click()
            self.assertEqual(scan.call_count, 2)
            self.assertEqual(window.front_combo.currentText(), "C")
            self.assertEqual(window.side_combo.currentText(), "B")
            self.assertIn("C", window.scan_status.text())

    def test_rescan_reports_no_devices_and_errors_and_allows_retry(self):
        with patch.object(self.calib, "list_cameras", return_value=[]) as scan, \
             patch.object(self.gui.calib_store, "load_roles", return_value=("oldF", "oldS")), \
             patch.object(self.gui.calib_store, "load_intrinsics", return_value={}):
            window = self.gui.CalibrationWindow()
            self.addCleanup(window.close)
            self.assertIn("未偵測", window.scan_status.text())
            self.assertEqual(window.front_combo.currentText(), "oldF")
            scan.side_effect = RuntimeError("SDK unavailable")
            window.scan_button.click()
            self.assertIn("SDK unavailable", window.scan_status.text())
            self.assertTrue(window.scan_button.isEnabled())
            scan.side_effect = None
            scan.return_value = [("A", "model"), ("B", "model")]
            window.scan_button.click()
            self.assertIn("2 台", window.scan_status.text())
            self.assertEqual(window.front_combo.currentText(), "A")
            self.assertEqual(window.side_combo.currentText(), "B")

    def test_wizard_board_defaults_to_8_by_5_corners_and_80_mm(self):
        with patch.object(self.calib, "list_cameras", return_value=[]),              patch.object(self.gui.calib_store, "load_roles", return_value=None),              patch.object(self.gui.calib_store, "load_intrinsics", return_value={}):
            window = self.gui.CalibrationWindow()
            self.addCleanup(window.close)
        self.assertEqual((window.cols.value(), window.rows.value(), window.square.value()), (8, 5, 80.0))
        self.assertIn("9 × 6 格", window.board_hint.text())
        window.rows.setValue(6)
        self.assertIn("9 × 7 格", window.board_hint.text())
        # The chessboard extrinsics keep the large 8 x 7, 100 mm board.
        from Src.calibration import board_defaults
        self.assertEqual((board_defaults.DEFAULT_PATTERN, board_defaults.DEFAULT_SQUARE_MM), ((8, 7), 100.0))

    def test_single_camera_tool_opens_on_the_8_by_5_80mm_board(self):
        with patch.object(self.calib, "list_cameras", return_value=[]),              patch.object(self.calib.calib_store, "load_roles", return_value=None),              patch.object(self.calib.calib_store, "load_intrinsics", return_value={}):
            window = self.calib.CalibWindow()
        self.addCleanup(window.close)
        window.timer.stop()
        self.assertEqual((window.spn_cols.value(), window.spn_rows.value(), window.spn_square.value()),
                         (8, 5, 80.0))

    def test_rescan_preserves_offline_selection_when_reusing_intrinsics(self):
        with patch.object(self.calib, "list_cameras", return_value=[("A", "model"), ("B", "model")]), \
             patch.object(self.gui.calib_store, "load_roles", return_value=None), \
             patch.object(self.gui.calib_store, "load_intrinsics", return_value={"oldF": {}, "oldS": {}}):
            window = self.gui.CalibrationWindow()
            self.addCleanup(window.close)
            window.reuse.setChecked(True)
            window.front_combo.setCurrentText("oldF")
            window.side_combo.setCurrentText("oldS")
            window.scan_button.click()
            self.assertEqual(window.front_combo.currentText(), "oldF")
            self.assertEqual(window.side_combo.currentText(), "oldS")

    def test_without_saved_roles_the_intrinsics_tell_front_from_side(self):
        entries = {"1side": {"view": "CS"}, "2front": {"view": "CF"}}
        with patch.object(self.calib, "list_cameras", return_value=[]), \
             patch.object(self.gui, "profile_serials", return_value=None), \
             patch.object(self.gui.calib_store, "load_roles", return_value=None), \
             patch.object(self.gui.calib_store, "load_intrinsics", return_value=entries):
            window = self.gui.CalibrationWindow()
        self.addCleanup(window.close)
        self.assertEqual((window.front_combo.currentText(), window.side_combo.currentText()), ("2front", "1side"))

    def test_camera_settings_tab_opens_the_selected_pair_and_frees_it_for_the_wizard(self):
        with patch.object(self.calib, "list_cameras", return_value=[("A", "model"), ("B", "model")]),              patch.object(self.gui.calib_store, "load_roles", return_value=None),              patch.object(self.gui.calib_store, "load_intrinsics", return_value={}):
            window = self.gui.CalibrationWindow()
        self.addCleanup(window.close)
        self.assertEqual([window.tabs.tabText(i) for i in range(window.tabs.count())], ["校正流程", "相機參數"])
        self.assertFalse([b for b in window.tuning.findChildren(self.gui.QPushButton) if b.text() == "套用"])
        started = []
        with patch.object(self.gui.CaptureWorker, "start", lambda worker: started.append(worker.roles)):
            window.tabs.setCurrentWidget(window.tuning)
            window.tuning.open_box.setChecked(True)
        self.assertEqual(started, [("A", "B")])
        worker = window.tune_capture
        front, side = Mock(_released=False), Mock(_released=False)
        worker.cameras = (front, side)
        worker.latest = (self.gui.time.monotonic(), "cf", "cs")
        self.assertEqual(window._tuning_cameras(), (front, side))
        self.assertEqual(window._tuning_frames(), ("cf", "cs"))
        # Going back to the wizard releases the cameras so its steps can open them.
        with patch.object(worker, "requestInterruption") as stop, patch.object(worker, "wait") as wait:
            window.tabs.setCurrentIndex(0)
        stop.assert_called_once()
        wait.assert_called_once()
        self.assertIsNone(window.tune_capture)
        # While the intrinsic step owns a camera, the page cannot open the pair.
        window.panel = Mock()
        self.addCleanup(setattr, window, "panel", None)
        self.assertIn("內參", window._set_tuning_open(True))
        self.assertIsNone(window.tune_capture)

    def test_hand_choice_fills_that_hands_cameras_and_reconnects_the_settings_tab(self):
        cameras = [(sn, "model") for sn in "ABCD"]
        with patch.object(self.calib, "list_cameras", return_value=cameras), \
             patch.object(self.gui.calib_store, "load_roles", return_value=None), \
             patch.object(self.gui.calib_store, "load_intrinsics", return_value={}):
            window = self.gui.CalibrationWindow()
        self.addCleanup(window.close)
        serials = {"right": ("A", "B"), "left": ("C", "D")}
        started = []
        with patch.object(self.gui, "profile_serials", side_effect=lambda hand: serials[hand]), \
             patch.object(self.gui.CaptureWorker, "start", lambda worker: started.append(worker.roles)), \
             patch.object(self.gui, "stop_worker", return_value=True):
            window.set_hand("right")
            window.setup_hand.setCurrentIndex(window.setup_hand.findData("left"))
            self.assertEqual((window.front_combo.currentText(), window.side_combo.currentText()), ("C", "D"))
            self.assertEqual(window.tuning_hand.currentData(), "left")  # both menus show it
            window.tabs.setCurrentWidget(window.tuning)
            window.tuning.open_box.setChecked(True)
            window.tuning_hand.setCurrentIndex(window.tuning_hand.findData("right"))
            self.assertEqual(window.setup_hand.currentData(), "right")
            window.tabs.setCurrentIndex(0)
        self.assertEqual(started, [("C", "D"), ("A", "B")])  # reconnected with the right-handed pair
        self.assertEqual((window.front_combo.currentText(), window.side_combo.currentText()), ("A", "B"))
        window.state = "capture"  # a session in progress keeps its cameras
        self.addCleanup(setattr, window, "state", "setup")
        window.tuning_hand.setCurrentIndex(window.tuning_hand.findData("left"))
        self.assertEqual((window.hand, window.tuning_hand.currentData()), ("right", "right"))

    def wizard_for(self, hand, connected):
        """The wizard opened when `hand` was last chosen; camera_roles.json has the right pair."""
        serials = {"right": ("A", "B"), "left": ("C", "D")}
        with patch.object(self.calib, "list_cameras", return_value=[(sn, "model") for sn in connected]), \
             patch.object(self.gui.calib_store, "load_roles", return_value=("A", "B")), \
             patch.object(self.gui.calib_store, "load_intrinsics", return_value={}), \
             patch.object(self.gui.calib_store, "session_hand", return_value=hand), \
             patch.object(self.gui, "profile_serials", side_effect=lambda h: serials[h]):
            window = self.gui.CalibrationWindow()
        self.addCleanup(window.close)
        return window

    def test_the_wizard_opens_with_the_pair_of_the_hand_it_shows(self):
        window = self.wizard_for("left", "ABCD")
        self.assertEqual(window.setup_hand.currentData(), "left")
        self.assertEqual((window.front_combo.currentText(), window.side_combo.currentText()), ("C", "D"))

    def test_a_hand_whose_cameras_are_not_connected_says_so(self):
        window = self.wizard_for("left", "AB")
        # Only connected cameras are offered for a new capture, and the log says why.
        self.assertEqual((window.front_combo.currentText(), window.side_combo.currentText()), ("A", "B"))
        self.assertIn("左投相機 SNC、SND 沒有連接", window.log_area.toPlainText())

    def test_same_serial_twice_is_refused_by_the_settings_tab(self):
        with patch.object(self.calib, "list_cameras", return_value=[]),              patch.object(self.gui.calib_store, "load_roles", return_value=None),              patch.object(self.gui.calib_store, "load_intrinsics", return_value={}):
            window = self.gui.CalibrationWindow()
        self.addCleanup(window.close)
        window.front_combo.setCurrentText("A")
        window.side_combo.setCurrentText("A")
        self.assertIn("序號", window._set_tuning_open(True))
        self.assertIsNone(window.tune_capture)

if __name__ == "__main__":
    unittest.main()

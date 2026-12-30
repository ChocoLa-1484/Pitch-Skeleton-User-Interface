"""Calibration is kept per venue: storage, the main window's venue menu and the calibration center."""
import json
import os
import re
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

UI_DIR = Path(__file__).resolve().parents[1]
os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ.setdefault("CONDA_PREFIX", sys.prefix)
sys.path.insert(0, str(UI_DIR.parents[1]))

from Src.calibration import calib_store  # noqa: E402
from Src.cameras import pitch_profiles  # noqa: E402

SESSION_ENV = (calib_store.ENV_VENUE, calib_store.ENV_DATE, calib_store.ENV_FRONT, calib_store.ENV_SIDE)


def write_intrinsic(root, date, serial, hand, view, fx):
    path = Path(root) / "Intrinsics" / f"Intrinsic_{date}" / "Intrinsics_all.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    data[f"{serial}_{hand}_{view}"] = {
        "serial_number": serial, "pitch_hand": hand.lower(), "view": view,
        "intrinsic_matrix": [[fx, 0, 960], [0, fx, 540], [0, 0, 1]],
        "distortion_coefficients": [0, 0, 0, 0, 0]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


class TempCalibrationRoot(unittest.TestCase):
    """Every test gets its own Db/Calibration and leaves the module as it was."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.addCleanup(calib_store.restore_state, calib_store.state())
        calib_store.CALIB_ROOT = str(self.root)
        calib_store.set_venue(None)
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        for name in SESSION_ENV:
            os.environ.pop(name, None)


class VenueStorageTests(TempCalibrationRoot):
    def test_venue_moves_every_calibration_path(self):
        self.assertEqual(calib_store.CALIB_DIR, str(self.root))
        calib_store.set_venue("TSG_Bullpen")
        venue = self.root / "TSG_Bullpen"
        self.assertEqual(Path(calib_store.CALIB_DIR), venue)
        self.assertEqual(Path(calib_store.INTRINSIC_DIR), venue / "Intrinsics")
        self.assertEqual(Path(calib_store.FUNDAMENTAL_JSON), venue / "extrinsic" / "fundamental.json")
        self.assertEqual(Path(calib_store.ROLES_JSON), venue / "camera_roles.json")
        self.assertEqual(pitch_profiles.profile_file(), venue / "pitch_camera_profiles.json")
        with self.assertRaises(ValueError):
            calib_store.set_venue("台鋼")

    def test_intrinsics_come_from_the_venue_then_the_old_shared_folder(self):
        write_intrinsic(self.root, "20261111", "111", "Right", "CF", 1000)           # before venues
        write_intrinsic(self.root / "KCGH", "20261201", "111", "Right", "CF", 2000)  # this venue
        write_intrinsic(self.root, "20261111", "222", "Right", "CS", 3000)
        calib_store.set_venue("KCGH")
        source, entry = calib_store.intrinsic_source("111", "right", "CF")
        self.assertEqual((source, entry["intrinsic_matrix"][0][0]), ("venue", 2000))
        source, entry = calib_store.intrinsic_source("222", "right", "CS")
        self.assertEqual((source, entry["intrinsic_matrix"][0][0]), ("legacy", 3000))
        self.assertEqual(calib_store.get_intrinsic("222", "right", "CS")[0][0][0], 3000)
        self.assertIsNone(calib_store.intrinsic_source("999", "right", "CF"))
        # Another venue has none of its own, so it only sees the shared ones.
        calib_store.set_venue("Lab")
        self.assertEqual(calib_store.intrinsic_source("111", "right", "CF")[0], "legacy")
        self.assertEqual(calib_store.find_intrinsic("111", "right", "CF")["intrinsic_matrix"][0][0], 1000)

    def test_camera_profile_falls_back_until_the_venue_saves_its_own(self):
        pitch_profiles.save_profile("right", "F0", "S0")  # shared, from before venues
        calib_store.set_venue("NCKU_Bullpen")
        self.assertEqual(pitch_profiles.profile_serials("right"), ("F0", "S0"))
        pitch_profiles.save_camera_assignments({"right": ("F1", "S1"), "left": ("", "")})
        self.assertTrue((self.root / "NCKU_Bullpen" / "pitch_camera_profiles.json").is_file())
        self.assertEqual(pitch_profiles.profile_serials("right"), ("F1", "S1"))
        calib_store.set_venue(None)
        self.assertEqual(pitch_profiles.profile_serials("right"), ("F0", "S0"))

    def test_dated_chessboard_extrinsics_are_found_by_the_hands_serials(self):
        calib_store.set_venue("Lab")
        pitch_profiles.save_camera_assignments({"right": ("F1", "S1"), "left": ("F1", "S2")})
        for label in ("20261130_CF1_CS1", "20261201_CFF1_CSS1", "20261202_CFF1_CSS2"):
            path = self.root / "Lab" / "chessboard" / label / "pnp" / "stereo.json"
            path.parent.mkdir(parents=True)
            path.write_text("{}", encoding="utf-8")
        self.assertEqual(pitch_profiles.calibration_path("right", "pnp").parent.parent.name, "20261201_CFF1_CSS1")
        self.assertEqual(pitch_profiles.calibration_path("left", "pnp").parent.parent.name, "20261202_CFF1_CSS2")
        self.assertEqual(pitch_profiles.calibration_path("right", "8point"),
                         self.root / "Lab" / "chessboard" / "8point" / "stereo.json")

    def test_second_calibration_of_a_day_does_not_replace_the_first(self):
        calib_store.set_venue("Lab")
        pitch_profiles.save_camera_assignments({"right": ("F1", "S1"), "left": ("", "")})

        def folder(source=None):
            return Path(calib_store.dated_output_dir("wood_frame", "F1", "S1", "20261210", source))

        def save(path, **rig):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(rig), encoding="utf-8")

        first = folder("D:/sessions/morning")
        self.assertEqual(first.name, "20261210_CFF1_CSS1")
        save(first / "stereo.json", source_session="D:\\sessions\\morning")
        self.assertEqual(folder("D:/sessions/morning"), first)      # the same photos calculated again
        second = folder("D:/sessions/afternoon")                    # a camera was moved in between
        self.assertEqual(second.name, "20261210_CFF1_CSS1_2")
        self.assertEqual(folder(), second)
        (second / "pnp").mkdir(parents=True)
        (second / "pnp" / "stereo.json").write_text("{broken", encoding="utf-8")
        self.assertEqual(folder("D:/sessions/afternoon").name, "20261210_CFF1_CSS1_3")
        # The main program finds both and takes the later one, whichever file is newer.
        save(second / "stereo.json")
        os.utime(second / "stereo.json", (1., 1.))
        found = pitch_profiles.available_calibrations("F1", "S1")
        self.assertEqual([(item["path"].parent, item["number"], item["own"]) for item in found],
                         [(second, 2, True), (first, 1, True)])
        self.assertEqual(pitch_profiles.available_calibrations("F1", "S9"), [])
        self.assertEqual(pitch_profiles.calibration_path("right", "pnp"), second / "stereo.json")
        from Src.UI_Control.widgets.calibration_choice import calibration_title
        self.assertEqual([calibration_title(item) for item in found],
                         ["木框 PnP 2026-12-10（第 2 次）", "木框 PnP 2026-12-10"])

    def test_calibration_center_settings_reach_the_tools(self):
        os.environ.update({calib_store.ENV_DATE: "20261130", calib_store.ENV_FRONT: "F1",
                           calib_store.ENV_SIDE: "S1"})
        calib_store.set_venue("Lab")
        self.assertEqual(calib_store.session_date(), "20261130")
        self.assertEqual(calib_store.load_roles(), ("F1", "S1"))
        self.assertEqual(Path(calib_store.dated_output_dir("wood_frame")),
                         self.root / "Lab" / "wood_frame" / "20261130_CFF1_CSS1")
        from Src.calibration.calibration_workflow import dated_intrinsics_name
        self.assertEqual(dated_intrinsics_name(calib_store.CALIB_DIR),
                         "Intrinsics/Intrinsic_20261130/Intrinsics_all.json")
        os.environ[calib_store.ENV_DATE] = "bad"
        self.assertRegex(calib_store.session_date(), r"^\d{8}$")  # today

    def test_intrinsics_say_which_camera_stood_in_front(self):
        entries = {"S1": {"view": "CS", "pitch_hand": "right"}, "F1": {"view": "CF", "pitch_hand": "right"},
                   "old": {}}
        self.assertEqual(calib_store.roles_from_intrinsics(entries), ("F1", "S1"))
        self.assertEqual(calib_store.roles_from_intrinsics(entries, "right"), ("F1", "S1"))
        self.assertIsNone(calib_store.roles_from_intrinsics(entries, "left"))
        keyed = {"9_Right_CS": {"view": "CS", "serial_number": "9"}, "7_Right_CF": {"view": "CF", "serial_number": "7"}}
        self.assertEqual(calib_store.roles_from_intrinsics(keyed), ("7", "9"))
        keyed["8_Left_CF"] = {"view": "CF", "serial_number": "8"}
        self.assertIsNone(calib_store.roles_from_intrinsics(keyed), "two front cameras: not clear which one")

    def test_active_venue_is_remembered(self):
        self.assertIsNone(calib_store.load_active_venue())
        calib_store.save_active_venue("KCGH")
        self.assertEqual(calib_store.load_active_venue(), "KCGH")

    def test_damaged_active_venue_is_ignored(self):
        path = self.root / calib_store.ACTIVE_VENUE_NAME
        for text in ('{"venue": "KC', '["KCGH"]', '{"venue": 5}', '{"venue": "台鋼"}', ''):
            path.write_text(text, encoding="utf-8")
            self.assertIsNone(calib_store.load_active_venue(), text)

    def test_json_is_replaced_whole_or_not_at_all(self):
        path = self.root / "x" / "data.json"
        calib_store.write_json(str(path), {"a": 1})
        with self.assertRaises(TypeError):
            calib_store.write_json(str(path), {"a": object()})  # fails halfway through writing
        self.assertEqual(calib_store.read_json(str(path)), {"a": 1})
        self.assertEqual(os.listdir(path.parent), ["data.json"])  # no temp file left behind

    def test_tools_started_alone_use_the_main_programs_venue(self):
        self.assertIsNone(calib_store.default_venue())
        calib_store.save_active_venue("KCGH")
        self.assertEqual(calib_store.default_venue(), "KCGH")
        os.environ[calib_store.ENV_VENUE] = "Lab"  # the calibration center decides when it starts the tool
        self.assertEqual(calib_store.default_venue(), "Lab")
        os.environ[calib_store.ENV_VENUE] = "台鋼"
        self.assertEqual(calib_store.default_venue(), "KCGH")

    def test_exact_position_beats_the_venue_having_another_position(self):
        write_intrinsic(self.root / "KCGH", "20261201", "111", "Left", "CF", 2000)  # venue: left-hand CF only
        write_intrinsic(self.root, "20261111", "111", "Right", "CF", 1000)          # shared: right-hand CF
        calib_store.set_venue("KCGH")
        source, entry = calib_store.intrinsic_source("111", "right", "CF")
        self.assertEqual((source, entry["intrinsic_matrix"][0][0]), ("legacy", 1000))
        self.assertEqual(calib_store.intrinsic_source("111", "left", "CF")[0], "venue")
        # The same position in both: this venue wins.
        write_intrinsic(self.root / "KCGH", "20261201", "111", "Right", "CF", 3000)
        self.assertEqual(calib_store.intrinsic_source("111", "right", "CF")[1]["intrinsic_matrix"][0][0], 3000)
        # Nothing at that position anywhere: fall back to any entry of the camera, venue first.
        self.assertEqual(calib_store.intrinsic_source("111", "right", "CS")[0], "venue")

    def test_one_damaged_intrinsics_file_does_not_hide_the_others(self):
        write_intrinsic(self.root, "20261111", "111", "Right", "CF", 1000)
        bad = self.root / "Intrinsics" / "Intrinsic_20261201" / "Intrinsics_all.json"
        bad.parent.mkdir(parents=True)
        bad.write_text('{"111_Right_CF": {"intr', encoding="utf-8")
        with patch("builtins.print"):
            self.assertEqual(calib_store.get_intrinsic("111", "right", "CF")[0][0][0], 1000)
            self.assertIn("111", calib_store.load_intrinsics())

    def test_latest_intrinsics_fall_back_to_the_shared_folder(self):
        os.environ[calib_store.ENV_DATE] = "20261130"
        calib_store.set_venue("Lab")
        self.assertEqual(Path(calib_store.latest_intrinsics_json()),
                         self.root / "Lab" / "Intrinsics" / "Intrinsic_20261130" / "Intrinsics_all.json")
        write_intrinsic(self.root, "20261111", "111", "Right", "CF", 1000)
        self.assertEqual(Path(calib_store.latest_intrinsics_json()),
                         self.root / "Intrinsics" / "Intrinsic_20261111" / "Intrinsics_all.json")
        write_intrinsic(self.root / "Lab", "20261101", "111", "Right", "CF", 2000)  # the venue's own wins
        self.assertEqual(Path(calib_store.latest_intrinsics_json()).parents[2], self.root / "Lab")


class MainWindowVenueTests(TempCalibrationRoot):
    @classmethod
    def setUpClass(cls):
        cls.old_cwd = os.getcwd()
        os.chdir(UI_DIR)
        cls.addClassCleanup(os.chdir, cls.old_cwd)
        import Src.UI_Control.main as main
        cls.main = main
        cls.app = main.QApplication.instance() or main.QApplication([])

    def setUp(self):
        super().setUp()
        pitch_profiles.save_profile("right", "F1", "S1")
        write_intrinsic(self.root, "20261111", "S1", "Right", "CS", 1500)
        write_intrinsic(self.root / "TSG_Bullpen", "20261201", "F1", "Right", "CF", 2500)

    def window(self):
        with patch.object(self.main, "Model", return_value=SimpleNamespace(setImageSize=Mock(), clear_gpu_cache=Mock())),                 patch.object(self.main, "detect_connected_serials", return_value=[]):
            window = self.main.Main()
        self.addCleanup(self.app.processEvents)
        self.addCleanup(window.close)
        return window

    def test_one_venue_menu_switches_calibration_and_the_2d_menu(self):
        window = self.window()
        self.assertEqual(calib_store.VENUE, "NCKU_Bullpen")  # default before any venue is remembered
        self.assertEqual(window.pitch_tab.venueCombo.currentData(), "成大牛棚")
        self.assertIn("CF F1：尚無內參", window.venue_status.text())
        # Changing the 2D tab's menu is the same as changing the camera tab's.
        window.pitch_tab.venueCombo.setCurrentIndex(window.pitch_tab.venueCombo.findData("台鋼牛棚"))
        self.assertEqual(window.venue_combo.currentData(), "台鋼牛棚")
        self.assertEqual(calib_store.VENUE, "TSG_Bullpen")
        self.assertIn("CF F1：本場地內參", window.venue_status.text())
        self.assertIn("CS S1：沿用未分場地的舊內參", window.venue_status.text())
        self.assertEqual(calib_store.load_active_venue(), "TSG_Bullpen")
        window.close()
        self.assertEqual(self.window().venue_combo.currentData(), "台鋼牛棚")  # remembered

    def test_venue_does_not_change_while_recording(self):
        window = self.window()
        with patch.object(window, "_capture_busy", return_value=True), \
                patch.object(self.main.QMessageBox, "warning") as warning:
            window.venue_combo.setCurrentIndex(window.venue_combo.findData("高雄長庚"))
        warning.assert_called_once()
        self.assertEqual(calib_store.VENUE, "NCKU_Bullpen")
        self.assertEqual(window.venue_combo.currentData(), "成大牛棚")
        self.assertEqual(window.pitch_tab.venueCombo.currentData(), "成大牛棚")

    def test_closing_does_not_switch_or_remember_a_venue(self):
        window = self.window()
        window.close()
        # Destroying the combo boxes moves their current item, as these changes do.
        window.pitch_tab.venueCombo.setCurrentIndex(1)
        window.venue_combo.setCurrentIndex(2)
        self.assertEqual(calib_store.VENUE, "NCKU_Bullpen")
        self.assertIsNone(calib_store.load_active_venue())

    def test_damaged_files_do_not_stop_the_window_opening(self):
        (self.root / calib_store.ACTIVE_VENUE_NAME).write_text('{"venue": "TSG', encoding="utf-8")
        bad = self.root / "TSG_Bullpen" / "Intrinsics" / "Intrinsic_20261202" / "Intrinsics_all.json"
        bad.parent.mkdir(parents=True)
        bad.write_text("{", encoding="utf-8")
        with patch("builtins.print"):
            window = self.window()
            self.assertEqual(window.venue_combo.currentData(), "成大牛棚")
            window.venue_combo.setCurrentIndex(window.venue_combo.findData("台鋼牛棚"))
        self.assertIn("CF F1：本場地內參", window.venue_status.text())  # the good day still counts

    def test_status_survives_an_unreadable_intrinsics_lookup(self):
        window = self.window()
        with patch.object(calib_store, "intrinsic_source", side_effect=ValueError("壞檔")):
            window._update_venue_status()
        self.assertIn("CF F1：內參讀取失敗（壞檔）", window.venue_status.text())

    def test_camera_tab_has_no_placeholder_resolution(self):
        label = self.window().camera_tab.ui.ResolutionLabel
        self.assertTrue(label.isHidden())
        self.assertNotIn("(0, 0)", label.text())


    def test_date_and_hand_are_remembered_for_the_calibration_center(self):
        from PyQt5.QtCore import QDate
        window = self.window()
        self.assertEqual(window.calib_date.date(), QDate.currentDate())
        window.calib_date.setDate(QDate(2026, 11, 30))
        window.set_pitch_hand("left")
        self.assertEqual(calib_store.load_main_session(), {"date": "20261130", "hand": "left"})
        self.assertEqual(self.window().calib_date.date(), QDate(2026, 11, 30))  # read back on opening

    def test_camera_settings_show_which_hands_are_set_and_drop_old_controls(self):
        from PyQt5.QtWidgets import QPushButton
        window = self.window()
        panel = window.pitch_camera_assignments
        status = re.sub("<[^>]+>", "", panel.hand_status.text())
        self.assertEqual(status, "右投：已設定　左投：未設定")
        self.assertFalse(hasattr(panel, "distances"))
        texts = [button.text() for button in window.findChildren(QPushButton)]
        self.assertFalse([text for text in texts if "含外參" in text])
        self.assertEqual(window.tuning_tab.idle_text, "")  # no 「勾選右側開啟相機…」 hint

    def test_live_sidebar_groups_line_up_with_replay_and_labelling(self):
        window = self.window()
        window.resize(1920, 1040)
        window.show()
        window.ui.Two_d_Tab.setCurrentIndex(1)
        ui = window.pitch_tab.ui
        boxes = {}
        for index, group in ((0, ui.camerSettingGroupBox), (1, ui.kptAdjustGroupbox),
                             (2, window.pitch_tab.label_panel)):
            ui.tabWidget.setCurrentIndex(index)
            for _ in range(3):
                self.app.processEvents()
            boxes[index] = (group.mapTo(ui.tabWidget, group.rect().topLeft()), group.width())
        self.assertEqual(boxes[0], boxes[1])  # same inset, title position and width
        self.assertEqual(boxes[0], boxes[2])
        self.assertEqual(ui.displayGroupBox.x(), ui.camerSettingGroupBox.x())
        self.assertEqual([window.pitch_tab.venueLabel.text(), ui.label_2.text(), ui.pitchLabel.text(),
                          ui.PLabel.text()], ["場地", "選手", "投手", "投球數"])  # no colons, as in 回放

    def test_guides_and_record_button(self):
        from Src.UI_Control.widgets.appearance import STYLESHEET
        window = self.window()
        tab = window.camera_tab
        self.assertFalse(any(column.guides for column in window.tuning_tab.columns))
        tab.guidesCheckBox.setChecked(True)
        self.assertTrue(all(column.guides for column in window.tuning_tab.columns))
        record = tab.recordButton
        self.assertEqual(record.text(), "開始錄影")
        with patch.object(tab, "startRecording", return_value=True), \
                patch.object(tab.camera, "stop_recording", return_value=None):
            record.click()
            self.assertTrue(tab.ui.recordCheckBox.isChecked())
            self.assertEqual(record.text(), "停止錄影")
            tab.ui.recordCheckBox.setChecked(False)  # a refused or finished recording
        self.assertEqual((record.text(), record.isChecked()), ("開始錄影", False))
        self.assertIn("QPushButton#recordButton:checked", STYLESHEET)
        self.assertIn("#pictureButton, QPushButton#recordButton { background: #ffffff; color: #000000;",
                      STYLESHEET)

    def test_venue_and_date_from_the_calibration_center_are_followed(self):
        from PyQt5.QtCore import QDate
        window = self.window()
        calib_store.save_active_venue("TSG_Bullpen")
        calib_store.save_main_session(date="20261224")
        with patch.object(window, "_capture_busy", return_value=True):
            window.sync_shared_calibration_settings()
        self.assertEqual(window.venue_combo.currentData(), "成大牛棚")  # never while recording
        self.assertEqual(window.calib_date.date(), QDate(2026, 12, 24))
        window.sync_shared_calibration_settings()
        self.assertEqual(window.venue_combo.currentData(), "台鋼牛棚")
        self.assertEqual(window.pitch_tab.venueCombo.currentData(), "台鋼牛棚")
        self.assertEqual(calib_store.VENUE, "TSG_Bullpen")

    def test_hand_from_the_calibration_center_is_followed(self):
        window = self.window()
        pitch_profiles.save_profile("left", "F2", "S2")
        calib_store.save_main_session(hand="left")
        with patch.object(window, "_capture_busy", return_value=True):
            window.sync_shared_calibration_settings()
        self.assertEqual(window.pitch_hand, "right")  # never while recording
        window.sync_shared_calibration_settings()
        self.assertEqual(window.pitch_hand, "left")
        self.assertTrue(window.pitch_tab.ui.pitchInput_L.isChecked())
        self.assertEqual(window.pitch_hand_combo.currentData(), "left")

    def opened_camera(self, tab):
        """Mark a tab's camera open without hardware; closing and reopening go through the
        tab's real handlers. Returns the mocked Camera.toggleCamera."""
        camera, box = tab.camera, tab.ui.cameraCheckBox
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

    def test_venue_and_hand_chosen_together_switch_the_cameras_once(self):
        window = self.window()
        calib_store.set_venue("TSG_Bullpen")  # only 台鋼 has left-handed cameras
        pitch_profiles.save_camera_assignments({"right": ("F1", "S1"), "left": ("F2", "S2")})
        calib_store.set_venue("NCKU_Bullpen")
        toggle = self.opened_camera(window.pitch_tab)
        calib_store.save_active_venue("TSG_Bullpen")
        calib_store.save_main_session(hand="left")
        with patch.object(self.main.QMessageBox, "warning") as warning:
            window.sync_shared_calibration_settings()
        warning.assert_not_called()  # the left-handed pair was looked for at 台鋼, not 成大
        self.assertEqual((window.venue, window.pitch_hand, calib_store.VENUE),
                         ("台鋼牛棚", "left", "TSG_Bullpen"))
        self.assertEqual(calib_store.load_main_session()["hand"], "left")  # the center's choice stays
        self.assertEqual([c.args for c in toggle.call_args_list], [(False,), (True,)])  # closed, opened once
        self.assertTrue(window.pitch_tab.camera.is_opened)

    def test_venue_and_hand_refused_together_leave_the_cameras_open(self):
        window = self.window()
        toggle = self.opened_camera(window.pitch_tab)
        calib_store.save_active_venue("TSG_Bullpen")
        calib_store.save_main_session(hand="left")  # no venue has left-handed cameras
        with patch.object(self.main.QMessageBox, "warning") as warning:
            window.sync_shared_calibration_settings()
            window.sync_shared_calibration_settings()  # tried once
        warning.assert_called_once()
        self.assertIn("左投", warning.call_args[0][2])
        self.assertEqual((window.venue, window.pitch_hand, calib_store.VENUE),
                         ("成大牛棚", "right", "NCKU_Bullpen"))
        self.assertEqual(calib_store.load_main_session()["hand"], "right")  # the hand in use
        toggle.assert_not_called()

    def test_detected_hand_switches_the_hand_and_its_settings(self):
        window = self.window()
        message = window.auto_switch_pitch_hand("left")
        self.assertIn("已換成左投", message)
        self.assertEqual(window.pitch_hand, "left")
        self.assertTrue(window.pitch_tab.ui.pitchInput_L.isChecked())
        self.assertEqual(window.pitch_tab.hand_detector.hand, "left")
        self.assertEqual(calib_store.load_main_session()["hand"], "left")
        self.assertEqual(window.auto_switch_pitch_hand("left"), "")  # already that hand

    def test_detected_hand_waits_for_recordings_and_trusts_the_roster(self):
        window = self.window()
        with patch.object(window, "_capture_busy", return_value=True):
            self.assertIn("錄影中", window.auto_switch_pitch_hand("left"))
        with patch.object(window.player_selector, "current_player",
                          return_value={"code": "WangA", "hand": "right"}):
            self.assertIn("名冊登記 WangA 為右投", window.auto_switch_pitch_hand("left"))
        self.assertEqual(window.pitch_hand, "right")

    def test_players_who_throw_with_both_hands_follow_the_detection(self):
        window = self.window()
        both = {"code": "ShuangTou", "name": "雙投", "english_name": "Shuang Tou", "hand": "both",
                "venue": "", "note": ""}
        with patch.object(window, "set_pitch_hand") as set_hand:
            window._player_changed(both)  # choosing the player keeps the current hand
        set_hand.assert_not_called()
        self.assertEqual(window.pitch_tab.current_player["code"], "ShuangTou")
        with patch.object(window.player_selector, "current_player", return_value=both):
            self.assertIn("已換成左投", window.auto_switch_pitch_hand("left"))
            self.assertEqual(window.pitch_hand, "left")
            self.assertIn("已換成右投", window.auto_switch_pitch_hand("right"))
        self.assertEqual(window.pitch_hand, "right")

    def test_live_analysis_hands_a_detection_to_the_main_window(self):
        import numpy as np
        window = self.window()
        tab = window.pitch_tab
        self.assertTrue(tab.ui.autoHandCheckBox.isChecked())
        tab.auto_hand_handler = Mock(return_value="偵測到左投，已換成左投的相機與設定。")
        tab.is_pitching, tab.is_video = True, False
        tab.pose_estimater_2.person_id = 1
        with patch.object(tab.pose_estimater_2, "getPersonDf", return_value=np.ones((26, 4))),                 patch.object(tab.hand_detector, "process", return_value="left"):
            tab.pitherAnaylze()
            tab.ui.autoHandCheckBox.setChecked(False)
            tab.pitherAnaylze()  # switched off: not asked
        for _ in range(3):
            self.app.processEvents()
        tab.auto_hand_handler.assert_called_once_with("left")
        self.assertEqual(tab.autoHandStatus.text(), "偵測到左投，已換成左投的相機與設定。")
        self.assertFalse(tab.autoHandStatus.isHidden())
        tab.is_pitching = False
        tab.pose_estimater_2.person_id = None

    def test_connect_camera_is_a_button_that_turns_into_disconnect(self):
        from PyQt5.QtCore import Qt
        from PyQt5.QtWidgets import QPushButton
        window = self.window()
        for tab in (window.camera_tab, window.pitch_tab):
            button = tab.ui.cameraCheckBox
            self.assertIsInstance(button, QPushButton)
            self.assertEqual(button.text(), "連接相機")
            states = []
            button.stateChanged.connect(states.append)
            button.blockSignals(True)  # the tabs undo a refused switch this way
            button.setChecked(True)
            button.blockSignals(False)
            self.assertEqual((button.text(), states), ("中斷連接", []))
            button.setCheckState(0)
            self.assertEqual((button.text(), button.checkState(), states), ("連接相機", Qt.Unchecked, [0]))


class CalibrationCenterSessionTests(TempCalibrationRoot):
    """The center shows (and passes on) the main program's venue, date and hand's cameras."""
    @classmethod
    def setUpClass(cls):
        from PyQt5.QtWidgets import QApplication
        from Src.calibration import calibration_center
        cls.center = calibration_center
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        super().setUp()
        calib_store.save_active_venue("KCGH")
        calib_store.set_venue("KCGH")
        pitch_profiles.save_profile("right", "F1", "S1")
        pitch_profiles.save_profile("left", "F2", "S2")
        calib_store.save_main_session(date="20261130", hand="right")
        self.window = self.opened()
        self.sent = []
        self.window.start = lambda commands: self.sent.extend(commands)

    def opened(self):
        window = self.center.CalibrationCenter()
        self.addCleanup(window.close)
        return window

    def shown(self, window=None):
        window = window or self.window
        return window.venue_combo.currentData(), window.date_edit.date().toString("yyyyMMdd")

    def test_venue_and_date_start_from_the_main_program(self):
        self.assertEqual(self.shown(), ("KCGH", "20261130"))
        self.assertEqual(self.window.session(), ("KCGH", "20261130", "F1", "S1"))

    def test_changes_in_the_main_program_are_picked_up(self):
        calib_store.save_main_session(date="20261201", hand="left")
        calib_store.save_active_venue("TSG_Bullpen")
        calib_store.set_venue("TSG_Bullpen")
        pitch_profiles.save_profile("left", "F3", "S3")
        self.window.reload_session()
        self.assertEqual(self.window.session(), ("TSG_Bullpen", "20261201", "F3", "S3"))

    def test_venue_and_date_chosen_here_are_shared_with_the_main_program(self):
        from PyQt5.QtCore import QDate
        calib_store.set_venue("TSG_Bullpen")
        pitch_profiles.save_profile("right", "F9", "S9")
        window = self.window
        window.venue_combo.setCurrentIndex(window.venue_combo.findData("TSG_Bullpen"))
        window.date_edit.setDate(QDate(2026, 12, 24))
        self.assertEqual(window.session(), ("TSG_Bullpen", "20261224", "F9", "S9"))  # that venue's cameras
        self.assertIn(str(self.root / "TSG_Bullpen"), window.save_path.text())
        self.assertEqual(window.session_env().value(calib_store.ENV_DATE), "20261224")
        self.assertEqual(calib_store.load_active_venue(), "TSG_Bullpen")
        self.assertEqual(calib_store.load_main_session(), {"date": "20261224", "hand": "right"})

    def test_chessboard_saves_under_venue_date_and_serials(self):
        self.assertIn(str(self.root / "KCGH"), self.window.save_path.text())
        images = self.root / "shots"
        for camera in ("cf", "cs"):
            (images / camera).mkdir(parents=True)
        self.window.cb_images.edit.setText(str(images))
        self.window.run_chessboard()
        out = self.sent[0][1][self.sent[0][1].index("--output") + 1]
        self.assertEqual(Path(out), self.root / "KCGH" / "chessboard" / "20261130_CFF1_CSS1")
        # The same photos once more use the folder again, others of that day get their own.
        rig = Path(out) / "8point" / "stereo.json"
        for source, name in ((images.resolve(), "20261130_CFF1_CSS1"), (self.root / "morning", "20261130_CFF1_CSS1_2")):
            rig.parent.mkdir(parents=True, exist_ok=True)
            rig.write_text(json.dumps({"source_images": str(source)}), encoding="utf-8")
            self.sent.clear()
            self.window.run_chessboard()
            self.assertEqual(Path(self.sent[0][1][-1]).name, name)
            self.assertEqual(Path(self.sent[1][1][self.sent[1][1].index("--calibration") + 1]).name, name)
        env = self.window.session_env()
        self.assertEqual([env.value(name) for name in SESSION_ENV], ["KCGH", "20261130", "F1", "S1"])
        self.assertEqual(calib_store.load_active_venue(), "KCGH")  # the main program's choice is kept

    def test_hand_chosen_here_picks_its_cameras_and_is_shared(self):
        window = self.window
        self.assertEqual(window.hand_combo.currentData(), "right")
        self.assertIn("右投相機：正面 CF F1、側面 CS S1", window.save_path.text())
        window.hand_combo.setCurrentIndex(window.hand_combo.findData("left"))
        self.assertEqual(window.session(), ("KCGH", "20261130", "F2", "S2"))
        self.assertEqual(calib_store.load_main_session()["hand"], "left")  # the main program follows
        self.assertEqual(window.session_env().value(calib_store.ENV_HAND), "left")
        self.assertIn("左投相機：正面 CF F2", window.save_path.text())
        calib_store.save_main_session(hand="right")  # changed in the main program
        window.reload_session()
        self.assertEqual(window.hand_combo.currentData(), "right")

    def test_tools_take_the_hand_from_the_center_then_the_main_program(self):
        calib_store.save_main_session(hand="left")
        self.assertEqual(calib_store.session_hand(), "left")
        os.environ[calib_store.ENV_HAND] = "right"
        self.assertEqual(calib_store.session_hand(), "right")
        os.environ[calib_store.ENV_HAND] = "bad"
        self.assertEqual(calib_store.session_hand(), "left")

    def test_hand_without_cameras_passes_no_serials(self):
        calib_store.save_main_session(hand="left")
        calib_store.save_active_venue("TSG_Bullpen")  # no profiles saved for this venue
        self.window.reload_session()
        self.assertEqual(self.window.session()[2:], ("", ""))
        env = self.window.session_env()
        self.assertFalse(env.contains(calib_store.ENV_FRONT))
        self.assertEqual(self.window.session_label(), "20261130")

    def test_damaged_profile_blocks_the_run(self):
        (self.root / "KCGH" / "pitch_camera_profiles.json").write_text("{bad", encoding="utf-8")
        self.window.reload_session()
        self.assertTrue(self.window.save_path.text().startswith("⚠"))
        with patch.object(self.center.QMessageBox, "warning") as warning:
            self.window.open_window(self.center.CAL / "calib.py")
        warning.assert_called_once()
        self.assertEqual(self.sent, [])

    def test_a_date_chosen_on_another_day_returns_to_today(self):
        from datetime import datetime
        path = self.root / calib_store.MAIN_SESSION_NAME
        path.write_text(json.dumps({"date": "20261130", "hand": "left",
                                    "updated_at": "2026-11-30T09:00:00"}), encoding="utf-8")
        self.assertEqual(calib_store.load_main_session(),
                         {"date": datetime.now().strftime("%Y%m%d"), "hand": "left"})

    def test_main_session_survives_a_damaged_file(self):
        (self.root / calib_store.MAIN_SESSION_NAME).write_text("{bad", encoding="utf-8")
        session = calib_store.load_main_session()
        self.assertEqual(session["hand"], "right")
        self.assertEqual(len(session["date"]), 8)
        with self.assertRaises(ValueError):
            calib_store.save_main_session(date="20261340")


class IntrinsicToolCameraTests(TempCalibrationRoot):
    """calib.py follows the center's front/side serials and never keeps the other view's camera."""

    @classmethod
    def setUpClass(cls):
        sdk = patch.dict(sys.modules, {"PySpin": MagicMock()})
        sdk.start()
        cls.addClassCleanup(sdk.stop)
        import Src.calibration.calib as calib
        cls.calib = calib
        cls.app = calib.QApplication.instance() or calib.QApplication([])

    def window(self, cameras):
        os.environ.update({calib_store.ENV_FRONT: "111", calib_store.ENV_SIDE: "222"})
        with patch.object(self.calib, "list_cameras", return_value=cameras), \
                patch.object(self.calib.calib_store, "load_intrinsics", return_value={}):
            window = self.calib.CalibWindow()
        self.addCleanup(window.close)
        window.timer.stop()
        window.log = Mock()
        return window

    def test_each_view_selects_its_camera(self):
        window = self.window([("111", "BFS"), ("222", "BFS")])
        self.assertEqual(window.cmb_camera.currentData(), "111")
        window.view_buttons["CS"].click()
        self.assertEqual(window.cmb_camera.currentData(), "222")

    def test_missing_side_camera_clears_the_choice_and_warns(self):
        window = self.window([("111", "BFS")])
        self.assertEqual(window.cmb_camera.currentData(), "111")
        window.view_buttons["CS"].click()
        self.assertIsNone(window.cmb_camera.currentData())
        self.assertIn("222", window.log.call_args[0][0])
        window.connect_camera()
        window.log.assert_called_with("請先選擇相機。")

    def test_connected_camera_of_the_other_view_is_reported(self):
        window = self.window([("111", "BFS"), ("222", "BFS")])
        window.camera, window.connected_sn = Mock(), "111"
        window.view_buttons["CS"].click()
        self.assertIn("SN 111", window.log.call_args[0][0])
        window.camera = None

    def test_one_button_connects_and_disconnects(self):
        window = self.window([("111", "BFS")])
        button = window.btn_connect
        self.assertEqual((button.text(), button.isChecked()), ("連接相機", False))
        with patch.object(self.calib, "FlirCameraSystem", side_effect=RuntimeError("busy")):
            button.click()
        self.assertEqual((button.text(), button.isChecked()), ("連接相機", False))  # failed: stays off
        with patch.object(self.calib, "FlirCameraSystem", return_value=Mock()):
            button.click()
        self.assertIsNotNone(window.camera)
        self.assertEqual(button.text(), "中斷連接")
        self.assertFalse(window.cmb_camera.isEnabled())
        button.click()
        self.assertIsNone(window.camera)
        self.assertEqual((button.text(), button.isChecked()), ("連接相機", False))
        self.assertTrue(window.cmb_camera.isEnabled())

    def test_capture_switches_between_automatic_and_manual(self):
        window = self.window([("111", "BFS")])
        self.assertEqual(window.capture_mode(), "auto")
        self.assertTrue(window.manual_group.isHidden())
        window.camera = Mock()
        window.btn_auto.setChecked(True)
        self.assertTrue(window.auto_running)
        window.capture_mode_buttons["manual"].click()
        self.assertFalse(window.auto_running)  # switching to manual stops the automatic capture
        self.assertTrue(window.auto_group.isHidden())
        self.assertFalse(window.manual_group.isHidden())
        self.assertEqual(window.btn_capture.text(), "擷取一組（空白鍵）")
        window.capture_mode_buttons["auto"].click()
        self.assertFalse(window.auto_group.isHidden())
        window.resize(1366, 768)
        window.show()
        heights = []
        for mode in ("auto", "manual", "auto"):
            window.capture_mode_buttons[mode].click()
            for _ in range(5):
                self.app.processEvents()
            heights.append(window.capture_card.height())
        self.assertEqual(len(set(heights)), 1, heights)  # the card keeps the 自動擷取 size
        window.camera = None

    def test_leaving_the_intrinsic_tab_disconnects_its_camera(self):
        window = self.window([("111", "BFS")])
        with patch.object(self.calib, "FlirCameraSystem", return_value=Mock()):
            window.btn_connect.click()
        self.assertIsNotNone(window.camera)
        window.tabs.setCurrentIndex(0)  # 相機設定
        self.assertIsNone(window.camera)
        self.assertEqual(window.btn_connect.text(), "連接相機")
        self.assertIn("中斷", window.log.call_args[0][0])

    def test_reconnecting_the_same_camera_keeps_its_samples(self):
        window = self.window([("111", "BFS"), ("222", "BFS")])
        with patch.object(self.calib, "FlirCameraSystem", return_value=Mock()):
            window.btn_connect.click()
            window.captured_count, window.objpoints, window.imgpoints = 3, [1, 2, 3], [1, 2, 3]
            window.tabs.setCurrentIndex(0)  # 相機設定: disconnects
            window.tabs.setCurrentWidget(window.intrinsic_page)
            window.btn_connect.click()
            self.assertEqual(window.captured_count, 3)
            self.assertIn("保留先前的 3 組樣本", window.log.call_args_list[-1][0][0])
            window.btn_connect.click()  # 中斷連接
            window.cmb_camera.setCurrentIndex(window.cmb_camera.findData("222"))
            window.btn_connect.click()  # another camera starts over
        self.assertEqual((window.captured_count, window.objpoints), (0, []))

    def test_a_changed_focus_discards_the_samples_of_that_camera(self):
        from Src.cameras.settings import ControlState
        window = self.window([("111", "BFS")])

        def camera(focus):
            states = {"focus": ControlState(value=focus), "focal_length": ControlState(reason="手動鏡頭")}
            return Mock(**{"settings.describe.return_value": states})

        with patch.object(self.calib, "FlirCameraSystem", side_effect=[camera(1.5), camera(1.5), camera(2.0)]):
            window.btn_connect.click()
            window.captured_count, window.objpoints, window.imgpoints = 3, [1, 2, 3], [1, 2, 3]
            window.btn_connect.click()
            window.btn_connect.click()  # same lens: kept
            self.assertEqual(window.captured_count, 3)
            window.btn_connect.click()
            window.btn_connect.click()  # focus moved in 相機設定 meanwhile
        self.assertEqual(window.captured_count, 0)
        self.assertTrue(any("作廢" in call[0][0] for call in window.log.call_args_list))

    def test_layout_defaults_and_guides(self):
        window = self.window([("111", "BFS")])
        self.assertEqual((window.spn_cols.value(), window.spn_rows.value(), window.spn_square.value()),
                         (8, 5, 80.0))
        self.assertEqual([window.tabs.tabText(i) for i in range(window.tabs.count())], ["相機設定", "內參校正"])
        self.assertIs(window.tabs.currentWidget(), window.intrinsic_page)  # opens on 內參校正
        window.resize(1366, 768)
        window.show()
        self.app.processEvents()
        options = window.findChild(self.calib.QWidget, "optionsPane")
        preview = window.lbl_view
        self.assertLess(preview.mapTo(window, preview.rect().topLeft()).x(),
                        options.mapTo(window, options.rect().topLeft()).x())  # camera left
        self.assertFalse(window.chk_guides.isChecked())
        board_text = " ".join(label.text() for label in window.board_card.findChildren(self.calib.QLabel))
        self.assertIn("9 × 6 格的板子填 8 × 5", board_text)
        self.assertEqual(window.tuning.idle_text, "")

    def test_camera_settings_buttons_share_the_title_row_at_the_top_right(self):
        window = self.window([("111", "BFS")])
        window.resize(1366, 768)
        window.show()
        window.tabs.setCurrentIndex(0)  # 相機設定
        for _ in range(3):
            self.app.processEvents()
        tuning = window.tuning
        front, side = tuning.columns
        self.assertEqual((front.heading.text(), side.heading.text()), ("正面 CF", "側面 CS"))
        self.assertEqual(front.title(), "")  # the title is in the row above the box

        from PyQt5.QtCore import QPoint, QRect

        def box(widget):
            return QRect(widget.mapTo(window, QPoint(0, 0)), widget.size())

        button, guides, heading = box(tuning.open_box), box(window.tuning_guides), box(side.heading)
        for widget in (button, guides):
            self.assertLess(abs(widget.center().y() - heading.center().y()), 4)  # same row
            self.assertLessEqual(widget.bottom(), box(side).top())  # above the camera boxes
        self.assertLess(guides.right(), button.left())  # 輔助線, then 連接相機 at the right end
        self.assertLess(abs(button.right() - box(side).right()), 4)
        self.assertGreater(guides.left(), heading.right())

    def test_camera_settings_tab_waits_for_the_main_programs_cameras(self):
        window = self.window([("111", "BFS")])
        window.tuning_hand.setCurrentIndex(window.tuning_hand.findData("left"))
        self.assertIn("尚未設定左投", window._set_tuning_open(True))  # no left-hand profile saved
        self.assertIsNone(window.tune_capture)
        window.camera = Mock()
        self.assertIn("內參校正", window._set_tuning_open(True))
        window.camera = None

    def test_camera_settings_hand_follows_the_save_choice_and_picks_that_hands_cameras(self):
        window = self.window([("111", "BFS"), ("222", "BFS"), ("333", "BFS"), ("444", "BFS")])
        pitch_profiles.save_profile("left", "333", "444")
        self.assertEqual(window.tuning_hand.currentData(), "right")
        window.hand_buttons["left"].click()  # 儲存至：左投
        self.assertEqual(window.tuning_hand.currentData(), "left")
        self.assertEqual(window.cmb_camera.currentData(), "333")  # the left-handed CF
        self.assertEqual(window._tuning_serials(), ("333", "444"))
        window.tuning_hand.setCurrentIndex(window.tuning_hand.findData("right"))
        self.assertTrue(window.hand_buttons["right"].isChecked())
        self.assertEqual(window.cmb_camera.currentData(), "111")  # the center's right-handed CF
        self.assertEqual(window._tuning_serials(), ("111", "222"))
        import Src.calibration.calibrate as wizard
        with patch.object(wizard, "CaptureWorker") as worker, \
                patch.object(wizard, "stop_worker", return_value=True):
            worker.return_value.cameras, worker.return_value.latest = [], None
            self.assertEqual(window._set_tuning_open(True), "")
            window.tuning_hand.setCurrentIndex(window.tuning_hand.findData("left"))
            self.assertEqual([call.args[0] for call in worker.call_args_list], [("111", "222"), ("333", "444")])
            window.stop_tuning_capture()
        window.captured_count = 3  # samples belong to the left-handed CF: the hand stays
        self.addCleanup(setattr, window, "captured_count", 0)
        window.tuning_hand.setCurrentIndex(window.tuning_hand.findData("right"))
        self.assertEqual((window.hand(), window.tuning_hand.currentData()), ("left", "left"))
        self.assertIn("清空樣本", window.log.call_args[0][0])

    def test_space_does_not_capture_on_the_camera_settings_tab(self):
        from PyQt5.QtCore import QEvent, Qt
        from PyQt5.QtGui import QKeyEvent
        window = self.window([("111", "BFS")])
        window.tabs.setCurrentIndex(0)  # 相機設定
        with patch.object(window, "capture_sample") as capture:
            window.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Space, Qt.NoModifier))
            capture.assert_not_called()
            window.tabs.setCurrentWidget(window.intrinsic_page)
            window.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Space, Qt.NoModifier))
        self.assertEqual(capture.call_count, 1 if window.method() == "live" else 0)


if __name__ == "__main__":
    unittest.main()

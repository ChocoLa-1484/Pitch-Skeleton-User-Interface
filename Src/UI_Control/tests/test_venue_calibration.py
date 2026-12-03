"""Calibration is kept per venue: storage, the main window's venue menu and the calibration center."""
import json
import os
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
        with patch.object(self.main, "Model", return_value=SimpleNamespace(setImageSize=Mock())):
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


class CalibrationCenterSessionTests(TempCalibrationRoot):
    @classmethod
    def setUpClass(cls):
        from PyQt5.QtWidgets import QApplication
        from Src.calibration import calibration_center
        cls.center = calibration_center
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        super().setUp()
        pitch_profiles.save_profile("right", "F1", "S1")
        self.window = self.center.CalibrationCenter()
        self.addCleanup(self.window.close)
        self.sent = []
        self.window.start = lambda commands: self.sent.extend(commands)

    def choose(self, venue="高雄長庚", date="20261130", front="F1", side="S1"):
        w = self.window
        w.venue.setCurrentIndex(w.venue.findText(venue, flags=self.center.Qt.MatchStartsWith))
        w.date.setText(date)
        w.front.setEditText(front)
        w.side.setEditText(side)

    def test_known_serials_are_offered(self):
        items = [self.window.front.itemText(i) for i in range(self.window.front.count())]
        self.assertEqual(items, ["F1", "S1"])

    def test_chessboard_saves_under_venue_date_and_serials(self):
        self.choose()
        self.assertIn(str(self.root / "KCGH"), self.window.save_path.text())
        images = self.root / "shots"
        for camera in ("cf", "cs"):
            (images / camera).mkdir(parents=True)
        self.window.cb_images.edit.setText(str(images))
        self.window.run_chessboard()
        out = self.sent[0][1][self.sent[0][1].index("--output") + 1]
        self.assertEqual(Path(out), self.root / "KCGH" / "chessboard" / "20261130_CFF1_CSS1")
        # The center remembers its own venue; the main program's is left alone.
        self.assertEqual(calib_store.load_active_venue(calib_store.CENTER_VENUE_NAME), "KCGH")
        self.assertIsNone(calib_store.load_active_venue())
        self.assertEqual(self.center.CalibrationCenter().venue.currentData(), "KCGH")
        env = self.window.session_env()
        self.assertEqual([env.value(name) for name in SESSION_ENV], ["KCGH", "20261130", "F1", "S1"])

    def test_bad_session_blocks_the_run(self):
        for date, front, side in (("2026113", "F1", "S1"), ("20261130", "F1", "F1"), ("20261130", "王", "S1")):
            self.choose(date=date, front=front, side=side)
            self.assertTrue(self.window.save_path.text().startswith("⚠"))
            with patch.object(self.center.QMessageBox, "warning") as warning:
                self.window.open_window(self.center.CAL / "calib.py")
            warning.assert_called_once()
        self.assertEqual(self.sent, [])

    def test_blank_serials_are_not_passed_on(self):
        self.choose(front="", side="")
        env = self.window.session_env()
        self.assertFalse(env.contains(calib_store.ENV_FRONT))
        self.assertEqual(self.window.session_label(), "20261130")

    def test_center_opens_on_the_main_programs_venue_first_time(self):
        calib_store.save_active_venue("TSG_Bullpen")
        center = self.center.CalibrationCenter()
        self.addCleanup(center.close)
        self.assertEqual(center.venue.currentData(), "TSG_Bullpen")

    def test_malformed_camera_files_do_not_break_the_serial_menu(self):
        lab = self.root / "Lab"
        lab.mkdir()
        (lab / "pitch_camera_profiles.json").write_text(
            '{"profiles": {"right": "F9", "left": {"front": "F8", "side": null}}}', encoding="utf-8")
        (lab / "camera_roles.json").write_text('["F7"]', encoding="utf-8")
        self.assertEqual(self.center.known_serials("Lab"), ["F8", "F1", "S1"])
        (lab / "pitch_camera_profiles.json").write_text('{"profiles": [1, 2]}', encoding="utf-8")
        self.assertEqual(self.center.known_serials("Lab"), ["F1", "S1"])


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


if __name__ == "__main__":
    unittest.main()

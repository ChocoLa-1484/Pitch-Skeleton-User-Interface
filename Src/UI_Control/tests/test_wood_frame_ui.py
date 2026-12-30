"""Guided capture/session regression tests; only temporary images/calibrations."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import cv2
import numpy as np
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication

from Src.UI_Control.widgets.appearance import ask_save_path
from Src.calibration import calibrate_wood_frame as gui
from Src.calibration.wood_frame import faces_angle, wood_frame_target, load_wood_frame_rig


class WoodFrameUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        camera = {"intrinsic_matrix": [[1200., 0, 640], [0, 1200., 480], [0, 0, 1]],
                  "distortion_coefficients": [0.] * 5, "image_size": [1280, 960]}
        self.intrinsics = {"123": copy.deepcopy(camera), "456": copy.deepcopy(camera)}
        self.store_patch = patch.object(gui.calib_store, "CALIB_DIR", str(self.root))
        self.store_patch.start()
        self.addCleanup(self.store_patch.stop)
        with patch.object(gui.WoodFrameWindow, "_load_defaults"):
            self.window = gui.WoodFrameWindow()
        self.addCleanup(self.close_window)
        self.window.fail = Mock()
        self.window.set_intrinsics(self.intrinsics, self.root / "intrinsics.json")
        self.window.start_session()
        self.assertEqual(self.window.phase, "capture")
        self.image = np.zeros((960, 1280, 3), np.uint8)

    def close_window(self):
        self.window.capture = None
        self.window.close()

    def fill_pairs(self, count=6):
        target = wood_frame_target()
        xyz = {p["id"]: p["xyz_mm"] for p in target["points"]}
        Rrelative = cv2.Rodrigues(np.array([.02, -.9, .01]))[0]
        trelative = np.array([1500., 20., 700.])
        rng = np.random.default_rng(60)
        pairs = []
        for i in range(count):
            Rf = cv2.Rodrigues(np.array([.1, .3, -.05]) + rng.uniform(-.15, .15, 3))[0]
            tf = np.array([-200., -200., 2200.]) + rng.uniform(-100, 100, 3)
            pair = {"id": str(i)}
            for role in gui.ROLES:
                R, t = (Rf, tf) if role == "cf" else (Rrelative @ Rf, Rrelative @ tf + trelative)
                ids = gui.POINT_IDS[role]
                points = cv2.projectPoints(np.array([xyz[key] for key in ids], float),
                                          cv2.Rodrigues(R)[0], t,
                                          np.array(self.intrinsics["123"]["intrinsic_matrix"]),
                                          np.zeros(5))[0].reshape(-1, 2)
                path = self.window.session / role / (str(i) + ".png")
                gui.write_image(path, self.image)
                pair[role] = {"path": str(path), "image_size": [1280, 960],
                              "points": dict(zip(ids, points.tolist()))}
            pairs.append(pair)
        self.window.pairs = pairs
        self.window.persist()
        return pairs

    def test_default_cameras_follow_the_view_written_in_the_intrinsics(self):
        entries = {"123_Right_CS": dict(self.intrinsics["123"], serial_number="123", view="CS"),
                   "456_Right_CF": dict(self.intrinsics["456"], serial_number="456", view="CF")}
        path = self.root / "Intrinsics_all.json"
        path.write_text(json.dumps(entries), encoding="utf-8")
        with patch.object(gui.calib_store, "latest_intrinsics_json", return_value=str(path)), \
                patch.object(gui.calib_store, "load_roles", return_value=None):
            window = gui.WoodFrameWindow()
        self.addCleanup(window.close)
        self.assertEqual([window.combos[r].currentText() for r in gui.ROLES], ["456_Right_CF", "123_Right_CS"])
        self.assertEqual([window.serials[r].text() for r in gui.ROLES], ["456", "123"])

    def test_capture_fresh_pair_duplicate_stale_and_failed_write(self):
        self.window.capture = Mock(latest=(time.monotonic(), self.image, self.image))
        self.window.capture_pair()
        self.assertEqual(len(self.window.pairs), 1)
        self.assertTrue(Path(self.window.pairs[0]["cf"]["path"]).is_file())
        self.window.capture_pair()
        self.assertEqual(len(self.window.pairs), 1)
        self.window.capture.latest = (time.monotonic() - 10, self.image, self.image)
        self.window.capture_pair()
        self.assertEqual(len(self.window.pairs), 1)
        self.assertIn("新的雙機影像", self.window.fail.call_args[0][0])
        self.window.capture.latest = (time.monotonic(), self.image, self.image)
        before = sorted(self.window.session.rglob("*.png"))
        with patch.object(gui, "write_image", side_effect=OSError("disk full")):
            self.window.capture_pair()
        self.assertEqual(sorted(self.window.session.rglob("*.png")), before)
        self.assertEqual(len(self.window.pairs), 1)

    def test_capture_failure_remains_visible_after_worker_finishes(self):
        self.window.capture = Mock()
        self.window.capture_failed("相機連線失敗：GPIO")
        self.window.capture_stopped()
        self.assertEqual(self.window.status.text(), "相機連線失敗：GPIO")

    def test_annotation_skip_calculate_export_and_resume(self):
        pairs = self.fill_pairs()
        pairs[-1]["cf"]["points"] = {}
        self.window.begin_annotation()
        self.window.index = len(pairs) - 1
        self.window.show_pair()
        self.assertFalse(self.window.calculate_button.isEnabled())
        self.window.include_pair.setChecked(False)
        self.assertTrue(self.window.calculate_button.isEnabled())
        self.window.index = 2
        self.window.show_pair()
        self.window.world_reference.setChecked(True)
        self.window.calculate()
        deadline = time.monotonic() + 30
        while self.window.job is not None and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(.01)
        self.assertIsNone(self.window.job)
        self.assertEqual(self.window.phase, "result", self.window.fail.call_args)
        self.assertEqual(self.window.result["manually_excluded_pairs"], ["5"])
        self.assertEqual(self.window.result["world_reference_pair_id"], "2")
        self.assertEqual(self.window.result_table.rowCount(), 5)
        path = self.root / "export" / "木框.json"
        with patch.object(gui.QFileDialog, "getSaveFileName", return_value=(str(path), "")), \
                patch.object(gui.QMessageBox, "information"):
            self.window.export_result()
        self.assertEqual(load_wood_frame_rig(path)["target_type"], "wood_frame")
        session = self.window.session / "session.json"
        expected = copy.deepcopy(self.window.pairs)
        self.window.reset()
        with patch.object(gui.QFileDialog, "getOpenFileName", return_value=(str(session), "")):
            self.window.resume_session()
        self.assertEqual(self.window.phase, "annotate")
        self.assertEqual(self.window.pairs, expected)
        self.assertEqual(self.window.world_pair_id, "2")
        self.window.index = 0
        self.window.show_pair()
        old_points = copy.deepcopy(self.window.pairs[0]["cf"]["points"])
        with patch.object(self.window, "persist", side_effect=OSError("full")):
            self.window.mark_point("cf", 200, 300)
        self.assertEqual(self.window.pairs[0]["cf"]["points"], old_points)

    def test_custom_geometry_is_saved_and_restored_without_replacing_it_with_defaults(self):
        self.window.reset()
        target = wood_frame_target()
        target["points"][4]["xyz_mm"][0] += 2.
        path = self.root / "measured_target.json"
        path.write_text(json.dumps(target), encoding="utf-8")
        with patch.object(gui.QFileDialog, "getOpenFileName", return_value=(str(path), "")):
            self.window.choose_target()
        self.assertEqual(self.window.target_definition(), target)
        self.window.start_session()
        session = self.window.session / "session.json"
        self.window.reset()
        self.window.use_measured_target()
        self.assertNotEqual(self.window.target_definition(), target)
        self.assertTrue(self.window.resume_session(str(session)))
        self.assertEqual(self.window.target_definition(), target)
        self.assertEqual(self.window.target_source, str(path))
        self.window.reset()
        target["view_point_ids"]["cf"] = target["view_point_ids"]["cs"]
        path.write_text(json.dumps(target), encoding="utf-8")
        before = self.window.target_definition()
        with patch.object(gui.QFileDialog, "getOpenFileName", return_value=(str(path), "")):
            self.window.choose_target()
        self.assertEqual(self.window.target_definition(), before)
        self.window.fail.assert_called()

    def test_world_reference_save_failure_and_exclusion(self):
        self.fill_pairs()
        self.window.begin_annotation()
        with patch.object(self.window, "persist", side_effect=OSError("disk full")):
            self.window.world_reference.setChecked(True)
        self.assertIsNone(self.window.world_pair_id)
        self.assertFalse(self.window.world_reference.isChecked())
        self.window.world_reference.setChecked(True)
        self.assertEqual(self.window.world_pair_id, "0")
        self.window.include_pair.setChecked(False)
        self.assertIsNone(self.window.world_pair_id)
        self.assertFalse(self.window.world_reference.isEnabled())

    def test_bad_session_and_intrinsic_formats_leave_current_work_unchanged(self):
        self.fill_pairs()
        before = copy.deepcopy(self.window.pairs)
        bad = self.root / "bad.json"
        for value in ([], {"cameras": []}, None):
            bad.write_text(json.dumps(value), encoding="utf-8")
            with self.assertRaises(ValueError):
                gui.load_intrinsic_choices(bad)
        data = json.loads((self.window.session / "session.json").read_text(encoding="utf-8"))
        data["pairs"][0]["cf"]["points"] = []
        bad.write_text(json.dumps(data), encoding="utf-8")
        with patch.object(gui.QFileDialog, "getOpenFileName", return_value=(str(bad), "")):
            self.window.resume_session()
        self.assertEqual(self.window.pairs, before)
        self.window.fail.assert_called()

    def test_exif_import_uses_same_source_pixels_as_canvas(self):
        from PIL import Image
        path = self.root / "rotated.jpg"
        image = Image.new("RGB", (120, 80), "red")
        exif = Image.Exif()
        exif[274] = 6
        image.save(path, exif=exif)
        source = gui.read_image(path)
        size = self.window.views["cf"].set_image(path)
        self.assertEqual(size, (source.shape[1], source.shape[0]))
        self.assertEqual(size, (120, 80))


class StandingFrameWindowTests(unittest.TestCase):
    """One held pose, as in the recording of 2026-12-10: result, scene check, export and old sessions."""

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        import test_wood_frame
        cls.bullpen = test_wood_frame.BullpenSetUpTests("still")
        cls.bullpen.setUp()

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        store = patch.object(gui.calib_store, "CALIB_DIR", str(self.root))
        store.start()
        self.addCleanup(store.stop)
        with patch.object(gui.WoodFrameWindow, "_load_defaults"):
            self.window = gui.WoodFrameWindow()
        self.addCleanup(self.window.close)
        self.window.fail = Mock()
        self.window.set_intrinsics(dict(zip(("111", "222"), (self.bullpen.cameras[r] for r in gui.ROLES))), "i.json")
        self.window.faces_angle.setValue(90.)       # the synthetic frame is square
        self.window.start_session()
        self.window.pairs = [self.pair("one")]
        self.window.persist()

    def pair(self, name):
        pair = dict(self.bullpen.still(), id=name)
        image = np.random.default_rng(1).integers(0, 255, (1080, 1920, 3)).astype(np.uint8)
        for role in gui.ROLES:
            path = self.window.session / role / (name + ".png")
            gui.write_image(path, image)
            pair[role].update(path=str(path), source_path="D:/ManualRecord/20261210_093611/%s_20261210_093611.mp4" % role.upper())
        return pair

    def wait(self):
        deadline = time.monotonic() + 30
        while self.window.job is not None and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(.01)
        self.assertIsNone(self.window.job)

    def calculate(self):
        self.window.begin_annotation()
        self.assertTrue(self.window.calculate_button.isEnabled())
        self.window.calculate()
        self.wait()
        self.assertEqual(self.window.phase, "result", self.window.fail.call_args)

    def rows(self):
        table = self.window.environment_table
        return {table.item(r, 0).text(): (table.item(r, 1).text(), table.item(r, 2).text()) for r in range(table.rowCount())}

    def test_one_pose_gives_a_result_with_its_limits_and_the_date_of_the_recording(self):
        self.calculate()
        self.assertTrue(self.window.result_summary.text().startswith("✔"))
        rows = self.rows()
        self.assertEqual(rows["夾角誤差"], ("約 2–4°", "–"))
        self.assertEqual(rows["兩台相機相距"][1], "✔")
        self.assertIn("不足 5 種", self.window.result_text.toPlainText())
        self.assertIn("相機高度依第 1 組木框（最直立的一組）推算", self.window.result_text.toPlainText())
        self.window.result["fit"]["scene"]["undecided"] = True
        self.window.show_results()
        self.assertIn("只供參考：看不出哪一組是直立的", self.window.result_text.toPlainText())
        self.window.result["fit"]["scene"]["undecided"] = False
        folder = Path(self.window.output_folder())
        self.assertEqual((folder.parent.name, folder.name), ("wood_frame", "20261210_CF111_CS222"))
        path = self.root / "out" / "stereo.json"
        with patch.object(gui.QFileDialog, "getSaveFileName", return_value=(str(path), "")), \
                patch.object(gui.QMessageBox, "information"), patch.object(gui.QMessageBox, "question") as question:
            self.window.export_result()
        question.assert_not_called()
        self.assertEqual(sorted(p.name for p in path.parent.iterdir()), ["reference_cf.jpg", "reference_cs.jpg", "stereo.json"])
        self.assertTrue(all(row["ok"] is not False for row in load_wood_frame_rig(path)["environment_check"]))

    def save(self, path):
        """Save the result there; returns what the window says about it."""
        with patch.object(gui.QFileDialog, "getSaveFileName", return_value=(str(path), "")), \
                patch.object(gui.QMessageBox, "information") as message:
            self.window.export_result()
        self.window.fail.assert_not_called()
        return message.call_args[0][2]

    def test_two_calibrations_of_one_day_are_kept_apart(self):
        self.calculate()
        first = Path(self.window.output_folder())
        self.assertIn("「可用校正」會列出", self.save(first / "stereo.json"))
        self.assertEqual(Path(self.window.output_folder()), first)      # the same session calculated again
        before = {p.name: p.read_bytes() for p in first.iterdir()}
        self.window.reset()
        self.window.start_session()                                     # the cameras were moved: a new session
        self.window.pairs = [self.pair("two")]
        self.calculate()
        second = Path(self.window.output_folder())
        self.assertEqual(second.name, first.name + "_2")
        self.save(second / "stereo.json")
        self.assertEqual({p.name: p.read_bytes() for p in first.iterdir()}, before)
        # Under another name the main program does not find it, and the views of stereo.json stay its own.
        views = (first / "reference_cf.jpg").stat().st_mtime_ns
        self.assertIn("不會自動列出", self.save(first / "下午.json"))
        self.assertEqual((first / "reference_cf.jpg").stat().st_mtime_ns, views)
        self.assertTrue((first / "下午_cf.jpg").is_file())
        for pair in self.window.pairs:
            Path(pair["cs"]["path"]).unlink()
        self.assertIn("沒有保存參考畫面", self.save(second / "stereo.json"))
        self.assertEqual([p.name for p in second.iterdir()], ["stereo.json"])

    def ask(self, default, accept):
        """Answer Qt's own save dialog as it opens; returns (folder it shows, chosen path)."""
        shown, timer = [], QTimer()

        def answer():
            dialog = QApplication.activeModalWidget()
            if dialog is not None and not shown:
                shown.append(Path(dialog.directory().absolutePath()))
                dialog.accept() if accept else dialog.reject()

        timer.timeout.connect(answer)
        timer.start(20)
        path = ask_save_path(self.window, "儲存", default)
        timer.stop()
        return shown[0], path

    def test_the_save_dialog_shows_the_new_folder_and_not_the_last_visited_one(self):
        first, second = (self.root / "wood_frame" / name for name in ("20261210_CF111_CS222", "20261210_CF111_CS222_2"))
        self.assertEqual(self.ask(first / "stereo.json", False), (first, ""))
        self.assertFalse(first.parent.exists())                 # cancelled: no empty folders are left
        shown, path = self.ask(first / "stereo.json", True)
        self.assertEqual((shown, Path(path)), (first, first / "stereo.json"))
        Path(path).write_text("{}", encoding="utf-8")
        shown, path = self.ask(second / "stereo.json", True)
        self.assertEqual((shown, Path(path)), (second, second / "stereo.json"))
        self.assertTrue(second.is_dir())
        # Another place was chosen: the offered folder goes again, the one with a calibration stays.
        third = first.with_name("20261210_CF111_CS222_3")
        with patch.object(gui.QFileDialog, "getSaveFileName", return_value=(str(self.root / "a.json"), "")):
            ask_save_path(self.window, "儲存", third / "stereo.json")
            ask_save_path(self.window, "儲存", first / "stereo.json")
        self.assertEqual((third.exists(), first.is_dir()), (False, True))

    def test_photos_taken_live_are_filed_under_their_own_day(self):
        self.window.pairs = [self.pair("20261201_235958_000000"), self.pair("20261202_000100_000000")]
        for pair in self.window.pairs:
            for role in gui.ROLES:
                pair[role].pop("source_path")
        self.assertEqual(Path(self.window.output_folder()).name, "20261202_CF111_CS222")

    def test_skeletons_that_do_not_fit_are_shown_and_asked_about_before_saving(self):
        folder = self.root / "pitch"
        folder.mkdir()
        self.window.begin_annotation()
        self.window.add_skeleton_folder(str(folder))
        self.window.fail.assert_called_once()                   # no videos, no skeletons
        self.assertEqual(self.window.skeleton_folders, [])
        rng = np.random.default_rng(3)
        frames = 30
        wrong = {"cf": rng.uniform([600, 200], [1300, 900], (26 * frames, 2)),
                 "cs": rng.uniform([300, 200], [1600, 900], (26 * frames, 2)),
                 "joint": np.tile(np.arange(26), frames), "frame": np.repeat(np.arange(frames), 26)}
        with patch.object(gui, "skeleton_matches", return_value=wrong):
            self.window.add_skeleton_folder(str(folder))
            self.assertIn("pitch", self.window.skeleton_label.text())
            self.calculate()
        self.assertTrue(self.window.result_summary.text().startswith("✘"))
        self.assertEqual(self.rows()["兩台骨架對應誤差"][1], "✘")
        self.assertEqual(self.window.result["environment_pitches"], [str(folder)])
        with patch.object(gui.QFileDialog, "getSaveFileName") as save, \
                patch.object(gui.QMessageBox, "question", return_value=gui.QMessageBox.No) as question:
            self.window.export_result()
        question.assert_called_once()
        save.assert_not_called()

    def session_with(self, change):
        """The session file as an older program saved it."""
        path = self.window.session / "session.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        change(data)
        path.write_text(json.dumps(data), encoding="utf-8")
        self.window.reset()
        return path

    def test_session_with_the_side_board_on_the_wrong_side_is_corrected(self):
        def older(data):
            for point, z in zip(data["target"]["points"][4:], (106., 338., 338., 106.)):
                point["xyz_mm"][2] = z
            side = data["pairs"][0]["cs"]
            right = side["points"]
            # Canonical marker corners 1-4 were stored as S1-S4; they are S4, S1, S2, S3.
            side["points"] = dict(zip(("S1", "S2", "S3", "S4"), (right[k] for k in ("S4", "S1", "S2", "S3"))))
            side["aruco_detection"] = {"points": dict(side["points"])}
        right = copy.deepcopy(self.window.pairs[0]["cs"]["points"])
        path = self.session_with(older)
        before = path.read_bytes()
        with patch.object(self.window, "detect_aruco_pairs") as detect:
            self.assertTrue(self.window.resume_session(str(path)))
        detect.assert_called_once()
        self.assertEqual(self.window.pairs[0]["cs"]["points"], right)
        self.assertEqual(self.window.target_definition(), wood_frame_target(90.))
        self.assertIn("舊版木框座標", self.window.status.text())
        self.assertEqual(path.with_name("session_old_target.json").read_bytes(), before)
        self.calculate()
        self.assertTrue(self.window.result_summary.text().startswith("✔"))

    def test_session_with_the_paper_corners_has_its_markers_found_again(self):
        def older(data):
            corners = {"F1": (80, 320, -3), "F2": (320, 320, -3), "F3": (320, 80, -3), "F4": (80, 80, -3),
                       "S1": (403, 320, 30), "S2": (403, 320, 270), "S3": (403, 80, 270), "S4": (403, 80, 30)}
            for point in data["target"]["points"]:
                point["xyz_mm"] = [float(v) for v in corners[point["id"]]]
        path = self.session_with(older)
        with patch.object(self.window, "detect_aruco_pairs") as detect:
            self.assertTrue(self.window.resume_session(str(path)), self.window.fail.call_args)
        detect.assert_called_once_with([0])
        self.assertEqual([self.window.pairs[0][role]["points"] for role in gui.ROLES], [{}, {}])

    def test_target_file_old_versions_refused_fitted_frame_of_a_rig_accepted(self):
        self.calculate()
        self.window.reset()
        self.window.faces_angle.setValue(86.5)
        self.assertAlmostEqual(faces_angle(self.window.target_definition()), 86.5)
        self.assertIn("86.5°", self.window.geometry_label.text())
        old = wood_frame_target()
        for point, z in zip(old["points"][4:], (106., 338., 338., 106.)):
            point["xyz_mm"][2] = z
        path = self.root / "old.json"
        path.write_text(json.dumps(old), encoding="utf-8")
        with patch.object(gui.QFileDialog, "getOpenFileName", return_value=(str(path), "")):
            self.window.choose_target()
        self.assertIn("舊版木框座標", self.window.fail.call_args[0][0])
        self.assertAlmostEqual(faces_angle(self.window.target_definition()), 86.5)
        path.write_text(json.dumps({"schema": "metric_stereo_v1", "wood_frame": wood_frame_target(88.)}), encoding="utf-8")
        with patch.object(gui.QFileDialog, "getOpenFileName", return_value=(str(path), "")):
            self.window.choose_target()
        self.assertAlmostEqual(faces_angle(self.window.target_definition()), 88.)

    def test_recording_folder_is_staged_from_its_videos(self):
        self.window.return_to_capture()
        folder = self.root / "20261210_093611"
        folder.mkdir()
        for role in gui.ROLES:
            (folder / (role.upper() + "_20261210_093611.mp4")).write_bytes(b"video")
        with patch.object(gui, "stage_recording", return_value=[self.pair("video")]) as stage, \
                patch.object(self.window, "on_pairs_imported") as imported:
            self.window.import_pairs(str(folder))
            self.wait()
        self.assertEqual(stage.call_args[0][0], str(folder))
        self.assertEqual([p["id"] for p in self.window.pairs], ["one", "video"])
        imported.assert_called_once_with([1])
        self.window.fail.assert_not_called()


if __name__ == "__main__":
    unittest.main()

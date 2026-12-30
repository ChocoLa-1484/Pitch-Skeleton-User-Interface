"""Run with: python -m unittest discover -s Src/UI_Control/tests -v"""
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import cv2
import numpy as np
from PyQt5.QtWidgets import QApplication
from Src.calibration import calibration_workflow as workflow


def sample_data(outliers=False):
    rng = np.random.RandomState(42)
    K = np.array([[950., 0, 640], [0, 960, 480], [0, 0, 1]])
    rotation = np.array([0.04, -0.13, 0.02])
    translation = np.array([550., 30., 50.])
    world = rng.uniform([-700, -500, 2200], [700, 500, 4500], (60, 3))
    side = cv2.projectPoints(world, np.zeros(3), np.zeros(3), K, None)[0].reshape(-1, 2)
    front = cv2.projectPoints(world, rotation, translation, K, None)[0].reshape(-1, 2)
    front += rng.normal(0, 0.12, front.shape)
    side += rng.normal(0, 0.12, side.shape)
    if outliers:
        front[::6] += [100, -100]
    front_dict = {"{:02d}.jpg".format(i+1): front[i*6:(i+1)*6].tolist() for i in range(10)}
    side_dict = {"{:02d}.jpg".format(i+1): side[i*6:(i+1)*6].tolist() for i in range(10)}
    entry = {"intrinsic_matrix": K.tolist(), "distortion_coefficients": [[0.] * 5],
             "image_size": [1280, 960]}
    return front_dict, side_dict, entry


class GeometryTests(unittest.TestCase):
    def test_recovers_direction_and_rejects_outliers(self):
        front, side, _ = sample_data(True)
        result = workflow.estimate_wand_fundamental(front, side, 1.0)
        self.assertGreaterEqual(result["inliers"], 48)
        self.assertLessEqual(result["inliers"], 50)
        F = np.array(result["F"])
        x_f = np.vstack(list(front.values()))
        x_s = np.vstack(list(side.values()))
        good = np.arange(len(x_f)) % 6 != 0
        self.assertLess(np.median(workflow.epipolar_errors(F, x_s[good], x_f[good])), 0.5)
        self.assertGreater(np.median(workflow.epipolar_errors(F.T, x_s[good], x_f[good])), 5)
        self.assertEqual(np.linalg.matrix_rank(F), 2)
        repeated = workflow.estimate_wand_fundamental(front, side, 1.0)
        np.testing.assert_array_equal(result["F"], repeated["F"])
        self.assertEqual(result["inliers"], repeated["inliers"])

    def test_wand_gives_the_angle_and_distance_of_the_cameras(self):
        """Front and side camera 21.5 m apart at 105 degrees, wands of 6 balls (1 to 4 = 340 mm)."""
        rng = np.random.RandomState(3)
        front = {"intrinsic_matrix": [[8533., 0, 960], [0, 8533., 540], [0, 0, 1]],
                 "distortion_coefficients": [0.] * 5}
        side = {"intrinsic_matrix": [[1412., 0, 952], [0, 1412., 569], [0, 0, 1]],
                "distortion_coefficients": [-.05, .02, 0., 0., 0.]}
        turn = np.radians(105.)
        R = np.array([[np.cos(turn), 0, -np.sin(turn)], [0, 1, 0], [np.sin(turn), 0, np.cos(turn)]])
        t = -R @ np.array([-3200., 50., 21500.])
        points = {"cf": {}, "cs": {}}
        for i in range(12):
            direction = rng.normal(size=3)
            direction /= np.linalg.norm(direction)
            centre = rng.uniform([-700, -500, 19500], [700, 500, 22500])
            wand = centre + np.outer(np.array([-170., -60., 50., 170., 230., 290.]), direction)
            for role, camera, pose in (("cf", front, (np.eye(3), np.zeros(3))), ("cs", side, (R, t))):
                pixels = cv2.projectPoints(wand, cv2.Rodrigues(pose[0])[0], pose[1], np.array(camera["intrinsic_matrix"]),
                                           np.array(camera["distortion_coefficients"]))[0].reshape(-1, 2)
                points[role]["{:02d}.jpg".format(i)] = pixels.tolist()
        cross = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
        F = np.linalg.inv(np.array(side["intrinsic_matrix"])).T @ cross @ R @ np.linalg.inv(np.array(front["intrinsic_matrix"]))
        found = workflow.wand_geometry({"F": (F.T / np.linalg.norm(F)).tolist()}, points, front, side)
        self.assertAlmostEqual(found["camera_angle_deg"], 105., delta=.5)
        self.assertAlmostEqual(found["camera_distance_m"], np.linalg.norm(t) / 1000., delta=.3)
        self.assertTrue(found["plausible"])

    def test_rejects_incomplete_nonfinite_and_collinear_input(self):
        front, side, _ = sample_data()
        with self.assertRaises(ValueError):
            workflow.estimate_wand_fundamental({"01.jpg": front["01.jpg"]}, side)
        front["01.jpg"][0][0] = float("nan")
        with self.assertRaises(ValueError):
            workflow.estimate_wand_fundamental(front, side)
        points = {str(i): [[j + i*6, 2*(j + i*6)] for j in range(6)] for i in range(4)}
        with self.assertRaises(ValueError):
            workflow.estimate_wand_fundamental(points, points)

    def test_pairing_requires_identical_names(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for role in ("cf", "cs"):
                (folder / role).mkdir()
                for name in ("01.jpg", "02.jpg", "03.jpg", "10.jpg"):
                    (folder / role / name).touch()
            self.assertEqual(workflow.match_image_pairs(folder), ["01.jpg", "02.jpg", "03.jpg", "10.jpg"])
            (folder / "cs/03.jpg").rename(folder / "cs/04.jpg")
            with self.assertRaises(ValueError):
                workflow.match_image_pairs(folder)

    def test_rejects_unsafe_roles_and_invalid_intrinsics(self):
        for roles in (("a", "a"), ("", "b"), ("../a", "b")):
            with self.assertRaises(ValueError):
                workflow.validate_roles(*roles)
        _, _, entry = sample_data()
        workflow.validate_intrinsic(entry)
        entry["image_size"] = [0, 960]
        with self.assertRaises(ValueError):
            workflow.validate_intrinsic(entry)


class StorageTests(unittest.TestCase):
    def test_publish_backup_compatibility_and_rollback(self):
        front, side, entry = sample_data()
        report = workflow.estimate_wand_fundamental(front, side)
        entries = {"front123": entry, "side456": entry}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            session = root / "sessions/test"
            session.mkdir(parents=True)
            roles_path = root / "camera_roles.json"
            roles_path.write_text('{"front":"old","side":"rig"}', encoding="utf-8")
            before = roles_path.read_bytes()
            original_write = workflow.atomic_write

            def failing_write(file, data):
                if Path(file) == root / "extrinsic/fundamental.json":
                    raise OSError("simulated disk failure")
                original_write(file, data)

            with patch.object(workflow, "atomic_write", side_effect=failing_write):
                with self.assertRaises(OSError):
                    workflow.publish_calibration(root, session, tuple(entries), entries, report,
                                                 {"cf": front, "cs": side})
            self.assertEqual(roles_path.read_bytes(), before)
            self.assertEqual(list(root.glob("Intrinsics/**/*.json")), [])
            view = np.full((40, 60, 3), 90, np.uint8)
            workflow.publish_calibration(root, session, tuple(entries), entries, report,
                                         {"cf": front, "cs": side}, {"cf": view, "cs": view})
            self.assertEqual({p.name for p in (root / "extrinsic").glob("*.jpg")}, {"reference_cf.jpg", "reference_cs.jpg"})
            self.assertEqual((session / "previous_calibration/camera_roles.json").read_bytes(), before)
            from Src.calibration import calib_store
            with patch.multiple(calib_store, ROLES_JSON=str(roles_path),
                                INTRINSIC_DIR=str(root / "Intrinsics"),
                                FUNDAMENTAL_JSON=str(root / "extrinsic/fundamental.json")):
                calibration, reason = calib_store.load_stereo_calibration()
                self.assertIsNone(reason)
                np.testing.assert_allclose(calibration["F"], report["F"])
                self.assertEqual(calibration["front"], "front123")


class IntrinsicOnlyTests(unittest.TestCase):
    def test_publish_intrinsics_keeps_extrinsic_and_backs_up_roles(self):
        _, _, entry = sample_data()
        entries = {"front123": entry, "side456": entry}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            session = root / "sessions/test"
            session.mkdir(parents=True)
            (root / "camera_roles.json").write_text('{"front":"old","side":"rig"}', encoding="utf-8")
            fundamental = root / "extrinsic/fundamental.json"
            fundamental.parent.mkdir(parents=True)
            fundamental.write_text('{"F": "unchanged"}', encoding="utf-8")
            workflow.publish_intrinsics(root, session, ("front123", "side456"), entries, "2026-10-14T00:00:00")
            roles = json.loads((root / "camera_roles.json").read_text(encoding="utf-8"))
            self.assertEqual((roles["front"], roles["side"]), ("front123", "side456"))
            # Only the day folder holds intrinsics; nothing is written at Intrinsics/ top level.
            self.assertFalse((root / "Intrinsics/intrinsics_all.json").exists())
            day = root / "Intrinsics" / ("Intrinsic_" + datetime.now().strftime("%Y%m%d"))
            stored = json.loads((day / "Intrinsics_all.json").read_text(encoding="utf-8"))
            self.assertEqual(set(stored), {"front123_CF", "side456_CS"})
            self.assertEqual(stored["front123_CF"]["serial_number"], "front123")
            self.assertEqual(fundamental.read_text(encoding="utf-8"), '{"F": "unchanged"}')
            self.assertTrue((session / "previous_calibration/camera_roles.json").exists())


class GuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import Src.calibration.calibrate as calibrate
        # The camera SDK is mocked; these tests exercise Qt/OpenCV and lifecycle,
        # not physical cameras or the vendor's native DLL loader.
        sdk_patch = patch.dict(sys.modules, {"PySpin": MagicMock()})
        sdk_patch.start()
        cls.addClassCleanup(sdk_patch.stop)
        import Src.calibration.calib as calib
        cls.gui = calibrate
        cls.app = QApplication.instance() or QApplication([])

    def test_point_mapping_zoom_and_undo(self):
        from PyQt5.QtCore import Qt, QPointF
        from PyQt5.QtTest import QTest
        view = self.gui.PointView()
        view.resize(600, 400)
        view.show()
        points = []
        view.set_image(np.zeros((960, 1280, 3), dtype=np.uint8), points, True)
        self.app.processEvents()
        for target in (QPointF(200, 200), QPointF(400, 400)):
            view.scale(1.2, 1.2)
            position = view.mapFromScene(target)
            QTest.mouseClick(view.viewport(), Qt.LeftButton, pos=position)
            np.testing.assert_allclose(points[-1], [target.x(), target.y()], atol=3)
        QTest.mouseClick(view.viewport(), Qt.RightButton, pos=view.mapFromScene(QPointF(400, 400)))
        self.assertEqual(len(points), 1)
        view.close()

    def test_existing_intrinsics_to_publication_and_cancel(self):
        front, side, entry = sample_data()
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(self.gui.CalibrationWindow, "scan_cameras"), \
                 patch.object(self.gui.calib_store, "CALIB_DIR", directory), \
                 patch.object(self.gui.calib_store, "find_intrinsic",
                              side_effect=lambda sn, hand=None, view=None: entry if sn in ("F", "S") else None):
                window = self.gui.CalibrationWindow()
                failures = []
                window.fail = failures.append
                window.front_combo.setCurrentText("F")
                window.side_combo.setCurrentText("S")
                window.reuse.setChecked(True)
                window.start_session()
                self.assertEqual(window.state, "capture")
                window.cancel()
                self.assertFalse((Path(directory) / "camera_roles.json").exists())
                window.start_session()
                window.names = list(front)
                image = np.zeros((960, 1280, 3), dtype=np.uint8)
                for name in window.names:
                    for role in ("cf", "cs"):
                        self.gui.write_image(window.session / role / name, image)
                with self.assertRaises(ValueError):
                    window.check_image_size(image[:500], "cf")
                window.points = {"cf": front, "cs": side}
                window.begin_annotation()
                # These cameras look the same way (8 degrees apart), which no front / side pair does.
                for answer, state in ((self.gui.QMessageBox.No, "annotate"), (self.gui.QMessageBox.Yes, "done")):
                    with patch.object(self.gui.QMessageBox, "question", return_value=answer) as question:
                        window.calculate_extrinsic()
                        deadline = time.monotonic() + 10
                        while window.job is not None and time.monotonic() < deadline:
                            self.app.processEvents()
                            time.sleep(0.01)
                    self.assertIsNone(window.job)
                    self.assertIn("夾角 8°", question.call_args[0][2])
                    self.assertEqual(failures, [])
                    self.assertEqual(window.state, state)
                    self.assertEqual((Path(directory) / "extrinsic/fundamental.json").exists(), state == "done")
                report = json.loads((window.session / "report.json").read_text(encoding="utf-8"))
                self.assertEqual(report["front"], "F")
                self.assertTrue((Path(directory) / "extrinsic/fundamental.json").exists())
                window.close()

    def test_extrinsic_choice_changes_the_steps_and_opens_the_wood_frame_window(self):
        import Src.calibration.calibrate_wood_frame as wood
        _, _, entry = sample_data()
        opened = []

        class Window(wood.WoodFrameWindow):
            def start_session(window):
                opened.append(([window.serials[r].text() for r in wood.ROLES],
                               [window.combos[r].currentText() for r in wood.ROLES],
                               [window.entries[window.combos[r].currentText()]["serial_number"] for r in wood.ROLES]))

        with tempfile.TemporaryDirectory() as directory:
            with patch.object(self.gui.CalibrationWindow, "scan_cameras"), \
                 patch.object(self.gui.calib_store, "CALIB_DIR", directory), \
                 patch.object(wood, "WoodFrameWindow", Window), \
                 patch.object(self.gui.calib_store, "find_intrinsic", side_effect=lambda sn, hand=None, view=None: entry):
                window = self.gui.CalibrationWindow("wood_frame")
                self.assertEqual(window.extrinsic_combo.currentData(), "wood_frame")
                self.assertEqual(window.step_label.text(), "1 設定 → 2 正面內參 → 3 側面內參 → 4 木框外參（另開視窗）")
                window.front_combo.setCurrentText("F")
                window.side_combo.setCurrentText("S")
                window.reuse.setChecked(True)
                self.assertEqual(window.step_label.text(), "1 設定 → 2 木框外參（另開視窗）")
                window.start_session()
                self.assertEqual(opened, [(["F", "S"], ["F_CF", "S_CS"], ["F", "S"])])
                self.assertEqual(window.state, "setup")     # the wood-frame window has its own session
                self.assertFalse((Path(directory) / "sessions").exists())
                with self.assertRaisesRegex(ValueError, "已經開啟"):
                    window.start_session()
                window.wood_frame.close()
                window.extrinsic_combo.setCurrentIndex(window.extrinsic_combo.findData("none"))
                with self.assertRaisesRegex(ValueError, "沒有要做的事"):
                    window.start_session()
                # After fresh intrinsics the same window follows by itself, with the new values published.
                window.reuse.setChecked(False)
                window.extrinsic_combo.setCurrentIndex(window.extrinsic_combo.findData("wood_frame"))
                window.roles, window.entries = ("F", "S"), {"F": entry, "S": entry}
                window.session = Path(directory) / "sessions" / "run"
                window.finish_intrinsics()
                self.assertEqual((window.state, len(opened)), ("done", 2))
                self.assertTrue(list(Path(directory).glob("Intrinsics/*/Intrinsics_all.json")))
                window.wood_frame.close()
                window.close()

    def test_intrinsics_that_fail_the_check_are_not_accepted(self):
        import Src.calibration.calib as calib
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(self.gui.CalibrationWindow, "scan_cameras"), \
                 patch.object(self.gui.calib_store, "CALIB_DIR", directory), \
                 patch.object(calib, "list_cameras", return_value=[]):
                window = self.gui.CalibrationWindow()
                window.roles, window.state = ("F", "S"), "intrinsic_0"
                window.panel = calib.CalibWindow()
                window.panel.image_size, window.panel.captured_count = (1920, 1080), 20
                window.panel.spn_focal.setValue(50.)     # 8532 px, but the board gave 10926 px (2026-12-10)
                K = np.array([[10926., 0, 960], [0, 10926., 540], [0, 0, 1]])
                with self.assertRaisesRegex(ValueError, "不合格"):
                    window.intrinsic_finished((.12, K, np.zeros((1, 5)), np.full(20, .1), np.linspace(0, 40, 20)))
                self.assertEqual(window.entries, {})
                window.panel.close()
                window.panel = None
                window.state = "setup"
                window.close()

    def test_both_intrinsics_are_staged_before_publication(self):
        import Src.calibration.calib as calib
        from unittest.mock import Mock
        camera = Mock()
        camera.get_grayscale_image.return_value = (False, None)
        _, _, entry = sample_data()
        K = np.asarray(entry["intrinsic_matrix"])
        obj = np.zeros((8*11, 3), np.float32)
        obj[:, :2] = np.mgrid[0:8, 0:11].T.reshape(-1, 2) * 10
        rng = np.random.RandomState(8)
        objects, images = [], []
        for _ in range(15):
            rotation = rng.uniform(-0.5, 0.5, 3)
            translation = rng.uniform([-150, -100, 400], [50, 50, 800])
            corners = cv2.projectPoints(obj, rotation, translation, K, np.zeros(5))[0]
            objects.append(obj.copy())
            images.append(corners)
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(self.gui.CalibrationWindow, "scan_cameras"), \
                 patch.object(self.gui.calib_store, "CALIB_DIR", directory), \
                 patch.object(calib, "list_cameras", return_value=[("F", "test"), ("S", "test")]), \
                 patch.object(calib, "FlirCameraSystem", return_value=camera):
                window = self.gui.CalibrationWindow()
                failures = []
                window.fail = failures.append
                window.front_combo.setCurrentText("F")
                window.side_combo.setCurrentText("S")
                window.start_session()
                for index, serial in enumerate(("F", "S")):
                    self.assertEqual(window.state, "intrinsic_{}".format(index))
                    window.panel.image_size = (1280, 960)
                    window.panel.objpoints = objects.copy()
                    window.panel.imgpoints = images.copy()
                    window.panel.captured_count = 15
                    window.calculate_intrinsic()
                    deadline = time.monotonic() + 10
                    while window.job is not None and time.monotonic() < deadline:
                        self.app.processEvents()
                        time.sleep(0.01)
                    self.assertIsNone(window.job)
                    self.assertEqual(failures, [])
                    self.assertIn(serial, window.entries)
                    # No npz any more; per-image quality lives in the entry.
                    self.assertEqual(list(window.session.rglob("*.npz")), [])
                    self.assertEqual(len(window.entries[serial]["per_image_rms"]), 15)
                    self.assertEqual(window.entries[serial]["view"], "CF" if serial == "F" else "CS")
                    self.assertEqual(list(Path(directory).glob("Intrinsics/**/*.json")), [])
                self.assertEqual(window.state, "capture")
                self.assertEqual(camera.release.call_count, 2)
                window.close()


if __name__ == "__main__":
    unittest.main()

"""Was a camera turned or moved since its calibration? Synthetic backgrounds only."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from Src.calibration.camera_position import (background_picture, check_cameras, compare_pictures,
    copy_reference_pictures, reference_pictures, save_with_pictures, turned_rig)

WIDTH, HEIGHT = 1280, 720


def picture(seed, width=WIDTH, height=HEIGHT):
    """A background with plenty of distinct corners."""
    rng = np.random.default_rng(seed)
    image = np.full((height, width, 3), 110, np.uint8)
    for _ in range(900):
        x, y = rng.integers(0, width), rng.integers(0, height)
        w, h = rng.integers(8, 60, 2)
        colour = tuple(int(v) for v in rng.integers(0, 256, 3))
        cv2.rectangle(image, (int(x), int(y)), (int(x + w), int(y + h)), colour, -1)
    return cv2.GaussianBlur(image, (0, 0), .8)


class CameraPositionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.K = np.array([[1100., 0., 640.], [0., 1100., 360.], [0., 0., 1.]])
        cls.camera = {"intrinsic_matrix": cls.K.tolist(), "distortion_coefficients": [0.] * 5,
                      "image_size": [WIDTH, HEIGHT]}
        # A larger scene, so that a turned camera sees new background at the edge.
        cls.wide = picture(3, WIDTH + 400, HEIGHT + 400)
        shift = np.array([[1., 0., -200.], [0., 1., -200.], [0., 0., 1.]])
        cls.shift = shift
        cls.before = cv2.warpPerspective(cls.wide, shift, (WIDTH, HEIGHT))

    def turned(self, R, seed=0):
        H = self.K @ R @ np.linalg.inv(self.K) @ self.shift
        image = cv2.warpPerspective(self.wide, H, (WIDTH, HEIGHT))
        noise = np.random.default_rng(seed).normal(0., 3., image.shape)
        return np.clip(image + noise, 0, 255).astype(np.uint8)

    def test_same_position_despite_noise_and_a_person_in_the_picture(self):
        after = self.turned(np.eye(3))
        cv2.rectangle(after, (500, 150), (700, 700), (200, 180, 160), -1)
        result = compare_pictures(self.before, after, self.camera)
        self.assertEqual(result["status"], "same", result)
        self.assertLess(result["shift_px"], .5)

    def test_turn_is_measured_and_its_direction_is_right(self):
        R = cv2.Rodrigues(np.radians([1.2, -3.1, .6]))[0]
        result = compare_pictures(self.before, self.turned(R), self.camera)
        self.assertEqual(result["status"], "turned", result)
        np.testing.assert_allclose(result["R"], R, atol=2e-4)          # X_after = R @ X_before
        self.assertAlmostEqual(result["turn_deg"], np.linalg.norm([1.2, -3.1, .6]), delta=.02)
        ahead = self.K @ R @ np.array([0., 0., 1.])
        np.testing.assert_allclose(result["centre_shift_px"], ahead[:2] / ahead[2] - [640., 360.], atol=.5)

    def test_carried_camera_shows_parallax_and_is_not_called_a_turn(self):
        # A wall on the right, a third of the picture, is near: it moves more than the far rest.
        edge = WIDTH * 2 // 3
        after = cv2.warpAffine(self.before, np.float32([[1, 0, -15], [0, 1, 0]]), (WIDTH, HEIGHT))
        near = cv2.warpAffine(self.before, np.float32([[1, 0, -90], [0, 1, 12]]), (WIDTH, HEIGHT))
        after[:, edge:] = near[:, edge:]
        result = compare_pictures(self.before, after, self.camera)
        self.assertEqual(result["status"], "moved", result)
        self.assertIn("換了位置", result["note"])

    def test_other_place_is_moved_and_a_dark_picture_decides_nothing(self):
        self.assertEqual(compare_pictures(self.before, picture(77), self.camera)["status"], "moved")
        dark = compare_pictures(self.before, np.zeros_like(self.before), self.camera)
        self.assertEqual(dark["status"], "unknown")
        self.assertIsNone(dark["turn_deg"])
        smaller = compare_pictures(self.before, self.before[:-4], self.camera)
        self.assertEqual(smaller["status"], "unknown")
        self.assertIn("尺寸", smaller["note"])

    def test_background_picture_leaves_the_moving_person_out(self):
        frames = []
        for i in range(9):
            frame = self.before.copy()
            cv2.rectangle(frame, (100 + 120 * i, 200), (180 + 120 * i, 600), (0, 0, 255), -1)
            frames.append(frame)
        np.testing.assert_array_equal(background_picture(frames), self.before)
        self.assertIs(background_picture(self.before), self.before)      # one picture, not a list of its rows
        with self.assertRaisesRegex(ValueError, "可讀取"):
            background_picture([])

    def rig(self):
        from Src.calibration.wood_frame import _world_pose, frame_scene, wood_frame_target
        R = cv2.Rodrigues(np.array([.01, -1.4, .02]))[0]
        t = np.array([15000., 300., 14000.])
        frame_R, frame_t = np.diag([1., -1., -1.]), np.array([0., 900., 20000.])
        poses = {"cf": (frame_R, frame_t), "cs": (R @ frame_R, R @ frame_t + t)}
        scene = frame_scene(R, t, frame_R, frame_t, wood_frame_target())
        return {"R_cs_from_cf": R.tolist(), "t_cs_from_cf_mm": t.tolist(), "warnings": [],
                "intrinsics": {"cf": self.camera, "cs": self.camera},
                "world": {"cameras": {role: _world_pose({"R": A, "t": b, "rms_px": .1, "min_depth_mm": 900.})
                                      for role, (A, b) in poses.items()}},
                "fit": {"scene": {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in scene.items()}}}

    def test_rig_follows_turned_cameras_and_refuses_moved_ones(self):
        rig = self.rig()
        turn = {"cf": cv2.Rodrigues(np.radians([.5, -1., .2]))[0], "cs": cv2.Rodrigues(np.radians([-1., 4., .3]))[0]}
        checks = {role: {"status": "turned", "R": R.tolist(), "turn_deg": 2., "shift_px": 30., "points": 100, "fit_px": .5}
                  for role, R in turn.items()}
        new = turned_rig(rig, checks)
        point = np.array([300., -500., 19000.])                 # in the old front camera's axes
        side = np.array(rig["R_cs_from_cf"]) @ point + rig["t_cs_from_cf_mm"]
        np.testing.assert_allclose(np.array(new["R_cs_from_cf"]) @ (turn["cf"] @ point) + new["t_cs_from_cf_mm"],
                                   turn["cs"] @ side, atol=1e-6)
        for role in ("cf", "cs"):
            pose = new["world"]["cameras"][role]
            np.testing.assert_allclose(np.array(pose["T_camera_from_world_mm"]) @ pose["T_world_from_camera_mm"],
                                       np.eye(4), atol=1e-9)
        # The world still links both cameras, and the vertical followed the front camera.
        a, b = (np.array(new["world"]["cameras"][role]["T_camera_from_world_mm"]) for role in ("cf", "cs"))
        np.testing.assert_allclose((b @ np.linalg.inv(a))[:3, :3], new["R_cs_from_cf"], atol=1e-9)
        np.testing.assert_allclose(new["fit"]["scene"]["up"], turn["cf"] @ rig["fit"]["scene"]["up"], atol=1e-9)
        self.assertIn("已依固定背景修正", new["warnings"][-1])
        self.assertEqual(rig["warnings"], [])                   # the given rig is untouched
        self.assertAlmostEqual(np.linalg.norm(new["t_cs_from_cf_mm"]), np.linalg.norm(rig["t_cs_from_cf_mm"]))
        checks["cs"]["status"] = "moved"
        with self.assertRaisesRegex(ValueError, "重新校正"):
            turned_rig(rig, checks)
        with self.assertRaisesRegex(ValueError, "重新校正"):
            turned_rig(rig, {"cf": {"status": "same", "R": np.eye(3).tolist()}})

    def test_reference_pictures_beside_the_file_its_original_or_the_photo_pair(self):
        with tempfile.TemporaryDirectory() as folder:
            original, pitch = Path(folder) / "原始" / "stereo.json", Path(folder) / "pitch" / "calibration_pnp.json"
            pitch.parent.mkdir()
            rig = self.rig()
            self.assertEqual(reference_pictures(rig, pitch), {})
            self.assertEqual(check_cameras(rig, pitch, {"cf": self.before, "cs": self.before}), {})
            photos = {}
            for role in ("cf", "cs"):
                photos[role] = Path(folder) / (role + "_照片.png")
                cv2.imencode(".png", self.before)[1].tofile(str(photos[role]))
            rig.update(best_pair_id="7", source_pairs=[{"id": "7", "cf": {"path": str(photos["cf"])},
                                                        "cs": {"path": str(photos["cs"])}}])
            self.assertEqual(reference_pictures(rig, pitch), photos)
            self.keep(original, rig, {"cf": self.before, "cs": photos["cs"]})
            rig["snapshot_of"] = str(original)
            self.assertEqual(reference_pictures(rig, pitch)["cf"], original.parent / "reference_cf.jpg")
            R = cv2.Rodrigues(np.radians([0., 2., 0.]))[0]
            checks = check_cameras(rig, pitch, {"cf": self.before, "cs": self.turned(R)})
            self.assertEqual({role: check["status"] for role, check in checks.items()}, {"cf": "same", "cs": "turned"})

    def keep(self, path, rig, pictures):
        return save_with_pictures(path, lambda: path.write_text(json.dumps(rig), encoding="utf-8"), pictures)

    def test_a_replaced_calibration_does_not_lend_its_pictures_to_earlier_pitches(self):
        with tempfile.TemporaryDirectory() as folder:
            original, pitch = Path(folder) / "20261210" / "stereo.json", Path(folder) / "pitch" / "calibration_pnp.json"
            pitch.parent.mkdir()
            morning, views = self.rig(), {"cf": self.before, "cs": self.before}
            self.assertTrue(self.keep(original, morning, views))
            snapshot = dict(morning, snapshot_of=str(original))
            copy_reference_pictures(snapshot, original, pitch)
            self.assertEqual(sorted(p.name for p in pitch.parent.iterdir()), ["calibration_pnp_cf.jpg", "calibration_pnp_cs.jpg"])
            self.assertEqual(reference_pictures(snapshot, pitch)["cs"], pitch.with_name("calibration_pnp_cs.jpg"))
            for copied in list(pitch.parent.iterdir()):         # a recording of before the views were copied
                copied.unlink()
            self.assertEqual(reference_pictures(snapshot, pitch)["cs"], original.with_name("reference_cs.jpg"))
            moved = dict(morning, t_cs_from_cf_mm=[15400., 300., 14000.])
            other = picture(77)
            self.assertTrue(self.keep(original, moved, {"cf": other, "cs": other}))
            self.assertEqual(reference_pictures(snapshot, pitch), {})
            self.assertEqual(check_cameras(moved, original, {"cf": other, "cs": other})["cf"]["status"], "same")

    def test_each_file_of_a_folder_has_its_own_pictures(self):
        with tempfile.TemporaryDirectory() as folder:
            first, second = Path(folder) / "stereo.json", Path(folder) / "stereo_2.json"
            other = picture(77)
            self.keep(first, self.rig(), {"cf": self.before, "cs": self.before})
            self.keep(second, self.rig(), {"cf": other, "cs": other})
            self.assertEqual(reference_pictures(self.rig(), second)["cf"], second.with_name("stereo_2_cf.jpg"))
            checks = check_cameras(self.rig(), first, {"cf": self.before, "cs": other})
            self.assertEqual({role: check["status"] for role, check in checks.items()}, {"cf": "same", "cs": "moved"})
            # The photos are gone: never the earlier views beside the new calibration.
            self.assertFalse(self.keep(first, self.rig(), {"cf": Path(folder) / "none.png", "cs": other}))
            self.assertEqual(reference_pictures(self.rig(), first), {})
            # The file cannot be written: the earlier calibration stays, and so do its views.
            before = {p.name: p.read_bytes() for p in Path(folder).iterdir()}
            with self.assertRaisesRegex(OSError, "disk full"):
                save_with_pictures(second, Mock(side_effect=OSError("disk full")), {"cf": self.before, "cs": self.before})
            self.assertEqual({p.name: p.read_bytes() for p in Path(folder).iterdir()}, before)
            self.assertEqual(len(reference_pictures(self.rig(), second)), 2)

    def test_a_corrected_calibration_never_uses_the_photos_it_was_made_from(self):
        with tempfile.TemporaryDirectory() as folder:
            photo = Path(folder) / "photo.png"
            cv2.imencode(".png", self.before)[1].tofile(str(photo))
            rig = dict(self.rig(), best_pair_id="7", source_pairs=[{"id": "7", **{r: {"path": str(photo)} for r in ("cf", "cs")}}])
            self.assertEqual(len(reference_pictures(rig, Path(folder) / "calibration_pnp.json")), 2)
            rig["camera_turns_corrected"] = {"cs": {"turn_deg": 4.}}
            self.assertEqual(reference_pictures(rig, Path(folder) / "calibration_pnp_turned.json"), {})


if __name__ == "__main__":
    unittest.main()

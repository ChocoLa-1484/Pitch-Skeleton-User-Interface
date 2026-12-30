"""Synthetic ground-truth checks for paired wood-frame PnP and persisted rigs."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from Src.calibration.chessboard_cross.chessboard_extrinsic import load_rig
from Src.calibration import wood_frame
from Src.calibration.environment_check import check_environment, verdict
from Src.calibration.wood_frame import (_height_doubt, cameras_up, corrected_points, faces_angle, fit_frame_pairs,
    fit_still_frame_rig, fit_wood_frame_rig, frame_scene, load_wood_frame_rig, outdated_target, rectangle_target,
    save_wood_frame_rig, validate_target, wood_frame_target)


class WoodFrameTests(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(1)
        self.K = np.array([[1400., 0, 960.], [0, 1380., 542.], [0, 0, 1.]])
        self.cameras = {role: {"intrinsic_matrix": self.K.tolist(),
                              "distortion_coefficients": [.005, -.002, 0., 0., 0.],
                              "image_size": [1920, 1084]} for role in ("cf", "cs")}
        self.target = rectangle_target(600., 800., 3.)
        self.R = cv2.Rodrigues(np.array([.01, -.17, .025]))[0]
        self.t = np.array([780., 20., 70.])
        self.pairs, self.truth = self.make_pairs(self.target)

    def make_pairs(self, target, count=8, noise=0., base=None):
        ids, xyz = validate_target(target)
        # Rotate the XZ rectangle to face the cameras, then vary its tilt.
        if base is None:
            base = cv2.Rodrigues(np.array([np.pi / 2, 0., 0.]))[0]
        view_ids = target.get("view_point_ids", {role: ids for role in ("cf", "cs")})
        rng = np.random.default_rng(851)
        pairs, truth = [], {}
        for index in range(count):
            Rcf = cv2.Rodrigues(rng.uniform(-.35, .35, 3))[0] @ base
            tcf = rng.uniform([-600., 100., 2800.], [-100., 450., 4500.])
            pair = {"id": str(index)}
            truth[str(index)] = (Rcf, tcf)
            for role in ("cf", "cs"):
                R, t = (Rcf, tcf) if role == "cf" else (self.R @ Rcf, self.R @ tcf + self.t)
                role_xyz = xyz[[ids.index(i) for i in view_ids[role]]]
                pixels = cv2.projectPoints(role_xyz, cv2.Rodrigues(R)[0], t, self.K,
                                           np.array(self.cameras[role]["distortion_coefficients"]))[0].reshape(-1, 2)
                pixels += rng.normal(0., noise, pixels.shape)
                pair[role] = {"image_size": [1920, 1084],
                              "points": dict(zip(view_ids[role], pixels.tolist())),
                              "path": f"{role}/{index}.png"}
            pairs.append(pair)
        return pairs, truth

    def test_recovers_stereo_and_same_pair_world_despite_moving_frame(self):
        original = copy.deepcopy((self.cameras, self.target, self.pairs))
        rig = fit_wood_frame_rig(self.cameras, self.target, self.pairs)
        np.testing.assert_allclose(rig["R_cs_from_cf"], self.R, atol=1e-6)
        np.testing.assert_allclose(rig["t_cs_from_cf_mm"], self.t, atol=.01)
        Rcf, tcf = self.truth[rig["best_pair_id"]]
        pose = rig["world"]["cameras"]["cf"]
        np.testing.assert_allclose(pose["R_camera_from_world"], Rcf, atol=1e-6)
        np.testing.assert_allclose(pose["t_camera_from_world_mm"], tcf, atol=.01)
        self.assertEqual(rig["fit"]["support_pairs"], len(self.pairs))
        self.assertLess(rig["fit"]["other_pairs_median_rms_px"], .001)
        self.assertEqual(original, (self.cameras, self.target, self.pairs))

    def test_consensus_rejects_mismatched_pair_even_if_individual_pnp_is_perfect(self):
        pairs = copy.deepcopy(self.pairs)
        pairs[0]["cs"] = copy.deepcopy(pairs[1]["cs"])
        rig = fit_wood_frame_rig(self.cameras, self.target, pairs)
        self.assertNotEqual(rig["best_pair_id"], "0")
        self.assertIn("0", rig["rejected_pairs"])
        np.testing.assert_allclose(rig["t_cs_from_cf_mm"], self.t, atol=.01)
        bad = next(d for d in rig["candidate_diagnostics"] if d["id"] == "0")
        self.assertLess(bad["cameras"]["cs"]["rms_px"], .001)
        self.assertGreater(bad["cross_projection_rms_px"], 9.)

    def test_noise_and_general_nonplanar_points(self):
        target = copy.deepcopy(self.target)
        target["points"] += [{"id": "P5", "xyz_mm": [180., 200., 300.]},
                             {"id": "P6", "xyz_mm": [420., 120., 500.]}]
        pairs, _ = self.make_pairs(target, noise=.12)
        rig = fit_wood_frame_rig(self.cameras, target, pairs)
        np.testing.assert_allclose(rig["R_cs_from_cf"], self.R, atol=.003)
        np.testing.assert_allclose(rig["t_cs_from_cf_mm"], self.t, atol=8.)
        self.assertFalse(rig["candidate_diagnostics"][0]["cameras"]["cf"]["planar"])

    def test_json_roundtrip_existing_loader_and_corruption_rejection(self):
        rig = fit_wood_frame_rig(self.cameras, self.target, self.pairs)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "木框" / "stereo.json"
            save_wood_frame_rig(path, rig)
            self.assertEqual(load_wood_frame_rig(path), rig)
            self.assertEqual(load_rig(path)["method"], "pnp")
            bad = copy.deepcopy(rig)
            bad["world"]["cameras"]["cf"]["t_camera_from_world_mm"][0] += 10
            before = path.read_bytes()
            with self.assertRaisesRegex(ValueError, "世界座標"):
                save_wood_frame_rig(path, bad)
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(list(path.parent.glob("*.tmp")), [])
            path.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_wood_frame_rig(path)

    def test_rejects_nonfinite_out_of_image_missing_id_and_size_mismatch(self):
        for change in ("nan", "outside", "id", "size", "duplicate"):
            with self.subTest(change=change):
                pairs = copy.deepcopy(self.pairs)
                view = pairs[0]["cf"]
                if change == "nan":
                    view["points"]["P1"][0] = float("nan")
                elif change == "outside":
                    view["points"]["P1"][0] = 1920.
                elif change == "id":
                    view["points"].pop("P1")
                elif change == "size":
                    view["image_size"] = [1920, 1080]
                else:
                    view["points"]["P1"] = view["points"]["P2"]
                with self.assertRaises(ValueError):
                    fit_wood_frame_rig(self.cameras, self.target, pairs)

    def test_rejects_bad_target_intrinsics_and_insufficient_pairs(self):
        with self.assertRaises(ValueError):
            rectangle_target(0., 10., 3.)
        self.assertEqual(rectangle_target(10., 20., .3)["points"][0]["xyz_mm"], [0., .3, 0.])
        for values in ([{"id": str(i), "xyz_mm": [i, 0, 0]} for i in range(4)],
                       [{"id": "x", "xyz_mm": [i, i % 2, 0]} for i in range(4)]):
            with self.assertRaises(ValueError):
                validate_target({"schema": "wood_frame_target_v1", "units": "mm", "points": values})
        cameras = copy.deepcopy(self.cameras)
        cameras["cf"]["intrinsic_matrix"][0][0] = -1.
        with self.assertRaises(ValueError):
            fit_wood_frame_rig(cameras, self.target, self.pairs)
        with self.assertRaises(ValueError):
            fit_wood_frame_rig(self.cameras, self.target, self.pairs[:2])

    def test_inconsistent_camera_poses_do_not_get_a_plausible_best_pair(self):
        pairs = copy.deepcopy(self.pairs[:5])
        for index, pair in enumerate(pairs):
            pair["cs"] = copy.deepcopy(self.pairs[(index + 2) % len(self.pairs)]["cs"])
        with self.assertRaisesRegex(ValueError, "一致"):
            fit_wood_frame_rig(self.cameras, self.target, pairs)

    def fixed_frame_setup(self, noise=0.):
        self.target = wood_frame_target()
        self.R = cv2.Rodrigues(np.array([.01, 1.05, -.02]))[0]
        self.t = np.array([0., 0., 3300.]) - self.R @ np.array([0., 0., 3300.])
        base = cv2.Rodrigues(np.array([0., -.25, 0.]))[0]
        self.pairs, self.truth = self.make_pairs(self.target, count=15, noise=noise, base=base)

    def test_fixed_geometry_includes_thickness_once(self):
        target = wood_frame_target()
        self.assertEqual(target["view_point_ids"], {"cf": ["F1", "F2", "F3", "F4"],
                                                    "cs": ["S1", "S2", "S3", "S4"]})
        np.testing.assert_array_equal(validate_target(target)[1],
            [[0, 232, 0], [232, 232, 0], [232, 0, 0], [0, 0, 0],
             [363, 232, -106], [363, 232, -338], [363, 0, -338], [363, 0, -106]])
        self.assertEqual(target["metadata"]["measurement_input_units"], "cm")
        target["points"][0]["xyz_mm"][0] = -999.
        self.assertEqual(wood_frame_target()["points"][0]["xyz_mm"][0], 0.)

    def test_different_planar_faces_recover_one_shared_world_and_rig(self):
        self.fixed_frame_setup()
        rig = fit_wood_frame_rig(self.cameras, self.target, self.pairs)
        np.testing.assert_allclose(rig["R_cs_from_cf"], self.R, atol=1e-6)
        np.testing.assert_allclose(rig["t_cs_from_cf_mm"], self.t, atol=.01)
        Rcf, tcf = self.truth[rig["best_pair_id"]]
        for role, R, t in (("cf", Rcf, tcf), ("cs", self.R @ Rcf, self.R @ tcf + self.t)):
            pose = rig["world"]["cameras"][role]
            np.testing.assert_allclose(pose["R_camera_from_world"], R, atol=1e-6)
            np.testing.assert_allclose(pose["t_camera_from_world_mm"], t, atol=.01)
        self.assertTrue(all(d["cameras"][role]["planar"] for d in rig["candidate_diagnostics"]
                            for role in ("cf", "cs")))
        self.assertEqual(rig["fit"]["support_pairs"], 15)

    def test_fixed_faces_noise_consensus_and_bad_pair(self):
        self.fixed_frame_setup(noise=.08)
        self.pairs[0]["cs"] = copy.deepcopy(self.pairs[1]["cs"])
        rig = fit_wood_frame_rig(self.cameras, self.target, self.pairs)
        self.assertIn("0", rig["rejected_pairs"])
        self.assertNotEqual(rig["best_pair_id"], "0")
        np.testing.assert_allclose(rig["R_cs_from_cf"], self.R, atol=.006)
        np.testing.assert_allclose(rig["t_cs_from_cf_mm"], self.t, atol=18.)
        self.assertLess(rig["fit"]["other_pairs_median_rms_px"], 2.)

    def test_role_specific_ids_cannot_be_swapped_or_undefined(self):
        self.fixed_frame_setup()
        self.pairs[0]["cf"]["points"] = copy.deepcopy(self.pairs[0]["cs"]["points"])
        with self.assertRaisesRegex(ValueError, "ID"):
            fit_wood_frame_rig(self.cameras, self.target, self.pairs)
        self.target["view_point_ids"]["cs"][0] = "unknown"
        with self.assertRaisesRegex(ValueError, "ID"):
            validate_target(self.target)

    def test_planar_branches_are_selected_by_consensus_not_solver_order(self):
        self.fixed_frame_setup()
        solver = wood_frame._poses
        branch_counts = []
        def reversed_branches(*args):
            solutions, planar = solver(*args)
            branch_counts.append(len(solutions))
            return list(reversed(solutions)), planar
        with patch.object(wood_frame, "_poses", side_effect=reversed_branches):
            rig = fit_wood_frame_rig(self.cameras, self.target, self.pairs)
        self.assertGreater(max(branch_counts), 1)
        np.testing.assert_allclose(rig["R_cs_from_cf"], self.R, atol=1e-6)
        np.testing.assert_allclose(rig["t_cs_from_cf_mm"], self.t, atol=.01)

    def repeated_pose(self, distance, tilt):
        ids, xyz = validate_target(self.target)
        Rcf = cv2.Rodrigues(np.array([np.pi / 2 + tilt, 0., 0.]))[0]
        tcf = np.array([0., 0., distance]) - Rcf @ xyz.mean(axis=0)
        pair = {}
        for role in ("cf", "cs"):
            R, t = (Rcf, tcf) if role == "cf" else (self.R @ Rcf, self.R @ tcf + self.t)
            pixels = cv2.projectPoints(xyz, cv2.Rodrigues(R)[0], t, self.K,
                np.array(self.cameras[role]["distortion_coefficients"]))[0].reshape(-1, 2)
            pair[role] = {"image_size": [1920, 1084], "points": dict(zip(ids, pixels.tolist()))}
        return [dict(copy.deepcopy(pair), id=str(i)) for i in range(3)]

    def test_weak_perspective_repeated_pose_does_not_silently_choose_mirror_rig(self):
        pairs = self.repeated_pose(distance=12000., tilt=.1)
        with self.assertRaisesRegex(ValueError, "無法區分"):
            fit_wood_frame_rig(self.cameras, self.target, pairs)

    def test_exact_frontoparallel_target_still_solves_and_warns_about_diversity(self):
        pairs = self.repeated_pose(distance=4000., tilt=0.)
        rig = fit_wood_frame_rig(self.cameras, self.target, pairs)
        np.testing.assert_allclose(rig["t_cs_from_cf_mm"], self.t, atol=.01)
        self.assertTrue(any("8°" in warning for warning in rig["warnings"]))

    def test_target_saved_before_the_side_board_was_corrected_is_recognised(self):
        old = wood_frame_target()
        for point, xyz in zip(old["points"][4:], ([363, 232, 106], [363, 232, 338], [363, 0, 338], [363, 0, 106])):
            point["xyz_mm"] = xyz
        self.assertEqual(outdated_target(old), "side")
        self.assertIsNone(outdated_target(wood_frame_target()))
        # The marker's canonical corners were stored as S1..S4; they are S4, S1, S2, S3.
        detected = {"S1": [1., 1.], "S2": [2., 2.], "S3": [3., 3.], "S4": [4., 4.]}
        front = {"F1": [9., 9.]}
        self.assertEqual(corrected_points({**front, **detected}, detected, "side"),
                         {**front, "S4": [1., 1.], "S1": [2., 2.], "S2": [3., 3.], "S3": [4., 4.]})
        by_hand = {**detected, "S2": [2., 3.]}          # the labels on the frame were followed
        self.assertEqual(corrected_points(by_hand, detected, "side"), by_hand)
        self.assertEqual(corrected_points(front, {}, "side"), front)
        self.assertEqual(corrected_points({**front, **detected}, detected, "paper"), {})
        for point, xyz in zip(old["points"][4:], ([403, 320, 30], [403, 320, 270], [403, 80, 270], [403, 80, 30])):
            point["xyz_mm"] = xyz
        self.assertEqual(outdated_target(old), "paper")

    def test_faces_angle_turns_the_side_board_about_its_middle(self):
        for angle in (90., 87., 95.):
            target = wood_frame_target(angle)
            self.assertAlmostEqual(faces_angle(target), angle, places=6)
            side = validate_target(target)[1][4:]
            np.testing.assert_allclose(side.mean(axis=0), [363., 116., -222.], atol=1e-9)
        with self.assertRaisesRegex(ValueError, "夾角"):
            wood_frame_target(20.)


class BullpenSetUpTests(unittest.TestCase):
    """Cameras as on 2026-12-10: 50 mm lens 21.5 m in front, 8 mm lens 3 m beside the frame."""

    def setUp(self):
        cv2.setNumThreads(1)
        self.cameras = {"cf": {"intrinsic_matrix": [[8533., 0., 959.5], [0., 8533., 539.5], [0., 0., 1.]],
                               "distortion_coefficients": [0.] * 5, "image_size": [1920, 1080]},
                        "cs": {"intrinsic_matrix": [[1411.7, 0., 952.5], [0., 1411.7, 569.], [0., 0., 1.]],
                               "distortion_coefficients": [-.175, .11, .0022, -.0009, 0.], "image_size": [1920, 1080]}}
        self.R = cv2.Rodrigues(np.array([0., np.radians(80.), 0.]))[0]
        self.centre = np.array([3184., 60., 21519.])
        self.t = -self.R @ self.centre
        self.rng = np.random.default_rng(5)

    def pair(self, name, target, R, t, noise):
        ids, xyz = validate_target(target)
        views = {"id": name}
        for role, (A, b) in (("cf", (R, t)), ("cs", (self.R @ R, self.R @ t + self.t))):
            names = target["view_point_ids"][role]
            points = xyz[[ids.index(i) for i in names]]
            if np.min((points @ A.T + b)[:, 2]) < 500.:
                return None
            pixels = cv2.projectPoints(points, cv2.Rodrigues(A)[0], b, np.array(self.cameras[role]["intrinsic_matrix"]),
                                       np.array(self.cameras[role]["distortion_coefficients"]))[0].reshape(-1, 2)
            pixels += self.rng.normal(0., noise, pixels.shape)
            if (np.any(pixels < 5) or np.any(pixels > [1915., 1075.])
                    or cv2.contourArea(cv2.convexHull(pixels.astype(np.float32))) < 1500.):
                return None
            views[role] = {"image_size": [1920, 1080], "points": dict(zip(names, pixels.tolist()))}
        return views

    def poses(self, target, count, tilt_deg=25., noise=.1):
        upright, pairs = np.diag([1., -1., -1.]), []        # frame X right, Y up, Z toward the front camera
        while len(pairs) < count:
            R = cv2.Rodrigues(np.radians(self.rng.uniform(-tilt_deg, tilt_deg, 3)))[0] @ upright
            t = np.array([self.rng.uniform(-900., 700.), self.rng.uniform(-200., 900.), self.rng.uniform(21000., 22300.)])
            pair = self.pair(str(len(pairs)), target, R, t, noise)
            if pair is not None:
                pairs.append(pair)
        return pairs

    def error(self, rig):
        R, t = np.asarray(rig["R_cs_from_cf"]), np.asarray(rig["t_cs_from_cf_mm"])
        return (float(np.degrees(np.linalg.norm(cv2.Rodrigues(R @ self.R.T)[0]))),
                float(np.linalg.norm(-R.T @ t - self.centre)))

    def test_all_poses_together_settle_the_rig_and_the_crooked_side_board(self):
        crooked = wood_frame_target(86.)
        pairs = self.poses(crooked, 10)
        pairs[3]["cs"] = copy.deepcopy(pairs[7]["cs"])          # one mismatched photo
        rig = fit_wood_frame_rig(self.cameras, wood_frame_target(), pairs, min_pairs=5)
        angle, shift = self.error(rig)
        self.assertLess(angle, .4)
        self.assertLess(shift, 30.)
        self.assertEqual(rig["rejected_pairs"], ["3"])
        self.assertAlmostEqual(rig["fit"]["side_board"]["faces_angle_deg"], 86., delta=.6)
        self.assertAlmostEqual(faces_angle(rig["wood_frame"]), 86., delta=.6)
        self.assertTrue(any("實際夾角" in warning for warning in rig["warnings"]))
        self.assertLess(rig["fit"]["rotation_sd_deg"], .6)
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(load_wood_frame_rig(save_wood_frame_rig(Path(folder) / "stereo.json", rig)), rig)

    def test_repeated_pose_is_refused_by_the_multi_pose_fit(self):
        R = cv2.Rodrigues(np.radians([2., 5., 0.]))[0] @ np.diag([1., -1., -1.])
        pairs = [self.pair(str(i), wood_frame_target(), R, np.array([0., 700., 21500.]), .1) for i in range(6)]
        with self.assertRaisesRegex(ValueError, "無法區分"):
            fit_wood_frame_rig(self.cameras, wood_frame_target(), pairs, min_pairs=5)

    def still(self, flipped=False, noise=.02):
        """The frame level on the ground, either way up; both cameras about 1.1 m above the ground."""
        upright = np.diag([1., -1., -1.]) if not flipped else np.diag([-1., 1., -1.])
        R = cv2.Rodrigues(np.radians([0., 6., 0.]))[0] @ upright
        lowest = 1100. - 58.                                   # image y of the marker's lower edge, mm below CF
        t = np.array([0., lowest if not flipped else lowest - 232., 21500.])
        return self.pair("still", wood_frame_target(), R, t, noise)

    def test_one_still_pose_leaves_out_cameras_below_the_ground(self):
        for flipped in (False, True):
            with self.subTest(flipped=flipped):
                rig = fit_still_frame_rig(self.cameras, wood_frame_target(), [self.still(flipped)])
                angle, shift = self.error(rig)
                self.assertLess(angle, 6.)
                self.assertLess(shift, 500.)
                scene = rig["fit"]["scene"]
                self.assertLess(abs(scene["cs_height_mm"] - 1040.), 60.)
                self.assertTrue(100. < scene["cf_height_mm"] < 2500.)
                self.assertTrue(any("不足 5 種" in warning for warning in rig["warnings"]))
                self.assertFalse(rig["independently_validated_for_measurement"])
                with tempfile.TemporaryDirectory() as folder:
                    load_wood_frame_rig(save_wood_frame_rig(Path(folder) / "stereo.json", rig))

    def test_body_joints_settle_the_front_camera_height(self):
        body = np.array([0., 300., 21000.]) + self.rng.uniform([-1200., -800., -900.], [1200., 700., 900.], (900, 3))
        views = [cv2.projectPoints(body @ R.T + t, np.zeros(3), np.zeros(3), np.array(self.cameras[role]["intrinsic_matrix"]),
                                   np.array(self.cameras[role]["distortion_coefficients"]))[0].reshape(-1, 2)
                 + self.rng.normal(0., 3., (900, 2))
                 for role, R, t in (("cf", np.eye(3), np.zeros(3)), ("cs", self.R, self.t))]
        rig = fit_still_frame_rig(self.cameras, wood_frame_target(), [self.still(noise=.1)], matches=views)
        self.assertLess(abs(rig["fit"]["scene"]["cf_height_mm"] - 1100.), 150.)
        self.assertLess(rig["fit"]["skeleton_error_px"], 6.)
        self.assertEqual(rig["fit"]["skeleton_matches"], 900)

    def turned(self, name, tilt, x=0., lifted=0., faces=90.):
        """The frame upright or tilted (degrees about the front camera's axes), its lowest corner on the ground."""
        target = wood_frame_target(faces)
        R = cv2.Rodrigues(np.radians(np.array(tilt, float)))[0] @ np.diag([1., -1., -1.])
        lowest = (validate_target(target)[1] @ R.T)[:, 1].max()             # image y: 1100 mm down to the ground
        pair = self.pair(name, target, R, np.array([x, 1100. - 58. - lifted - lowest, 21500.]), .03)
        self.assertIsNotNone(pair, name)
        return pair

    def fit(self, pairs, **options):
        rig = fit_frame_pairs(self.cameras, wood_frame_target(), pairs, **options)
        with tempfile.TemporaryDirectory() as folder:       # heights are read from the file later
            rig = load_wood_frame_rig(save_wood_frame_rig(Path(folder) / "stereo.json", rig))
        return rig, {row["name"]: row for row in check_environment(rig)}

    def test_camera_heights_come_from_the_upright_pose_in_any_order(self):
        # 21 m away a frame tilted by 20 degrees would put the front camera 7 m too high or too low.
        pairs = [self.turned("back", (20, 0, 0)), self.turned("up", (0, 8, 0), -300.),
                 self.turned("roll", (0, 0, 18), -200.), self.turned("forward", (-20, 15, 0))]
        for order in (pairs, pairs[::-1], [pairs[0], pairs[1]]):
            with self.subTest(order=[p["id"] for p in order]):
                rig, rows = self.fit(order)
                angle, shift = self.error(rig)
                self.assertLess(angle, 1.)
                self.assertLess(shift, 60.)
                scene = rig["fit"]["scene"]
                self.assertEqual((scene["pair_id"], scene["upright"], scene["standing"]), ("up", True, False))
                self.assertAlmostEqual(scene["cf_height_mm"], 1100., delta=250.)
                self.assertAlmostEqual(scene["cs_height_mm"], 1040., delta=60.)
                self.assertTrue(rows["正面相機高度"]["ok"] and rows["側面相機高度"]["ok"])

    def test_tilted_frames_alone_give_the_right_rig_but_no_heights(self):
        # Taken as standing, a wrong solution 30-45 degrees off has the more likely heights.
        for tilts in (((25, 0, 0), (-25, 0, 0)), ((20, 0, 0), (0, 0, 20)), ((20, 0, 0), (-20, 10, 0), (0, 0, 20))):
            with self.subTest(tilts=tilts):
                rig, rows = self.fit([self.turned(str(i), tilt) for i, tilt in enumerate(tilts)])
                self.assertLess(self.error(rig)[0], 2.)
                self.assertFalse(rig["fit"]["scene"]["upright"])
                self.assertEqual((rows["相機高度"]["value"], rows["相機高度"]["ok"]), ("無法判斷", None))
                self.assertNotIn("正面相機高度", rows)
                self.assertTrue(verdict(list(rows.values()))[0])

    def test_a_single_leaning_frame_is_not_trusted(self):
        rig, rows = self.fit([self.turned("one", (10, 0, 0))])
        self.assertAlmostEqual(rig["fit"]["scene"]["lean_deg"], 10., delta=.5)
        self.assertIs(rows["木框直立"]["ok"], False)
        self.assertIn("木框直立", verdict(list(rows.values()))[1])
        rig, rows = self.fit([self.turned("one", (0, 5, 0))])
        self.assertNotIn("木框直立", rows)
        self.assertTrue(rig["fit"]["scene"]["standing"])

    def test_heights_of_many_poses_and_of_the_one_the_user_marked(self):
        tilts = [(20, 0, 0), (-20, 10, 0), (0, 0, 20), (15, -20, 0), (0, 22, 0), (-8, 0, 0)]
        pairs = [self.turned(str(i), tilt, 100. * i - 700.) for i, tilt in enumerate(tilts)]
        # The most upright photo was taken with the frame held up: a tilted one stood on the ground.
        pairs[4] = self.turned("4", tilts[4], -300., lifted=600.)
        rig, rows = self.fit(pairs)
        self.assertGreaterEqual(len(rig["training_pairs"]), 5)
        self.assertIsNone(rig["fit"].get("still_poses"))
        self.assertEqual(rig["fit"]["scene"]["pair_id"], "4")
        self.assertAlmostEqual(rig["fit"]["scene"]["cs_height_mm"], 1040., delta=80.)
        self.assertAlmostEqual(rig["fit"]["scene"]["cf_height_mm"], 1100., delta=350.)
        self.assertTrue(rows["正面相機高度"]["ok"] and rows["側面相機高度"]["ok"])
        # The user's own field origin is taken as it stands, here on a slope of 8 degrees.
        rig, rows = self.fit(pairs, world_pair_id="5")
        self.assertEqual(rig["fit"]["scene"]["pair_id"], "5")
        self.assertLess(rig["fit"]["scene"]["cf_height_mm"], -1000.)
        self.assertTrue(rig["fit"]["scene"]["undecided"])
        self.assertIsNone(rows["正面相機高度"]["ok"])
        self.assertIn("歪 8°", rows["正面相機高度"]["note"])
        self.assertIn("但正面相機高度、側面相機高度無法確定", verdict(list(rows.values()))[1])

    def aimed(self, front_deg=(0., 0.), side_deg=(0., 0.), heights=(1100., 1040.)):
        """Both cameras at these heights, turned where they stand: (looking down, crooked) in degrees."""
        def turn(down, crooked):
            return cv2.Rodrigues(np.radians([0., 0., crooked]))[0] @ cv2.Rodrigues(np.radians([down, 0., 0.]))[0]

        self.front, self.front_height, side = turn(*front_deg), heights[0], turn(*side_deg)
        level, centre = cv2.Rodrigues(np.radians([0., 80., 0.]))[0], np.array([3184., heights[0] - heights[1], 21519.])
        self.R, self.t, self.centre = side @ level @ self.front.T, -side @ level @ centre, self.front @ centre

    def seen(self, name, tilt, x=0.):
        """``turned`` for cameras that do not stand level: the frame on the ground below them."""
        target = wood_frame_target()
        R = cv2.Rodrigues(np.radians(np.array(tilt, float)))[0] @ np.diag([1., -1., -1.])
        lowest = (validate_target(target)[1] @ R.T)[:, 1].max()
        t = np.array([x, self.front_height - 58. - lowest, 21500.])
        pair = self.pair(name, target, self.front @ R, self.front @ t, .03)
        self.assertIsNotNone(pair, name)
        return pair

    def test_cameras_that_look_down_do_not_make_an_upright_frame_lean(self):
        self.aimed(front_deg=(7., 0.), side_deg=(12., 0.), heights=(3000., 1600.))
        up = self.seen("up", (0, 8, 0))
        rig, rows = self.fit([up])
        scene = rig["fit"]["scene"]
        self.assertGreater(min(scene["cf_tilt_deg"], scene["cs_tilt_deg"]), 5.)
        self.assertLess(scene["lean_deg"], 4.)
        self.assertNotIn("木框直立", rows)
        self.assertTrue(verdict(list(rows.values()))[0])
        # A frame that leans back by the front camera's own slope looks upright to that camera.
        rig, rows = self.fit([self.seen("back", (-8, 0, 0), -400.), up, self.seen("forward", (8, 0, 0), 300.)])
        self.assertLess(self.error(rig)[0], 2.)
        scene = rig["fit"]["scene"]
        self.assertEqual((scene["pair_id"], scene["undecided"]), ("up", False))
        self.assertAlmostEqual(scene["cf_height_mm"], 3000., delta=250.)
        self.assertTrue(rows["正面相機高度"]["ok"] and rows["側面相機高度"]["ok"])

    def test_heights_stay_open_when_a_crooked_camera_hides_which_frame_is_upright(self):
        self.aimed(side_deg=(1.7, 3.6))         # as on 2026-12-10
        pairs = [self.seen("up", (0, 0, 0)), self.seen("a", (6, 0, 0), -300.), self.seen("b", (-6, 0, 0), 300.)]
        rig, rows = self.fit(pairs)
        self.assertLess(self.error(rig)[0], 2.)
        self.assertTrue(rig["fit"]["scene"]["undecided"])
        self.assertEqual([rows[name]["ok"] for name in ("正面相機高度", "側面相機高度")], [None, None])
        rig, rows = self.fit(pairs, world_pair_id="up")
        self.assertFalse(rig["fit"]["scene"]["undecided"])
        self.assertAlmostEqual(rig["fit"]["scene"]["cf_height_mm"], 1100., delta=250.)
        self.assertTrue(rows["正面相機高度"]["ok"] and rows["側面相機高度"]["ok"])

    def test_vertical_of_two_cameras(self):
        for front, side, limit in (((0., 0.), (0., 0.), 1e-4), ((8., 0.), (12., 0.), 4.), ((0., 0.), (1.7, 3.6), 4.)):
            self.aimed(front, side)
            up = cameras_up(self.R)
            self.assertAlmostEqual(np.linalg.norm(up), 1.)
            self.assertLess(np.degrees(np.arccos(min(up @ self.front @ [0., -1., 0.], 1.))), limit)

    def test_an_impossible_height_is_refused_only_when_no_unseen_lean_explains_it(self):
        scene = {"cf_height_mm": 1100., "cs_height_mm": 1040., "cf_distance_mm": 21000., "cs_distance_mm": 3200., "cf_tilt_deg": 1.}
        for change, doubt in (({}, 0), ({"cf_height_mm": -150.}, 1), ({"cf_height_mm": -1100.}, 2), ({"cs_height_mm": -20.}, 1),
                              ({"cs_height_mm": -150.}, 2), ({"cf_height_mm": 8900.}, 1), ({"cf_tilt_deg": 50.}, 2)):
            self.assertEqual(_height_doubt(dict(scene, **change)), doubt, change)

    def test_moving_the_frame_without_tilting_it_leaves_the_angle_open(self):
        pairs = [self.turned(str(i), (0, 0, 0), 150. * i - 800., faces=86.) for i in range(5)]
        rig, rows = self.fit(pairs)
        self.assertGreater(self.error(rig)[0], .8)                  # the board angle was taken as 90 degrees
        self.assertEqual((rows["夾角誤差"]["value"], rows["夾角誤差"]["ok"]), ("約 2–4°", None))
        self.assertTrue(any("2–4°" in warning for warning in rig["warnings"]), rig["warnings"])
        self.assertTrue(rig["fit"]["scene"]["standing"])            # it always stood the same way

    def test_frame_scene_measures_heights_and_distances(self):
        R = np.diag([1., -1., -1.])
        t = np.array([0., 1042., 21500.])
        scene = frame_scene(self.R, self.t, R, t, wood_frame_target())
        self.assertAlmostEqual(scene["cf_height_mm"], 1100., places=3)
        self.assertAlmostEqual(scene["cs_height_mm"], 1100. - 60., places=3)
        self.assertAlmostEqual(scene["cf_tilt_deg"], 0., places=6)
        self.assertAlmostEqual(scene["cs_tilt_deg"], 0., places=6)
        self.assertAlmostEqual(scene["cf_distance_mm"], 21630., delta=40.)


if __name__ == "__main__":
    unittest.main()

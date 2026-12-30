"""Does a rig fit the scene? A synthetic pitcher walks in front of the bullpen's two cameras."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from Src.calibration.environment_check import (check_environment, join_matches, pose_rows, rig_scene,
    skeleton_matches, verdict)
from Src.calibration.wood_frame import frame_scene, wood_frame_target

# HALPE-26 joints of a standing person: x across, y above the ground, z forward (mm).
BODY = np.array([
    [0, 1600, 90], [35, 1630, 60], [-35, 1630, 60], [75, 1610, 0], [-75, 1610, 0],
    [190, 1400, 0], [-190, 1400, 0], [240, 1120, 10], [-240, 1120, 10], [250, 880, 60], [-250, 880, 60],
    [120, 900, 0], [-120, 900, 0], [130, 490, 20], [-130, 490, 20], [130, 85, 0], [-130, 85, 0],
    [0, 1720, 0], [0, 1450, 0], [0, 910, 0],
    [140, 20, 170], [-140, 20, 170], [170, 20, 140], [-170, 20, 140], [130, 20, -60], [-130, 20, -60]], float)
UP = np.array([0., -1., 0.])
GROUND = np.array([0., 1100., 21000.])          # front camera axes: 1.1 m below the lens, 21 m away


class EnvironmentCheckTests(unittest.TestCase):
    def setUp(self):
        self.cameras = {"cf": {"intrinsic_matrix": [[8533., 0., 959.5], [0., 8533., 539.5], [0., 0., 1.]],
                               "distortion_coefficients": [0.] * 5, "image_size": [1920, 1080]},
                        "cs": {"intrinsic_matrix": [[1411.7, 0., 952.5], [0., 1411.7, 569.], [0., 0., 1.]],
                               "distortion_coefficients": [-.175, .11, .0022, -.0009, 0.], "image_size": [1920, 1080]}}
        self.R = cv2.Rodrigues(np.array([0., np.radians(80.), 0.]))[0]
        self.t = -self.R @ np.array([3184., 60., 21000.])
        self.rng = np.random.default_rng(4)

    def rig(self, turn_deg=(0., 0., 0.), scene=True):
        R = cv2.Rodrigues(np.radians(turn_deg))[0]
        rig = {"R_cs_from_cf": (R @ self.R).tolist(), "t_cs_from_cf_mm": (R @ self.t).tolist(),
               "intrinsics": copy.deepcopy(self.cameras)}
        if scene:
            rig["fit"] = {"scene": {"up": UP.tolist(), "ground": GROUND.tolist()}, "still_poses": 1}
        return rig

    def person(self, frame, offset=(0., 0., 0.), scale=1.):
        """(front, side) keypoints of a person seen by the true cameras."""
        turn = cv2.Rodrigues(np.array([0., .02 * frame, 0.]))[0]
        body = (BODY * [1., -1., -1.] * scale) @ turn.T + GROUND + offset + [4. * frame, 0., 6. * frame]
        views = []
        for role, R, t in (("cf", np.eye(3), np.zeros(3)), ("cs", self.R, self.t)):
            pixels = cv2.projectPoints(body @ R.T + t, np.zeros(3), np.zeros(3),
                                       np.array(self.cameras[role]["intrinsic_matrix"]),
                                       np.array(self.cameras[role]["distortion_coefficients"]))[0].reshape(-1, 2)
            views.append(np.c_[pixels + self.rng.normal(0., 1., pixels.shape), np.full(26, .9)])
        return views

    def rows(self, frames=40, other=False):
        rows = {"cf": [], "cs": []}
        for frame in range(frames):
            people = [self.person(frame)]
            if other:       # somebody bigger, closer to the front camera
                people.append(self.person(frame, offset=(700., 0., -1500.), scale=1.12))
            for front, side in people:
                rows["cf"].append((frame, front, 1))
                rows["cs"].append((frame, side, 1))
        return rows

    def table(self, rig, matches, **options):
        return {row["name"]: row for row in check_environment(rig, matches, **options)}

    def test_true_rig_fits_and_a_wrong_one_does_not(self):
        matches = skeleton_matches(None, rows=self.rows())
        rows = self.table(self.rig(), matches)
        self.assertEqual([name for name, row in rows.items() if row["ok"] is False], [])
        self.assertEqual(rows["兩台相機相距"]["value"], "21.24 m")
        self.assertIn("右邊 3.18 m、前方 21.00 m", rows["兩台相機相距"]["note"])
        self.assertEqual(rows["正面相機高度"]["value"], "1.10 m")
        self.assertEqual(rows["側面相機高度"]["value"], "1.04 m")
        self.assertLess(abs(float(rows["腳離地面"]["value"].split()[0]) - 20.), 15.)
        self.assertAlmostEqual(float(rows["站直時頭頂到腳底"]["value"].split()[0]), 1.70, delta=.03)
        self.assertEqual(verdict(list(rows.values())), (True, "符合現場環境。"))
        self.assertIsNone(rows["夾角誤差"]["ok"])          # one pose cannot tell its own angle error
        fits, words = verdict(check_environment(self.rig(turn_deg=(3., 0., 0.)), matches))      # side camera tilted
        self.assertFalse(fits)
        self.assertIn("兩台骨架對應誤差", words)
        # Turned about the vertical, every joint only slides along its line: no body check can see
        # that, which is why the angle has a row of its own.
        self.assertTrue(verdict(check_environment(self.rig(turn_deg=(0., 3., 0.)), matches))[0])

    def test_person_who_agrees_with_the_rig_is_chosen_over_a_mixed_pair(self):
        rows = self.rows(other=True)
        rows["cs"] = [row for i, row in enumerate(rows["cs"]) if i % 2 == 0]       # the side camera sees one of them
        matches = skeleton_matches(None, self.rig(), rows)
        self.assertLess(float(self.table(self.rig(), matches)["兩台骨架對應誤差"]["value"].split()[0]), 3.)
        biggest = skeleton_matches(None, None, rows)            # without a rig the bigger, wrong person is taken
        self.assertGreater(float(self.table(self.rig(), biggest)["兩台骨架對應誤差"]["value"].split()[0]), 30.)

    def test_low_confidence_joints_and_missing_skeletons(self):
        rows = self.rows(frames=5)
        for role in rows:
            for _, points, _ in rows[role]:
                points[9, 2] = .1
        self.assertNotIn(9, skeleton_matches(None, rows=rows)["joint"])
        with self.assertRaisesRegex(ValueError, "正面骨架"):
            skeleton_matches(None, rows={"cf": [], "cs": rows["cs"]})
        apart = {"cf": rows["cf"], "cs": [(frame + 500, points, person) for frame, points, person in rows["cs"]]}
        with self.assertRaisesRegex(ValueError, "同時"):
            skeleton_matches(None, rows=apart)

    def test_several_pitches_keep_their_frames_apart(self):
        items = [skeleton_matches(None, rows=self.rows(frames=3)) for _ in range(2)]
        joined = join_matches(items)
        self.assertEqual(len(np.unique(joined["frame"])), 6)
        self.assertEqual(len(joined["cf"]), 2 * len(items[0]["cf"]))
        self.assertTrue(verdict(check_environment(self.rig(), joined))[0])

    def test_rig_alone_checks_camera_positions_and_their_movement(self):
        rows = self.table(self.rig(), None, positions={
            "cf": {"status": "same", "note": "相機沒有移動"}, "cs": {"status": "turned", "turn_deg": 4.07, "note": "可以修正"}})
        self.assertTrue(rows["正面相機位置"]["ok"])
        self.assertEqual((rows["側面相機位置"]["value"], rows["側面相機位置"]["ok"]), ("轉動 4.1°", False))
        fits, words = verdict(list(self.table(self.rig(), None).values()))
        self.assertTrue(fits)
        self.assertIn("加入投球骨架", words)

    def test_heights_that_a_lean_of_the_frame_explains_are_not_called_wrong(self):
        rig, matches = self.rig(), skeleton_matches(None, rows=self.rows(frames=8))
        scene = rig["fit"]["scene"]
        scene["ground"] = [0., -200., 21000.]           # the front camera 0.2 m below the ground: 3 degrees of lean
        rows = self.table(rig, None)
        self.assertEqual((rows["正面相機高度"]["value"], rows["正面相機高度"]["ok"]), ("-0.20 m", None))
        self.assertIn("差 1.1 m", rows["正面相機高度"]["note"])
        self.assertIs(rows["側面相機高度"]["ok"], False)      # 3 m beside the frame the same lean is 17 cm
        fits, words = verdict(list(rows.values()))
        self.assertEqual((fits, words), (False, "有 1 項不符合現場：側面相機高度。"))
        scene["ground"] = [0., -1500., 21000.]
        self.assertIs(self.table(rig, None)["正面相機高度"]["ok"], False)
        # Of several tilted photos nobody knows which one stood on the ground: nothing is called wrong.
        scene["standing"] = False
        rows = self.table(rig, matches)
        self.assertEqual([rows[name]["ok"] for name in ("正面相機高度", "側面相機高度", "腳離地面")], [None] * 3)
        fits, words = verdict(list(rows.values()))
        self.assertTrue(fits)
        self.assertIn("但正面相機高度、側面相機高度、腳離地面無法確定", words)
        scene.update(ground=GROUND.tolist(), upright=False)     # no upright pose at all
        self.assertIsNone(rig_scene(rig))
        self.assertNotIn("腳離地面", self.table(rig, matches))

    def test_pitcher_on_the_mound_above_the_frame_is_no_error(self):
        rig, matches = self.rig(), skeleton_matches(None, rows=self.rows(frames=8))
        for lower, ok in ((0., True), (250., None), (600., False)):
            rig["fit"]["scene"]["ground"] = [0., 1100. + lower, 21000.]
            self.assertIs(self.table(rig, matches)["腳離地面"]["ok"], ok, lower)

    def test_one_pose_that_leans_against_both_cameras(self):
        rig = self.rig()
        self.assertNotIn("木框直立", self.table(rig, None))            # a file that does not say
        rig["fit"]["scene"].update(one_pose=True, lean_deg=4.4)
        self.assertNotIn("木框直立", self.table(rig, None))
        rig["fit"]["scene"]["lean_deg"] = 5.8
        row = self.table(rig, None)["木框直立"]
        self.assertEqual((row["value"], row["ok"]), ("傾斜 5.8°", False))
        rig["fit"]["scene"]["one_pose"] = False         # several poses settle the rig among themselves
        self.assertNotIn("木框直立", self.table(rig, None))

    def test_heights_are_only_a_guide_while_the_upright_frame_is_not_known(self):
        rig, matches = self.rig(), skeleton_matches(None, rows=self.rows(frames=8))
        rig["fit"]["scene"].update(undecided=True, standing=False, lean_deg=2.)
        rows = self.table(rig, matches)
        self.assertEqual((rows["正面相機高度"]["value"], rows["正面相機高度"]["ok"]), ("1.10 m", None))
        self.assertIn("設為場地原點", rows["正面相機高度"]["note"])
        fits, words = verdict(list(rows.values()))
        self.assertTrue(fits)
        self.assertIn("但正面相機高度、側面相機高度無法確定", words)
        rig["fit"]["scene"]["lean_deg"] = 9.            # the user's own field origin leans
        self.assertIn("看起來歪 9°", self.table(rig, matches)["側面相機高度"]["note"])

    def test_scene_from_the_upright_wood_frame_but_not_from_a_lying_one(self):
        rig = self.rig(scene=False)
        self.assertIsNone(rig_scene(rig))
        self.assertNotIn("正面相機高度", self.table(rig, None))
        target = wood_frame_target()
        for tilt, known in ((0., True), (80., False)):
            frame_R = cv2.Rodrigues(np.radians([tilt, 0., 0.]))[0] @ np.diag([1., -1., -1.])
            frame_t = np.array([0., 1042., 21000.])
            rig.update(target_type="wood_frame", wood_frame=target,
                       world={"cameras": {"cf": {"R_camera_from_world": frame_R.tolist(),
                                                 "t_camera_from_world_mm": frame_t.tolist()}}})
            found = rig_scene(rig)
            self.assertEqual(found is not None, known, tilt)
            if known:
                expected = frame_scene(self.R, self.t, frame_R, frame_t, target)
                self.assertAlmostEqual(found["cf_height_mm"], expected["cf_height_mm"])

    def test_saved_skeletons_are_read_in_source_frames(self):
        rows = [{"frame_number": f, "person_id": 1, "keypoints": np.full((26, 3), float(f)).tolist()} for f in (3, 4)]
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            for name in ("CF_a", "CS_a"):
                (folder / (name + ".mp4")).write_bytes(b"")
            (folder / "CF_a.json").write_text(json.dumps(rows), encoding="utf-8")
            # Analysed in the 3D tab only, on a timeline shifted by one frame.
            (folder / "CS_a_pnp_poses.json").write_text(json.dumps({"Analysis": {
                "video_name": "CF_a", "video_name_2": "CS_a", "frame_offset": 1}, "records": rows}), encoding="utf-8")
            self.assertEqual([frame for frame, _, _ in pose_rows(folder, "CF_a")], [3, 4])
            self.assertEqual([frame for frame, _, _ in pose_rows(folder, "CS_a")], [2, 3])
            self.assertEqual(pose_rows(folder, "CS_missing"), [])
            # Paired by the moment, not by the number: the side video can be ahead.
            for lag, together in ((0., [3]), (1 / 60, [3, 4])):
                (folder / "recording_context.json").write_text(json.dumps({"side_lag_s": lag}), encoding="utf-8")
                np.testing.assert_array_equal(np.unique(skeleton_matches(folder)["frame"]), together)


if __name__ == "__main__":
    unittest.main()

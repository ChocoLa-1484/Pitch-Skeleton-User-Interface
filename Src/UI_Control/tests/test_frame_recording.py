"""Wood-frame pairs from a manual recording: held poses are found in small synthetic videos."""
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from Src.calibration.calibration_import import ImportCancelled
from Src.calibration.frame_recording import recording_videos, stage_recording, still_moments
from Src.calibration.wood_frame import wood_frame_target

SIZE = (640, 400)
SIDE, MARGIN = 160, 40                  # marker and its white card, in the real frame's proportions
POSES = ((60, 60), (150, 110))          # upper left corner of the marker while it is held still


def picture(ident, corner):
    aruco = cv2.aruco
    dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
    draw = getattr(aruco, "generateImageMarker", None) or aruco.drawMarker
    image = np.full((SIZE[1], SIZE[0]), 90, np.uint8)
    x, y = corner
    image[y - MARGIN:y + SIDE + MARGIN, x - MARGIN:x + SIDE + MARGIN] = 245
    image[y:y + SIDE, x:x + SIDE] = np.rot90(draw(dictionary, ident, SIDE))
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


class FrameRecordingTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.recording = self.root / "20261210_093611"
        self.recording.mkdir()
        self.session = self.root / "session"
        for role in ("cf", "cs"):
            (self.session / role).mkdir(parents=True)
        camera = {"intrinsic_matrix": [[800., 0., 320.], [0., 800., 200.], [0., 0., 1.]],
                  "distortion_coefficients": [0.] * 5, "image_size": list(SIZE)}
        self.cameras = {"cf": camera, "cs": camera}

    def write(self, role, corners, ident=None):
        path = self.recording / "{}_20261210_093611.mp4".format(role.upper())
        video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30., SIZE)
        for corner in corners:
            video.write(picture({"cf": 0, "cs": 1}[role] if ident is None else ident, corner))
        video.release()
        return path

    def path_of_frame(self):
        """20 frames still, 15 frames on the move, 20 frames still."""
        first, second = np.array(POSES)
        way = [tuple(int(v) for v in first + (second - first) * i / 16.) for i in range(1, 16)]
        return [POSES[0]] * 20 + way + [POSES[1]] * 20

    def test_each_held_pose_becomes_one_averaged_pair(self):
        for role in ("cf", "cs"):
            self.write(role, self.path_of_frame())
        seen = []
        pairs = stage_recording(self.recording, self.session, self.cameras, wood_frame_target(),
                                progress=lambda done, total, name: seen.append((done, total)))
        self.assertEqual(len(pairs), 2)
        self.assertEqual(len({pair["id"] for pair in pairs}), 2)
        for pair, corner in zip(pairs, POSES):
            self.assertIn("20261210_093611 第", pair["original_name"])
            for role in ("cf", "cs"):
                view = pair[role]
                self.assertEqual((view["points"], view["image_size"]), ({}, list(SIZE)))
                self.assertEqual(Path(view["source_path"]).name, "{}_20261210_093611.mp4".format(role.upper()))
                image = cv2.imdecode(np.fromfile(view["path"], np.uint8), cv2.IMREAD_COLOR)
                truth = picture({"cf": 0, "cs": 1}[role], corner)
                self.assertLess(np.abs(image.astype(int) - truth).mean(), 4.)
        first, last = pairs[0]["cf"]["source_frames"]
        self.assertTrue(first == 0 and 9 <= last <= 21, (first, last))
        self.assertTrue(all(done <= total for done, total in seen))

    def test_moving_or_missing_frame_and_wrong_sizes_are_refused_without_leftovers(self):
        moving = [(50 + 7 * i, 50 + 3 * i) for i in range(40)]
        self.write("cf", moving)
        with self.assertRaisesRegex(ValueError, "CS_"):
            stage_recording(self.recording, self.session, self.cameras, wood_frame_target())
        self.write("cs", moving)
        with self.assertRaisesRegex(ValueError, "靜止"):
            stage_recording(self.recording, self.session, self.cameras, wood_frame_target())
        self.write("cs", [POSES[0]] * 20, ident=5)          # not the side marker
        with self.assertRaisesRegex(ValueError, "ID 1 的 0/"):
            stage_recording(self.recording, self.session, self.cameras, wood_frame_target())
        other = {role: dict(self.cameras[role], image_size=[640, 480]) for role in ("cf", "cs")}
        with self.assertRaisesRegex(ValueError, "尺寸"):
            stage_recording(self.recording, self.session, other, wood_frame_target())
        self.assertEqual(list(self.session.rglob("*.png")), [])

    def test_cancelled_import_removes_the_pictures_it_wrote(self):
        for role in ("cf", "cs"):
            self.write(role, [POSES[0]] * 20)
        with self.assertRaises(ImportCancelled):
            stage_recording(self.recording, self.session, self.cameras, wood_frame_target(), cancelled=lambda: True)
        # Cancelled just after the first picture was written.
        with self.assertRaises(ImportCancelled):
            stage_recording(self.recording, self.session, self.cameras, wood_frame_target(),
                            cancelled=lambda: any(self.session.rglob("*.png")))
        self.assertEqual(list(self.session.rglob("*.png")), [])

    def test_recording_folder_needs_one_video_per_camera(self):
        self.assertIsNone(recording_videos(self.root / "missing"))
        self.write("cf", [POSES[0]] * 2)
        self.assertIsNone(recording_videos(self.recording))
        path = self.write("cs", [POSES[0]] * 2)
        self.assertEqual(recording_videos(self.recording)["cs"], path)
        path.with_name("CS_other.mp4").write_bytes(path.read_bytes())
        with self.assertRaisesRegex(ValueError, "多支 CS"):
            recording_videos(self.recording)

    def test_slow_drift_is_not_a_held_pose_and_a_repeated_pose_counts_once(self):
        square = np.array([[0., 0.], [50., 0.], [50., 50.], [0., 50.]])
        drift = {n: square + [.5 * i, 0.] for i, n in enumerate(range(0, 200, 10))}
        # .5 px between looks passes one step; against the start of the run it does not.
        self.assertEqual(still_moments(drift, drift, 10, 60), [])
        view = {}
        for n in range(0, 300, 10):
            view[n] = square if n < 100 or n >= 200 else square + [30., 5.] if 120 <= n < 180 else None
        found = still_moments(view, view, 10, 30)
        self.assertEqual([(a, b) for a, b, _ in found], [(0, 90), (120, 170)])
        np.testing.assert_allclose(found[1][2]["cf"], square + [30., 5.])


if __name__ == "__main__":
    unittest.main()

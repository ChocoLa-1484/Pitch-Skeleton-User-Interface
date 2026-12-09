"""Automatic left/right-handed pitcher detection on synthetic side-view skeletons."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from Src.analysis.handedness import HandednessDetector  # noqa: E402

# HALPE-26 indices for each side of the body (anatomical left / right).
SIDES = {"left": {"wrist": 9, "hip": 11, "knee": 13, "ankle": 15},
         "right": {"wrist": 10, "hip": 12, "knee": 14, "ankle": 16}}
NECK = 18


def standing():
    points = np.zeros((26, 3))
    points[:, 2] = 1.0
    for side, x in (("left", 300.0), ("right", 320.0)):
        joints = SIDES[side]
        points[joints["hip"], :2] = (x, 500)
        points[joints["knee"], :2] = (x, 600)
        points[joints["ankle"], :2] = (x, 700)
        points[joints["wrist"], :2] = (x, 470)
    points[NECK, :2] = (310, 350)
    return points


def pitch(hand):
    """Frames of one pitch: stand, lift the lead knee, arm up in a stride, arm down."""
    lead = SIDES["left" if hand == "right" else "right"]
    arm = SIDES[hand]
    frames = [standing() for _ in range(12)]
    lift = standing()
    lift[lead["knee"], 1] = 520
    frames += [lift] * 3
    stride = standing()
    stride[lead["ankle"], 0] = 460
    stride[arm["wrist"], 1] = 300
    frames += [stride] * 3
    down = stride.copy()
    down[arm["wrist"], 1] = 620
    frames += [down] * 3
    frames += [standing() for _ in range(8)]
    return frames


FPS = 30  # live skeletons arrive at a few tens of frames per second


def run(detector, frames, fps=FPS):
    """Feed the frames 1/fps s apart; returns the hands reported."""
    results = [detector.process(frame, now=index / fps) for index, frame in enumerate(frames)]
    return [result for result in results if result is not None]


class HandednessDetectorTests(unittest.TestCase):
    def test_a_pitch_with_the_other_hand_is_reported(self):
        for selected, thrown in (("right", "left"), ("left", "right")):
            with self.subTest(selected=selected):
                self.assertEqual(run(HandednessDetector(selected), pitch(thrown)), [thrown])

    def test_a_pitch_with_the_selected_hand_is_not(self):
        for hand in ("right", "left"):
            with self.subTest(hand=hand):
                self.assertEqual(run(HandednessDetector(hand), pitch(hand) * 3), [])

    def test_standing_still_or_poor_keypoints_say_nothing(self):
        detector = HandednessDetector("right")
        self.assertEqual(run(detector, [standing()] * 50), [])
        faint = [frame.copy() for frame in pitch("left")]
        for frame in faint:
            frame[:, 2] = 0.3  # below the trigger's confidence threshold
        self.assertEqual(run(detector, faint), [])

    def test_after_switching_the_first_hand_is_watched(self):
        detector = HandednessDetector("right")
        self.assertEqual(run(detector, pitch("left")), ["left"])
        detector.set_hand("left")
        self.assertEqual(run(detector, pitch("left")), [])
        self.assertEqual(run(detector, pitch("right")), ["right"])  # a wrong switch corrects itself

    def test_a_stale_knee_lift_is_not_completed_by_later_arm_movements(self):
        detector = HandednessDetector("right")
        frames = pitch("right")
        swing = standing()  # the right-hander's pivot (right) knee swings up after release
        swing[SIDES["right"]["knee"], 1] = 520
        idle = int(HandednessDetector.PITCH_SECONDS * FPS) + 5
        frames += [swing] * 2 + [standing() for _ in range(idle)]
        catch = standing()  # seconds later: feet apart, glove (left) hand above the head ...
        catch[SIDES["left"]["ankle"], 0] = 460
        catch[SIDES["left"]["wrist"], 1] = 300
        rest = standing()  # ... then hanging at the side
        rest[SIDES["left"]["wrist"], 1] = 600
        frames += [catch] * 2 + [rest] * 2
        self.assertEqual(run(detector, frames), [])

    def test_a_slow_delivery_at_a_high_frame_rate_is_still_reported(self):
        frames = pitch("left")
        lift = 12  # the first knee-lift frame: hold it 1.5 s at 60 skeletons a second
        slow = frames[:lift] + [frames[lift]] * 90 + frames[lift + 3:]
        self.assertEqual(run(HandednessDetector("right"), slow, fps=60), ["left"])

    def test_unknown_hand_is_rejected(self):
        with self.assertRaises(ValueError):
            HandednessDetector().set_hand("both")


if __name__ == "__main__":
    unittest.main()

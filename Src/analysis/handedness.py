"""Live left/right-handed pitcher detection on the side camera's skeleton.

Each hand has its own pitch trigger (PitchingAnalyzer): a lead-knee lift, the throwing arm
above the neck with the feet in a stride, then that arm coming down. The lead leg is the one
opposite the throwing arm, so a right-hander's pitch lifts the knee the left-hand trigger never
watches, and the other way round. When the other hand's trigger completes a whole pitch while
the selected hand's trigger saw no delivery, the pitcher throws with the other hand. A wrong
guess corrects itself: after a switch the first hand becomes "the other" and is watched too.
"""
from Src.analysis.PitchingAnalyzer import PitchingAnalyzer

HANDS = ("right", "left")


def other_hand(hand):
    return "left" if hand == "right" else "right"


class HandednessDetector:
    def __init__(self, hand="right"):
        self.hand = hand
        self.triggers = {name: PitchingAnalyzer(name) for name in HANDS}
        self._selected_moved = False  # the selected hand's trigger saw a delivery during the other's pitch

    def set_hand(self, hand):
        """The hand now selected (by the user, a roster player or this detector)."""
        if hand not in HANDS:
            raise ValueError("投球手別必須為 left 或 right。")
        self.hand = hand
        self.reset()

    def reset(self):
        for trigger in self.triggers.values():
            trigger.reset()
        self._selected_moved = False

    def process(self, keypoints):
        """Feed one frame of the selected person's side-view keypoints (HALPE-26).
        Returns the other hand when its pitch is seen and the selected hand's is not, else None."""
        other = other_hand(self.hand)
        signals = {name: trigger.process(keypoints) for name, trigger in self.triggers.items()}
        if signals[other] == "START":
            self._selected_moved = False
        # Only a delivery counts: a trigger can sit in its knee-lift state for a long time (the
        # pivot leg swings up after release), which says nothing about the throwing arm.
        if self.triggers[self.hand].state in ("DELIVERY", "FOLLOW") or signals[self.hand] == "PITCHED":
            self._selected_moved = True
        if signals[other] != "PITCHED":
            return None
        moved, self._selected_moved = self._selected_moved, False
        return None if moved else other

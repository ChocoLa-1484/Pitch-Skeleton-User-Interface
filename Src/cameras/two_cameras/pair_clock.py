"""Tells from the cameras' own time stamps which images of two cameras belong together."""


class PairClock:
    """Compares each image pair with the last one.

    The two clocks run independently of each other and their unit is not assumed. What counts is
    how far each went since the last pair: a camera that lost an image went a frame further than
    the other one. Less than that is not a lost image but a changed exposure time.
    """

    LOST = 0.9  # frames of difference that mean a lost image

    def __init__(self):
        self.last = None  # time stamps of the last pair
        self.frame = None  # the shortest step seen: the time of one frame

    def compare(self, first, second):
        """0: the images belong together. 1: the second one is from a later moment, -1: an earlier one."""
        if not first or not second:
            return 0  # no time stamps: take the images in the order they come
        if self.last is not None:
            steps = first - self.last[0], second - self.last[1]
            if min(steps) > 0:  # else a clock was set anew: go on from this pair
                self.frame = min(steps) if self.frame is None else min(self.frame, *steps)
                if abs(steps[1] - steps[0]) > self.LOST * self.frame:
                    return 1 if steps[1] > steps[0] else -1
        self.last = first, second
        return 0

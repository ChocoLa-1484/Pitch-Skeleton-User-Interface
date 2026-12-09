"""Measured frame rate of a capture loop, shown beside the camera previews."""
import time


class RateMeter:
    """The capture thread calls tick() per frame pair; `value` is frames per second over the
    last window (None until the first window ends). A float assignment is atomic, so the UI
    thread reads it without a lock."""

    def __init__(self, window_s=1.0, clock=time.perf_counter):
        self.window_s, self.clock = window_s, clock
        self._start, self._count = None, 0
        self.value = None

    def tick(self):
        now = self.clock()
        if self._start is None:
            self._start, self._count = now, 0
            return
        self._count += 1
        elapsed = now - self._start
        if elapsed >= self.window_s:
            self.value = self._count / elapsed
            self._start, self._count = now, 0

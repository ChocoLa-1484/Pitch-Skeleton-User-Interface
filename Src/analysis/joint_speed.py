"""Speed of one tracked joint from its positions and the real frame rate (no Qt).

Until 2026-12-25 the 3D tab divided by a fixed 0.014 s per frame (71 fps), so the
180 fps recordings showed 40 % of the true speeds.
"""
import numpy as np

HALF_WINDOW_S = .02


def speed_at(position, frame, fps, half_window_s=HALF_WINDOW_S):
    """Speed at one frame in position units per second, NaN when it was not measured.

    ``position(frame)`` gives the joint's coordinates, or None / NaN where it was not
    found. The speed is the slope of a parabola through every position within
    ``half_window_s`` of the frame, of a straight line when they all lie on one side:
    a skeleton that jitters by a pixel does not turn into metres per second, and no
    gap longer than the window is ever bridged.
    """
    half = max(1, int(round(half_window_s * fps)))
    steps, points = [], []
    for step in range(-half, half + 1):
        point = position(frame + step)
        if point is not None and np.isfinite(point).all():
            steps.append(step)
            points.append(np.asarray(point, float))
    if 0 not in steps or len(steps) < 2:
        return float('nan')
    degree = 2 if steps[0] < 0 < steps[-1] else 1
    slope = np.polyfit(np.asarray(steps) / fps, np.asarray(points), degree)[-2]
    return float(np.linalg.norm(slope))

"""One Euro filter (Casiez et al., CHI 2012) for keypoint coordinates.

Every coordinate is its own signal: the caller keeps each signal's smoothed
derivative (``dx``) next to the smoothed value, so the speed of one joint never
changes how strongly another joint is smoothed. Time is in seconds, so a 180 fps
clip and a 60 fps clip are smoothed over the same time span, and frames that are
several video frames apart (coarse pose pass) use their real time gap.

The defaults reproduce the original per-frame tuning (min_cutoff 0.15, beta 0.3,
d_cutoff 1 with a one-frame time step) exactly at 60 fps: cut-off frequencies
are those values times 60 Hz, and beta is unchanged because the derivative is
now in pixels per second instead of pixels per frame.
"""
# Support both python -m and direct file execution from any working directory.
import sys as _sys
from pathlib import Path as _Path
if __package__ in (None, ""):
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

import math

import numpy as np


def smoothing_factor(t_e, cutoff):
    """Exponential smoothing weight for a time step t_e (s) and cut-off (Hz); arrays allowed."""
    r = 2 * math.pi * cutoff * t_e
    return r / (r + 1)


def exponential_smoothing(a, x, x_prev):
    return a * x + (1 - a) * x_prev


class OneEuroFilter:
    def __init__(self, min_cutoff=9.0, beta=0.3, d_cutoff=60.0):
        """
        min_cutoff (Hz): smoothing of a still signal; lower is smoother.
        beta: how fast the cut-off rises with speed (per pixel/second).
        d_cutoff (Hz): smoothing of the derivative.
        """
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)

    def step(self, x, x_prev, dx_prev, t_e):
        """Filter x given the previous smoothed value and derivative.

        x, x_prev, dx_prev: arrays of the same shape (one entry per signal).
        t_e: seconds since x_prev. Returns (smoothed x, smoothed derivative).
        """
        x = np.asarray(x, dtype=np.float64)
        x_prev = np.asarray(x_prev, dtype=np.float64)
        dx_prev = np.asarray(dx_prev, dtype=np.float64)
        t_e = float(t_e)
        if not t_e > 0:
            raise ValueError("t_e must be positive")
        a_d = smoothing_factor(t_e, self.d_cutoff)
        dx_hat = exponential_smoothing(a_d, (x - x_prev) / t_e, dx_prev)
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = smoothing_factor(t_e, cutoff)
        return exponential_smoothing(a, x, x_prev), dx_hat


if __name__ == "__main__":
    flt = OneEuroFilter()
    values, dx, prev = [1., 2., 3., 2., 1.], np.zeros(1), None
    for value in values:
        if prev is None:
            prev = np.array([value])
            continue
        prev, dx = flt.step([value], prev, dx, 1 / 60)
        print(float(prev[0]))

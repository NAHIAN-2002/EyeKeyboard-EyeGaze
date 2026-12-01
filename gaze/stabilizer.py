"""Pointer stabiliser: turns noisy gaze readings into a steady but responsive on-screen pointer.

Three stages (each fixes a different kind of shakiness):
  1. median of the last N readings      removes single bad frames (landmark glitches, half-blinks)
  2. One-Euro low-pass filter           smooths noise; opens up when the eyes really move fast
  3. fixation hold                      while you keep looking at one place the pointer is held still, and it
                                        is released as soon as your gaze really moves somewhere else

LEVELS 1 (lightest, most direct) ... 5 (steadiest, a little slower to follow big moves).
"""
from collections import deque
from dataclasses import dataclass

import numpy as np

from .filters import OneEuroFilter


@dataclass(frozen=True)
class StabilizerParams:
    median_n: int = 5
    min_cutoff: float = 0.5
    beta: float = 0.0008
    d_cutoff: float = 1.0
    hold: bool = True
    fix_radius: float = 0.022        # fraction of screen width: readings this close together = fixation
    leave_radius: float = 0.045      # fraction of screen width: this far from the held point = looking elsewhere
    fix_frames: int = 6              # frames needed to establish a fixation
    leave_frames: int = 3            # frames beyond leave_radius needed to release it
    ease_frames: int = 4             # blend from the held point to the live pointer over this many frames


LEVELS = {
    1: StabilizerParams(median_n=3, min_cutoff=0.9, beta=0.004, hold=False),
    2: StabilizerParams(median_n=5, min_cutoff=0.6, beta=0.002, hold=False),
    3: StabilizerParams(median_n=5, min_cutoff=0.5, beta=0.0008, hold=True),
    4: StabilizerParams(median_n=5, min_cutoff=0.4, beta=0.0006, hold=True, fix_radius=0.03, leave_radius=0.055),
    5: StabilizerParams(median_n=7, min_cutoff=0.3, beta=0.0004, hold=True, fix_radius=0.035, leave_radius=0.065,
                        leave_frames=4),
}
DEFAULT_LEVEL = 3


class GazeStabilizer:
    def __init__(self, params, screen_w):
        self.p = params
        self.w = float(screen_w)
        self.reset()

    def reset(self):
        self._hx, self._hy = deque(maxlen=self.p.median_n), deque(maxlen=self.p.median_n)
        self._fx = OneEuroFilter(self.p.min_cutoff, self.p.beta, self.p.d_cutoff)
        self._fy = OneEuroFilter(self.p.min_cutoff, self.p.beta, self.p.d_cutoff)
        self._recent = deque(maxlen=self.p.fix_frames)
        self._center = None          # held fixation point (None = following the gaze)
        self._away = 0
        self._ease = 0               # frames left of the easing after a release
        self._ease_from = None

    def __call__(self, x, y, t):
        p = self.p
        self._hx.append(x)
        self._hy.append(y)
        mx, my = float(np.median(self._hx)), float(np.median(self._hy))
        fx, fy = self._fx(mx, t), self._fy(my, t)
        if not p.hold:
            return fx, fy
        pt = np.array([fx, fy])
        if self._center is None:
            if self._ease > 0 and self._ease_from is not None:        # glide away from the old held point
                a = 1.0 - self._ease / (p.ease_frames + 1)
                self._ease -= 1
                self._recent.clear()
                g = self._ease_from + a * (pt - self._ease_from)
                return float(g[0]), float(g[1])
            self._recent.append(pt)
            if len(self._recent) == p.fix_frames:
                arr = np.array(self._recent)
                if np.max(np.linalg.norm(arr - arr.mean(axis=0), axis=1)) < p.fix_radius * self.w:
                    self._center, self._away = arr.mean(axis=0), 0
                    self._recent.clear()
            return fx, fy
        if np.linalg.norm(pt - self._center) > p.leave_radius * self.w:
            self._away += 1
            if self._away >= p.leave_frames:                        # the gaze really moved: release the hold
                self._ease_from, self._ease = self._center.copy(), p.ease_frames
                self._center, self._away = None, 0
                self._recent.clear()
                a = 1.0 / (p.ease_frames + 1)
                g = self._ease_from + a * (pt - self._ease_from)
                return float(g[0]), float(g[1])
        else:
            self._away = 0
            self._center = self._center + 0.08 * (pt - self._center)   # follow slow drift very gently
        return float(self._center[0]), float(self._center[1])


def make_stabilizer(level, screen_w):
    return GazeStabilizer(LEVELS[min(max(int(level), 1), 5)], screen_w)

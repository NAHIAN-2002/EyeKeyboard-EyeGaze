"""Mouse-driven fake gaze source, so the keyboard UI can be built and tested without a webcam."""
import time

import numpy as np

from .stabilizer import make_stabilizer
from .tracker import GazeSample


class MockGazeSource:
    """Same read()/calibrated interface as GazeTracker. Mouse = gaze; noise mimics a real tracker."""

    calibrated = True

    def __init__(self, cfg, mouse_pos_fn, noise_px=6.0, fps=30, seed=0):
        self.cfg = cfg
        self._pos = mouse_pos_fn          # callable -> (x, y) in screen pixels
        self.noise_px = noise_px
        self._dt = 1.0 / fps
        self._rng = np.random.default_rng(seed)
        self.smoothing_level = cfg.smoothing_level
        self._stab = make_stabilizer(self.smoothing_level, cfg.screen_width)
        self.simulate_away = False        # toggle to test the off-screen pause
        self._blink_until = 0.0
        self._enabled = True
        self._good_since = None

    def set_smoothing(self, level):
        self.smoothing_level = min(max(int(level), 1), 5)
        self._stab = make_stabilizer(self.smoothing_level, self.cfg.screen_width)
        return self.smoothing_level

    def blink(self, seconds=0.7):
        """Pretend the user closes their eyes for `seconds` (a deliberate blink)."""
        self._blink_until = time.monotonic() + seconds

    def read(self):
        time.sleep(self._dt)
        t = time.monotonic()
        ear = 0.05 if t < self._blink_until else 0.30
        mx, my = self._pos()
        rx = mx + self._rng.normal(0, self.noise_px)
        ry = my + self._rng.normal(0, self.noise_px)
        if self.simulate_away:
            self._enabled, self._good_since = False, None
            self._stab.reset()
        elif not self._enabled:
            self._good_since = self._good_since or t
            if t - self._good_since >= self.cfg.resume_delay_s:
                self._enabled = True
        W, H = self.cfg.screen_width, self.cfg.screen_height
        sx, sy = self._stab(rx, ry, t)
        x = float(np.clip(sx, 0, W - 1))
        y = float(np.clip(sy, 0, H - 1))
        reason = "ok" if self._enabled else "off_screen"
        return GazeSample(t, x, y, rx, ry, True, ear < self.cfg.ear_closed, self._enabled, reason, True, ear)

    def close(self):
        pass

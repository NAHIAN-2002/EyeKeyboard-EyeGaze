"""GazeTracker: camera -> landmarks -> calibrated, smoothed, presence-aware gaze samples."""
import os
import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from .stabilizer import make_stabilizer
from .presence import PresenceMonitor


@dataclass
class GazeSample:
    t: float
    x: float                 # smoothed gaze, screen pixels, clipped to the screen
    y: float
    raw_x: float             # unsmoothed, unclipped
    raw_y: float
    face_found: bool
    blink: bool              # eyes currently closed
    input_enabled: bool      # False -> UI must ignore this sample (paused / looking away)
    reason: str              # 'ok', 'no_face', 'eyes_closed', 'off_screen', 'head_turned'
    calibrated: bool
    ear: Optional[float] = None   # eye openness (None = no face); used for deliberate-blink clicks


class GazeTracker:
    def __init__(self, cfg, landmarker=None):
        self.cfg = cfg
        self.landmarker = landmarker
        self.calibration = None
        self.presence = PresenceMonitor(cfg)
        self.last_frame = None
        self.last_feats = None       # latest FaceFeatures (for the camera overlay)
        self.last_sample = None
        self._cap = None
        self.camera_info = None      # (backend name, width, height) once the camera is open
        self.smoothing_level = cfg.smoothing_level
        self._stab = make_stabilizer(self.smoothing_level, cfg.screen_width)
        self._ear_ref = None         # typical open-eye openness (to spot half-closed eyes that bias the iris reading)
        self._last = (cfg.screen_width / 2.0, cfg.screen_height / 2.0)
        self._last_raw = self._last

    @property
    def calibrated(self):
        return self.calibration is not None

    def set_calibration(self, calibration):
        self.calibration = calibration
        self._reset_filters()

    # ---------- camera ----------
    def open(self):
        if self.landmarker is None:
            from .landmarks import FaceLandmarker
            self.landmarker = FaceLandmarker()
        self._cap, self.camera_info = self._open_camera()

    def _open_camera(self):
        """Open the webcam. On Windows DirectShow is tried first (the default backend can be very slow or give
        black frames on some webcams); every backend is checked by actually reading frames."""
        backends = [("DirectShow", getattr(cv2, "CAP_DSHOW", None)), ("default", None)] if os.name == "nt" \
            else [("default", None)]
        tried = []
        for name, api in backends:
            if name != "default" and api is None:
                continue
            cap = cv2.VideoCapture(self.cfg.camera_index) if api is None else \
                cv2.VideoCapture(self.cfg.camera_index, api)
            if not cap.isOpened():
                tried.append(f"{name}: could not open")
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg.frame_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.frame_height)
            cap.set(cv2.CAP_PROP_FPS, self.cfg.camera_fps)
            frame = None
            for _ in range(15):                          # the first frames are often black while exposure settles
                ok, f = cap.read()
                if ok and f is not None and float(f.mean()) > 1.0:
                    frame = f
                    break
            if frame is None:
                tried.append(f"{name}: opened but only black / no frames")
                cap.release()
                continue
            return cap, (name, frame.shape[1], frame.shape[0])
        raise RuntimeError(
            f"Cannot open camera {self.cfg.camera_index} ({'; '.join(tried)}). Close other apps using the "
            "webcam (Zoom, Teams, Camera), allow camera access in Windows Settings > Privacy > Camera, "
            "or try --camera 1.")

    def close(self):
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        if self.landmarker is not None and hasattr(self.landmarker, "close"):
            self.landmarker.close()

    def read_raw(self):
        """Grab one frame. Returns (t, FaceFeatures|None) or None if the camera gave no frame."""
        if self._cap is None:
            raise RuntimeError("Call open() first")
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None
        t = time.monotonic()
        self.last_frame = frame
        self.last_feats = self.landmarker.process(frame)
        return t, self.last_feats

    def read(self):
        raw = self.read_raw()
        return None if raw is None else self.update(*raw)

    # ---------- core logic (camera independent, easy to test) ----------
    def _reset_filters(self):
        self._stab.reset()

    def set_smoothing(self, level):
        """1 = most direct ... 5 = steadiest. Returns the level actually set."""
        self.smoothing_level = min(max(int(level), 1), 5)
        self._stab = make_stabilizer(self.smoothing_level, self.cfg.screen_width)
        return self.smoothing_level

    def update(self, t, feats):
        self.last_sample = self._update(t, feats)
        return self.last_sample

    def _update(self, t, feats):
        cfg = self.cfg
        W, H = cfg.screen_width, cfg.screen_height
        scale = np.array([W, H], dtype=float)

        if feats is None:
            enabled, reason = self.presence.update(t, False, None, None, None)
            if not enabled:
                self._reset_filters()
            return GazeSample(t, *self._last, *self._last_raw, False, False,
                              enabled, reason, self.calibrated, None)

        closed = feats.ear < cfg.ear_closed
        if not closed:                                    # half-closed eyes (mid-blink, squint) misplace the iris
            self._ear_ref = feats.ear if self._ear_ref is None else 0.97 * self._ear_ref + 0.03 * feats.ear
        partial = (not closed) and self._ear_ref is not None and feats.ear < 0.72 * self._ear_ref
        norm = None
        if self.calibrated and not closed and not partial:
            norm = self.calibration.predict(feats.vector)
            self._last_raw = tuple(norm * scale)

        enabled, reason = self.presence.update(t, True, feats.ear, norm, feats.yaw)
        if not enabled:
            self._reset_filters()
        elif norm is not None:
            sx, sy = self._stab(self._last_raw[0], self._last_raw[1], t)
            x = float(np.clip(sx, 0, W - 1))
            y = float(np.clip(sy, 0, H - 1))
            self._last = (x, y)             # during a blink we simply hold the last point
        return GazeSample(t, *self._last, *self._last_raw, True, bool(closed),
                          enabled, reason, self.calibrated, float(feats.ear))

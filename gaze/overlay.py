"""Camera window: the webcam picture with the tracking drawn on it, so you can SEE what the tracker sees.

Shows eye outlines, iris circles, eye openness, head turn, whether input is active or paused, simple
positioning hints (distance, light, centring) and a mini screen map with the predicted gaze point
(and the calibration target while calibrating).
"""
import time

import cv2
import numpy as np

from .presence import REASON_TEXT

RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
LEFT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
IRIS_R = [468, 469, 470, 471, 472]
IRIS_L = [473, 474, 475, 476, 477]
NOSE = 1

FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN, RED, AMBER, CYAN, WHITE = (90, 220, 90), (60, 60, 235), (0, 190, 255), (255, 220, 0), (240, 240, 240)


def face_guidance(frame, feats, ear_closed=0.17):
    """[(ok, text)] - what to fix so tracking works well. Pure function (used on screen and in tests)."""
    if feats is None:
        return [(False, "No face found: face the camera, add light")]
    items = []
    ew = float(feats.vector[8])                        # eye width / frame width: ~0.08 at 60 cm
    if ew < 0.05:
        items.append((False, "Move closer to the camera"))
    elif ew > 0.15:
        items.append((False, "Move back from the camera"))
    else:
        items.append((True, "Distance OK"))
    fx, fy = float(feats.vector[5]), float(feats.vector[6])
    if not (0.3 <= fx <= 0.7 and 0.25 <= fy <= 0.75):
        items.append((False, "Centre your face in the picture"))
    else:
        items.append((True, "Face centred"))
    if frame is not None and frame.size:
        small = cv2.resize(frame, (64, 48))
        mean = float(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).mean())
        if mean < 60:
            items.append((False, "Too dark: add light on your face"))
        elif mean > 210:
            items.append((False, "Too bright: reduce glare"))
        else:
            items.append((True, "Light OK"))
    if feats.ear < ear_closed:
        items.append((False, "Eyes closed"))
    if abs(feats.yaw) > 0.18:
        items.append((False, "Face the screen (head is turned)"))
    return items


class CameraView:
    def __init__(self, cfg, name="EyeKeyboard - camera", size=(480, 360), mirror=True, max_fps=20, topmost=True,
                 monitor=None):
        self.cfg, self.name, self.size, self.mirror = cfg, name, size, mirror
        self.monitor = monitor                           # real monitor size (the keyboard window may be smaller)
        self.max_fps, self.topmost = max_fps, topmost
        self.enabled = False
        self._last = 0.0

    # ---------- window handling ----------
    def open(self):
        cv2.namedWindow(self.name, cv2.WINDOW_NORMAL)
        try:
            cv2.resizeWindow(self.name, *self.size)
            cv2.moveWindow(self.name, *self._position())
            if self.topmost:                              # stay above the fullscreen keyboard window
                cv2.setWindowProperty(self.name, getattr(cv2, "WND_PROP_TOPMOST", 5), 1)
        except cv2.error:
            pass
        self.enabled = True

    def _position(self):
        """Next to a windowed keyboard if there is room, otherwise the top-right corner of the monitor."""
        mw, mh = self.monitor or (self.cfg.screen_width, self.cfg.screen_height)
        beside = self.cfg.screen_width + 20
        if self.cfg.screen_width < mw - 40 and beside + self.size[0] <= mw:
            return beside, 20
        return max(0, mw - self.size[0] - 20), 20

    def close(self):
        if self.enabled:
            try:
                cv2.destroyWindow(self.name)
            except cv2.error:
                pass
        self.enabled = False

    def toggle(self):
        self.close() if self.enabled else self.open()

    def update(self, frame, feats=None, sample=None, target=None, note=""):
        if not self.enabled or frame is None:
            return
        now = time.monotonic()
        if now - self._last < 1.0 / self.max_fps:
            return
        self._last = now
        out = self.render(frame, feats, sample, target, note)
        if out.shape[0] != self.size[1]:                  # first frame tells us the camera's aspect ratio
            self.size = (self.size[0], out.shape[0])
            try:
                cv2.resizeWindow(self.name, *self.size)
            except cv2.error:
                pass
        cv2.imshow(self.name, out)
        try:                                              # the user closed the window with its X button
            if cv2.getWindowProperty(self.name, cv2.WND_PROP_VISIBLE) < 1:
                self.enabled = False
        except cv2.error:
            pass

    # ---------- drawing ----------
    def render(self, frame, feats=None, sample=None, target=None, note=""):
        out_w = self.size[0]
        out_h = int(round(out_w * frame.shape[0] / frame.shape[1]))          # keep the camera's own aspect ratio
        img = cv2.resize(frame, (out_w, out_h))
        if self.mirror:
            img = cv2.flip(img, 1)
        active = sample is None or sample.input_enabled
        color = GREEN if active else RED

        def px(lm, i):
            x = 1.0 - lm[i, 0] if self.mirror else lm[i, 0]
            return int(x * out_w), int(lm[i, 1] * out_h)

        if feats is not None and feats.landmarks is not None:
            lm = feats.landmarks
            for eye in (RIGHT_EYE, LEFT_EYE):
                cv2.polylines(img, [np.array([px(lm, i) for i in eye], np.int32)], True, color, 1, cv2.LINE_AA)
            for iris in (IRIS_R, IRIS_L):
                c = px(lm, iris[0])
                r = int(np.mean([np.hypot(px(lm, i)[0] - c[0], px(lm, i)[1] - c[1]) for i in iris[1:]]))
                cv2.circle(img, c, max(2, r), CYAN, 1, cv2.LINE_AA)
                cv2.circle(img, c, 2, CYAN, -1, cv2.LINE_AA)
            cv2.circle(img, px(lm, NOSE), 3, AMBER, -1, cv2.LINE_AA)
        else:
            cv2.putText(img, "No face detected", (out_w // 2 - 95, out_h // 2), FONT, 0.7, RED, 2, cv2.LINE_AA)

        # status lines (top-left)
        lines = []
        if note:
            lines.append((note, AMBER))
        if feats is not None:
            lines.append((f"eye openness {feats.ear:.2f}   head turn {feats.yaw:+.2f}", WHITE))
        if sample is not None:
            if sample.blink:
                lines.append(("BLINK", AMBER))
            lines.append((REASON_TEXT.get(sample.reason, sample.reason) if not sample.input_enabled else "Tracking",
                          color))
        for k, (text, col) in enumerate(lines):
            cv2.putText(img, text, (8, 20 + 20 * k), FONT, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, text, (8, 20 + 20 * k), FONT, 0.5, col, 1, cv2.LINE_AA)

        # positioning hints (bottom-left)
        hints = face_guidance(frame, feats, self.cfg.ear_closed)
        bad = [t for ok, t in hints if not ok]
        shown = [(t, RED) for t in bad] or [("Position looks good", GREEN)]
        for k, (text, col) in enumerate(reversed(shown[:3])):
            y = out_h - 10 - 20 * k
            cv2.putText(img, text, (8, y), FONT, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, text, (8, y), FONT, 0.5, col, 1, cv2.LINE_AA)

        # mini screen map (bottom-right): where the tracker thinks you look, and the calibration target
        if sample is not None or target is not None:
            mw, mh = 128, 72
            x0, y0 = out_w - mw - 8, out_h - mh - 8
            cv2.rectangle(img, (x0, y0), (x0 + mw, y0 + mh), (0, 0, 0), -1)
            cv2.rectangle(img, (x0, y0), (x0 + mw, y0 + mh), WHITE, 1)
            if target is not None:
                cv2.circle(img, (x0 + int(target[0] * mw), y0 + int(target[1] * mh)), 5, AMBER, 1, cv2.LINE_AA)
            if sample is not None and sample.calibrated:
                gx = min(max(sample.x / self.cfg.screen_width, 0.0), 1.0)
                gy = min(max(sample.y / self.cfg.screen_height, 0.0), 1.0)
                cv2.circle(img, (x0 + int(gx * mw), y0 + int(gy * mh)), 3, color, -1, cv2.LINE_AA)
        return img

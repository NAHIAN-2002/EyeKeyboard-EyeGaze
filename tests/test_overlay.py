import cv2
import numpy as np
import pytest

from config import GazeConfig
from gaze import CameraView, face_guidance
from gaze.features import extract_features
from gaze.tracker import GazeSample
from test_gaze import synthetic_landmarks

CFG = GazeConfig(screen_width=1280, screen_height=720)


def feats(**kw):
    return extract_features(synthetic_landmarks(**kw), 1000, 1000)


def frame(level=128):
    return np.full((480, 640, 3), level, np.uint8)


def sample(enabled=True, blink=False, reason="ok", x=640, y=360):
    return GazeSample(0.0, x, y, x, y, True, blink, enabled, reason, True, 0.3)


def texts(items):
    return [t for _, t in items]


def test_guidance_flags_each_problem():
    f = feats()
    ok = face_guidance(frame(), f)
    f2 = feats()
    f2.vector[8] = 0.03
    assert (False, "Move closer to the camera") in face_guidance(frame(), f2)
    f2.vector[8] = 0.30
    assert (False, "Move back from the camera") in face_guidance(frame(), f2)
    f3 = feats()
    f3.vector[5] = 0.9
    assert (False, "Centre your face in the picture") in face_guidance(frame(), f3)
    assert any("dark" in t for t in texts(face_guidance(frame(20), f)))
    assert any("bright" in t for t in texts(face_guidance(frame(250), f)))
    assert texts(face_guidance(frame(), None))[0].startswith("No face")
    f4 = feats(open_half=0.001)
    assert (False, "Eyes closed") in face_guidance(frame(), f4)
    f5 = feats()
    f5.yaw = 0.4
    assert any("turned" in t for t in texts(face_guidance(frame(), f5)))
    assert all(good for good, _ in ok)


def test_good_position_has_no_complaints():
    f = feats()
    f.vector[8] = 0.08
    f.vector[5], f.vector[6] = 0.5, 0.5
    assert all(ok for ok, _ in face_guidance(frame(), f))


def test_render_draws_the_tracking_overlay_and_mirrors_it():
    view = CameraView(CFG, size=(480, 360), mirror=True)
    base = frame()
    f = feats()
    img = view.render(base, f, sample())
    assert img.shape == (360, 480, 3) and img.dtype == np.uint8
    plain = cv2.flip(cv2.resize(base, (480, 360)), 1)
    assert not np.array_equal(img, plain)                                  # something was drawn
    # the iris of the eye at normalised x=0.43 appears mirrored, at x = (1-0.43)*480
    ix, iy = int((1 - 0.43) * 480), int(0.45 * 360)
    patch = img[iy - 12:iy + 12, ix - 12:ix + 12].reshape(-1, 3)
    cyan = (np.abs(patch.astype(int) - np.array([255, 220, 0])).sum(axis=1) < 60).sum()
    assert cyan > 3
    unmirrored = CameraView(CFG, size=(480, 360), mirror=False).render(base, f, sample())
    ix2 = int(0.43 * 480)
    patch2 = unmirrored[iy - 12:iy + 12, ix2 - 12:ix2 + 12].reshape(-1, 3)
    assert (np.abs(patch2.astype(int) - np.array([255, 220, 0])).sum(axis=1) < 60).sum() > 3


def test_render_states_and_mini_map():
    view = CameraView(CFG)
    no_face = view.render(frame(), None, sample(False, reason="no_face"))
    assert no_face.shape == (360, 480, 3)
    ok = view.render(frame(), feats(), sample(True))
    paused = view.render(frame(), feats(), sample(False, reason="off_screen"))
    assert not np.array_equal(ok, paused)                                  # red outline + message when paused
    with_target = view.render(frame(), feats(), sample(True, x=100, y=50), target=(0.9, 0.9), note="Dot 3/40")
    without = view.render(frame(), feats(), sample(True, x=100, y=50))
    assert not np.array_equal(with_target, without)
    assert view.render(frame(), feats(), None).shape == (360, 480, 3)


def test_window_handling_and_throttling(monkeypatch):
    calls = []
    for name in ("namedWindow", "resizeWindow", "moveWindow", "setWindowProperty", "destroyWindow"):
        monkeypatch.setattr(cv2, name, lambda *a, _n=name, **k: calls.append((_n, a)))
    shown = []
    monkeypatch.setattr(cv2, "imshow", lambda n, i: shown.append(n))
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *a: 1.0)
    view = CameraView(CFG, max_fps=1000)
    view.update(frame(), feats(), sample())
    assert shown == []                                                     # not open yet
    view.open()
    names = [c[0] for c in calls]
    assert "namedWindow" in names and "moveWindow" in names
    top = [c for c in calls if c[0] == "setWindowProperty"][0]
    assert top[1][2] == 1                                                  # always on top of the keyboard window
    moved = [c for c in calls if c[0] == "moveWindow"][0]
    assert moved[1][1] == 1280 - 480 - 20                                  # top-right corner
    view.update(frame(), feats(), sample())
    assert shown == ["EyeKeyboard - camera"]
    view.toggle()
    assert not view.enabled and ("destroyWindow" in [c[0] for c in calls])
    view.toggle()
    assert view.enabled
    slow = CameraView(CFG, max_fps=1)
    slow.open()
    shown.clear()
    slow.update(frame(), feats(), sample()); slow.update(frame(), feats(), sample())
    assert len(shown) == 1                                                 # second call within 1 s is skipped
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *a: 0.0)          # user closed the window with the X
    fast = CameraView(CFG, max_fps=1000)
    fast.open()
    fast.update(frame(), feats(), sample())
    assert not fast.enabled


def test_window_position_beside_a_windowed_keyboard_or_top_right_when_fullscreen():
    win = CameraView(GazeConfig(screen_width=1280, screen_height=720), monitor=(1920, 1080))
    assert win._position() == (1300, 20)                                   # right next to the 1280-wide window
    full = CameraView(GazeConfig(screen_width=1920, screen_height=1080), monitor=(1920, 1080))
    assert full._position() == (1920 - 480 - 20, 20)                       # fullscreen: top-right, kept on top
    small = CameraView(GazeConfig(screen_width=1280, screen_height=720), monitor=(1366, 768))
    assert small._position() == (1366 - 480 - 20, 20)                      # no room beside it: top-right corner


def test_wide_camera_pictures_are_not_squashed():
    view = CameraView(CFG, size=(480, 360))
    wide = np.full((720, 1280, 3), 128, np.uint8)
    img = view.render(wide, None, None)
    assert img.shape == (270, 480, 3)                                      # 16:9 stays 16:9
    assert view.render(frame(), None, None).shape == (360, 480, 3)          # 4:3 stays 4:3

import numpy as np
import pytest

from config import GazeConfig
from gaze import (Calibration, CalibrationSession, FaceFeatures, GazeTracker,
                  OneEuroFilter, PresenceMonitor, extract_features)

FPS = 30.0
DT = 1.0 / FPS


# ---------------------------------------------------------------- helpers
def synthetic_landmarks(iris_dx=0.0, iris_dy=0.0, open_half=0.01):
    """478 landmarks for a frontal face on a square 1000x1000 frame."""
    lm = np.zeros((478, 2))
    def eye(left, right, iris, ear_pts, x0, x1):
        cy = 0.45
        lm[left] = (x0, cy)
        lm[right] = (x1, cy)
        xa, xb = x0 + (x1 - x0) / 3, x0 + 2 * (x1 - x0) / 3
        p2, p3, p5, p6 = ear_pts[1], ear_pts[2], ear_pts[4], ear_pts[5]
        lm[p2] = (xa, cy - open_half); lm[p6] = (xa, cy + open_half)
        lm[p3] = (xb, cy - open_half); lm[p5] = (xb, cy + open_half)
        lm[iris] = ((x0 + x1) / 2 + iris_dx, cy + iris_dy)
    eye(33, 133, 468, (33, 160, 158, 133, 153, 144), 0.40, 0.46)
    eye(362, 263, 473, (362, 385, 387, 263, 373, 380), 0.54, 0.60)
    lm[1] = (0.5, 0.55); lm[234] = (0.3, 0.5); lm[454] = (0.7, 0.5)
    lm[10] = (0.5, 0.3); lm[152] = (0.5, 0.8)
    return lm


def fake_vec(nx, ny, rng=None, ear=0.30):
    """Pretend feature vector for a gaze at normalised screen position (nx, ny)."""
    n = (lambda s: rng.normal(0, s)) if rng is not None else (lambda s: 0.0)
    vr = (ny - 0.5) * 0.10
    return np.array([(nx - 0.5) * 0.20 + n(0.0008), vr + n(0.0008), ear + 0.05 * (ny - 0.5), n(0.002), n(0.002),
                     0.5 + n(0.002), 0.5 + n(0.002), 0.8 * vr + n(0.0008), 0.08])


def run_calibration(cfg, seed=0):
    rng = np.random.default_rng(seed)
    sess = CalibrationSession(grid=cfg.calib_grid, margin=cfg.calib_margin, settle_s=cfg.calib_settle_s,
                              collect_s=cfg.calib_collect_s, min_samples=cfg.calib_min_samples,
                              n_validation=cfg.calib_validation)
    t = 0.0
    for _ in range(20000):
        if sess.done:
            break
        sess.add_sample(t, fake_vec(*sess.target, rng))
        t += DT
    assert sess.done
    return sess.fit(cfg.screen_width, cfg.screen_height, cfg.ridge_alpha)


# ---------------------------------------------------------------- features
def test_features_centered_iris_and_ear():
    f = extract_features(synthetic_landmarks(), 1000, 1000)
    assert f is not None and f.vector.shape == (9,)
    assert abs(f.vector[0]) < 1e-6 and abs(f.vector[1]) < 1e-6
    assert f.ear == pytest.approx(1 / 3, abs=1e-3)
    assert abs(f.yaw) < 1e-6 and abs(f.pitch) < 1e-6


def test_features_iris_shift_and_blink():
    right = extract_features(synthetic_landmarks(iris_dx=0.012), 1000, 1000)
    down = extract_features(synthetic_landmarks(iris_dy=0.006), 1000, 1000)
    assert right.vector[0] == pytest.approx(0.2, abs=1e-6)
    assert down.vector[1] == pytest.approx(0.1, abs=1e-6)
    closed = extract_features(synthetic_landmarks(open_half=0.001), 1000, 1000)
    assert closed.ear < GazeConfig().ear_closed


def test_features_rejects_bad_input():
    assert extract_features(np.zeros((10, 3)), 640, 480) is None
    assert extract_features(np.zeros((478, 3)), 640, 480) is None


# ---------------------------------------------------------------- filter
def test_one_euro_smooths_and_tracks_steps():
    rng = np.random.default_rng(1)
    f = OneEuroFilter(0.8, 0.01, 1.0)
    out = [f(500 + rng.normal(0, 5), i * DT) for i in range(300)]
    assert np.std(out[60:]) < 2.5
    out = [f(1000 + rng.normal(0, 5), (300 + i) * DT) for i in range(60)]
    assert abs(out[-1] - 1000) < 30


# ---------------------------------------------------------------- calibration
def test_calibration_recovers_mapping_and_saves(tmp_path):
    cfg = GazeConfig()
    cal = run_calibration(cfg)
    rng = np.random.default_rng(5)
    pts = rng.uniform(0.1, 0.9, size=(100, 2))
    pred = cal.predict_many(np.array([fake_vec(*p) for p in pts]))
    err = np.linalg.norm((pred - pts) * [cfg.screen_width, cfg.screen_height], axis=1)
    assert err.mean() < 60                       # px, on a 1920x1080 screen
    assert cal.train_rmse_px < 60

    path = tmp_path / "cal.json"
    cal.save(path)
    again = Calibration.load(path)
    v = fake_vec(0.3, 0.7)
    assert np.allclose(cal.predict(v), again.predict(v))


def test_calibration_session_repeats_target_when_too_few_samples():
    cfg = GazeConfig()
    sess = CalibrationSession(grid=cfg.calib_grid, margin=cfg.calib_margin, settle_s=cfg.calib_settle_s,
                              collect_s=cfg.calib_collect_s, min_samples=cfg.calib_min_samples,
                              n_validation=cfg.calib_validation)
    first = sess.target
    t = 0.0
    sess.add_sample(t, fake_vec(*first))        # starts the window
    sess.add_sample(t + 10.0, fake_vec(*first))  # long gap -> window closes with <10 samples
    assert sess.target == first and not sess.done


def test_drift_correction_removes_offset():
    cfg = GazeConfig()
    cal = run_calibration(cfg)
    shifted = [fake_vec(0.5, 0.5) + np.array([0.01, 0.0, 0, 0, 0, 0, 0, 0, 0]) for _ in range(20)]
    before = cal.predict(shifted[0])
    assert abs(before[0] - 0.5) > 0.02
    cal.recenter(shifted, (0.5, 0.5))
    after = cal.predict(shifted[0])
    assert np.allclose(after, (0.5, 0.5), atol=1e-6)
    cal.nudge(shifted[0], (0.52, 0.5), rate=0.5)
    assert cal.predict(shifted[0])[0] > 0.5


# ---------------------------------------------------------------- presence
def _drive(pm, start, seconds, **kw):
    t = start
    res = None
    while t < start + seconds:
        res = pm.update(t, kw.get("face", True), kw.get("ear", 0.3), kw.get("gaze", (0.5, 0.5)),
                        kw.get("yaw", 0.0))
        t += DT
    return t, res


def test_presence_off_screen_pause_and_resume():
    pm = PresenceMonitor(GazeConfig())
    t, res = _drive(pm, 0, 1.0)
    assert res == (True, "ok")
    t, res = _drive(pm, t, 0.3, gaze=(1.6, 0.5))          # short glance: ignored
    assert res[0] is True
    t, res = _drive(pm, t, 0.6, gaze=(1.6, 0.5))          # keeps looking away
    assert res == (False, "off_screen")
    t, res = _drive(pm, t, 0.5, gaze=(0.5, 0.5))          # back, but not stable yet
    assert res[0] is False
    t, res = _drive(pm, t, 0.6, gaze=(0.5, 0.5))
    assert res == (True, "ok")


def test_presence_blinks_vs_long_closure_and_no_face_and_head_turn():
    pm = PresenceMonitor(GazeConfig())
    t, res = _drive(pm, 0, 0.3, ear=0.05)                 # normal blink
    assert res[0] is True
    t, res = _drive(pm, t, 1.5, ear=0.05)
    assert res == (False, "eyes_closed")
    t, res = _drive(pm, t, 1.0)
    assert res[0] is True

    pm = PresenceMonitor(GazeConfig())
    _, res = _drive(pm, 0, 0.8, face=False, ear=None, gaze=None, yaw=None)
    assert res == (False, "no_face")
    pm = PresenceMonitor(GazeConfig())
    _, res = _drive(pm, 0, 1.0, yaw=0.4)
    assert res == (False, "head_turned")


# ---------------------------------------------------------------- tracker (no camera)
def make_feats(nx, ny, ear=0.30, yaw=0.0):
    v = fake_vec(nx, ny, ear=ear)
    v[3] = yaw
    return FaceFeatures(vector=v, ear=float(v[2]) if ear == 0.30 else ear, yaw=yaw, pitch=0.0)


def test_tracker_end_to_end_with_synthetic_features():
    cfg = GazeConfig()
    tr = GazeTracker(cfg, landmarker=object())
    tr.set_calibration(run_calibration(cfg))
    t = 0.0
    for _ in range(90):
        s = tr.update(t, make_feats(0.25, 0.75)); t += DT
    assert s.input_enabled and s.calibrated
    assert abs(s.x - 0.25 * cfg.screen_width) < 40 and abs(s.y - 0.75 * cfg.screen_height) < 40

    held = (s.x, s.y)
    for _ in range(5):                                   # blink: position is held
        s = tr.update(t, make_feats(0.25, 0.75, ear=0.05)); t += DT
    assert s.blink and s.input_enabled and (s.x, s.y) == held

    for _ in range(45):                                  # looks far off-screen
        s = tr.update(t, make_feats(1.8, 0.5)); t += DT
    assert not s.input_enabled and s.reason == "off_screen"
    assert 0 <= s.x < cfg.screen_width                   # output always clipped to the screen

    for _ in range(60):                                  # returns -> resumes
        s = tr.update(t, make_feats(0.5, 0.5)); t += DT
    assert s.input_enabled

    for _ in range(30):                                  # face lost
        s = tr.update(t, None); t += DT
    assert not s.input_enabled and s.reason == "no_face"


def test_tracker_uncalibrated_does_not_crash():
    tr = GazeTracker(GazeConfig(), landmarker=object())
    s = tr.update(0.0, make_feats(0.5, 0.5))
    assert not s.calibrated and s.input_enabled


# ---------------------------------------------------------------- real MediaPipe (skipped if unavailable)
def test_real_face_mesh_blank_image_has_no_face():
    pytest.importorskip("mediapipe")
    from gaze.landmarks import FaceLandmarker
    lm = FaceLandmarker()
    try:
        assert lm.process(np.zeros((480, 640, 3), np.uint8)) is None
    finally:
        lm.close()


def test_real_face_mesh_on_sample_photo():
    pytest.importorskip("mediapipe")
    try:
        from skimage import data
        img = data.astronaut()[:, :, ::-1].copy()          # RGB -> BGR
    except Exception:
        pytest.skip("sample photo not available")
    from gaze.landmarks import FaceLandmarker
    lm = FaceLandmarker()
    try:
        f = lm.process(img)
    finally:
        lm.close()
    assert f is not None, "face mesh found no face in the sample photo"
    assert f.vector.shape == (9,) and np.all(np.isfinite(f.vector))
    assert 0.15 < f.ear < 0.5 and abs(f.yaw) < 0.25
    assert abs(f.vector[0]) < 0.3 and abs(f.vector[1]) < 0.3


# ---------------------------------------------------------------- camera opening (Windows backends, black frames)
class FakeCap:
    def __init__(self, opened=True, frames=None):
        self._opened, self._frames, self.props, self.released = opened, list(frames or []), {}, False

    def isOpened(self): return self._opened
    def set(self, k, v): self.props[k] = v
    def release(self): self.released = True

    def read(self):
        if not self._frames:
            return False, None
        return True, self._frames.pop(0)


def _tracker_with_caps(monkeypatch, caps, nt=True):
    import cv2
    import gaze.tracker as tr
    calls = []

    def fake_capture(index, api=None):
        calls.append(api)
        return caps.pop(0)

    monkeypatch.setattr(cv2, "VideoCapture", fake_capture)
    monkeypatch.setattr(tr.os, "name", "nt" if nt else "posix")
    t = GazeTracker(GazeConfig(), landmarker=object())
    return t, calls


def test_camera_opening_prefers_directshow_on_windows_and_falls_back(monkeypatch):
    import cv2
    good = np.full((480, 640, 3), 90, np.uint8)
    black = np.zeros((480, 640, 3), np.uint8)
    # DirectShow gives only black frames -> falls back to the default backend, which works
    t, calls = _tracker_with_caps(monkeypatch, [FakeCap(True, [black] * 15), FakeCap(True, [good])])
    t.open()
    assert calls == [cv2.CAP_DSHOW, None] and t.camera_info == ("default", 640, 480)
    # DirectShow works at once
    t, calls = _tracker_with_caps(monkeypatch, [FakeCap(True, [black, good])])
    t.open()
    assert calls == [cv2.CAP_DSHOW] and t.camera_info[0] == "DirectShow"
    # on other systems only the default backend is used
    t, calls = _tracker_with_caps(monkeypatch, [FakeCap(True, [good])], nt=False)
    t.open()
    assert calls == [None]


def test_camera_failure_message_is_helpful(monkeypatch):
    t, _ = _tracker_with_caps(monkeypatch, [FakeCap(False), FakeCap(True, [])])
    with pytest.raises(RuntimeError) as e:
        t.open()
    msg = str(e.value)
    assert "Cannot open camera 0" in msg and "DirectShow: could not open" in msg and "Privacy" in msg

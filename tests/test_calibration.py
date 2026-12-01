import copy

import numpy as np
import pytest

from config import GazeConfig
from eye_sim import collect, sim_vec
from gaze.calibration import (VALIDATION_TARGETS, Calibration, CalibrationSession, Correction, region_of)

W, H = 1920, 1080
SCALE = np.array([W, H])


def true_error(cal, head=(0, 0, 0, 0), seed=9, n=500):
    rng = np.random.default_rng(seed)
    pts = rng.uniform([0.03, 0.03], [0.97, 0.97], size=(n, 2))
    F = np.array([sim_vec(x, y, rng, head=head) for x, y in pts])
    err = np.linalg.norm((cal.predict_many(F) - pts) * SCALE, axis=1)
    top = pts[:, 1] < 0.3
    return float(np.sqrt(np.mean(err ** 2))), float(np.sqrt(np.mean(err[top] ** 2)))


def run_check(session, head=(0, 0, 0, 0), seed=100):
    rng = np.random.default_rng(seed)
    t = 0.0
    while not session.done:
        session.add_sample(t, sim_vec(*session.target, rng, head=head))
        t += 0.02
    return session


# ---------------------------------------------------------------- session layouts
def test_default_session_is_the_classic_9_plus_an_upper_row_and_9_check_dots():
    s = CalibrationSession.from_config(GazeConfig())
    assert s.n_cal == 12 and len(s.targets) == 21 and s.stage == "calibrate"
    ys = sorted({round(y, 2) for _, y in s.targets[:12]})
    xs = sorted({round(x, 2) for x, _ in s.targets[:12]})
    assert ys == [0.07, 0.27, 0.5, 0.93] and xs == [0.08, 0.5, 0.92]
    val = s.targets[12:]
    assert val == VALIDATION_TARGETS and len(val) == 9
    assert sum(1 for _, y in val if y < 0.45) >= 4                       # most check dots are in the upper half
    assert not set(map(tuple, np.round(val, 2))) & set(map(tuple, np.round(s.targets[:12], 2)))


def test_calibration_point_choices_and_accuracy_only_session():
    g = lambda **kw: CalibrationSession.from_config(GazeConfig(**kw))
    c9 = g(calib_points=9)
    assert c9.n_cal == 9 and sorted({round(y, 2) for _, y in c9.targets[:9]}) == [0.08, 0.5, 0.92]   # the old 9 dots
    assert g(calib_points=20).n_cal == 20 and g(calib_points=30).n_cal == 30
    assert g(calib_points=9, calib_validation=0).targets[-1] != VALIDATION_TARGETS[-1]
    assert g(calib_grid=(4, 3)).n_cal == 12 and g(calib_points=9, calib_validation=0).n_cal == 9
    only = CalibrationSession.from_config(GazeConfig(), only_check=True)
    assert only.n_cal == 0 and only.stage == "validate" and only.targets == VALIDATION_TARGETS


def test_check_dots_are_shorter_than_calibration_dots():
    s = CalibrationSession(grid=(3, 3), n_validation=2, settle_s=0.7, collect_s=1.5, min_samples=5)
    assert s._settle + s._collect == pytest.approx(2.2)
    rng = np.random.default_rng(0)
    t = 0.0
    while s.stage == "calibrate":
        s.add_sample(t, sim_vec(*s.target, rng)); t += 0.02
    assert s._settle + s._collect == pytest.approx(1.8)
    interim = s.interim_fit(W, H)
    assert isinstance(interim, Calibration) and s.interim_fit(W, H) is interim


# ---------------------------------------------------------------- the correction
def dots(n=12, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform([0.1, 0.1], [0.9, 0.9], size=(n, 2))


def test_correction_removes_a_shift_a_gain_error_and_leaves_noise_alone():
    rng = np.random.default_rng(1)
    T = dots()
    shifted = T + [0.04, -0.03] + rng.normal(0, 0.004, T.shape)
    corr, info = Correction.fit(shifted, T, SCALE)
    assert corr.kind != "none" and np.sqrt(np.mean(info["after"] ** 2)) < 0.4 * np.sqrt(np.mean(info["before"] ** 2))
    squeezed = T.copy()
    squeezed[:, 1] = 0.5 + 0.75 * (T[:, 1] - 0.5) + rng.normal(0, 0.004, len(T))     # vertical range too small
    corr, info = Correction.fit(squeezed, T, SCALE)
    assert corr.kind in ("gain", "vquad") and np.sqrt(np.mean(info["after"] ** 2)) < 0.6 * np.sqrt(np.mean(info["before"] ** 2))
    clean = T + rng.normal(0, 0.006, T.shape)
    corr, info = Correction.fit(clean, T, SCALE)
    assert corr.kind == "none"                                                          # must not "fix" what is not broken


def test_correction_apply_serialise_and_safety_limits():
    P = np.array([[0.2, 0.3], [0.7, 0.9]])
    assert np.allclose(Correction().apply(P), P)
    assert np.allclose(Correction("offset", (0.1, -0.1)).apply(P), P + [0.1, -0.1])
    assert np.allclose(Correction("gain", (1.0, 0.0, 1.2, -0.1)).apply(P)[:, 1], 1.2 * P[:, 1] - 0.1)
    c = Correction("vquad", (1.0, 0.0, 0.05, 1.0, 0.1))
    assert np.allclose(c.apply(P)[:, 1], 0.05 + P[:, 1] + 0.1 * P[:, 1] ** 2)
    again = Correction.from_dict(c.to_dict())
    assert again.kind == "vquad" and np.allclose(again.apply(P), c.apply(P))
    with pytest.raises(ValueError):
        Correction.from_dict({"kind": "weird"})
    # absurd inputs cannot produce a wild gain
    T = dots()
    corr = Correction._fit_kind("gain", T * 0.1, T)
    assert 0.6 <= corr.params[0] <= 1.6 and 0.6 <= corr.params[2] <= 1.6
    c2, info = Correction.fit(T[:4], T[:4] + 0.05, SCALE)                               # too few dots: only simple kinds
    assert c2.kind in ("none", "offset")


# ---------------------------------------------------------------- the whole flow on simulated eyes
def test_accuracy_test_measures_and_corrects_drift():
    cfg = GazeConfig()
    s = collect(CalibrationSession.from_config(cfg), np.random.default_rng(1))
    cal = s.fit(W, H)
    assert cal.val_before_px is not None and cal.val_after_px is not None
    assert cal.val_after_px <= cal.val_before_px * 1.02 and cal.correction.kind in Correction.KINDS
    assert {"top", "bottom", "left", "right", "center"} <= set(cal.region_after) == set(cal.region_before)
    assert len(cal.val_points) == len(VALIDATION_TARGETS) and all(len(p) == 4 for p in cal.val_points)
    assert cal.cv_rmse_px > 0 and cal.train_rmse_px > 0 and cal.val_rmse_px == cal.val_after_px
    assert region_of(0.5, 0.1) == "top" and region_of(0.5, 0.5) == "center"


def test_a_head_shift_after_calibration_does_not_throw_the_pointer_off():
    s = collect(CalibrationSession.from_config(GazeConfig(calib_validation=0)), np.random.default_rng(1))
    cal = s.fit(W, H)
    still, _ = true_error(cal)
    moved, _ = true_error(cal, head=(0.0, 0.05, 0.04, 0.03))
    assert moved < 1.25 * still                                   # the head columns cannot dominate the prediction


def test_standalone_accuracy_test_corrects_drift_without_recalibrating():
    s = collect(CalibrationSession.from_config(GazeConfig()), np.random.default_rng(2))
    cal = s.fit(W, H)
    drift = (0.0, 0.06, 0.05, 0.04)                               # the user has moved since calibrating
    before, _ = true_error(cal, head=drift)
    fixed = copy.deepcopy(cal)
    cal.offset = np.array([0.02, -0.02])                          # an old manual drift fix is replaced by the new test
    chk = run_check(CalibrationSession.from_config(GazeConfig(), only_check=True), head=drift)
    info = chk.correct(fixed)
    after, _ = true_error(fixed, head=drift)
    assert after < before * 1.02 and np.allclose(fixed.offset, 0) and info["kind"] in Correction.KINDS
    with pytest.raises(RuntimeError):
        CalibrationSession.from_config(GazeConfig(), only_check=True).correct(fixed)    # not finished yet
    with pytest.raises(RuntimeError):
        chk.fit(W, H)                                              # an accuracy-only session cannot calibrate


def test_the_accuracy_test_helps_when_the_base_model_is_systematically_off():
    # a calibration whose base model is biased (as after drift): the correction must reduce the real error
    s = collect(CalibrationSession.from_config(GazeConfig(calib_validation=0)), np.random.default_rng(3))
    cal = s.fit(W, H)
    biased = copy.deepcopy(cal)
    biased.ymean = biased.ymean + np.array([0.03, 0.05])           # simulate the model being shifted by drift
    before, before_top = true_error(biased)
    fixed = copy.deepcopy(biased)
    run_check_session = run_check(CalibrationSession.from_config(GazeConfig(), only_check=True))
    run_check_session.correct(fixed)
    after, after_top = true_error(fixed)
    assert after < 0.7 * before and after_top < 0.8 * before_top


def test_auto_model_is_still_available_and_beats_classic_on_the_simulated_nonlinear_eye():
    s = collect(CalibrationSession(cols=5, rows_y=(0.06, 0.21, 0.40, 0.60, 0.78, 0.94), x_margin=0.05, n_validation=0),
                np.random.default_rng(1))
    auto = Calibration.fit(np.array(s._X), np.array(s._Y), W, H, model="auto")
    classic = Calibration.fit(np.array(s._X), np.array(s._Y), W, H)
    assert auto.model == "auto" and classic.model == "classic" and auto.degree in (2, 3)
    assert true_error(auto)[0] < true_error(classic)[0]


# ---------------------------------------------------------------- persistence and speed
def test_save_load_roundtrip_and_old_formats_are_rejected(tmp_path):
    cal = collect(CalibrationSession.from_config(GazeConfig()), np.random.default_rng(4)).fit(W, H)
    cal.recenter([sim_vec(0.5, 0.5, np.random.default_rng(0))] * 5, (0.5, 0.5))
    path = tmp_path / "c.json"
    cal.save(path)
    again = Calibration.load(path)
    v = sim_vec(0.3, 0.2, np.random.default_rng(5))
    assert np.allclose(cal.predict(v), again.predict(v)) and again.model == "classic"
    assert again.correction.kind == cal.correction.kind and again.region_after == cal.region_after
    assert again.val_before_px == pytest.approx(cal.val_before_px)
    import json
    d = json.loads(path.read_text())
    d["version"] = 2                                               # the earlier dense-calibration format
    path.write_text(json.dumps(d))
    with pytest.raises(ValueError):
        Calibration.load(path)
    d["version"], d["mu"] = 3, d["mu"][:-1]
    path.write_text(json.dumps(d))
    with pytest.raises(ValueError):
        Calibration.load(path)
    with pytest.raises(ValueError):
        Calibration.fit(np.zeros((5, 9)), np.zeros((5, 2)), W, H)


def test_fitting_is_fast():
    import time
    s = collect(CalibrationSession.from_config(GazeConfig()), np.random.default_rng(3))
    t0 = time.time()
    s.fit(W, H)
    assert time.time() - t0 < 2.0
